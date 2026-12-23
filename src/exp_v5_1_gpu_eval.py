"""
WaveMuon v5.1.0 Comprehensive Resumable GPU Verification Suite (`src/exp_v5_1_gpu_eval.py`).

Atomic JSON-checkpointed benchmark suite (`--resume` enabled automatically whenever `--out`
exists) comparing WaveMuon v5.1.0 against well-tuned AdamW (fused & 8-bit), NorMuon,
Muon+PH (NS5), Muon_N3+PH (kernel-matched N3), and WaveMuon v5.0 across 4 tracks:

  Track 0 (T0): Speed, Numerical Precision & Roofline Validation
    - T0A: Triton `dual-fp16` Gram-N3 vs cuBLAS tf32/fp32 vs fp64 SVD + adversarial stress;
           Triton `fused_int8_mom_nesterov`, `fused_int8_mom_probe_nesterov` (`r=64`, `r=128`),
           and `fused_aux_adamw_int8_log_u8` accuracy & standalone kernel speedup.
    - T0B: Full 28-layer Qwen2.5-1.5B (196 mats + norms + embed) step latency & VRAM
           (AdamW fused, 8-bit AdamW, Muon NS5, Muon_N3, v5.0, v5.0 i8, v5.1 Triton/cuBLAS/fused-i8).
    - T0C: 7B Transformer layer-slice (4096x11008 MLP + 4096x4096 Attn, n/m=2.69 >= 7/3) latency.

  Track 1 (T1): 3-Seed 30M GPT Pretraining (A1_clean & A2_noisy) + 16-Expert 2D Sparse MoE
    - Includes tuned AdamW (cosine LR sweep), 8-bit AdamW (if available), NorMuon,
      Muon+PH (NS5), Muon_N3+PH, v5.0 (`safe_3band`, `dyadic_4band`), and v5.1.0 (`dense`, `ph`, `ph_i8`).

  Track 2 (T2): Qwen2.5-1.5B-Instruct Post-Training
    - T2A: 60-step GRPO RLVR (safe LR 5e-5, seeds 42 & 43) + 30-step 3x-LR shock (1.5e-4, s=42)
           comparing tuned AdamW, 8-bit AdamW, NorMuon, Muon+PH, Muon_N3+PH, v5.0, v5.1.0, v5.1.0-i8.
    - T2B: 60-step Sparse/Low-Rank CoT SFT on hard arithmetic (Pass@1 vs WikiText-2 dNLL).

  Track 3 (T3): 6.9B 64-Expert OLMoE-1B-7B-0125-Instruct Native GPU (<40 GiB) int8 Showcase
    - Runs when GPU VRAM >= 38 GB: compares v5.1.0 fused-int8 (`0 MB` CPU offload, `bf16` scales,
      `sketch_int8`, `r<=64` MoE cap, `N3` + Triton SYRK + Triton Quant) against v5.0 int8 / 8-bit AdamW.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import math
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p_dir in (SCRIPT_DIR, "/content"):
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)

from triton_syrk import TRITON_AVAILABLE, batched_syrk, batched_dual_fp16_symm
from triton_quant import (
    TRITON_QUANT_AVAILABLE,
    fused_int8_mom_nesterov,
    fused_int8_mom_probe_nesterov,
    fused_aux_adamw_int8_log_u8,
)
from wavemuon import (
    HybridSpectralOptimizer,
    WaveMuon,
    WaveMuonV4,
    WaveMuonV5,
    WaveMuonV51,
    muon_ns5_kernel,
    muon_n3_kernel,
    n3_gram_filtration_v5_1,
    n3_xspace_filtration_v5_1,
)
from exp_v2_pretrain_ablation import (
    MiniGPT,
    MiniMoEGPT,
    eval_val_loss,
    get_batch,
    load_wikitext_tokens,
)
from exp_v2_rlvr_scale import (
    compute_token_logprobs,
    eval_forgetting_nll,
    eval_pass1,
    generate_hard_arithmetic,
    verify_ans,
)

try:
    import bitsandbytes as bnb
    BNB_AVAILABLE = True
except Exception:
    bnb = None
    BNB_AVAILABLE = False


def save_json(path: str, data: dict):
    """Atomic JSON write so checkpoints can never corrupt on runtime disconnect."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _opt_state_bytes(opt) -> dict:
    gpu_mom = cpu_mom = gpu_sk = gpu_aux = cpu_aux = 0

    def _acc(obj, bucket: str):
        nonlocal gpu_mom, cpu_mom, gpu_sk, gpu_aux, cpu_aux
        if isinstance(obj, torch.Tensor):
            nb = obj.numel() * obj.element_size()
            if bucket == "mom":
                if obj.is_cuda:
                    gpu_mom += nb
                else:
                    cpu_mom += nb
            elif bucket == "sk":
                if obj.is_cuda:
                    gpu_sk += nb
            else:
                if obj.is_cuda:
                    gpu_aux += nb
                else:
                    cpu_aux += nb
        elif isinstance(obj, dict):
            for v in obj.values():
                _acc(v, bucket)

    for st in opt.state.values():
        for k, v in st.items():
            if k == "M":
                _acc(v, "mom")
            elif k == "Y_prev":
                _acc(v, "sk")
            else:
                _acc(v, "aux")
    return {
        "mom_gpu_mb": round(gpu_mom / 1e6, 2),
        "mom_cpu_mb": round(cpu_mom / 1e6, 2),
        "sketch_gpu_mb": round(gpu_sk / 1e6, 2),
        "aux_gpu_mb": round(gpu_aux / 1e6, 2),
        "aux_cpu_mb": round(cpu_aux / 1e6, 2),
        "total_gpu_mb": round((gpu_mom + gpu_sk + gpu_aux) / 1e6, 2),
        "total_cpu_mb": round((cpu_mom + cpu_aux) / 1e6, 2),
    }


class GPUNorMuon(torch.optim.Optimizer):
    """
    Hybrid NorMuon baseline (unfloored post-NS row-RMS normalization on 2D hidden matrices +
    decoupled AdamW on norms/embeddings/routers) for apples-to-apples LLM comparisons.
    """

    def __init__(self, param_groups, lr=1e-4, momentum=0.95, beta2=0.95, eps=1e-8, weight_decay=0.01, bf16=True):
        defaults = dict(
            lr=lr, momentum=momentum, beta2=beta2, eps=eps, weight_decay=weight_decay,
            adam_betas=(0.9, 0.95), use_matrix=True,
        )
        super().__init__(param_groups, defaults)
        self.bf16 = bf16

    @classmethod
    def from_model(cls, model: nn.Module, lr: float = 1e-4, aux_lr: Optional[float] = None,
                   weight_decay: float = 0.01, momentum: float = 0.95, bf16: bool = True):
        if aux_lr is None:
            aux_lr = min(lr * 0.25, 1e-3)
        aux_kw = ("embed", "wte", "wpe", "lm_head", "norm", "ln_", "router", "shared_expert_gate")
        no_wd_kw = ("norm", "ln_", "router", "shared_expert_gate")
        mat_p, aux_wd, aux_nowd = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            ln = name.lower()
            is_router = ln.endswith(".mlp.gate.weight") or ".router." in ln
            if p.ndim != 2 or any(k in ln for k in aux_kw) or is_router:
                if p.ndim >= 2 and (not is_router) and (not any(k in ln for k in no_wd_kw)):
                    aux_wd.append(p)
                else:
                    aux_nowd.append(p)
            else:
                mat_p.append(p)
        pgs = []
        if mat_p:
            pgs.append({"params": mat_p, "use_matrix": True, "lr": lr, "weight_decay": weight_decay})
        if aux_wd:
            pgs.append({"params": aux_wd, "use_matrix": False, "lr": aux_lr, "weight_decay": weight_decay})
        if aux_nowd:
            pgs.append({"params": aux_nowd, "use_matrix": False, "lr": aux_lr, "weight_decay": 0.0})
        return cls(pgs, lr=lr, momentum=momentum, weight_decay=weight_decay, bf16=bf16)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if not group.get("use_matrix", True):
                b1, b2 = group["adam_betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((st["m"] / (st["v"].sqrt() / math.sqrt(bc2) + eps)).to(p.dtype), alpha=-lr / bc1)
                continue

            beta = group["momentum"]
            b2 = group["beta2"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["M"] = torch.zeros_like(p, dtype=torch.float32)
                    st["vr"] = torch.zeros((p.size(0), 1), dtype=torch.float32, device=p.device)
                st["step"] += 1
                M = st["M"]
                gf = g.float()
                M.mul_(beta).add_(gf, alpha=1.0 - beta)
                M_eff = M.mul(beta).add_(gf, alpha=1.0 - beta)
                D = muon_ns5_kernel(M_eff, bf16=self.bf16).float()
                st["vr"].mul_(b2).add_(gf.square().mean(dim=1, keepdim=True), alpha=1.0 - b2)
                vr_hat = st["vr"] / (1.0 - b2 ** st["step"])
                D_raw = D / (vr_hat.sqrt() + eps)
                D_out = D_raw * (D.norm() / D_raw.norm().clamp_min(1e-12))
                scale = 0.2 * math.sqrt(max(p.shape))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(D_out.to(p.dtype), alpha=-lr * scale)


# =============================================================================
# TRACK 0: Numerical Precision, Fused Triton Quant Kernels & 1.5B/7B Latency
# =============================================================================

def run_track0_kernels_and_latency(results: dict, out_path: str) -> None:
    print("\n=== TRACK 0: N3 GRAM-SPACE, FUSED TRITON QUANT & 1.5B/7B LATENCY ===", flush=True)
    device = "cuda"
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    t0_out = results.setdefault("track0_v51_roofline", {
        "triton_available": TRITON_AVAILABLE,
        "triton_quant_available": TRITON_QUANT_AVAILABLE,
        "bnb_available": BNB_AVAILABLE,
        "n3_kernel_bench": {},
        "triton_quant_bench": {},
        "qwen15b_latency_ms": {},
        "llama7b_slice_latency_ms": {},
    })

    # --- T0A: Gram-Space N3 (dual-fp16 Triton vs fp32 vs NS5) across 1.5B, 7B, and OLMoE shapes ---
    if not t0_out["n3_kernel_bench"]:
        print("\n--- T0A: N3 Gram-Space vs X-Space vs NS5 Kernel Speed & Precision ---", flush=True)
        for label, shp in [
            ("1.5B_MLP_8x1536x8960",   (8, 1536, 8960)),
            ("1.5B_Attn_28x1536x1536", (28, 1536, 1536)),
            ("1.5B_PH_64x128x1536",    (64, 128, 1536)),
            ("7B_MLP_4x4096x11008",    (4, 4096, 11008)),
            ("OLMoE_Exp_16x1024x2048", (16, 1024, 2048)),
        ]:
            torch.manual_seed(42)
            X = torch.randn(*shp, device=device, dtype=dtype) * (1.0 / math.sqrt(shp[2]))
            B = shp[0]
            w_full = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32).unsqueeze(0).expand(B, 4)

            # Accuracy: dual-fp16 Triton Gram-N3 & fused bf16 X-Space N3 vs fp32 reference on first slice
            Acc_dp, _, _ = n3_gram_filtration_v5_1(X[:2], w_full[:2], bf16=True, use_triton_syrk=True, step0_precision="dual_fp16")
            Acc_xs, _, _ = n3_xspace_filtration_v5_1(X[:2], w_full[:2], bf16=True, use_triton_syrk=True)
            Acc_f32, _, _ = n3_gram_filtration_v5_1(X[:2].float(), w_full[:2], bf16=False, use_triton_syrk=False, step0_precision="fp32")
            rel_err = float((Acc_dp.float() - Acc_f32).norm() / Acc_f32.norm().clamp_min(1e-12))
            rel_err_xs = float((Acc_xs.float() - Acc_f32).norm() / Acc_f32.norm().clamp_min(1e-12))
            sv0 = float(torch.linalg.svdvals(Acc_dp[0].float())[0].item())
            sv0_xs = float(torch.linalg.svdvals(Acc_xs[0].float())[0].item())

            def _bench_fn(fn, n_warm=3, n_it=12):
                for _ in range(n_warm):
                    _ = fn()
                torch.cuda.synchronize()
                ta = time.perf_counter()
                for _ in range(n_it):
                    _ = fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - ta) * 1000.0 / n_it

            ms_ns5 = _bench_fn(lambda: muon_ns5_kernel(X, bf16=bf16_ok))
            ms_n3_tr = _bench_fn(lambda: muon_n3_kernel(X, bf16=bf16_ok, use_triton_syrk=True))
            ms_n3_cu = _bench_fn(lambda: muon_n3_kernel(X, bf16=bf16_ok, use_triton_syrk=False))
            t0_out["n3_kernel_bench"][label] = {
                "ns5_ms": round(ms_ns5, 3),
                "n3_triton_ms": round(ms_n3_tr, 3),
                "n3_cublas_ms": round(ms_n3_cu, 3),
                "speedup_vs_ns5": round(ms_ns5 / max(ms_n3_tr, 1e-6), 3),
                "xs_bf16_rel_err": round(rel_err_xs, 5),
                "xs_bf16_sv_max": round(sv0_xs, 5),
                "dual_fp16_rel_err": round(rel_err, 5),
                "dual_fp16_sv_max": round(sv0, 5),
            }
            print(
                f"  {label:24s} | NS5={ms_ns5:6.2f}ms | N3-Triton={ms_n3_tr:6.2f}ms ({ms_ns5/max(ms_n3_tr,1e-6):.2f}x) "
                f"| N3-cuBLAS={ms_n3_cu:6.2f}ms | xs_rel={rel_err_xs:.4f} sv={sv0_xs:.4f} | gram_dp16_rel={rel_err:.4f}",
                flush=True,
            )
            del X, Acc_dp, Acc_xs, Acc_f32
            torch.cuda.empty_cache()

        # Adversarial GPU dual-fp16 stress test (spike1_bulk0.005 & 1e-13..1e-3 on real GPU fp16 Tensor Cores!)
        torch.manual_seed(902)
        U_a, _, Vh_a = torch.linalg.svd(torch.randn(128, 512, device=device), full_matrices=False)
        adv_out = {}
        for cname, s_vec in [
            ("spike1_bulk0.005", torch.cat([torch.tensor([1.0], device=device), torch.full((127,), 0.005, device=device)])),
            ("dyn_1e-13..1e-3", torch.exp(torch.linspace(math.log(1e-3), math.log(1e-13), 128, device=device))),
            ("powerlaw_0.015", torch.exp(torch.linspace(0.0, math.log(0.015), 128, device=device))),
        ]:
            Ma = ((U_a * s_vec.unsqueeze(0)) @ Vh_a).unsqueeze(0)
            w1 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
            Adp, _, _ = n3_gram_filtration_v5_1(Ma, w1, bf16=True, use_triton_syrk=True, step0_precision="dual_fp16")
            Aref, _, _ = n3_gram_filtration_v5_1(Ma, w1, bf16=False, use_triton_syrk=False, step0_precision="fp32")
            sv_a = float(torch.linalg.svdvals(Adp[0].float())[0].item())
            rel_a = float((Adp[0].float() - Aref[0]).norm() / Aref[0].norm().clamp_min(1e-12))
            adv_out[cname] = {"sv_max": round(sv_a, 5), "rel_err": round(rel_a, 5), "finite": bool(torch.isfinite(Adp).all().item())}
            print(f"  GPU dual-fp16 adv {cname:18s}: sv_max={sv_a:.4f}, rel_err={rel_a:.4f}, finite={adv_out[cname]['finite']}", flush=True)
        t0_out["n3_kernel_bench"]["gpu_dual_fp16_adversarial"] = adv_out
        save_json(out_path, results)

    # --- T0A2: Fused Triton Quantized Kernels Parity & Speedup ---
    if not t0_out["triton_quant_bench"]:
        print("\n--- T0A2: Fused Triton int8 & log2-uint8 Kernel Parity & Speedup ---", flush=True)
        # 1. Kernel A1 & A2 (r=64 & r=128) parity + speedup on 4096x11008 and 16x1024x2048
        for label, shp, r_w, is_tr in [
            ("MLP_1536x8960_contig", (1536, 8960), 128, False),
            ("MLP_8960x1536_pre_tr", (1536, 8960), 128, True),
            ("OLMoE_16x1024x2048_r64", (16, 1024, 2048), 64, False),
            ("7B_Attn_4096x4096_r128", (4096, 4096), 128, False),
        ]:
            torch.manual_seed(77)
            p_dummy = nn.Parameter(torch.empty(*shp, device=device, dtype=dtype))
            opt_t = WaveMuonV51([{"params": [p_dummy], "use_matrix": True}], mom_int8=True, bf16=bf16_ok)
            st_tr = {"M": opt_t._alloc_mom(p_dummy)}
            st_py = {"M": opt_t._alloc_mom(p_dummy)}
            G_raw = torch.randn(shp[1], shp[0], device=device, dtype=dtype).T if is_tr else torch.randn(*shp, device=device, dtype=dtype)
            # Warm one step to populate nonzero int8 momentum
            M1_tr = fused_int8_mom_nesterov(st_tr["M"], G_raw, 0.95, True, dtype, mom_scale_bf16=True, use_triton=True)
            M1_py = fused_int8_mom_nesterov(st_py["M"], G_raw, 0.95, True, dtype, mom_scale_bf16=True, use_triton=False)
            # Step 2: test parity on nonzero M_old
            G2 = torch.randn(shp[1], shp[0], device=device, dtype=dtype).T if is_tr else torch.randn(*shp, device=device, dtype=dtype)
            M2_tr = fused_int8_mom_nesterov(st_tr["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=True)
            M2_py = fused_int8_mom_nesterov(st_py["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=False)
            m_rel = float((M2_tr.float() - M2_py.float()).norm() / M2_py.float().norm().clamp_min(1e-12))

            # Benchmark Kernel A1 vs PyTorch eager int8
            for _ in range(3):
                _ = fused_int8_mom_nesterov(st_tr["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=True)
                _ = fused_int8_mom_nesterov(st_py["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=False)
            torch.cuda.synchronize()
            ta = time.perf_counter()
            for _ in range(15):
                _ = fused_int8_mom_nesterov(st_py["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=False)
            torch.cuda.synchronize()
            ms_py = (time.perf_counter() - ta) * 1000.0 / 15.0
            ta = time.perf_counter()
            for _ in range(15):
                _ = fused_int8_mom_nesterov(st_tr["M"], G2, 0.95, True, dtype, mom_scale_bf16=True, use_triton=True)
            torch.cuda.synchronize()
            ms_tr = (time.perf_counter() - ta) * 1000.0 / 15.0

            # Also test Kernel A2 fused probe when N % 128 == 0 and r in {64, 128}
            z_rel = None
            ms_tr_probe = None
            G3 = G2.unsqueeze(0) if G2.ndim == 2 else G2
            B3, M3, N3 = G3.shape
            if (N3 % 128 == 0) and (r_w == 64 or r_w % 128 == 0):
                K_t = (N3 + r_w - 1) // r_w
                sig = (torch.randint(0, 2, (B3, K_t), device=device, dtype=torch.int8).float() * 2.0 - 1.0).to(dtype)
                st_p = {"M": opt_t._alloc_mom(p_dummy)}
                st_p["M"]["q"].copy_(st_tr["M"]["q"])
                st_p["M"]["scale"].copy_(st_tr["M"]["scale"])
                _me_p, Z_tr = fused_int8_mom_probe_nesterov(st_p["M"], G3, sig, r_w, 0.95, True, dtype, dtype, mom_scale_bf16=True, use_triton=True)
                Z_ref = opt_t._block_fold_apply(G3, 2, sig, K_t, r_w, K_t * r_w - N3, dtype)
                if Z_tr is not None:
                    z_rel = float((Z_tr.float() - Z_ref.float()).norm() / Z_ref.float().norm().clamp_min(1e-12))
                    for _ in range(3):
                        _ = fused_int8_mom_probe_nesterov(st_p["M"], G3, sig, r_w, 0.95, True, dtype, dtype, mom_scale_bf16=True, use_triton=True)
                    torch.cuda.synchronize()
                    ta = time.perf_counter()
                    for _ in range(15):
                        _ = fused_int8_mom_probe_nesterov(st_p["M"], G3, sig, r_w, 0.95, True, dtype, dtype, mom_scale_bf16=True, use_triton=True)
                    torch.cuda.synchronize()
                    ms_tr_probe = (time.perf_counter() - ta) * 1000.0 / 15.0

            t0_out["triton_quant_bench"][label] = {
                "mom_rel_err": round(m_rel, 6),
                "z_probe_rel_err": round(z_rel, 6) if z_rel is not None else None,
                "pytorch_i8_ms": round(ms_py, 3),
                "triton_i8_ms": round(ms_tr, 3),
                "triton_i8_probe_ms": round(ms_tr_probe, 3) if ms_tr_probe is not None else None,
                "speedup": round(ms_py / max(ms_tr, 1e-6), 2),
            }
            print(
                f"  Quant {label:24s} | PyTorch={ms_py:.3f}ms vs Triton={ms_tr:.3f}ms ({ms_py/max(ms_tr,1e-6):.2f}x) "
                f"| probe={ms_tr_probe if ms_tr_probe is None else round(ms_tr_probe,3)}ms | rel={m_rel:.2e} z_rel={z_rel}",
                flush=True,
            )
            del p_dummy, st_tr, st_py, G_raw, G2
            torch.cuda.empty_cache()

        # 2. Kernel B: Fused Aux-AdamW int8 + log2-uint8 on Qwen2.5-1.5B embed_tokens (151936 x 1536)
        torch.manual_seed(78)
        E_tr = nn.Parameter(torch.randn(151936, 1536, device=device, dtype=dtype) * 0.02)
        E_py = nn.Parameter(E_tr.detach().clone())
        # Sparse row gradient (like real embedding backward: 95% exact zero rows!)
        G_e = torch.zeros_like(E_tr)
        G_e[:4096] = torch.randn(4096, 1536, device=device, dtype=dtype) * 0.01
        opt_e_tr = WaveMuonV51([{"params": [E_tr], "use_matrix": False, "lr": 1e-4, "weight_decay": 0.01}], mom_int8=True, aux_mom_int8=True, use_triton_quant=True)
        opt_e_py = WaveMuonV51([{"params": [E_py], "use_matrix": False, "lr": 1e-4, "weight_decay": 0.01}], mom_int8=True, aux_mom_int8=True, use_triton_quant=False)
        for _ in range(3):
            E_tr.grad = G_e; E_py.grad = G_e
            opt_e_tr.step(); opt_e_py.step()
        e_rel = float((E_tr.detach().float() - E_py.detach().float()).norm() / E_py.detach().float().norm().clamp_min(1e-12))
        torch.cuda.synchronize()
        ta = time.perf_counter()
        for _ in range(10):
            opt_e_py.step()
        torch.cuda.synchronize()
        ms_ep = (time.perf_counter() - ta) * 1000.0 / 10.0
        ta = time.perf_counter()
        for _ in range(10):
            opt_e_tr.step()
        torch.cuda.synchronize()
        ms_et = (time.perf_counter() - ta) * 1000.0 / 10.0
        t0_out["triton_quant_bench"]["Embed_151936x1536_aux_i8"] = {
            "rel_err": round(e_rel, 6),
            "pytorch_ms": round(ms_ep, 2),
            "triton_ms": round(ms_et, 2),
            "speedup": round(ms_ep / max(ms_et, 1e-6), 2),
        }
        print(
            f"  Aux-AdamW Embed 151936x1536   | PyTorch={ms_ep:.2f}ms vs Triton={ms_et:.2f}ms ({ms_ep/max(ms_et,1e-6):.2f}x) | rel={e_rel:.2e}",
            flush=True,
        )
        del E_tr, E_py, G_e, opt_e_tr, opt_e_py
        gc.collect()
        torch.cuda.empty_cache()
        save_json(out_path, results)

    # --- T0B: Full 28-layer Qwen2.5-1.5B Optimizer Step Latency (196 matrices + norms + embed) ---
    print("\n--- T0B: Full 28-Layer Qwen2.5-1.5B Optimizer Step Latency ---", flush=True)
    L = 28
    configs_15b = [
        ("adamw_fused",       "adamw_fused",  False, {}),
        ("adamw_8bit",        "adamw_8bit",   False, {}),
        ("muon_ph_bkt",       "muon",         True,  dict(bucket_max_mb=256.0)),
        ("muon_n3_ph_bkt",    "muon_n3",      True,  dict(bucket_max_mb=256.0, use_triton_syrk=True)),
        ("v5_safe3_ph_cu",    "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", use_triton_syrk=False)),
        ("v5_safe3_ph_i8",    "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", mom_int8=True, aux_mom_int8=True, use_triton_quant=False)),
        ("v51_ph_triton",     "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, use_triton_syrk=True)),
        ("v51_ph_cublas",     "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, use_triton_syrk=False)),
        ("v51_ph_fp32s0",     "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, use_triton_syrk=True, n3_step0_precision="fp32")),
        ("v51_ph_i8_fused",   "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, mom_int8=True, aux_mom_int8=True, use_triton_syrk=True, use_triton_quant=True)),
    ]
    for tag, mode, ph, kw in configs_15b:
        if tag in t0_out["qwen15b_latency_ms"]:
            r = t0_out["qwen15b_latency_ms"][tag]
            print(f"  [cached] 1.5B {tag:18s}: {r['ms']:7.2f} ms/step", flush=True)
            continue
        if mode == "adamw_8bit" and not BNB_AVAILABLE:
            print(f"  [skip] 1.5B {tag:18s}: bitsandbytes not installed", flush=True)
            continue
        torch.manual_seed(42)
        qs = [nn.Parameter(torch.randn(1536, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        ks = [nn.Parameter(torch.randn(256, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        vs = [nn.Parameter(torch.randn(256, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        os_ = [nn.Parameter(torch.randn(1536, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        gu = [nn.Parameter(torch.randn(8960, 1536, device=device, dtype=dtype) * 0.02) for _ in range(2 * L)]
        dn = [nn.Parameter(torch.randn(1536, 8960, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        norms = [nn.Parameter(torch.ones(1536, device=device, dtype=dtype)) for _ in range(2 * L + 1)]
        emb = [nn.Parameter(torch.randn(151936, 1536, device=device, dtype=dtype) * 0.02)]
        all_p = qs + ks + vs + os_ + gu + dn + norms + emb
        for p in all_p:
            p.grad = torch.randn_like(p) * 0.01

        if mode == "adamw_fused":
            opt = torch.optim.AdamW(all_p, lr=1e-5, betas=(0.9, 0.95), fused=True)
        elif mode == "adamw_8bit":
            opt = bnb.optim.AdamW8bit(all_p, lr=1e-5, betas=(0.9, 0.95))
        else:
            pgs = [
                {"params": qs,  "use_matrix": True, "num_heads": 12 if ph else 1, "split_dim": 0, "pool_groups": 1},
                {"params": ks,  "use_matrix": True, "num_heads": 2 if ph else 1,  "split_dim": 0, "pool_groups": 1},
                {"params": vs,  "use_matrix": True, "num_heads": 2 if ph else 1,  "split_dim": 0, "pool_groups": 1},
                {"params": os_, "use_matrix": True, "num_heads": 12 if ph else 1, "split_dim": 1, "pool_groups": 1},
                {"params": gu,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
                {"params": dn,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
                {"params": emb, "use_matrix": False, "lr": 1.25e-5, "weight_decay": 0.01},
                {"params": norms, "use_matrix": False, "lr": 1.25e-5, "weight_decay": 0.0},
            ]
            opt = HybridSpectralOptimizer(pgs, mode=mode, lr=5e-5, bf16=bf16_ok, **kw)

        for _ in range(4):
            opt.step()
        torch.cuda.synchronize()
        ta = time.perf_counter()
        n_it = 10
        for _ in range(n_it):
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - ta) * 1000.0 / n_it
        sm = _opt_state_bytes(opt)
        t0_out["qwen15b_latency_ms"][tag] = {"ms": round(ms, 2), "state_mem": sm}
        print(
            f"  1.5B full {tag:18s}: {ms:7.2f} ms/step | state_gpu={sm['total_gpu_mb']:7.1f}MB "
            f"(mom={sm['mom_gpu_mb']:.0f}, sk={sm['sketch_gpu_mb']:.0f}, aux={sm['aux_gpu_mb']:.0f})",
            flush=True,
        )
        del all_p, qs, ks, vs, os_, gu, dn, norms, emb, opt
        gc.collect()
        torch.cuda.empty_cache()
        save_json(out_path, results)

    # --- T0C: 7B Transformer 4-Layer Slice (4096x11008 MLP n/m=2.69 >= 7/3 + 4096x4096 Attn) ---
    print("\n--- T0C: 7B Shape 4-Layer Slice Latency (4096x11008 MLP + 4096x4096 Attn) ---", flush=True)
    L7 = 4
    configs_7b = [
        ("adamw_fused",     "adamw_fused",  False, {}),
        ("muon_ph_bkt",     "muon",         True,  dict(bucket_max_mb=256.0)),
        ("muon_n3_ph_bkt",  "muon_n3",      True,  dict(bucket_max_mb=256.0, use_triton_syrk=True)),
        ("v5_safe3_ph",     "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band")),
        ("v51_ph_triton",   "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, use_triton_syrk=True)),
        ("v51_ph_i8_fused", "wavemuon_v5_1",True,  dict(bucket_max_mb=256.0, mom_int8=True, use_triton_syrk=True, use_triton_quant=True)),
    ]
    for tag, mode, ph, kw in configs_7b:
        if tag in t0_out["llama7b_slice_latency_ms"]:
            continue
        torch.manual_seed(42)
        qs = [nn.Parameter(torch.randn(4096, 4096, device=device, dtype=dtype) * 0.02) for _ in range(L7)]
        ks = [nn.Parameter(torch.randn(1024, 4096, device=device, dtype=dtype) * 0.02) for _ in range(L7)]
        vs = [nn.Parameter(torch.randn(1024, 4096, device=device, dtype=dtype) * 0.02) for _ in range(L7)]
        os_ = [nn.Parameter(torch.randn(4096, 4096, device=device, dtype=dtype) * 0.02) for _ in range(L7)]
        gu = [nn.Parameter(torch.randn(11008, 4096, device=device, dtype=dtype) * 0.02) for _ in range(2 * L7)]
        dn = [nn.Parameter(torch.randn(4096, 11008, device=device, dtype=dtype) * 0.02) for _ in range(L7)]
        all_p = qs + ks + vs + os_ + gu + dn
        for p in all_p:
            p.grad = torch.randn_like(p) * 0.01
        if mode == "adamw_fused":
            opt = torch.optim.AdamW(all_p, lr=1e-5, betas=(0.9, 0.95), fused=True)
        else:
            pgs = [
                {"params": qs,  "use_matrix": True, "num_heads": 32 if ph else 1, "split_dim": 0, "pool_groups": 1},
                {"params": ks,  "use_matrix": True, "num_heads": 8 if ph else 1,  "split_dim": 0, "pool_groups": 1},
                {"params": vs,  "use_matrix": True, "num_heads": 8 if ph else 1,  "split_dim": 0, "pool_groups": 1},
                {"params": os_, "use_matrix": True, "num_heads": 32 if ph else 1, "split_dim": 1, "pool_groups": 1},
                {"params": gu,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
                {"params": dn,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
            ]
            opt = HybridSpectralOptimizer(pgs, mode=mode, lr=5e-5, bf16=bf16_ok, **kw)
        for _ in range(3):
            opt.step()
        torch.cuda.synchronize()
        ta = time.perf_counter()
        for _ in range(8):
            opt.step()
        torch.cuda.synchronize()
        ms4 = (time.perf_counter() - ta) * 1000.0 / 8.0
        sm = _opt_state_bytes(opt)
        t0_out["llama7b_slice_latency_ms"][tag] = {"ms_4layers": round(ms4, 2), "est_32layers_ms": round(ms4 * 8.0, 1), "state_mem_4layers": sm}
        print(f"  7B 4L-slice {tag:16s}: {ms4:7.2f} ms (est 32L={ms4*8.0:6.1f}ms) | state_gpu={sm['total_gpu_mb']:6.1f}MB", flush=True)
        del all_p, qs, ks, vs, os_, gu, dn, opt
        gc.collect()
        torch.cuda.empty_cache()
        save_json(out_path, results)


# =============================================================================
# TRACK 1: 3-Seed 30M GPT Pretraining (A1_clean & A2_noisy) + 16-Expert 2D MoE
# =============================================================================

def _build_gpt_opt_v51(model: nn.Module, opt_tag: str, lr: float):
    if opt_tag.startswith("adamw_8bit"):
        return bnb.optim.AdamW8bit(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    if opt_tag.startswith("adamw"):
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    if opt_tag == "normuon":
        return GPUNorMuon.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01)
    if opt_tag == "muon_ph":
        return WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, mode="muon", bucket_max_mb=256.0)
    if opt_tag == "muon_n3_ph":
        return WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, mode="muon_n3", bucket_max_mb=256.0)
    if opt_tag == "v5_safe3_ph":
        return WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, cascade_mode="safe_3band", bucket_max_mb=256.0)
    if opt_tag == "v5_dyadic4_ph":
        return WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, cascade_mode="dyadic_4band", bucket_max_mb=256.0)
    if opt_tag == "v51_dense":
        return WaveMuonV51.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=False, per_expert=False, bucket_max_mb=256.0)
    if opt_tag == "v51_ph":
        return WaveMuonV51.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, bucket_max_mb=256.0)
    if opt_tag == "v51_ph_i8":
        return WaveMuonV51.from_model(model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False, mom_int8=True, aux_mom_int8=True, bucket_max_mb=256.0)
    raise ValueError(f"Unknown GPT opt_tag: {opt_tag}")


def run_single_gpt_v51(opt_tag: str, regime: str, seed: int, tokens: dict, lr: float, device="cuda") -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MiniGPT().to(device)
    opt = _build_gpt_opt_v51(model, opt_tag, lr)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    steps, batch_size, noise_p = (240, 32, 0.0) if regime == "A1_clean" else (400, 2, 0.25)
    data_rng = torch.Generator().manual_seed(seed * 1000 + 7)
    noise_rng = torch.Generator(device=device).manual_seed(seed * 1000 + 13)
    torch.cuda.reset_peak_memory_stats()

    step_times, opt_times = [], []
    for step in range(1, steps + 1):
        if step <= 15:
            lr_mul = step / 15.0
        else:
            prog = (step - 15) / max(1, steps - 15)
            lr_mul = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            base_lr = g.setdefault("base_lr", g["lr"])
            g["lr"] = base_lr * lr_mul

        x, y = get_batch(tokens["train"], batch_size, 128, data_rng, device)
        if noise_p > 0.0:
            corrupt = torch.rand(y.shape, device=device, generator=noise_rng) < noise_p
            rand_tok = torch.randint(0, 50257, y.shape, device=device, generator=noise_rng)
            y = torch.where(corrupt, rand_tok, y)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if step > 10:
            step_times.append((t1 - t0) * 1000.0)
            opt_times.append((t1 - t_opt) * 1000.0)

    val_loss = eval_val_loss(model, tokens["val"], 128, device)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
    del model, opt
    torch.cuda.empty_cache()
    return {
        "opt": opt_tag,
        "regime": regime,
        "seed": seed,
        "lr": lr,
        "val_loss": round(val_loss, 5),
        "val_ppl": round(math.exp(val_loss), 2),
        "ms_per_step": round(sum(step_times) / len(step_times), 2),
        "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
        "peak_vram_mb": round(peak_mb, 1),
        "gate_summary": gs,
    }


def run_track1_gpt_and_moe(results: dict, out_path: str) -> None:
    print("\n=== TRACK 1: 3-SEED 30M GPT (A1_clean & A2_noisy) + 16-EXPERT 2D MoE ===", flush=True)
    tokens = load_wikitext_tokens()
    gpt_res = results.setdefault("track1_gpt30m", {"A1_clean": {}, "A2_noisy": {}})

    methods_a1 = [
        ("adamw_1e-3",    1.0e-3),
        ("adamw_3e-3",    3.0e-3),
        ("normuon",       0.01),
        ("muon_ph",       0.01),
        ("muon_n3_ph",    0.01),
        ("v5_safe3_ph",   0.01),
        ("v5_dyadic4_ph", 0.01),
        ("v51_dense",     0.01),
        ("v51_ph",        0.01),
        ("v51_ph_i8",     0.01),
    ]
    if BNB_AVAILABLE:
        methods_a1.insert(2, ("adamw_8bit_3e-3", 3.0e-3))

    methods_a2 = [
        ("adamw_3e-4",    3.0e-4),
        ("adamw_1e-3",    1.0e-3),
        ("normuon",       0.002),
        ("muon_ph",       0.002),
        ("muon_n3_ph",    0.002),
        ("v5_safe3_ph",   0.002),
        ("v5_dyadic4_ph", 0.002),
        ("v51_dense",     0.002),
        ("v51_ph",        0.002),
        ("v51_ph_i8",     0.002),
    ]
    if BNB_AVAILABLE:
        methods_a2.insert(2, ("adamw_8bit_1e-3", 1.0e-3))

    for regime, mlist in [("A1_clean", methods_a1), ("A2_noisy", methods_a2)]:
        print(f"\n--- Track 1A: 30M GPT {regime} (3 seeds, ddof=1) ---", flush=True)
        for tag, lr in mlist:
            if tag in gpt_res[regime] and len(gpt_res[regime][tag].get("runs", [])) == 3:
                r = gpt_res[regime][tag]
                print(f"  [cached] {tag:18s} | val={r['val_loss_mean']:.5f}+/-{r['val_loss_sd']:.5f} (PPL={r['val_ppl_mean']:.2f}) | opt={r['opt_ms_mean']:.1f}ms", flush=True)
                continue
            existing_runs = {r["seed"]: r for r in gpt_res[regime].get(tag, {}).get("runs", [])}
            runs = []
            for s in (42, 43, 44):
                if s in existing_runs:
                    runs.append(existing_runs[s])
                else:
                    r_s = run_single_gpt_v51(tag, regime, s, tokens, lr)
                    runs.append(r_s)
                    gpt_res[regime][tag] = {"runs": runs}
                    save_json(out_path, results)
            vls = [r["val_loss"] for r in runs]
            mean_v = sum(vls) / len(vls)
            sd_v = (sum((x - mean_v) ** 2 for x in vls) / max(1, len(vls) - 1)) ** 0.5
            opt_ms = sum(r["opt_ms_per_step"] for r in runs) / len(runs)
            g_last = [round(x, 3) for x in runs[0]["gate_summary"].get("mean", [])]
            gpt_res[regime][tag] = {
                "val_loss_mean": round(mean_v, 5),
                "val_loss_sd": round(sd_v, 5),
                "val_ppl_mean": round(math.exp(mean_v), 2),
                "opt_ms_mean": round(opt_ms, 2),
                "runs": runs,
            }
            print(
                f"  {tag:18s} | val={mean_v:.5f} +/- {sd_v:.5f} (PPL={math.exp(mean_v):.2f}) "
                f"| opt={opt_ms:.1f}ms | g(s42)={g_last}",
                flush=True,
            )
            save_json(out_path, results)

    # 1B: 16-Expert 2D Sparse MoE (Noisy B=2, 25% noise, 200 steps, 3 seeds)
    moe_res = results.setdefault("track1_moe16", {})
    print("\n--- Track 1B: 16-Expert 2D Sparse MoE (3 seeds, ddof=1) ---", flush=True)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for tag, lr in [
        ("adamw_1e-3",    1.0e-3),
        ("muon_bkt",      0.002),
        ("muon_n3_bkt",   0.002),
        ("v5_safe3_as",   0.002),
        ("v51_as",        0.002),
        ("v51_as_i8",     0.002),
    ]:
        if tag in moe_res and len(moe_res[tag].get("runs", [])) == 3:
            r = moe_res[tag]
            print(f"  [cached] MoE {tag:14s} | val={r['val_loss_mean']:.5f}+/-{r['val_loss_sd']:.5f} | opt={r['opt_ms_mean']:.1f}ms", flush=True)
            continue
        existing = {r["seed"]: r for r in moe_res.get(tag, {}).get("runs", [])}
        seed_runs = []
        for seed in (42, 43, 44):
            if seed in existing:
                seed_runs.append(existing[seed])
                continue
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = MiniMoEGPT(num_experts=16).to("cuda")
            if tag.startswith("adamw"):
                opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
            elif tag == "muon_bkt":
                opt = WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, per_head=False, per_expert=False, mode="muon", bucket_max_mb=256.0)
            elif tag == "muon_n3_bkt":
                opt = WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, per_head=False, per_expert=False, mode="muon_n3", bucket_max_mb=256.0)
            elif tag == "v5_safe3_as":
                opt = WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, cascade_mode="safe_3band", bucket_max_mb=256.0, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
            elif tag == "v51_as":
                opt = WaveMuonV51.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, bucket_max_mb=256.0, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
            else:
                opt = WaveMuonV51.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, bucket_max_mb=256.0, mom_int8=True, aux_mom_int8=True, sketch_int8=True, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)

            data_rng = torch.Generator().manual_seed(77 + seed)
            noise_rng = torch.Generator(device="cuda").manual_seed(88 + seed)
            opt_times = []
            for step in range(1, 201):
                x, y = get_batch(tokens["train"], 2, 128, data_rng, "cuda")
                corrupt = torch.rand(y.shape, device="cuda", generator=noise_rng) < 0.25
                y = torch.where(corrupt, torch.randint(0, 50257, y.shape, device="cuda", generator=noise_rng), y)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                opt.step()
                torch.cuda.synchronize()
                if step > 10:
                    opt_times.append((time.perf_counter() - t0) * 1000.0)
            vl = eval_val_loss(model, tokens["val"], 128, "cuda")
            gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
            seed_runs.append({
                "seed": seed,
                "val_loss": round(vl, 5),
                "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
                "gate_summary": gs,
            })
            moe_res[tag] = {"runs": seed_runs}
            save_json(out_path, results)
            del model, opt
            torch.cuda.empty_cache()

        vls = [r["val_loss"] for r in seed_runs]
        mean_v = sum(vls) / len(vls)
        sd_v = (sum((x - mean_v) ** 2 for x in vls) / max(1, len(vls) - 1)) ** 0.5
        mean_ms = sum(r["opt_ms_per_step"] for r in seed_runs) / len(seed_runs)
        moe_res[tag] = {"val_loss_mean": round(mean_v, 5), "val_loss_sd": round(sd_v, 5), "opt_ms_mean": round(mean_ms, 2), "runs": seed_runs}
        print(f"  MoE {tag:14s} | val={mean_v:.5f} +/- {sd_v:.5f} | opt={mean_ms:.1f}ms | g={[round(x, 3) for x in seed_runs[-1]['gate_summary'].get('mean', [])]}", flush=True)
        save_json(out_path, results)


# =============================================================================
# TRACKS 2 & 3: Qwen2.5-1.5B GRPO & Sparse SFT + 6.9B OLMoE Native int8
# =============================================================================

def _build_llm_opt(model: nn.Module, opt_tag: str, lr: float, is_moe: bool = False):
    aux_lr = min(lr * 0.25, 1e-5)
    if opt_tag == "adamw_fused":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    if opt_tag == "adamw_8bit":
        return bnb.optim.AdamW8bit(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    if opt_tag == "normuon":
        return GPUNorMuon.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9)
    if opt_tag == "muon_ph":
        return WaveMuon.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True, per_head=True, per_expert=False, mode="muon", bucket_max_mb=256.0)
    if opt_tag == "muon_n3_ph":
        return WaveMuon.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True, per_head=True, per_expert=False, mode="muon_n3", bucket_max_mb=256.0)
    if opt_tag == "v5_safe3_ph":
        return WaveMuonV5.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True, per_head=True, per_expert=is_moe, ema_decay=0.92, cascade_mode="safe_3band", bucket_max_mb=256.0)
    if opt_tag == "v51_ph":
        return WaveMuonV51.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True, per_head=True, per_expert=is_moe, ema_decay=0.92, bucket_max_mb=256.0)
    if opt_tag == "v51_ph_i8":
        return WaveMuonV51.from_model(model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True, per_head=True, per_expert=is_moe, ema_decay=0.92, bucket_max_mb=256.0, mom_int8=True, aux_mom_int8=True)
    if opt_tag == "v5_as_i8":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=True, ema_decay=0.92, cascade_mode="safe_3band",
            bucket_max_mb=128.0, mom_int8=True, mom_bf16=True, mom_offload=False,
            sketch_int8=True, aux_mom_int8=True, sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4,
        )
    if opt_tag == "v51_as_i8":
        return WaveMuonV51.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=True, ema_decay=0.92,
            bucket_max_mb=128.0, mom_int8=True, mom_bf16=True, mom_offload=False,
            sketch_int8=True, aux_mom_int8=True, sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4,
        )
    raise ValueError(f"Unknown LLM opt_tag: {opt_tag}")


def run_single_grpo_v51(
    model_id: str,
    ref_model,
    tokenizer,
    train_items,
    eval_items,
    forget_ids,
    base_acc: float,
    base_nll: float,
    opt_tag: str,
    lr: float,
    seed: int = 42,
    steps: int = 60,
    eval_steps=None,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 44,
    beta_kl: float = 0.02,
    mb_pol: int = 16,
    mb_ref: int = 16,
    swap_ref_from_cpu: bool = False,
    device: str = "cuda",
):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=amp_dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    is_moe = ("olmoe" in model_id.lower() or "moe" in model_id.lower())
    opt = _build_llm_opt(model, opt_tag, lr, is_moe=is_moe)

    probe_params = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and any(k in name for k in (".layers.2.", ".layers.8.", ".layers.14.", ".layers.24.")):
            if any(k in name for k in ("q_proj", "down_proj", "o_proj")):
                probe_params.append(p)
                if len(probe_params) >= 6:
                    break

    eval_steps = sorted(set(range(15, steps + 1, 15)) | {steps}) if eval_steps is None else sorted(set(eval_steps))
    acc_hist = [(0, round(base_acc, 4))]
    kl_hist, upd_rms_hist, opt_times_ms, step_times = [], [], [], []
    peak_train_vram_mb = 0.0
    peak_ref_vram_mb = 0.0

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_items = [
            train_items[((seed * 97 + step * prompts_per_step + i) % len(train_items))]
            for i in range(prompts_per_step)
        ]
        prompts = [it["prompt"] for it in batch_items]

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        model.eval()
        model.config.use_cache = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            seq_ids = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        model.config.use_cache = False
        model.train()

        comp_ids = seq_ids[:, prompt_len:]
        comp_texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
        eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
        comp_mask = (comp_ids != pad_id).float()
        is_eos = (comp_ids == eos_id)
        eos_cs = is_eos.cumsum(dim=1)
        comp_mask = comp_mask * ((eos_cs == 0) | ((eos_cs == 1) & is_eos)).float()
        full_mask = torch.cat([rep_mask, comp_mask.long()], dim=1)

        rewards = torch.zeros(prompts_per_step, group_size, device=device)
        for b in range(prompts_per_step):
            for g in range(group_size):
                r_val, _, _ = verify_ans(comp_texts[b * group_size + g], batch_items[b]["gold"])
                rewards[b, g] = r_val
        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, keepdim=True)
        adv_flat = torch.where(
            std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)
        ).view(-1)

        n_total = seq_ids.size(0)
        ref_chunks = []
        if swap_ref_from_cpu:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            ref_model.to(device)
        with torch.no_grad():
            for si in range(0, n_total, mb_ref):
                ei = min(n_total, si + mb_ref)
                ref_chunks.append(
                    compute_token_logprobs(ref_model, seq_ids[si:ei], full_mask[si:ei], prompt_len)
                )
        peak_ref_vram_mb = max(peak_ref_vram_mb, torch.cuda.memory_allocated() / (1024 ** 2))
        if swap_ref_from_cpu:
            ref_model.to("cpu")
            torch.cuda.empty_cache()
        ref_lp = torch.cat(ref_chunks, dim=0)
        del ref_chunks

        opt.zero_grad(set_to_none=True)
        total_kl = 0.0
        for si in range(0, n_total, mb_pol):
            ei = min(n_total, si + mb_pol)
            pol_lp = compute_token_logprobs(model, seq_ids[si:ei], full_mask[si:ei], prompt_len)
            cm = comp_mask[si:ei]
            log_ratio = (ref_lp[si:ei] - pol_lp).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
            tok_loss = -(adv_flat[si:ei].unsqueeze(1) * pol_lp) + beta_kl * kl_tok
            denom = cm.sum().clamp_min(1.0)
            ((tok_loss * cm).sum() / denom * ((ei - si) / n_total)).backward()
            total_kl += ((kl_tok * cm).sum() / denom).item() * ((ei - si) / n_total)
            peak_train_vram_mb = max(peak_train_vram_mb, torch.cuda.memory_allocated() / (1024 ** 2))

        del seq_ids, comp_ids, full_mask, ref_lp, adv_flat, rep_ids, rep_mask, enc
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        snaps = [p.detach().float().clone() for p in probe_params]
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t_opt) * 1000.0
        peak_train_vram_mb = max(peak_train_vram_mb, torch.cuda.memory_allocated() / (1024 ** 2))
        opt_times_ms.append(opt_ms)
        opt.zero_grad(set_to_none=True)

        rms_vals = [(p.detach().float() - pb).pow(2).mean().sqrt().item() for p, pb in zip(probe_params, snaps)]
        upd_rms_hist.append(sum(rms_vals) / len(rms_vals))
        step_times.append(time.perf_counter() - t0)
        kl_hist.append(round(total_kl, 5))

        if step in (1, 3, 5):
            gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
            g_str = f" | g={[round(x, 3) for x in gs['mean']]}" if "mean" in gs else ""
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | KL={total_kl:.4f} "
                f"| rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms | train_vram={peak_train_vram_mb:.0f}MB{g_str}",
                flush=True,
            )

        if step in eval_steps:
            model.config.use_cache = True
            acc, _ = eval_pass1(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
            g_str = f" | g={[round(x, 3) for x in gs['mean']]}" if "mean" in gs else ""
            if "moe_total_skip_rate" in gs:
                g_str += f" | moe_skip={100*gs['moe_total_skip_rate']:.1f}% (sleep={100*gs['moe_sleep_skip_rate']:.1f}%)"
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | acc={acc:.4f} "
                f"| KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms{g_str}",
                flush=True,
            )

    final_nll = eval_forgetting_nll(model, forget_ids)
    gate_summary = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    state_mem = _opt_state_bytes(opt)

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_id,
        "opt": opt_tag,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "base_acc": round(base_acc, 4),
        "peak_acc": max(v for _, v in acc_hist),
        "final_acc": acc_hist[-1][1],
        "acc_hist": acc_hist,
        "kl_hist": kl_hist,
        "kl_step3": kl_hist[2] if len(kl_hist) >= 3 else 0.0,
        "mean_kl_last15": round(sum(kl_hist[-15:]) / max(1, len(kl_hist[-15:])), 5),
        "max_kl": round(max(kl_hist), 5),
        "base_nll": round(base_nll, 4),
        "final_nll": round(final_nll, 4),
        "nll_forgetting": round(final_nll - base_nll, 4),
        "mean_update_rms": round(sum(upd_rms_hist) / max(1, len(upd_rms_hist)), 8),
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "sec_per_step": round(sum(step_times) / len(step_times), 3),
        "peak_vram_mb": round(peak_mb, 1),
        "peak_train_vram_mb": round(peak_train_vram_mb, 1),
        "peak_ref_vram_mb": round(peak_ref_vram_mb, 1),
        "opt_state_mem": state_mem,
        "gate_summary": gate_summary,
    }


def run_single_sft_v51(
    model_id: str,
    tokenizer,
    train_items,
    eval_items,
    forget_ids,
    base_acc: float,
    base_nll: float,
    opt_tag: str,
    lr: float,
    seed: int = 42,
    steps: int = 60,
    batch_size: int = 8,
    device: str = "cuda",
):
    """Sparse/low-rank CoT SFT on hard arithmetic measuring Pass@1 vs WikiText-2 dNLL forgetting."""
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=amp_dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = _build_llm_opt(model, opt_tag, lr, is_moe=False)
    opt_times_ms = []
    acc_hist = [(0, round(base_acc, 4))]

    for step in range(1, steps + 1):
        # Cosine schedule with 5-step warmup
        if step <= 5:
            lm = step / 5.0
        else:
            lm = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 5) / max(1, steps - 5)))
        for g in opt.param_groups:
            bl = g.setdefault("base_lr", g["lr"])
            g["lr"] = bl * lm

        batch = [train_items[((seed * 53 + step * batch_size + i) % len(train_items))] for i in range(batch_size)]
        texts = [f"{it['prompt']} The answer is \\boxed{{{it['gold']}}}.{tokenizer.eos_token}" for it in batch]
        prompts = [it["prompt"] for it in batch]
        enc_full = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        enc_p = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=96)
        labels = enc_full["input_ids"].clone()
        pad_id = tokenizer.pad_token_id
        for bi in range(batch_size):
            # Mask prompt tokens & pad tokens cleanly (left padding!)
            non_pad = (enc_full["input_ids"][bi] != pad_id).nonzero(as_tuple=False)
            p_len = int((enc_p["input_ids"][bi] != pad_id).sum().item())
            if non_pad.numel() > 0:
                start_idx = int(non_pad[0].item())
                labels[bi, :start_idx + p_len] = -100
        labels[enc_full["input_ids"] == pad_id] = -100

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = model(input_ids=enc_full["input_ids"], attention_mask=enc_full["attention_mask"], labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_times_ms.append((time.perf_counter() - t_opt) * 1000.0)

        if step in (30, steps):
            model.config.use_cache = True
            acc, _ = eval_pass1(model, tokenizer, eval_items, max_new_tokens=44)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
            g_str = f" | g={[round(x, 3) for x in gs['mean']]}" if "mean" in gs else ""
            print(f"    [SFT {opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | loss={loss.item():.4f} | acc={acc:.4f}{g_str}", flush=True)

    final_nll = eval_forgetting_nll(model, forget_ids)
    gs = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": model_id,
        "opt": opt_tag,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "base_acc": round(base_acc, 4),
        "peak_acc": max(v for _, v in acc_hist),
        "final_acc": acc_hist[-1][1],
        "acc_hist": acc_hist,
        "base_nll": round(base_nll, 4),
        "final_nll": round(final_nll, 4),
        "nll_forgetting": round(final_nll - base_nll, 4),
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "gate_summary": gs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/content/exp_v5_1_gpu_results.json")
    parser.add_argument("--tracks", type=str, default="0123")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(
        f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok} "
        f"| Triton: {TRITON_AVAILABLE} | TritonQuant: {TRITON_QUANT_AVAILABLE} | bnb: {BNB_AVAILABLE}",
        flush=True,
    )

    if args.resume and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
        print(f"Resumed checkpoint from {args.out}", flush=True)
    else:
        results = {
            "version": "v5.1.0",
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "bf16": bf16_ok,
            "triton_available": TRITON_AVAILABLE,
            "triton_quant_available": TRITON_QUANT_AVAILABLE,
            "bnb_available": BNB_AVAILABLE,
        }
        save_json(args.out, results)

    if "0" in args.tracks:
        run_track0_kernels_and_latency(results, args.out)

    if "1" in args.tracks:
        run_track1_gpt_and_moe(results, args.out)

    if "2" in args.tracks or "3" in args.tracks:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        train_items, train_keys = generate_hard_arithmetic(2000, seed=101)
        eval_items, _ = generate_hard_arithmetic(128, seed=999, exclude_keys=train_keys)
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        prose = "\n".join([x for x in wt["text"] if len(x.strip()) > 40][:200])

        if "2" in args.tracks:
            model_id = "Qwen/Qwen2.5-1.5B-Instruct"
            t2 = results.setdefault("track2_qwen15b_grpo", [])
            done_2 = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in t2}
            t2_sft = results.setdefault("track2_qwen15b_sft", [])
            done_sft = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in t2_sft}
            print(f"\n=== TRACK 2: {model_id} GRPO RLVR + SPARSE SFT ===", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            ref_m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
            for p in ref_m.parameters():
                p.requires_grad_(False)
            ids = tok(prose, return_tensors="pt", truncation=False)["input_ids"][0]
            forget_ids = torch.stack([ids[i:i + 256] for i in range(0, min(len(ids) - 256, 32 * 256), 256)])
            base_acc, _ = eval_pass1(ref_m, tok, eval_items)
            base_nll = eval_forgetting_nll(ref_m, forget_ids)
            print(f"Base {model_id}: Pass@1={base_acc:.4f}, NLL={base_nll:.4f}", flush=True)
            if vram_gb < 28.0:
                ref_m = ref_m.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

            schedule_2 = [
                ("v51_ph",       5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("muon_n3_ph",   5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v5_safe3_ph",  5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v51_ph_i8",    5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("adamw_fused",  1.0e-5, 42, 60, [15, 30, 45, 60]),
                ("adamw_fused",  3.0e-5, 42, 60, [15, 30, 45, 60]),
                ("muon_ph",      5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("normuon",      5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v51_ph",       5.0e-5, 43, 60, [15, 30, 45, 60]),
                # 3x-LR Shock (30 steps)
                ("v51_ph",       1.5e-4, 42, 30, [15, 30]),
                ("muon_n3_ph",   1.5e-4, 42, 30, [15, 30]),
                ("v5_safe3_ph",  1.5e-4, 42, 30, [15, 30]),
            ]
            if BNB_AVAILABLE:
                schedule_2.insert(6, ("adamw_8bit", 1.0e-5, 42, 60, [15, 30, 45, 60]))

            for opt_tag, lr, seed, n_steps, evs in schedule_2:
                if (opt_tag, lr, seed, n_steps) in done_2:
                    print(f"  [cached] Track 2 GRPO {opt_tag} lr={lr:.1e} T={n_steps} s={seed}", flush=True)
                    continue
                print(f"\n--- Track 2A GRPO: {opt_tag} lr={lr:.1e} T={n_steps} s={seed} ---", flush=True)
                r = run_single_grpo_v51(
                    model_id, ref_m, tok, train_items, eval_items, forget_ids,
                    base_acc, base_nll, opt_tag=opt_tag, lr=lr, seed=seed,
                    steps=n_steps, eval_steps=evs, mb_pol=16, mb_ref=16,
                    swap_ref_from_cpu=(vram_gb < 28.0),
                )
                t2.append(r)
                done_2.add((opt_tag, lr, seed, n_steps))
                print(
                    f"  DONE {opt_tag:14s} lr={lr:.1e} s={seed} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                    f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                    f"| opt={r['opt_ms_per_step']:.1f}ms",
                    flush=True,
                )
                save_json(args.out, results)

            # Track 2B: 60-step Sparse/CoT SFT
            del ref_m
            gc.collect()
            torch.cuda.empty_cache()
            schedule_sft = [
                ("adamw_fused", 2.0e-5, 42, 60),
                ("muon_n3_ph",  5.0e-5, 42, 60),
                ("v5_safe3_ph", 5.0e-5, 42, 60),
                ("v51_ph",      5.0e-5, 42, 60),
            ]
            for opt_tag, lr, seed, n_steps in schedule_sft:
                if (opt_tag, lr, seed, n_steps) in done_sft:
                    print(f"  [cached] Track 2B SFT {opt_tag} lr={lr:.1e} T={n_steps} s={seed}", flush=True)
                    continue
                print(f"\n--- Track 2B SFT: {opt_tag} lr={lr:.1e} T={n_steps} s={seed} ---", flush=True)
                rs = run_single_sft_v51(
                    model_id, tok, train_items, eval_items, forget_ids,
                    base_acc, base_nll, opt_tag=opt_tag, lr=lr, seed=seed, steps=n_steps,
                )
                t2_sft.append(rs)
                done_sft.add((opt_tag, lr, seed, n_steps))
                print(
                    f"  DONE SFT {opt_tag:14s} | peak={rs['peak_acc']:.4f} final={rs['final_acc']:.4f} "
                    f"| dNLL={rs['nll_forgetting']:+.4f} | opt={rs['opt_ms_per_step']:.1f}ms",
                    flush=True,
                )
                save_json(args.out, results)

        if "3" in args.tracks:
            if vram_gb < 38.0:
                print(f"\n[Skip Track 3] GPU VRAM {vram_gb:.1f} GB < 38 GB required for native 6.9B OLMoE.", flush=True)
            else:
                moe_id = "allenai/OLMoE-1B-7B-0125-Instruct"
                t3 = results.setdefault("track3_olmoe_v51_native_int8", [])
                done_3 = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in t3}
                print(f"\n=== TRACK 3: {moe_id} WaveMuon v5.1.0 <40 GiB Native GPU int8 Showcase ===", flush=True)
                tok_m = AutoTokenizer.from_pretrained(moe_id, padding_side="left")
                if tok_m.pad_token is None:
                    tok_m.pad_token = tok_m.eos_token
                ref_m = AutoModelForCausalLM.from_pretrained(moe_id, dtype=torch.bfloat16).to("cuda").eval()
                for p in ref_m.parameters():
                    p.requires_grad_(False)
                ids_m = tok_m(prose, return_tensors="pt", truncation=False)["input_ids"][0]
                forget_m = torch.stack([ids_m[i:i + 256] for i in range(0, min(len(ids_m) - 256, 32 * 256), 256)])
                base_acc_m, _ = eval_pass1(ref_m, tok_m, eval_items)
                base_nll_m = eval_forgetting_nll(ref_m, forget_m)
                print(f"Base {moe_id}: Pass@1={base_acc_m:.4f}, NLL={base_nll_m:.4f}", flush=True)
                ref_m = ref_m.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

                schedule_3 = [
                    ("v51_as_i8", 5.0e-5, 42, 20),
                    ("v5_as_i8",  5.0e-5, 42, 20),
                ]
                if BNB_AVAILABLE:
                    schedule_3.append(("adamw_8bit", 1.0e-5, 42, 20))

                for opt_tag, lr, seed, n_steps in schedule_3:
                    if (opt_tag, lr, seed, n_steps) in done_3:
                        print(f"  [cached] Track 3 OLMoE {opt_tag} lr={lr:.1e} T={n_steps}", flush=True)
                        continue
                    print(f"\n--- Track 3 (OLMoE Native GPU int8): {opt_tag} lr={lr:.1e} T={n_steps} s={seed} ---", flush=True)
                    r = run_single_grpo_v51(
                        moe_id, ref_m, tok_m, train_items, eval_items, forget_m,
                        base_acc_m, base_nll_m, opt_tag=opt_tag, lr=lr, seed=seed,
                        steps=n_steps, eval_steps=[10, 20], mb_pol=4, mb_ref=8,
                        swap_ref_from_cpu=True,
                    )
                    t3.append(r)
                    done_3.add((opt_tag, lr, seed, n_steps))
                    sm = r["opt_state_mem"]
                    print(
                        f"  DONE {opt_tag:14s} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                        f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                        f"| opt={r['opt_ms_per_step']:.0f}ms | train_vram={r['peak_train_vram_mb']/1024:.2f}GiB "
                        f"| peak_vram={r['peak_vram_mb']/1024:.2f}GiB "
                        f"(mom={sm['mom_gpu_mb']:.0f}MB, sk={sm['sketch_gpu_mb']:.0f}MB, aux={sm['aux_gpu_mb']:.0f}MB, cpu={sm['total_cpu_mb']:.0f}MB)",
                        flush=True,
                    )
                    save_json(args.out, results)
                del ref_m
                gc.collect()
                torch.cuda.empty_cache()

    print(f"\nALL SELECTED V5.1.0 GPU TRACKS COMPLETE! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
