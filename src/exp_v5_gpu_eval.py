"""
WaveMuon v5 Comprehensive A100-80GB GPU Verification Suite (`src/exp_v5_gpu_eval.py`).

Resumable JSON-checkpointed benchmark suite comparing WaveMuon v5 against AdamW,
Muon / Muon+PH, and WaveMuon v4.1 across 4 tracks:

  Track 0: Triton Lower-Triangular SYRK accuracy (bf16/fp32) & full 28-layer
           Qwen2.5-1.5B (196 matrices + aux embeddings/norms) step latency benchmark.
  Track 1: 3-Seed 30M GPT Pretraining (A1_clean & A2_noisy 25% label noise:
           dense per_head=False + per_head=True + scale_norm ablation + dyadic_4band)
           + 3-Seed 16-Expert 2D Sparse MoE (noisy B=2, 25% noise, 200 steps).
  Track 2: Qwen2.5-1.5B-Instruct GRPO RLVR (60-step safe LR 5e-5 + 30-step 3x-LR
           shock 1.5e-4 + anchor_model=ref_model ablation), exact apples-to-apples
           protocol with exp_v41_final_a100.py.
  Track 3: 6.9B 64-Expert OLMoE-1B-7B-0125-Instruct Native GPU int8 Showcase
           (mom_int8 + sketch_int8 + sleep eviction + log2-uint8 aux_mom_int8,
           0 MB CPU offload, verifying peak backward VRAM strictly < 40 GiB!).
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
from typing import Dict, List

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p_dir in (SCRIPT_DIR, "/content"):
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)

from triton_syrk import TRITON_AVAILABLE, batched_syrk, batched_syrk_poly_B
from wavemuon import HybridSpectralOptimizer, WaveMuon, WaveMuonV4, WaveMuonV5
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


def save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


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


# =============================================================================
# TRACK 0: Triton SYRK Accuracy + Full Qwen2.5-1.5B Optimizer Step Latency
# =============================================================================

def run_track0_syrk_and_latency() -> dict:
    print("\n=== TRACK 0: TRITON SYRK ACCURACY & QWEN2.5-1.5B STEP LATENCY ===", flush=True)
    device = "cuda"
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    out = {"triton_available": TRITON_AVAILABLE, "syrk_accuracy": {}, "qwen15b_latency_ms": {}}

    # 0A. Numerical equivalence of Triton lower-triangular SYRK vs torch.bmm
    for label, shp in [
        ("MLP_8x1536x8960", (8, 1536, 8960)),
        ("Attn_28x1536x1536", (28, 1536, 1536)),
        ("PH_64x128x1536", (64, 128, 1536)),
    ]:
        torch.manual_seed(42)
        X_bf = torch.randn(*shp, device=device, dtype=dtype) * (1.0 / math.sqrt(shp[2]))
        A_tr = batched_syrk(X_bf, use_triton=True)
        A_ref = torch.bmm(X_bf, X_bf.transpose(1, 2))
        a_diff_bf = float((A_tr.float() - A_ref.float()).abs().max().item())
        B_tr = batched_syrk_poly_B(A_ref, -1.25, 0.375, use_triton=True)
        B_ref = torch.bmm(A_ref, A_ref).mul_(0.375).add_(A_ref, alpha=-1.25)
        b_diff_bf = float((B_tr.float() - B_ref.float()).abs().max().item())
        # Also fp32 check on smaller batch slice
        X_f32 = X_bf[:2].float()
        A32_diff = float((batched_syrk(X_f32, use_triton=True) - torch.bmm(X_f32, X_f32.transpose(1, 2))).abs().max().item())
        # Measure standalone SYRK speedup on this shape
        for _ in range(3):
            _ = batched_syrk(X_bf, use_triton=True)
            _ = torch.bmm(X_bf, X_bf.transpose(1, 2))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            _ = torch.bmm(X_bf, X_bf.transpose(1, 2))
        torch.cuda.synchronize()
        cublas_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
        t0 = time.perf_counter()
        for _ in range(15):
            _ = batched_syrk(X_bf, use_triton=True)
        torch.cuda.synchronize()
        triton_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
        out["syrk_accuracy"][label] = {
            "a_max_diff_bf16": round(a_diff_bf, 6),
            "b_max_diff_bf16": round(b_diff_bf, 6),
            "a_max_diff_fp32": round(A32_diff, 7),
            "cublas_ms": round(cublas_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(cublas_ms / max(triton_ms, 1e-6), 3),
        }
        print(
            f"  SYRK {label:18s} | diff_A(bf16)={a_diff_bf:.2e} diff_B={b_diff_bf:.2e} diff_fp32={A32_diff:.2e} "
            f"| cuBLAS={cublas_ms:.2f}ms vs Triton={triton_ms:.2f}ms ({cublas_ms/max(triton_ms,1e-6):.2f}x)",
            flush=True,
        )
        del X_bf, A_tr, A_ref, B_tr, B_ref, X_f32
        torch.cuda.empty_cache()

    # 0B. Full 28-layer Qwen2.5-1.5B (196 matrices + 57 RMSNorms + embed_tokens) latency
    L = 28
    configs = [
        ("adamw_fused",            "adamw_fused",  False, {}),
        ("muon_ph_bkt",            "muon",         True,  dict(bucket_max_mb=256.0)),
        ("wavemuon_v41_ph",        "wavemuon_v4",  True,  dict(bucket_max_mb=256.0)),
        ("v5_safe3_ph_cublas",     "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", use_triton_syrk=False)),
        ("v5_safe3_ph_syrk",       "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", use_triton_syrk=True)),
        ("v5_safe3_ph_syrk_alt",   "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", use_triton_syrk=True, fast_alt_steps=True)),
        ("v5_dyadic4_ph_cublas",   "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="dyadic_4band", use_triton_syrk=False)),
        ("v5_dyadic4_ph_syrk",     "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="dyadic_4band", use_triton_syrk=True)),
        ("v5_safe3_ph_i8",         "wavemuon_v5",  True,  dict(bucket_max_mb=256.0, cascade_mode="safe_3band", mom_int8=True, aux_mom_int8=True)),
    ]
    for tag, mode, ph, kw in configs:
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
        t0 = time.perf_counter()
        n_iters = 10
        for _ in range(n_iters):
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        sm = _opt_state_bytes(opt)
        out["qwen15b_latency_ms"][tag] = {"ms": round(ms, 2), "state_mem": sm}
        print(
            f"  1.5B full {tag:22s}: {ms:7.2f} ms/step | state_gpu={sm['total_gpu_mb']:7.1f}MB "
            f"(mom={sm['mom_gpu_mb']:.0f}, sk={sm['sketch_gpu_mb']:.0f}, aux={sm['aux_gpu_mb']:.0f})",
            flush=True,
        )
        del all_p, qs, ks, vs, os_, gu, dn, norms, emb, opt
        gc.collect()
        torch.cuda.empty_cache()

    return out


# =============================================================================
# TRACK 1: 3-Seed 30M GPT Pretraining (A1_clean & A2_noisy) + 16-Expert 2D MoE
# =============================================================================

def _build_gpt_opt_v5(model: nn.Module, opt_tag: str, lr: float):
    if opt_tag == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    if opt_tag == "muon_dense":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=False, per_expert=False,
            mode="muon", bucket_max_mb=256.0,
        )
    if opt_tag == "muon_ph":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False,
            mode="muon", bucket_max_mb=256.0,
        )
    if opt_tag == "v41_dense":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=False, per_expert=False,
            redist_max=1.25, bucket_max_mb=256.0,
        )
    if opt_tag == "v41_ph":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False,
            redist_max=1.25, bucket_max_mb=256.0,
        )
    if opt_tag == "v5_safe3_dense":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=False, per_expert=False,
            cascade_mode="safe_3band", redist_max=1.25, bucket_max_mb=256.0,
        )
    if opt_tag == "v5_safe3_ph":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False,
            cascade_mode="safe_3band", redist_max=1.25, bucket_max_mb=256.0,
        )
    if opt_tag == "v5_safe3_ph_nosn":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False,
            cascade_mode="safe_3band", scale_norm_probe=False, redist_max=1.25, bucket_max_mb=256.0,
        )
    if opt_tag == "v5_dyadic4_ph":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=5e-4, weight_decay=0.01, per_head=True, per_expert=False,
            cascade_mode="dyadic_4band", redist_max=1.25, bucket_max_mb=256.0,
        )
    raise ValueError(f"Unknown GPT opt_tag: {opt_tag}")


def run_single_gpt_v5(opt_tag: str, regime: str, seed: int, tokens: dict, lr: float, device="cuda") -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MiniGPT().to(device)
    opt = _build_gpt_opt_v5(model, opt_tag, lr)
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
        ("muon_dense",       0.01),
        ("muon_ph",          0.01),
        ("v41_dense",        0.01),
        ("v41_ph",           0.01),
        ("v5_safe3_dense",   0.01),
        ("v5_safe3_ph",      0.01),
        ("v5_safe3_ph_nosn", 0.01),
        ("v5_dyadic4_ph",    0.01),
    ]
    methods_a2 = [
        ("muon_dense",       0.002),
        ("muon_ph",          0.002),
        ("v41_dense",        0.002),
        ("v41_ph",           0.002),
        ("v5_safe3_dense",   0.002),
        ("v5_safe3_ph",      0.002),
        ("v5_safe3_ph_nosn", 0.002),
        ("v5_dyadic4_ph",    0.002),
    ]
    for regime, mlist in [("A1_clean", methods_a1), ("A2_noisy", methods_a2)]:
        print(f"\n--- Track 1A: 30M GPT {regime} (3 seeds) ---", flush=True)
        for tag, lr in mlist:
            if tag in gpt_res[regime]:
                r = gpt_res[regime][tag]
                print(f"  [cached] {tag:18s} | val={r['val_loss_mean']:.5f}+/-{r['val_loss_sd']:.5f} (PPL={r['val_ppl_mean']:.2f})", flush=True)
                continue
            runs = [run_single_gpt_v5(tag, regime, s, tokens, lr) for s in (42, 43, 44)]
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

    # 1B: 16-Expert 2D MoE (Noisy B=2, 25% noise, 200 steps, 3 seeds)
    moe_res = results.setdefault("track1_moe16", {})
    print("\n--- Track 1B: 16-Expert 2D Sparse MoE (3 seeds) ---", flush=True)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for tag, lr in [
        ("muon_bkt",        0.002),
        ("v41_as",          0.002),
        ("v5_safe3_as",     0.002),
        ("v5_safe3_as_i8",  0.002),
        ("v5_dyadic4_as",   0.002),
    ]:
        if tag in moe_res:
            continue
        seed_runs = []
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = MiniMoEGPT(num_experts=16).to("cuda")
            if tag == "muon_bkt":
                opt = WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, per_head=False, per_expert=False, mode="muon", bucket_max_mb=256.0)
            elif tag == "v41_as":
                opt = WaveMuonV4.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, redist_max=1.25, bucket_max_mb=256.0, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
            elif tag == "v5_safe3_as":
                opt = WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, cascade_mode="safe_3band", redist_max=1.25, bucket_max_mb=256.0, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
            elif tag == "v5_safe3_as_i8":
                opt = WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, cascade_mode="safe_3band", redist_max=1.25, bucket_max_mb=256.0, mom_int8=True, sketch_int8=True, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
            else:
                opt = WaveMuonV5.from_model(model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True, cascade_mode="dyadic_4band", redist_max=1.25, bucket_max_mb=256.0, sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4)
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
            seed_runs.append({
                "seed": seed,
                "val_loss": round(vl, 5),
                "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
                "gate_summary": opt.get_gate_summary(),
            })
            del model, opt
            torch.cuda.empty_cache()
        vls = [r["val_loss"] for r in seed_runs]
        mean_v = sum(vls) / len(vls)
        sd_v = (sum((x - mean_v) ** 2 for x in vls) / max(1, len(vls) - 1)) ** 0.5
        mean_ms = sum(r["opt_ms_per_step"] for r in seed_runs) / len(seed_runs)
        moe_res[tag] = {"val_loss_mean": round(mean_v, 5), "val_loss_sd": round(sd_v, 5), "opt_ms_mean": round(mean_ms, 2), "runs": seed_runs}
        print(f"  MoE {tag:16s} | val={mean_v:.5f} +/- {sd_v:.5f} | opt={mean_ms:.1f}ms | g={[round(x, 3) for x in seed_runs[-1]['gate_summary'].get('mean', [])]}", flush=True)
        save_json(out_path, results)


# =============================================================================
# TRACKS 2 & 3: Qwen2.5-1.5B GRPO (60-step & 3x-LR) + 6.9B OLMoE Native int8
# =============================================================================

def _build_grpo_opt_v5(model: nn.Module, opt_tag: str, lr: float, is_moe: bool = False, ref_model=None):
    aux_lr = min(lr * 0.25, 1e-5)  # keep identical aux_lr as v4.1 GRPO runs for strict apples-to-apples!
    if opt_tag == "v5_safe3_ph":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=is_moe, ema_decay=0.92, redist_max=1.25,
            cascade_mode="safe_3band", bucket_max_mb=256.0, use_triton_syrk=False,
        )
    if opt_tag == "v5_dyadic4_ph":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=is_moe, ema_decay=0.92, redist_max=1.25,
            cascade_mode="dyadic_4band", bucket_max_mb=256.0, use_triton_syrk=False,
        )
    if opt_tag == "v5_safe3_ph_anc":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=is_moe, ema_decay=0.92, redist_max=1.25,
            cascade_mode="safe_3band", anchor_decay=1e-3, anchor_model=ref_model,
            bucket_max_mb=256.0, use_triton_syrk=False,
        )
    if opt_tag == "v5_as_i8":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=True, ema_decay=0.92, redist_max=1.25,
            cascade_mode="safe_3band", bucket_max_mb=128.0,
            mom_int8=True, mom_bf16=True, mom_offload=False,
            sketch_int8=True, aux_mom_int8=True,
            sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4,
        )
    if opt_tag == "v5_dyadic4_as_i8":
        return WaveMuonV5.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=True, ema_decay=0.92, redist_max=1.25,
            cascade_mode="dyadic_4band", bucket_max_mb=128.0,
            mom_int8=True, mom_bf16=True, mom_offload=False,
            sketch_int8=True, aux_mom_int8=True,
            sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4,
        )
    raise ValueError(f"Unknown GRPO opt_tag: {opt_tag}")


def run_single_grpo_v5(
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
    opt = _build_grpo_opt_v5(model, opt_tag, lr, is_moe=is_moe, ref_model=(None if swap_ref_from_cpu else ref_model))

    probe_params = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and any(k in name for k in (".layers.2.", ".layers.8.", ".layers.14.", ".layers.24.")):
            if any(k in name for k in ("q_proj", "down_proj", "o_proj")):
                probe_params.append(p)
                if len(probe_params) >= 6:
                    break

    if eval_steps is None:
        eval_steps = sorted(set(range(15, steps + 1, 15)) | {steps})
    else:
        eval_steps = sorted(set(eval_steps))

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
        cur_ref_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_ref_vram_mb = max(peak_ref_vram_mb, cur_ref_mb)
        if swap_ref_from_cpu:
            ref_model.to("cpu")
            torch.cuda.empty_cache()
        ref_lp = torch.cat(ref_chunks, dim=0)
        del ref_chunks

        opt.zero_grad(set_to_none=True)
        total_kl = 0.0
        # Track peak backward+step VRAM cleanly separately from ref_model swap!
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

        if step in (1, 2, 3, 5):
            gs = opt.get_gate_summary()
            g_str = f" | g={[round(x, 3) for x in gs['mean']]}"
            pk_now = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | KL={total_kl:.4f} "
                f"| rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms | train_vram={peak_train_vram_mb:.0f}MB "
                f"| peak_vram={pk_now:.0f}MB{g_str}",
                flush=True,
            )

        if step in eval_steps:
            model.config.use_cache = True
            acc, _ = eval_pass1(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            gs = opt.get_gate_summary()
            g_str = f" | g={[round(x, 3) for x in gs['mean']]}"
            if "moe_total_skip_rate" in gs:
                g_str += f" | moe_skip={100*gs['moe_total_skip_rate']:.1f}% (sleep={100*gs['moe_sleep_skip_rate']:.1f}%)"
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | acc={acc:.4f} "
                f"| KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms{g_str}",
                flush=True,
            )

    final_nll = eval_forgetting_nll(model, forget_ids)
    gate_summary = opt.get_gate_summary()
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/content/exp_v5_gpu_results.json")
    parser.add_argument("--tracks", type=str, default="0123")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok} | Triton: {TRITON_AVAILABLE}", flush=True)

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "bf16": bf16_ok,
            "triton_available": TRITON_AVAILABLE,
        }

    if "0" in args.tracks:
        results["track0_syrk_latency"] = run_track0_syrk_and_latency()
        save_json(args.out, results)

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
            print(f"\n=== TRACK 2: {model_id} GRPO (60-step Safe LR + 30-step 3x-LR Shock) ===", flush=True)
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

            schedule_2 = [
                ("v5_safe3_ph",     5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v5_safe3_ph",     5.0e-5, 43, 60, [15, 30, 45, 60]),
                ("v5_dyadic4_ph",   5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v5_safe3_ph_anc", 5.0e-5, 42, 60, [15, 30, 45, 60]),
                ("v5_safe3_ph",     1.5e-4, 42, 30, [15, 30]),
                ("v5_dyadic4_ph",   1.5e-4, 42, 30, [15, 30]),
            ]
            for opt_tag, lr, seed, n_steps, evs in schedule_2:
                if (opt_tag, lr, seed, n_steps) in done_2:
                    continue
                print(f"\n--- Track 2: {opt_tag} lr={lr:.1e} T={n_steps} s={seed} ---", flush=True)
                r = run_single_grpo_v5(
                    model_id, ref_m, tok, train_items, eval_items, forget_ids,
                    base_acc, base_nll, opt_tag=opt_tag, lr=lr, seed=seed,
                    steps=n_steps, eval_steps=evs, mb_pol=16, mb_ref=16,
                    swap_ref_from_cpu=False,
                )
                t2.append(r)
                done_2.add((opt_tag, lr, seed, n_steps))
                print(
                    f"  DONE {opt_tag:16s} lr={lr:.1e} s={seed} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                    f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                    f"| opt={r['opt_ms_per_step']:.1f}ms",
                    flush=True,
                )
                save_json(args.out, results)
            del ref_m
            gc.collect()
            torch.cuda.empty_cache()

        if "3" in args.tracks:
            moe_id = "allenai/OLMoE-1B-7B-0125-Instruct"
            t3 = results.setdefault("track3_olmoe_v5_native_int8", [])
            done_3 = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in t3}
            print(f"\n=== TRACK 3: {moe_id} WaveMuon v5 <40 GiB Native GPU int8 Showcase ===", flush=True)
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

            for opt_tag, lr, seed, n_steps in [
                ("v5_as_i8",        5.0e-5, 42, 20),
                ("v5_dyadic4_as_i8", 5.0e-5, 42, 20),
            ]:
                if (opt_tag, lr, seed, n_steps) in done_3:
                    continue
                print(f"\n--- Track 3 (OLMoE Native GPU int8): {opt_tag} lr={lr:.1e} T={n_steps} s={seed} ---", flush=True)
                r = run_single_grpo_v5(
                    moe_id, ref_m, tok_m, train_items, eval_items, forget_m,
                    base_acc_m, base_nll_m, opt_tag=opt_tag, lr=lr, seed=seed,
                    steps=n_steps, eval_steps=[10, 20], mb_pol=4, mb_ref=8,
                    swap_ref_from_cpu=True,
                )
                t3.append(r)
                done_3.add((opt_tag, lr, seed, n_steps))
                sm = r["opt_state_mem"]
                print(
                    f"  DONE {opt_tag:16s} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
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

    print(f"\nALL SELECTED V5 A100 TRACKS COMPLETE! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
