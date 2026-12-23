"""
WaveMuon v4.1 Apples-to-Apples GPU Verification Suite (L4 / A100 / G4 / H100, bf16).

Directly benchmarks WaveMuon v4.1 (quarter-power energy balance [0.85, 1.35], sign-safe
anti-inversion floor, divisor-snapped zero-copy stratified views, vectorized zero-copy
bucket gate updates, pre-multiplied boost epilogue, `_foreach` multi-tensor updates,
warm-started 2-iter PH cap, optional `@torch.compile` epilogue) against Muon / Muon+PH,
WaveMuon v3, and WaveMuon v4.0 on identical hardware, seeds, and datasets:

  Track A: bf16 Kernel Speed & VRAM (7B 4L, 1.5B 196-mat Dense/PH + compile + int8, 64-Exp 3D MoE)
  Track B: 3-Seed 30M GPT (A1_clean, A2_noisy: v3 vs v4.0 vs v4.1 vs v4.1+f15) + 16-Exp 2D MoE
  Track C: Qwen2.5-1.5B-Instruct GRPO RLVR:
           - C1 Standard lr=5e-5 (30 steps, 3 seeds): v3 vs v4.1 + v4.1_int8 (s=42)
           - C2 Extreme 3x LR lr=1.5e-4 (30 steps, 3 seeds): v3 vs v4.1
           - C3 Longer-Horizon 60-Step RLVR (lr=5e-5, seeds 42 & 43): v3 vs v4.1
"""

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import sys
import time

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p_dir in (SCRIPT_DIR, "/content"):
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)

from wavemuon import HybridSpectralOptimizer, WaveMuon, WaveMuonV3, WaveMuonV4
from exp_v2_pretrain_ablation import MiniGPT, MiniMoEGPT, eval_val_loss, get_batch, load_wikitext_tokens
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


def _mom_bytes_of_opt(opt) -> int:
    total = 0
    for st in opt.state.values():
        if "M" in st:
            M_st = st["M"]
            if isinstance(M_st, dict) and M_st.get("int8", False):
                total += M_st["q"].numel() * M_st["q"].element_size()
                total += M_st["scale"].numel() * M_st["scale"].element_size()
            elif isinstance(M_st, torch.Tensor):
                total += M_st.numel() * M_st.element_size()
    return total


def run_track_a_v41() -> dict:
    print("\n=== TRACK A (v4.1): bf16 KERNEL, VECTORIZED BUCKETING, COMPILE & INT8 SPEED ===", flush=True)
    device = "cuda"
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    out = {"bf16": bf16_ok, "7b_4layer": {}, "qwen15b_28layer_ph": {}, "moe_3d_64exp": {}}

    # A1: 7B 4-layer dense
    for shape_name, (m, n) in [("7B_Attn_4096x4096", (4096, 4096)), ("7B_MLP_4096x11008", (4096, 11008))]:
        out["7b_4layer"][shape_name] = {}
        for tag, mode, kw in [
            ("muon_bkt",         "muon",        dict(bucket_max_mb=256.0)),
            ("wavemuon_v3_bkt",  "wavemuon_v3", dict(bucket_max_mb=256.0)),
            ("wavemuon_v41_bkt", "wavemuon_v4", dict(bucket_max_mb=256.0)),
            ("wavemuon_v41_cmp", "wavemuon_v4", dict(bucket_max_mb=256.0, compile_epilogue=True)),
            ("wavemuon_v41_i8",  "wavemuon_v4", dict(bucket_max_mb=256.0, mom_int8=True)),
        ]:
            torch.manual_seed(42)
            params = [nn.Parameter(torch.randn(m, n, device=device, dtype=dtype) * 0.02) for _ in range(4)]
            opt = HybridSpectralOptimizer(
                [{"params": params, "use_matrix": True}],
                mode=mode, lr=1e-3, bf16=bf16_ok, **kw,
            )
            for p in params:
                p.grad = torch.randn_like(p) * 0.01
            for _ in range(4):
                opt.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(12):
                opt.step()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 12.0
            mom_mb = _mom_bytes_of_opt(opt) / 1e6
            out["7b_4layer"][shape_name][tag] = {"ms": round(ms, 2), "mom_mb": round(mom_mb, 1)}
            del params, opt
            torch.cuda.empty_cache()
        r = out["7b_4layer"][shape_name]
        m_ms = r["muon_bkt"]["ms"]
        print(
            f"  {shape_name:18s} | Muon={m_ms:.2f}ms | v3={r['wavemuon_v3_bkt']['ms']:.2f}ms "
            f"| v4.1={r['wavemuon_v41_bkt']['ms']:.2f}ms ({r['wavemuon_v41_bkt']['ms']/m_ms:.2f}x) "
            f"| v4.1_cmp={r['wavemuon_v41_cmp']['ms']:.2f}ms ({r['wavemuon_v41_cmp']['ms']/m_ms:.2f}x) "
            f"| v4.1_i8={r['wavemuon_v41_i8']['ms']:.2f}ms ({r['wavemuon_v41_i8']['mom_mb']:.0f}MB)",
            flush=True,
        )

    # A2: Full 28-layer Qwen2.5-1.5B (196 mats)
    L = 28
    for tag, mode, ph, kw in [
        ("muon_dense_bkt",     "muon",        False, dict(bucket_max_mb=256.0)),
        ("muon_ph_bkt",        "muon",        True,  dict(bucket_max_mb=256.0)),
        ("wavemuon_v3_dense",  "wavemuon_v3", False, dict(bucket_max_mb=256.0)),
        ("wavemuon_v3_ph",     "wavemuon_v3", True,  dict(bucket_max_mb=256.0)),
        ("wavemuon_v41_dense", "wavemuon_v4", False, dict(bucket_max_mb=256.0)),
        ("wavemuon_v41_ph",    "wavemuon_v4", True,  dict(bucket_max_mb=256.0)),
        ("wavemuon_v41_ph_cmp","wavemuon_v4", True,  dict(bucket_max_mb=256.0, compile_epilogue=True)),
        ("wavemuon_v41_ph_i8", "wavemuon_v4", True,  dict(bucket_max_mb=256.0, mom_int8=True)),
    ]:
        torch.manual_seed(42)
        qs = [nn.Parameter(torch.randn(1536, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        ks = [nn.Parameter(torch.randn(256, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        vs = [nn.Parameter(torch.randn(256, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        os_ = [nn.Parameter(torch.randn(1536, 1536, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        gu = [nn.Parameter(torch.randn(8960, 1536, device=device, dtype=dtype) * 0.02) for _ in range(2 * L)]
        dn = [nn.Parameter(torch.randn(1536, 8960, device=device, dtype=dtype) * 0.02) for _ in range(L)]
        pgs = [
            {"params": qs,  "use_matrix": True, "num_heads": 12 if ph else 1, "split_dim": 0, "pool_groups": 1},
            {"params": ks,  "use_matrix": True, "num_heads": 2 if ph else 1,  "split_dim": 0, "pool_groups": 1},
            {"params": vs,  "use_matrix": True, "num_heads": 2 if ph else 1,  "split_dim": 0, "pool_groups": 1},
            {"params": os_, "use_matrix": True, "num_heads": 12 if ph else 1, "split_dim": 1, "pool_groups": 1},
            {"params": gu,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
            {"params": dn,  "use_matrix": True, "num_heads": 1,               "split_dim": 0, "pool_groups": 1},
        ]
        opt = HybridSpectralOptimizer(pgs, mode=mode, lr=5e-5, bf16=bf16_ok, **kw)
        all_p = [p for g in pgs for p in g["params"]]
        for p in all_p:
            p.grad = torch.randn_like(p) * 0.01
        for _ in range(3):
            opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        mom_mb = _mom_bytes_of_opt(opt) / 1e6
        out["qwen15b_28layer_ph"][tag] = {"ms": round(ms, 2), "mom_mb": round(mom_mb, 1)}
        print(f"  1.5B (196 mats) {tag:20s}: {ms:7.2f} ms/step | mom={mom_mb:6.1f} MB", flush=True)
        del all_p, qs, ks, vs, os_, gu, dn, pgs, opt
        torch.cuda.empty_cache()

    # A3: Fused 3D 64-Expert MoE
    for tag, mode, kw in [
        ("muon",             "muon",        dict()),
        ("wavemuon_v3_as",   "wavemuon_v3", dict(sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4)),
        ("wavemuon_v41_as",  "wavemuon_v4", dict(sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4)),
        ("wavemuon_v41_i8",  "wavemuon_v4", dict(mom_int8=True, sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4)),
    ]:
        torch.manual_seed(42)
        params = [nn.Parameter(torch.randn(64, 512, 1024, device=device, dtype=dtype) * 0.02) for _ in range(4)]
        opt = HybridSpectralOptimizer(
            [{"params": params, "use_matrix": True, "is_expert": True}],
            mode=mode, lr=1e-4, bf16=bf16_ok, **kw,
        )
        sig_dir = torch.randn(512, 1024, device=device, dtype=dtype) * 0.02
        t0 = 0.0
        for st_i in range(20):
            if st_i == 4:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            for p in params:
                G = torch.zeros_like(p)
                for k in range(4):
                    ei = (st_i * 2 + k) % 16
                    G[ei] = sig_dir + torch.randn_like(sig_dir) * 0.002
                for ei in range(16, 20):
                    G[ei] = torch.randn_like(sig_dir) * 0.02
                p.grad = G
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 16.0
        mom_mb = _mom_bytes_of_opt(opt) / 1e6
        gs = opt.get_gate_summary()
        out["moe_3d_64exp"][tag] = {
            "ms": round(ms, 2),
            "mom_mb": round(mom_mb, 1),
            "sleep_skip_rate": round(float(gs.get("moe_sleep_skip_rate", 0.0)), 4),
            "total_skip_rate": round(float(gs.get("moe_total_skip_rate", 0.0)), 4),
        }
        print(
            f"  64-Exp 3D MoE  {tag:16s}: {ms:6.2f} ms/step | mom={mom_mb:5.1f} MB "
            f"| sleep={gs.get('moe_sleep_skip_rate', 0.0)*100:4.1f}% | tot_skip={gs.get('moe_total_skip_rate', 0.0)*100:4.1f}%",
            flush=True,
        )
        del params, opt
        torch.cuda.empty_cache()
    return out


def make_pretrain_opt_v41(model: nn.Module, opt_tag: str, lr: float):
    aux_lr = min(lr * 0.25, 1.5e-3)
    if opt_tag == "muon_ph":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=False, mode="muon", bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v3_ph":
        return WaveMuonV3.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=False, redist_max=1.25, bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v40_ph":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=False, redist_max=1.25, bucket_max_mb=256.0,
            eb_power=0.5, eb_bounds=(0.35, 3.0), anti_inv_floor=0.5,
        )
    elif opt_tag == "wavemuon_v41_ph":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=False, redist_max=1.25, bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v41_ph_f15":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=False, redist_max=1.25, bucket_max_mb=256.0,
            anti_inv_floor=0.15,
        )
    elif opt_tag == "wavemuon_v41":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=False, per_expert=False, redist_max=1.25, bucket_max_mb=256.0,
        )
    else:
        raise ValueError(opt_tag)


def run_gpt_seed_v41(tokens, opt_tag: str, lr: float, regime: str, seed: int, device: str = "cuda"):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MiniGPT().to(device)
    opt = make_pretrain_opt_v41(model, opt_tag, lr)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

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
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.cuda.synchronize()
            t_opt = time.perf_counter()
            scaler.step(opt)
            scaler.update()
        else:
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
    gate_summary = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}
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
        "gate_summary": gate_summary,
    }


def run_moe_16exp_v41(tokens, device="cuda") -> dict:
    print("\n=== TRACK B2 (v4.1): 16-EXPERT 2D SPARSE MoE (Noisy B=2, 25% Noise, 200 steps, 3 seeds) ===", flush=True)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    out = {}
    for tag, lr in [
        ("muon_bkt",        0.002),
        ("wavemuon_v3_as",  0.002),
        ("wavemuon_v41_as", 0.002),
        ("wavemuon_v41_i8", 0.002),
    ]:
        seed_runs = []
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = MiniMoEGPT(num_experts=16).to(device)
            if tag == "muon_bkt":
                opt = WaveMuon.from_model(
                    model, lr=lr, aux_lr=5e-4, per_head=False, per_expert=False,
                    mode="muon", bucket_max_mb=256.0,
                )
            elif tag == "wavemuon_v3_as":
                opt = WaveMuonV3.from_model(
                    model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True,
                    redist_max=1.25, bucket_max_mb=256.0,
                    sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4,
                )
            elif tag == "wavemuon_v41_as":
                opt = WaveMuonV4.from_model(
                    model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True,
                    redist_max=1.25, bucket_max_mb=256.0,
                    sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4,
                )
            else:
                opt = WaveMuonV4.from_model(
                    model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=True,
                    redist_max=1.25, bucket_max_mb=256.0, mom_int8=True,
                    sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4,
                )
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            data_rng = torch.Generator().manual_seed(77 + seed)
            noise_rng = torch.Generator(device=device).manual_seed(88 + seed)
            opt_times = []
            for step in range(1, 201):
                x, y = get_batch(tokens["train"], 2, 128, data_rng, device)
                corrupt = torch.rand(y.shape, device=device, generator=noise_rng) < 0.25
                rand_tok = torch.randint(0, 50257, y.shape, device=device, generator=noise_rng)
                y = torch.where(corrupt, rand_tok, y)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    opt.step()
                torch.cuda.synchronize()
                if step > 10:
                    opt_times.append((time.perf_counter() - t0) * 1000.0)
            val_loss = eval_val_loss(model, tokens["val"], 128, device)
            gs = opt.get_gate_summary()
            seed_runs.append({
                "seed": seed,
                "val_loss": round(val_loss, 5),
                "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
                "gate_summary": gs,
            })
            del model, opt
            torch.cuda.empty_cache()
        vls = [r["val_loss"] for r in seed_runs]
        mean_v = sum(vls) / len(vls)
        sd_v = (sum((x - mean_v) ** 2 for x in vls) / max(1, len(vls) - 1)) ** 0.5
        mean_ms = sum(r["opt_ms_per_step"] for r in seed_runs) / len(seed_runs)
        out[tag] = {
            "val_loss_mean": round(mean_v, 5),
            "val_loss_sd": round(sd_v, 5),
            "opt_ms_mean": round(mean_ms, 2),
            "runs": seed_runs,
        }
        print(f"  MoE {tag:16s} | val_loss={mean_v:.5f} +/- {sd_v:.5f} | opt={mean_ms:.1f}ms | g={[round(x, 3) for x in seed_runs[-1]['gate_summary'].get('mean', [1,1,1])]}", flush=True)
    return out


def build_grpo_opt_v41(model: nn.Module, opt_tag: str, lr: float):
    aux_lr = min(lr * 0.25, 1e-5)
    if opt_tag == "muon_ph_bkt":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=False, mode="muon", bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v3_ph":
        return WaveMuonV3.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=False, ema_decay=0.92, redist_max=1.25, bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v41_ph":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=False, ema_decay=0.92, redist_max=1.25, bucket_max_mb=256.0,
        )
    elif opt_tag == "wavemuon_v41_ph_i8":
        return WaveMuonV4.from_model(
            model, lr=lr, aux_lr=aux_lr, weight_decay=0.0, momentum=0.9, nesterov=True,
            per_head=True, per_expert=False, ema_decay=0.92, redist_max=1.25, bucket_max_mb=256.0,
            mom_int8=True,
        )
    else:
        raise ValueError(opt_tag)


def run_single_grpo_v41(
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
    steps: int = 30,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 44,
    beta_kl: float = 0.02,
    mb_pol: int = 8,
    device: str = "cuda",
):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=amp_dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    opt = build_grpo_opt_v41(model, opt_tag, lr)

    probe_params = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and any(k in name for k in (".layers.2.", ".layers.8.", ".layers.14.", ".layers.24.")):
            if any(k in name for k in ("q_proj", "down_proj", "o_proj")):
                probe_params.append(p)
                if len(probe_params) >= 6:
                    break

    eval_steps = sorted(set(range(15, steps + 1, 15)) | {steps})
    acc_hist, kl_hist, upd_rms_hist, opt_times_ms, step_times = [(0, round(base_acc, 4))], [], [], [], []

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_items = [train_items[((seed * 97 + step * prompts_per_step + i) % len(train_items))] for i in range(prompts_per_step)]
        prompts = [it["prompt"] for it in batch_items]

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        model.eval()
        model.config.use_cache = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            seq_ids = model.generate(
                input_ids=rep_ids, attention_mask=rep_mask,
                max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.8, top_p=0.95, pad_token_id=tokenizer.pad_token_id,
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
        adv_flat = torch.where(std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)).view(-1)

        n_total = seq_ids.size(0)
        ref_chunks = []
        with torch.no_grad():
            for si in range(0, n_total, 16):
                ei = min(n_total, si + 16)
                ref_chunks.append(compute_token_logprobs(ref_model, seq_ids[si:ei], full_mask[si:ei], prompt_len))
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

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        snaps = [p.detach().float().clone() for p in probe_params]
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t_opt) * 1000.0
        opt_times_ms.append(opt_ms)
        opt.zero_grad(set_to_none=True)
        rms_vals = [(p.detach().float() - pb).pow(2).mean().sqrt().item() for p, pb in zip(probe_params, snaps)]
        upd_rms_hist.append(sum(rms_vals) / len(rms_vals))
        step_times.append(time.perf_counter() - t0)
        kl_hist.append(round(total_kl, 5))

        if step in (1, 2, 3, 5):
            gs = opt.get_gate_summary()
            print(f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms | g={[round(x, 3) for x in gs['mean']]}", flush=True)

        if step in eval_steps:
            model.config.use_cache = True
            acc, _ = eval_pass1(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            gs = opt.get_gate_summary()
            print(f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | acc={acc:.4f} | KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms | g={[round(x, 3) for x in gs['mean']]}", flush=True)

    final_nll = eval_forgetting_nll(model, forget_ids)
    gate_summary = opt.get_gate_summary()
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    mom_mb = _mom_bytes_of_opt(opt) / 1e6
    del model, opt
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
        "step1_rms": round(upd_rms_hist[0], 8) if upd_rms_hist else 0.0,
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "sec_per_step": round(sum(step_times) / len(step_times), 3),
        "peak_vram_mb": round(peak_mb, 1),
        "mom_mb": round(mom_mb, 1),
        "gate_summary": gate_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/content/exp_v41_gpu_results.json")
    parser.add_argument("--tracks", type=str, default="ABC")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok}", flush=True)

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "bf16": bf16_ok,
            "track_a_speed": {},
            "track_b_pretrain": {"A1_clean": [], "A2_noisy": [], "moe_16exp_2d": {}},
            "track_c_rlvr": [],
        }

    if "A" in args.tracks and not results["track_a_speed"]:
        results["track_a_speed"] = run_track_a_v41()
        save_json(args.out, results)

    if "B" in args.tracks:
        tokens = load_wikitext_tokens()
        seeds = [42, 43, 44]
        done_b = {
            (r["regime"], r["opt"], r["seed"])
            for reg in ("A1_clean", "A2_noisy")
            for r in results["track_b_pretrain"].get(reg, [])
        }
        regimes = [
            ("A1_clean", 0.0080, ("muon_ph", "wavemuon_v3_ph", "wavemuon_v40_ph", "wavemuon_v41_ph", "wavemuon_v41_ph_f15")),
            ("A2_noisy", 0.0015, ("muon_ph", "wavemuon_v3_ph", "wavemuon_v40_ph", "wavemuon_v41_ph", "wavemuon_v41")),
        ]
        for regime, lr, opt_list in regimes:
            print(f"\n=== TRACK B1 (v4.1): {regime} (3 seeds) ===", flush=True)
            for opt_tag in opt_list:
                for s in seeds:
                    if (regime, opt_tag, s) in done_b:
                        continue
                    r = run_gpt_seed_v41(tokens, opt_tag, lr, regime, s)
                    results["track_b_pretrain"][regime].append(r)
                    done_b.add((regime, opt_tag, s))
                    save_json(args.out, results)
                sub = [r for r in results["track_b_pretrain"][regime] if r["opt"] == opt_tag]
                vls = [r["val_loss"] for r in sub]
                mean_l = sum(vls) / len(vls)
                sd_l = (sum((x - mean_l) ** 2 for x in vls) / max(1, len(vls) - 1)) ** 0.5
                mean_ms = sum(r["opt_ms_per_step"] for r in sub) / len(sub)
                g_mean = sub[-1]["gate_summary"].get("mean", [1.0, 1.0, 1.0])
                print(
                    f"  {opt_tag:19s} | val_loss={mean_l:.5f} +/- {sd_l:.5f} (PPL={math.exp(mean_l):.1f}) "
                    f"| opt={mean_ms:.2f}ms | g={[round(x, 3) for x in g_mean]}",
                    flush=True,
                )

        if not results["track_b_pretrain"].get("moe_16exp_2d"):
            results["track_b_pretrain"]["moe_16exp_2d"] = run_moe_16exp_v41(tokens)
            save_json(args.out, results)

    if "C" in args.tracks:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        train_items, train_keys = generate_hard_arithmetic(2000, seed=101)
        eval_items, _ = generate_hard_arithmetic(128, seed=999, exclude_keys=train_keys)
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        prose = "\n".join([x for x in wt["text"] if len(x.strip()) > 40][:200])
        done_rl = {(r["model"], r["opt"], r["lr"], r["seed"], r.get("steps", 30)) for r in results["track_c_rlvr"]}

        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        print(f"\n=== TRACK C (v4.1): {model_id} GRPO RLVR ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ref_dtype = torch.bfloat16 if bf16_ok else torch.float16
        ref_m = AutoModelForCausalLM.from_pretrained(model_id, dtype=ref_dtype).to("cuda").eval()
        for p in ref_m.parameters():
            p.requires_grad_(False)
        ids = tok(prose, return_tensors="pt", truncation=False)["input_ids"][0]
        forget_ids = torch.stack([ids[i:i + 256] for i in range(0, min(len(ids) - 256, 32 * 256), 256)])
        base_acc, _ = eval_pass1(ref_m, tok, eval_items)
        base_nll = eval_forgetting_nll(ref_m, forget_ids)
        print(f"Base {model_id}: Pass@1={base_acc:.4f}, NLL={base_nll:.4f}", flush=True)

        schedule_c = [
            # C1: Standard RLVR (lr=5e-5, 30 steps)
            ("muon_ph_bkt",        5.0e-5, 30, [42]),
            ("wavemuon_v3_ph",     5.0e-5, 30, [42, 43, 44]),
            ("wavemuon_v41_ph",    5.0e-5, 30, [42, 43, 44]),
            ("wavemuon_v41_ph_i8", 5.0e-5, 30, [42]),
            # C2: Extreme 3x LR Shock (lr=1.5e-4, 30 steps, 3 seeds)
            ("wavemuon_v3_ph",     1.5e-4, 30, [42, 43, 44]),
            ("wavemuon_v41_ph",    1.5e-4, 30, [42, 43, 44]),
            # C3: Longer-Horizon 60-Step RLVR (lr=5e-5, seeds 42 & 43)
            ("wavemuon_v3_ph",     5.0e-5, 60, [42, 43]),
            ("wavemuon_v41_ph",    5.0e-5, 60, [42, 43]),
        ]
        for opt_tag, lr, n_steps, seeds in schedule_c:
            for s in seeds:
                if (model_id, opt_tag, lr, s, n_steps) in done_rl:
                    continue
                print(f"\n--- Track C (v4.1): {opt_tag} lr={lr:.1e} steps={n_steps} seed={s} ---", flush=True)
                r = run_single_grpo_v41(
                    model_id, ref_m, tok, train_items, eval_items, forget_ids,
                    base_acc, base_nll, opt_tag, lr, seed=s, steps=n_steps,
                    mb_pol=8 if vram_gb < 35 else 16,
                )
                results["track_c_rlvr"].append(r)
                done_rl.add((model_id, opt_tag, lr, s, n_steps))
                print(
                    f"  DONE {opt_tag:18s} lr={lr:.1e} T={n_steps} s={s} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                    f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                    f"| rms={r['mean_update_rms']:.2e} | opt={r['opt_ms_per_step']:.0f}ms | mom={r['mom_mb']:.0f}MB",
                    flush=True,
                )
                save_json(args.out, results)
        del ref_m
        torch.cuda.empty_cache()

    print("\nALL REQUESTED WAVEMUON V4.1 GPU TRACKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
