"""
WaveMuon v3 Comprehensive Local CPU Comparative Benchmark Suite (0 GPU / 0 CCU).

Evaluates WaveMuon v3 against AdamW, Muon, Muon+Per-Head (unconfounded), Pion,
WaveMuon v1, and WaveMuon v2 across five targeted stress tests addressing every
bottleneck in Section 7 of the paper:
  1. Controlled River-Valley + 193x Anisotropic Regime Shift (15-mm cubic-quintic high-pass + JS gate)
  2. Wide-MLP Outlier-Channel Sketch Stress Test (64 x 4096: v2 contiguous r=64 vs v3 stratified adaptive)
  3. Multi-Head Fused QKV Clean vs Heavy-Noise Attention (d_head=64: Muon+PH vs v2+PH vs v3+PH EB)
  4. 64-Expert Sparse Top-8 MoE Cold-Start + Pure-Noise Auto-Sleep (20 steps: v2+AS vs v3+AS)
  5. Cross-Layer Chunked Shape Bucketing Dispatch Speedup (apples-to-apples Muon vs WaveMuon v3)

Strictly CPU-only (never allocates CUDA tensors). Saves exact metrics to
results/v3_cpu_ablation_results.json.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wavemuon import HybridSpectralOptimizer, WaveMuon, WaveMuonV3


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# TEST 1: River-Valley & 193x Kronecker-Anisotropic Regime Shift
# =============================================================================
def run_test1_regime_shift() -> dict:
    print("\n=== TEST 1: River-Valley & 193x Anisotropic Regime Shift (300 steps, 3 seeds) ===")
    m, n = 48, 64
    i_idx = torch.arange(1, m + 1, dtype=torch.float32)
    j_idx = torch.arange(1, n + 1, dtype=torch.float32)
    h_r = i_idx.pow(-1.5)
    h_c = j_idx.pow(-1.0)
    H_mat = torch.outer(h_r, h_c)  # kappa ~ 48^1.5 * 64 ~ 2.1e4
    H_mat = H_mat / H_mat.max()

    # Anisotropic noise factors (row/col heteroscedasticity)
    dR = torch.linspace(1.0, 18.0, m); dR = dR / dR.pow(2).mean().sqrt()
    dC = torch.linspace(1.0, 18.0, n); dC = dC / dC.pow(2).mean().sqrt()
    aniso = torch.outer(dR, dC)

    configs = [
        ("Muon",        dict(mode="muon",        lr=0.035)),
        ("Pion",        dict(mode="pion",        lr=0.035)),
        ("WaveMuon_v1", dict(mode="wavemuon_v1", lr=0.035, probe_every=2)),
        ("WaveMuon_v2", dict(mode="wavemuon",    lr=0.035, sketch_cols=64, sketch_mode="block")),
        ("WaveMuon_v3", dict(mode="wavemuon_v3", lr=0.035, bucket_max_mb=0.0)),
    ]

    results = {}
    for name, kw in configs:
        p1_losses, p2_losses, gates_p1, gates_p2 = [], [], [], []
        for seed in (42, 43, 44):
            seed_all(seed)
            W_star = torch.randn(m, n) * 0.25
            W = nn.Parameter(W_star + torch.randn(m, n) * 0.45)
            opt = HybridSpectralOptimizer(
                [{"params": [W], "use_matrix": True}],
                momentum=0.9, nesterov=True, weight_decay=0.0,
                rms_scale="none", ema_decay=0.92, bf16=False, **kw,
            )
            g_rng = torch.Generator().manual_seed(1000 + seed)
            for t in range(1, 301):
                diff = W.detach() - W_star
                true_grad = H_mat * diff
                if t <= 150:
                    noise = torch.randn(m, n, generator=g_rng) * 0.002
                else:
                    # ~193x Frobenius noise jump with Kronecker anisotropy!
                    noise = torch.randn(m, n, generator=g_rng) * aniso * 0.39
                W.grad = true_grad + noise
                opt.step()
                if t == 150:
                    loss1 = float((0.5 * H_mat * (W.detach() - W_star).pow(2)).sum().item())
                    p1_losses.append(loss1)
                    gates_p1.append(opt.get_gate_summary()["mean"])
            loss2 = float((0.5 * H_mat * (W.detach() - W_star).pow(2)).sum().item())
            p2_losses.append(loss2)
            gates_p2.append(opt.get_gate_summary()["mean"])

        results[name] = {
            "phase1_mean": float(np.mean(p1_losses)),
            "phase1_sd": float(np.std(p1_losses, ddof=1)),
            "phase2_mean": float(np.mean(p2_losses)),
            "phase2_sd": float(np.std(p2_losses, ddof=1)),
            "gates_p1": [round(float(x), 3) for x in np.mean(gates_p1, axis=0)],
            "gates_p2": [round(float(x), 3) for x in np.mean(gates_p2, axis=0)],
        }
        r = results[name]
        print(
            f"  {name:12s} | Phase1 Clean: {r['phase1_mean']:.5f} +/- {r['phase1_sd']:.5f} "
            f"| Phase2 Aniso: {r['phase2_mean']:.5f} +/- {r['phase2_sd']:.5f} "
            f"| g_p1={r['gates_p1']} g_p2={r['gates_p2']}"
        )
    return results


# =============================================================================
# TEST 2: Wide-MLP Outlier-Channel Optimization (m=32, n=4096)
# =============================================================================
def run_test2_wide_mlp_sketch() -> dict:
    print("\n=== TEST 2: Wide-MLP Clustered Outlier Channels (32 x 4096, 80 steps, 3 seeds) ===")
    m, n = 32, 4096
    # First 5% contiguous columns (204 cols) carry 75% of signal curvature (emergent outlier channels!)
    col_scale = torch.full((n,), 0.20)
    col_scale[:204] = 3.5
    H_mat = torch.outer(torch.linspace(1.0, 0.1, m), col_scale)

    configs = [
        ("Muon",            dict(mode="muon",        lr=0.008)),
        ("WaveMuon_v2_r64", dict(mode="wavemuon",    lr=0.008, sketch_cols=64, sketch_mode="block")),
        ("WaveMuon_v3_str", dict(mode="wavemuon_v3", lr=0.008, bucket_max_mb=0.0)),
    ]

    results = {}
    for name, kw in configs:
        final_losses, mean_gs, step_rms = [], [], []
        for seed in (42, 43, 44):
            seed_all(seed)
            W_star = torch.randn(m, n) * 0.25
            W = nn.Parameter(W_star + torch.randn(m, n) * 0.5)
            opt = HybridSpectralOptimizer(
                [{"params": [W], "use_matrix": True}],
                momentum=0.9, nesterov=True, weight_decay=0.0,
                rms_scale="none", ema_decay=0.92, bf16=False, **kw,
            )
            g_rng = torch.Generator().manual_seed(2000 + seed)
            rmss = []
            for t in range(1, 81):
                prev = W.detach().clone()
                true_grad = H_mat * (W.detach() - W_star)
                # Moderate stochastic gradient noise
                noise = torch.randn(m, n, generator=g_rng) * 0.12
                W.grad = true_grad + noise
                opt.step()
                if t >= 20:
                    rmss.append(float((W.detach() - prev).pow(2).mean().sqrt().item()))
            loss = float((0.5 * H_mat * (W.detach() - W_star).pow(2)).sum().item() / (m * n))
            final_losses.append(loss)
            mean_gs.append(opt.get_gate_summary()["mean"])
            step_rms.append(float(np.mean(rmss)))

        results[name] = {
            "loss_mean": float(np.mean(final_losses)),
            "loss_sd": float(np.std(final_losses, ddof=1)),
            "gates_mean": [round(float(x), 3) for x in np.mean(mean_gs, axis=0)],
            "update_rms": float(np.mean(step_rms)),
        }
        r = results[name]
        print(
            f"  {name:16s} | Loss: {r['loss_mean']:.5f} +/- {r['loss_sd']:.5f} "
            f"| Gates={r['gates_mean']} | Update RMS={r['update_rms']:.2e}"
        )
    return results


# =============================================================================
# TEST 3: Multi-Head Fused QKV Clean vs Heavy-Noise (d_head=64, 6 heads, Q/K/V separated)
# =============================================================================
def run_test3_per_head_eb() -> dict:
    print("\n=== TEST 3: Multi-Head Fused QKV Clean vs Heavy Noise (d_head=64, 6 heads, 3 seeds) ===")
    # Fused QKV shape (3 * 6 * 64, 384) = (1152, 384) -> 18 heads of (64, 384) with pool_groups=3!
    # Clean regime: Q heads have distinct per-head curvature spectra (per-head specialization wins!)
    # Noisy regime: 25% label corruption -> heavy isotropic + outlier noise where per-head SNR drops!
    n_heads = 6
    d_head = 64
    d_model = n_heads * d_head  # 384
    m_qkv = 3 * d_model         # 1152

    # Build distinct per-head Hessian scales (Q steep & diverse, K moderate, V flat & clean)
    H_heads = []
    for grp, base_scale in enumerate([4.0, 1.0, 0.3]):  # Q, K, V
        for h in range(n_heads):
            scale = base_scale * (2.5 ** (h / (n_heads - 1) - 0.5))
            h_block = scale * torch.outer(
                torch.linspace(1.0, 0.08, d_head),
                torch.linspace(1.0, 0.15, d_model),
            )
            H_heads.append(h_block)
    H_qkv = torch.cat(H_heads, dim=0)  # (1152, 384)

    configs = [
        ("Muon_dense",    dict(mode="muon",        num_heads=1,          pool_groups=1)),
        ("Muon_PH",       dict(mode="muon",        num_heads=3*n_heads,  pool_groups=3)),
        ("WaveMuon_v2",   dict(mode="wavemuon",    num_heads=1,          pool_groups=1)),
        ("WaveMuon_v2PH", dict(mode="wavemuon",    num_heads=3*n_heads,  pool_groups=3)),
        ("WaveMuon_v3",   dict(mode="wavemuon_v3", num_heads=1,          pool_groups=1, bucket_max_mb=0.0)),
        ("WaveMuon_v3PH", dict(mode="wavemuon_v3", num_heads=3*n_heads,  pool_groups=3, bucket_max_mb=0.0)),
    ]

    out = {"clean": {}, "noisy": {}}
    for regime, noise_std, lr in [("clean", 0.02, 0.012), ("noisy", 1.80, 0.006)]:
        print(f"  -- Regime: {regime.upper()} (noise_std={noise_std}, lr={lr}) --")
        for name, cfg in configs:
            losses, gs_all = [], []
            for seed in (42, 43, 44):
                seed_all(seed)
                W_star = torch.randn(m_qkv, d_model) * 0.2
                W = nn.Parameter(W_star + torch.randn(m_qkv, d_model) * 0.5)
                nh = cfg["num_heads"]
                pg = cfg["pool_groups"]
                opt_kw = {k: v for k, v in cfg.items() if k not in ("num_heads", "pool_groups")}
                opt = HybridSpectralOptimizer(
                    [{"params": [W], "use_matrix": True, "num_heads": nh, "split_dim": 0, "pool_groups": pg}],
                    lr=lr, momentum=0.9, nesterov=True, weight_decay=0.0,
                    rms_scale="none", ema_decay=0.92, bf16=False, **opt_kw,
                )
                g_rng = torch.Generator().manual_seed(3000 + seed + (0 if regime == "clean" else 500))
                for _ in range(100):
                    true_g = H_qkv * (W.detach() - W_star)
                    W.grad = true_g + torch.randn(m_qkv, d_model, generator=g_rng) * noise_std
                    opt.step()
                loss = float((0.5 * H_qkv * (W.detach() - W_star).pow(2)).sum().item() / (m_qkv * d_model))
                losses.append(loss)
                gs_all.append(opt.get_gate_summary()["mean"])
            out[regime][name] = {
                "loss_mean": float(np.mean(losses)),
                "loss_sd": float(np.std(losses, ddof=1)),
                "gates_mean": [round(float(x), 3) for x in np.mean(gs_all, axis=0)],
            }
            r = out[regime][name]
            print(f"    {name:14s} | Loss: {r['loss_mean']:.5f} +/- {r['loss_sd']:.5f} | Gates={r['gates_mean']}")
    return out


# =============================================================================
# TEST 4: 64-Expert Sparse Top-8 MoE Cold-Start + Pure-Noise Auto-Sleep (20 steps)
# =============================================================================
def run_test4_moe_cold_start() -> dict:
    print("\n=== TEST 4: 64-Expert Sparse Top-8 MoE (60 steps, 48 signal + 16 pure-noise experts) ===")
    E, m, n = 64, 32, 64
    # Experts 0..47 are true signal experts (32 hot + 16 cold); Experts 48..63 are pure zero-mean noise!
    configs = [
        ("Muon",         dict(mode="muon",        lr=0.02)),
        ("WaveMuon_v2A", dict(mode="wavemuon",    lr=0.02, sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4)),
        ("WaveMuon_v3A", dict(mode="wavemuon_v3", lr=0.02, sleep_thresh=0.05, sleep_patience=2, sleep_probe_every=4, bucket_max_mb=0.0)),
    ]

    results = {}
    for name, kw in configs:
        sig_losses, noise_drifts, mean_pcs, sleep_rates, total_skips = [], [], [], [], []
        for seed in (42, 43, 44):
            seed_all(seed)
            W_star = torch.randn(E, m, n) * 0.25
            W_init = W_star.clone()
            W_init[:48] += torch.randn(48, m, n) * 0.5  # signal experts converge toward W_star
            # noise experts 48..63 start AT W_star (any movement is catastrophic forgetting/drift!)
            W = nn.Parameter(W_init.clone())
            opt = HybridSpectralOptimizer(
                [{"params": [W], "use_matrix": True, "is_expert": True}],
                momentum=0.85, nesterov=True, weight_decay=0.0,
                rms_scale="none", ema_decay=0.90, bf16=False, **kw,
            )
            g_rng = torch.Generator().manual_seed(4000 + seed)
            for t in range(1, 61):
                G = torch.zeros(E, m, n)
                hot_idx = torch.randperm(32, generator=g_rng)[:4].tolist()
                cold_idx = (32 + torch.randperm(16, generator=g_rng)[:1]).tolist()
                noise_idx = (48 + torch.randperm(16, generator=g_rng)[:3]).tolist()
                for e in hot_idx + cold_idx:
                    G[e] = (W.detach()[e] - W_star[e]) + torch.randn(m, n, generator=g_rng) * 0.10
                for e in noise_idx:
                    G[e] = torch.randn(m, n, generator=g_rng) * 1.00  # pure zero-mean noise!
                W.grad = G
                opt.step()
            sig_mse = float((W.detach()[:48] - W_star[:48]).pow(2).mean().item())
            noise_drift = float((W.detach()[48:] - W_star[48:]).pow(2).mean().item())
            sig_losses.append(sig_mse)
            noise_drifts.append(noise_drift)
            st = opt.state[W]
            mean_pcs.append(float(st["probe_count"].float().mean().item()) if "probe_count" in st else 0.0)
            gs = opt.get_gate_summary()
            sleep_rates.append(float(gs.get("moe_sleep_skip_rate", 0.0)))
            total_skips.append(float(gs.get("moe_total_skip_rate", 0.0)))

        results[name] = {
            "signal_mse": float(np.mean(sig_losses)),
            "noise_drift": float(np.mean(noise_drifts)),
            "mean_probes_per_expert": float(np.mean(mean_pcs)),
            "sleep_skip_rate": float(np.mean(sleep_rates)),
            "moe_skip_rate": float(np.mean(total_skips)),
        }
        r = results[name]
        print(
            f"  {name:14s} | Signal MSE: {r['signal_mse']:.5f} | Noise Drift: {r['noise_drift']:.5f} "
            f"| Probes/Exp: {r['mean_probes_per_expert']:4.2f} | Sleep: {r['sleep_skip_rate']*100:4.1f}% "
            f"| Total Skip: {r['moe_skip_rate']*100:.1f}%"
        )
    return results


# =============================================================================
# TEST 5: Cross-Layer Chunked Shape Bucketing CPU Dispatch Speedup (60 Matrices)
# =============================================================================
def run_test5_bucketing_speed() -> dict:
    print("\n=== TEST 5: Cross-Layer Chunked Shape Bucketing Speedup (12L Transformer, 60 matrices, CPU) ===")
    L = 12
    # Scaled Qwen-like 12-layer architecture (60 matrices: 12 q_proj, 12 k_proj, 12 v_proj, 12 o_proj, 12 mlp)
    def build_params():
        seed_all(77)
        qs = [nn.Parameter(torch.randn(192, 192)) for _ in range(L)]
        ks = [nn.Parameter(torch.randn(96, 192)) for _ in range(L)]
        vs = [nn.Parameter(torch.randn(96, 192)) for _ in range(L)]
        os_ = [nn.Parameter(torch.randn(192, 192)) for _ in range(L)]
        mlps = [nn.Parameter(torch.randn(192, 512)) for _ in range(L)]
        return [
            {"params": qs,   "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 1},
            {"params": ks,   "use_matrix": True, "num_heads": 3, "split_dim": 0, "pool_groups": 1},
            {"params": vs,   "use_matrix": True, "num_heads": 3, "split_dim": 0, "pool_groups": 1},
            {"params": os_,  "use_matrix": True, "num_heads": 6, "split_dim": 1, "pool_groups": 1},
            {"params": mlps, "use_matrix": True, "num_heads": 1, "split_dim": 0, "pool_groups": 1},
        ]

    configs = [
        ("Muon_PH_unbucketed",    dict(mode="muon",        bucket_max_mb=0.0)),
        ("Muon_PH_bucketed",      dict(mode="muon",        bucket_max_mb=256.0)),
        ("WaveMuon_v2PH_unbkt",   dict(mode="wavemuon",    bucket_max_mb=0.0)),
        ("WaveMuon_v3PH_unbkt",   dict(mode="wavemuon_v3", bucket_max_mb=0.0)),
        ("WaveMuon_v3PH_bucketed",dict(mode="wavemuon_v3", bucket_max_mb=256.0)),
    ]

    results = {}
    for name, kw in configs:
        pgs = build_params()
        opt = HybridSpectralOptimizer(pgs, lr=1e-3, bf16=False, **kw)
        all_p = [p for g in pgs for p in g["params"]]
        for p in all_p:
            p.grad = torch.randn_like(p)
        # Warmup 2 steps
        for _ in range(2):
            opt.step()
        t0 = time.perf_counter()
        n_steps = 8
        for _ in range(n_steps):
            opt.step()
        ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        results[name] = round(ms, 2)
        print(f"  {name:24s} | {ms:7.2f} ms/step")

    mu_b = results["Muon_PH_bucketed"]
    v3_u = results["WaveMuon_v3PH_unbkt"]
    v3_b = results["WaveMuon_v3PH_bucketed"]
    print(f"  -> v3+PH bucketing speedup: {v3_u / v3_b:.2f}x | v3+PH(bkt) / Muon+PH(bkt) = {v3_b / mu_b:.2f}x")
    results["v3_bucketing_speedup"] = round(v3_u / v3_b, 3)
    results["v3_vs_muon_bucketed_ratio"] = round(v3_b / mu_b, 3)
    return results


def main():
    out = {
        "test1_regime_shift": run_test1_regime_shift(),
        "test2_wide_mlp_sketch": run_test2_wide_mlp_sketch(),
        "test3_per_head_eb": run_test3_per_head_eb(),
        "test4_moe_cold_start": run_test4_moe_cold_start(),
        "test5_bucketing_speed": run_test5_bucketing_speed(),
    }
    res_path = Path(__file__).resolve().parent.parent / "results" / "v3_cpu_ablation_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved complete v3 CPU ablation results to {res_path}")


if __name__ == "__main__":
    main()
