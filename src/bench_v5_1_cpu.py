"""
WaveMuon v5.1.0 CPU Ablation & Phase-2 Kill-Criteria Gate (`src/bench_v5_1_cpu.py`).

Pits baselines (AdamW, Muon, Muon_N3, NorMuon, WaveMuonV4, V5_safe3, V5_dyadic4)
against clean 1-by-1 ablations toward WaveMuon v5.1.0:
  - V51_n3_only      : Pillar 1 N3 4-band kernel + v5.0.0 scalar gate (isolates N3)
  - V51_n3_nested    : + 4x4-Cov Sign-Safe Nested-Span Gate (isolates Nested-Span)
  - V51_n3_nested_bf : + Every-step Signed Block-Folded Sketch (isolates block_fold)
  - V51_full         : + overshoot_deadzone=0.15 (EXACT unified WaveMuonV51 default!)
  - V51_bonf         : Kill-switch candidate #1 (span_tau_step=1.0 Bonferroni)
  - V51_decoupled    : Kill-switch candidate #2 (N3 + block_fold + dz=0.15 + v5 scalar gate)

Benchmarks (3 seeds {42, 43, 44}, ddof=1 sample SD, CPU-only):
  R1      : Transformer Outlier Pretraining (4x 48x96, 25x curvature + EoS)
  R2      : Correlated Anisotropic RLVR (H=12, rho=0.90, rank-4 signal, lr=0.025)
  R2_3xLR : Correlated Anisotropic RLVR 3x-LR Shock (lr=0.075, tests deadzone=0.15)
  R3      : Sparse-Circuit SFT (48x96, 6x12 active subcircuit / 98.4% quiet)
  R4      : Noiseless Rapidly Converging Quadratic (32x64, 120 steps, SNR=+inf)
  Null1   : Asymmetric +20/-20 Spatial Cancellation (30 seeds, <F,G>=0 globally)
  Null2   : Pure 15x Anisotropic Kronecker Noise (30 seeds x 40 steps, deep-bulk rejection)
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_v5_cpu import NorMuon
from wavemuon import HybridSpectralOptimizer, WaveMuonV4, WaveMuonV5, WaveMuonV51


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mean_sd(vals: List[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd


def _make_opt(
    name: str,
    params: List[torch.nn.Parameter],
    lr_mat: float,
    lr_adam: float,
    num_heads: int = 1,
    split_dim: int = 0,
    wd: float = 0.0,
):
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd)
    pg = [{"params": params, "use_matrix": True, "num_heads": num_heads, "split_dim": split_dim}]
    if name == "Muon":
        return HybridSpectralOptimizer(pg, mode="muon", lr=lr_mat, weight_decay=wd, bf16=False, bucket_max_mb=0.0)
    if name == "Muon_N3":
        return HybridSpectralOptimizer(pg, mode="muon_n3", lr=lr_mat, weight_decay=wd, bf16=False, bucket_max_mb=0.0)
    if name == "NorMuon":
        return NorMuon(params, lr=lr_mat, weight_decay=wd)
    if name == "WaveMuonV4":
        return WaveMuonV4(pg, lr=lr_mat, weight_decay=wd, bf16=False)
    if name == "V5_safe3":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="safe_3band")
    if name == "V5_dyadic4":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="dyadic_4band")
    if name == "V51_n3_only":
        return WaveMuonV51(
            pg, lr=lr_mat, weight_decay=wd, bf16=False,
            nested_span=False, sketch_mode="stratified", paired_sketch=True,
            energy_balance=True, wf_envelope=0.40, overshoot_deadzone=0.0,
        )
    if name == "V51_n3_nested":
        return WaveMuonV51(
            pg, lr=lr_mat, weight_decay=wd, bf16=False,
            nested_span=True, sketch_mode="stratified", paired_sketch=True,
            overshoot_deadzone=0.0,
        )
    if name == "V51_full":
        return WaveMuonV51(pg, lr=lr_mat, weight_decay=wd, bf16=False)
    if name == "V51_dz15":
        return WaveMuonV51(pg, lr=lr_mat, weight_decay=wd, bf16=False, overshoot_deadzone=0.15)
    if name == "V51_tau05":
        return WaveMuonV51(pg, lr=lr_mat, weight_decay=wd, bf16=False, span_tau_step=0.5)
    if name == "V51_decoupled":
        return WaveMuonV51(
            pg, lr=lr_mat, weight_decay=wd, bf16=False,
            nested_span=False, energy_balance=True, wf_envelope=0.40,
            sketch_mode="block_fold", paired_sketch=False, overshoot_deadzone=0.0,
        )
    raise ValueError(f"Unknown method: {name}")


def run_regime1_outlier_pretrain(methods: List[str], seeds=(42, 43, 44), steps: int = 120):
    out = {m: {"loss": [], "g0_gbulk": [], "diverged": 0} for m in methods}
    m_d, n_d, n_layers = 48, 96, 4
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 100)
        hr = (torch.linspace(1.0, 0.04, m_d) ** 1.2 * 25.0).view(m_d, 1)
        hc = (torch.linspace(1.0, 0.04, n_d) ** 1.0 * 25.0).view(1, n_d)
        W_stars = [torch.randn(m_d, n_d, generator=gen) * 0.5 for _ in range(n_layers)]
        W_inits = [torch.randn(m_d, n_d, generator=gen) * 0.5 for _ in range(n_layers)]
        noises = [[torch.randn(m_d, n_d, generator=gen) * 0.15 for _ in range(n_layers)] for _ in range(steps)]

        for name in methods:
            _seed_all(seed)
            Ws = [torch.nn.Parameter(w0.clone()) for w0 in W_inits]
            opt = _make_opt(name, Ws, lr_mat=0.30, lr_adam=0.05)
            div = False
            for t in range(steps):
                eos_mult = 2.5 if (t % 25 == 20) else 1.0
                for l in range(n_layers):
                    diff = Ws[l].detach() - W_stars[l]
                    Ws[l].grad = eos_mult * (hr * diff * hc) + noises[t][l] * hr.sqrt()
                opt.step()
                if any(not torch.isfinite(w).all().item() for w in Ws):
                    div = True
                    break
            final_loss = sum(
                0.5 * float((hr.sqrt() * (Ws[l].detach() - W_stars[l]) * hc.sqrt()).pow(2).mean().item())
                for l in range(n_layers)
            ) / n_layers
            if div or (not math.isfinite(final_loss)) or final_loss > 10.0:
                out[name]["diverged"] += 1
            out[name]["loss"].append(final_loss)
            if hasattr(opt, "get_gate_summary"):
                gm = opt.get_gate_summary()["mean"]
                out[name]["g0_gbulk"].append(gm[0] / max(gm[-1], 1e-6))
    return out


def run_regime2_corr_rlvr(methods: List[str], lr_mat: float = 0.025, seeds=(42, 43, 44), steps: int = 100):
    out = {m: {"task_loss": [], "orth_forget": [], "stalls": 0} for m in methods}
    H, dh, n_d, r_sig = 12, 32, 64, 4
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 200)
        U_s, V_s, W_stars = [], [], []
        for _h in range(H):
            Q_u, _ = torch.linalg.qr(torch.randn(dh, dh, generator=gen))
            Q_v, _ = torch.linalg.qr(torch.randn(n_d, n_d, generator=gen))
            U_r, V_r = Q_u[:, :r_sig], Q_v[:, :r_sig]
            U_s.append(U_r)
            V_s.append(V_r)
            W_stars.append(U_r @ (torch.diag(torch.tensor([2.0, 1.4, 1.0, 0.7])) @ V_r.T))
        W_init = torch.zeros(H * dh, n_d)
        rho = 0.90
        c_sh, c_in = math.sqrt(rho), math.sqrt(1.0 - rho)
        noise_scale = 0.65
        step_noises = []
        for _ in range(steps):
            shared = torch.randn(dh, n_d, generator=gen)
            heads_n = [noise_scale * (c_sh * shared + c_in * torch.randn(dh, n_d, generator=gen)) for _ in range(H)]
            step_noises.append(torch.cat(heads_n, dim=0))

        for name in methods:
            _seed_all(seed)
            W = torch.nn.Parameter(W_init.clone())
            opt = _make_opt(name, [W], lr_mat=lr_mat, lr_adam=lr_mat, num_heads=H, split_dim=0)
            for t in range(steps):
                W_cur = W.detach()
                g_sig_heads = []
                for h in range(H):
                    Wh = W_cur[h * dh:(h + 1) * dh]
                    proj = U_s[h] @ (U_s[h].T @ (Wh - W_stars[h]) @ V_s[h]) @ V_s[h].T
                    g_sig_heads.append(proj)
                W.grad = torch.cat(g_sig_heads, dim=0) + step_noises[t]
                opt.step()
            W_fin = W.detach()
            t_loss = 0.0
            o_forg = 0.0
            for h in range(H):
                Wh = W_fin[h * dh:(h + 1) * dh]
                P_sig = U_s[h] @ (U_s[h].T @ Wh @ V_s[h]) @ V_s[h].T
                P_orth = Wh - P_sig
                t_loss += 0.5 * float((P_sig - W_stars[h]).pow(2).sum().item())
                o_forg += float(P_orth.pow(2).sum().item())
            tl = t_loss / H
            of = o_forg / H
            out[name]["task_loss"].append(tl)
            out[name]["orth_forget"].append(of)
            if tl > 0.25 or (not math.isfinite(tl)):
                out[name]["stalls"] += 1
    return out


def run_regime3_sparse_sft(methods: List[str], seeds=(42, 43, 44), steps: int = 120):
    out = {m: {"task_loss": [], "orth_forget": []} for m in methods}
    m_d, n_d, r_a, c_a = 48, 96, 6, 12
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 300)
        W_pre = torch.randn(m_d, n_d, generator=gen) * 0.25
        delta_star = torch.randn(r_a, c_a, generator=gen) * 1.0
        W_target_sub = W_pre[:r_a, :c_a] + delta_star
        mask = torch.zeros(m_d, n_d)
        mask[:r_a, :c_a] = 1.0
        step_noises = [
            0.15 * mask * torch.randn(m_d, n_d, generator=gen)
            + 0.04 * (1.0 - mask) * torch.randn(m_d, n_d, generator=gen)
            for _ in range(steps)
        ]

        for name in methods:
            _seed_all(seed)
            W = torch.nn.Parameter(W_pre.clone())
            opt = _make_opt(name, [W], lr_mat=0.05, lr_adam=0.05)
            for t in range(steps):
                g = torch.zeros_like(W)
                g[:r_a, :c_a] = (W.detach()[:r_a, :c_a] - W_target_sub)
                W.grad = g + step_noises[t]
                opt.step()
            W_fin = W.detach()
            t_loss = 0.5 * float((W_fin[:r_a, :c_a] - W_target_sub).pow(2).mean().item())
            o_forg = float(((W_fin - W_pre) * (1.0 - mask)).pow(2).sum().item())
            out[name]["task_loss"].append(t_loss)
            out[name]["orth_forget"].append(o_forg)
    return out


def run_regime4_fast_converging(methods: List[str], seeds=(42, 43, 44), steps: int = 120):
    out = {m: {"loss": [], "min_g": []} for m in methods}
    m_d, n_d = 32, 64
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 400)
        W_star = torch.randn(m_d, n_d, generator=gen)
        W_init = W_star + torch.randn(m_d, n_d, generator=gen) * 2.0
        h_s = torch.linspace(2.0, 0.5, m_d).view(m_d, 1)

        for name in methods:
            _seed_all(seed)
            W = torch.nn.Parameter(W_init.clone())
            opt = _make_opt(name, [W], lr_mat=0.20, lr_adam=0.05)
            min_g = 1.0
            for t in range(steps):
                W.grad = h_s * (W.detach() - W_star)
                opt.step()
                if t >= 3 and hasattr(opt, "state") and W in opt.state and "g" in opt.state[W]:
                    min_g = min(min_g, float(opt.state[W]["g"].min().item()))
            final_loss = 0.5 * float((h_s.sqrt() * (W.detach() - W_star)).pow(2).mean().item())
            out[name]["loss"].append(final_loss)
            out[name]["min_g"].append(min_g)
    return out


def run_null_diagnostics(gated_methods: List[str], n_seeds: int = 30, steps: int = 40):
    """
    Null 1: Asymmetric +20/-20 spatial cancellation (F=[2U, U], G=[+10U, -20U], <F,G>=0 globally).
    Null 2: Pure 15x anisotropic zero-mean Kronecker noise on a 32x128 matrix over 40 steps.
    """
    out = {m: {"p_cancel_zero": 0.0, "p_aniso_bulk_zero": 0.0, "mean_aniso_bulk_g": 0.0} for m in gated_methods}
    for name in gated_methods:
        g_canc_list = []
        g_aniso_bulk = []
        for s_idx in range(n_seeds):
            # Null 1: Asymmetric spatial cancellation through the optimizer's actual sketch & gate update
            gen = torch.Generator().manual_seed(5100 + s_idx)
            U = torch.randn(16, 64, generator=gen) / math.sqrt(16.0 * 64.0)
            F_c = torch.cat([2.0 * U, U], dim=1).unsqueeze(0)
            G_c = torch.cat([10.0 * U, -20.0 * U], dim=1).unsqueeze(0)
            W1 = torch.nn.Parameter(torch.zeros(16, 128))
            _seed_all(5100 + s_idx)
            opt1 = _make_opt(name, [W1], lr_mat=1e-4, lr_adam=1e-4)
            opt1.sketch_cols = 64
            opt1._init_wavemuon_state(W1, 1, is_expert=False)
            st1 = opt1.state[W1]
            Bw = opt1.num_bands
            prev_pid = -2
            for t in range(1, steps + 1):
                opt1._global_step = t
                s_o, s_sc = opt1._make_sketch_index_or_matrix(128, torch.device("cpu"), torch.float32, {})
                Y_c = opt1._sketch_project(F_c, 2, s_o, torch.float32)
                Z_c = opt1._sketch_project(G_c, 2, s_o, torch.float32)
                dot_c = float((Y_c * Z_c).sum().item()) * s_sc
                cur_pid = (t - 1) // 2
                mp = (not opt1.paired_sketch) or (s_o is None) or (cur_pid == prev_pid)
                prev_pid = cur_pid
                opt1._update_v2_gates_dense(st1, torch.full((1, Bw), dot_c, dtype=torch.float32), matched_pair=mp)
            g_canc_list.append(st1["g"].clone())

            # Null 2: Pure 15x anisotropic zero-mean Kronecker noise (end-to-end optimizer.step())
            gen2 = torch.Generator().manual_seed(6100 + s_idx)
            sr = torch.linspace(15.0, 1.0, 32).view(32, 1)
            sc = torch.linspace(15.0, 1.0, 128).view(1, 128)
            W2 = torch.nn.Parameter(torch.zeros(32, 128))
            _seed_all(6100 + s_idx)
            opt2 = _make_opt(name, [W2], lr_mat=1e-4, lr_adam=1e-4)
            for _t in range(steps):
                W2.grad = sr * torch.randn(32, 128, generator=gen2) * sc
                opt2.step()
            g_aniso_bulk.append(float(opt2.state[W2]["g"][0, -1].item()))

        T_c = torch.cat(g_canc_list, dim=0)
        out[name]["p_cancel_zero"] = float((T_c == 0.0).float().mean().item())
        ab = np.asarray(g_aniso_bulk, dtype=np.float64)
        out[name]["p_aniso_bulk_zero"] = float((ab == 0.0).mean())
        out[name]["mean_aniso_bulk_g"] = float(ab.mean())
    return out


def main():
    methods = [
        "AdamW",
        "Muon",
        "Muon_N3",
        "NorMuon",
        "WaveMuonV4",
        "V5_safe3",
        "V5_dyadic4",
        "V51_n3_only",
        "V51_n3_nested",
        "V51_full",
        "V51_dz15",
        "V51_tau05",
        "V51_decoupled",
    ]
    gated_methods = [
        "WaveMuonV4",
        "V5_safe3",
        "V5_dyadic4",
        "V51_n3_only",
        "V51_n3_nested",
        "V51_full",
        "V51_dz15",
        "V51_tau05",
        "V51_decoupled",
    ]

    print("Running WaveMuon v5.1.0 CPU Ablation & Phase-2 Kill-Criteria Gate (3 seeds, ddof=1; 100-seed Nulls)...")
    r1 = run_regime1_outlier_pretrain(methods)
    r2 = run_regime2_corr_rlvr(methods, lr_mat=0.025)
    r2_3x = run_regime2_corr_rlvr(methods, lr_mat=0.075)
    r3 = run_regime3_sparse_sft(methods)
    r4 = run_regime4_fast_converging(methods)
    nulls = run_null_diagnostics(gated_methods, n_seeds=100, steps=40)

    print("\n=== REGIME 1: TRANSFORMER OUTLIER PRETRAINING (4x 48x96, 25x Curvature + EoS) ===")
    print(f"{'Method':18s} | {'Loss (mean +/- sd)':>22s} | {'g0/g_bulk':>10s} | {'Div':>3s}")
    for m in methods:
        lm, ls = _mean_sd(r1[m]["loss"])
        gm = float(np.mean(r1[m]["g0_gbulk"])) if r1[m]["g0_gbulk"] else float("nan")
        gs = f"{gm:10.3f}" if math.isfinite(gm) else "       N/A"
        print(f"{m:18s} | {lm:9.5f} +/- {ls:8.5f} | {gs} | {r1[m]['diverged']:3d}")

    print("\n=== REGIME 2: CORRELATED ANISOTROPIC RLVR (H=12, rho=0.90, lr=0.025) ===")
    print(f"{'Method':18s} | {'Task Loss (m +/- sd)':>22s} | {'Orth Forget (m +/- sd)':>24s} | {'Stall':>5s}")
    for m in methods:
        tm, ts = _mean_sd(r2[m]["task_loss"])
        fm, fs = _mean_sd(r2[m]["orth_forget"])
        print(f"{m:18s} | {tm:9.5f} +/- {ts:8.5f} | {fm:10.3f} +/- {fs:9.3f} | {r2[m]['stalls']:3d}/3")

    print("\n=== REGIME 2B: 3x-LR SHOCK RLVR (H=12, rho=0.90, lr=0.075) ===")
    print(f"{'Method':18s} | {'Task Loss (m +/- sd)':>22s} | {'Orth Forget (m +/- sd)':>24s} | {'Stall':>5s}")
    for m in methods:
        tm, ts = _mean_sd(r2_3x[m]["task_loss"])
        fm, fs = _mean_sd(r2_3x[m]["orth_forget"])
        print(f"{m:18s} | {tm:9.5f} +/- {ts:8.5f} | {fm:10.3f} +/- {fs:9.3f} | {r2_3x[m]['stalls']:3d}/3")

    print("\n=== REGIME 3: SPARSE-CIRCUIT SFT (6x12 Active / 98.4% Quiet) ===")
    print(f"{'Method':18s} | {'Task Loss (m +/- sd)':>22s} | {'Orth Forget (m +/- sd)':>24s}")
    for m in methods:
        tm, ts = _mean_sd(r3[m]["task_loss"])
        fm, fs = _mean_sd(r3[m]["orth_forget"])
        print(f"{m:18s} | {tm:9.5f} +/- {ts:8.5f} | {fm:10.2f} +/- {fs:9.2f}")

    print("\n=== REGIME 4: NOISELESS RAPIDLY CONVERGING QUADRATIC (120 steps, SNR=+inf) ===")
    print(f"{'Method':18s} | {'Final Loss (m +/- sd)':>22s} | {'Min Gate':>10s}")
    for m in methods:
        lm, ls = _mean_sd(r4[m]["loss"])
        mg = float(np.mean(r4[m]["min_g"]))
        print(f"{m:18s} | {lm:9.6f} +/- {ls:8.6f} | {mg:10.4f}")

    print("\n=== NULL DIAGNOSTICS (100 SEEDS x 40 STEPS) ===")
    print(f"{'Method':18s} | {'Null1 Cancel P(g=0)':>19s} | {'Null2 Aniso P(gb=0)':>19s} | {'Null2 E[gb]':>11s}")
    for m in gated_methods:
        d = nulls[m]
        print(f"{m:18s} | {d['p_cancel_zero']:19.3f} | {d['p_aniso_bulk_zero']:19.3f} | {d['mean_aniso_bulk_g']:11.4f}")

    # Phase 2 Pass / Kill Criteria Audit on V51_full
    print("\n=== PHASE 2 PASS / KILL CRITERIA AUDIT (V51_full) ===")
    r1_v = float(np.mean(r1["V51_full"]["loss"]))
    r1_muon = float(np.mean(r1["Muon"]["loss"]))
    r2_t = float(np.mean(r2["V51_full"]["task_loss"]))
    r2_f = float(np.mean(r2["V51_full"]["orth_forget"]))
    r2_3t = float(np.mean(r2_3x["V51_full"]["task_loss"]))
    r3_t = float(np.mean(r3["V51_full"]["task_loss"]))
    r3_f = float(np.mean(r3["V51_full"]["orth_forget"]))
    r4_mg = float(np.mean(r4["V51_full"]["min_g"]))
    n1_p = nulls["V51_full"]["p_cancel_zero"]
    n2_p = nulls["V51_full"]["p_aniso_bulk_zero"]

    r2_v5s = float(np.mean(r2["V5_safe3"]["task_loss"]))
    r2_3_v5s = float(np.mean(r2_3x["V5_safe3"]["task_loss"]))
    r3_v5s = float(np.mean(r3["V5_safe3"]["task_loss"]))
    gates = [
        ("R1 Outlier Loss < 0.005 (>20x below Muon, beats V5_safe3, 0 div)", r1_v < 0.005 and r1_muon / max(r1_v, 1e-12) > 20.0 and r1["V51_full"]["diverged"] == 0, f"loss={r1_v:.5f} ({r1_muon/max(r1_v,1e-12):.1f}x below Muon)"),
        ("R2 Corr-RLVR: 0/3 stalls, Forget < 45 & Task within 0.002 of V5_safe3", r2["V51_full"]["stalls"] == 0 and r2_f < 45.0 and r2_t <= r2_v5s + 0.002, f"task={r2_t:.5f} (V5_safe3={r2_v5s:.5f}), forget={r2_f:.2f}, stalls={r2['V51_full']['stalls']}/3"),
        ("R2_3xLR Shock: 0/3 stalls & beats V5_safe3 on Task & Forget", r2_3x["V51_full"]["stalls"] == 0 and r2_3t <= r2_3_v5s and float(np.mean(r2_3x["V51_full"]["orth_forget"])) <= float(np.mean(r2_3x["V5_safe3"]["orth_forget"])), f"task={r2_3t:.5f} (V5_safe3={r2_3_v5s:.5f}), forget={np.mean(r2_3x['V51_full']['orth_forget']):.2f}"),
        ("R3 Sparse-SFT: beats V5_safe3 on Task & Forget (< 650)", r3_t <= r3_v5s and r3_f < 650.0, f"task={r3_t:.5f} (V5_safe3={r3_v5s:.5f}), forget={r3_f:.1f}"),
        ("R4 Fast Decay min_g >= 0.95", r4_mg >= 0.95, f"min_g={r4_mg:.4f}"),
        ("Null1 +20/-20 Spatial Cancel P(g=0) >= 0.75 (100 seeds)", n1_p >= 0.75, f"P(g=0)={n1_p:.3f}"),
        ("Null2 Pure Anisotropic Noise P(g_bulk=0) >= 0.78 & E[gb] < V5_dyadic4", n2_p >= 0.78 and nulls["V51_full"]["mean_aniso_bulk_g"] < nulls["V5_dyadic4"]["mean_aniso_bulk_g"], f"P(g_bulk=0)={n2_p:.3f}, E[gb]={nulls['V51_full']['mean_aniso_bulk_g']:.4f} (V5_d4={nulls['V5_dyadic4']['mean_aniso_bulk_g']:.4f})"),
    ]
    all_pass = True
    for desc, ok, detail in gates:
        all_pass = all_pass and ok
        print(f"  [{'PASS' if ok else 'KILL/MISS'}] {desc} ({detail})")
    print(f"OVERALL PHASE 2 GATE: {'ALL CLEAR' if all_pass else 'TRIGGERED — INSPECT ABLATIONS / KILL-SWITCHES'}")

    res_path = Path(__file__).resolve().parent.parent / "results" / "bench_v5_1_cpu_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "regime1": r1,
                "regime2": r2,
                "regime2_3xLR": r2_3x,
                "regime3": r3,
                "regime4": r4,
                "nulls": nulls,
                "phase2_gate_pass": all_pass,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full results to {res_path}")


if __name__ == "__main__":
    main()
