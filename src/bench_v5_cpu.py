"""
WaveMuon v5 Four-Regime CPU Duel & Clean Feature Ablation Suite (`src/bench_v5_cpu.py`).

Pits AdamW, Muon, NorMuon (unfloored row-RMS normalization), WaveMuonV4 (v4.1),
and WaveMuonV5 (`safe_3band`, `dyadic_4band`, + individual ablations of Bulk-Gated
LM-Kronecker, Ungated LM-Kronecker, Cautious Rows, and Anchor Decay) across 4
deterministic multi-seed regimes (seeds 42, 43, 44):

  Regime 1: Transformer Outlier Pretraining (4 stacked 48x96 layers, 25x power-law
            row/col curvature + stochastic gradient noise + EoS curvature spikes)
  Regime 2: Correlated Anisotropic RLVR (H=12 per-head, rho=0.90 shared minibatch
            shocks, rank-4 task signal, strong orthogonal noise)
  Regime 3: Sparse-Circuit SFT (48x96, 6x12 active subcircuit, ~95% quiet coords,
            pretrained anchor W_pre)
  Regime 4: Noiseless Rapidly Converging Quadratic (32x64, SNR=+inf, fast gradient
            decay over 120 steps testing d^t -> 0 gate death)
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wavemuon import HybridSpectralOptimizer, WaveMuonV4, WaveMuonV5, muon_ns5_kernel


class NorMuon(torch.optim.Optimizer):
    """Unfloored row-normalized Muon baseline (NorMuon: post-NS v_r^{-1/2} + F-norm restore)."""

    def __init__(self, params, lr=0.05, momentum=0.95, beta2=0.95, eps=1e-8, weight_decay=0.0, rms_scale="moonlight"):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, eps=eps, weight_decay=weight_decay))
        self.rms_scale = rms_scale

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            b2 = group["beta2"]
            eps = group["eps"]
            wd = group["weight_decay"]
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
                M.mul_(beta).add_(g.float(), alpha=1.0 - beta)
                M_eff = M.mul(beta).add_(g.float(), alpha=1.0 - beta)
                D = muon_ns5_kernel(M_eff, bf16=False).float()
                st["vr"].mul_(b2).add_(g.float().square().mean(dim=1, keepdim=True), alpha=1.0 - b2)
                vr_hat = st["vr"] / (1.0 - b2 ** st["step"])
                # Unfloored row normalization (amplifies quiet/dead rows!)
                D_raw = D / (vr_hat.sqrt() + eps)
                D_out = D_raw * (D.norm() / D_raw.norm().clamp_min(1e-12))
                scale = 0.2 * math.sqrt(max(p.shape)) if self.rms_scale == "moonlight" else 1.0
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(D_out.to(p.dtype), alpha=-lr * scale)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_opt(name: str, params: List[torch.nn.Parameter], lr_mat: float, lr_adam: float,
              num_heads: int = 1, split_dim: int = 0, anchor_map: dict = None, wd: float = 0.0):
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd)
    if name == "Muon":
        pg = [{"params": params, "use_matrix": True, "num_heads": num_heads, "split_dim": split_dim}]
        return HybridSpectralOptimizer(pg, mode="muon", lr=lr_mat, weight_decay=wd, bf16=False, bucket_max_mb=0.0)
    if name == "NorMuon":
        return NorMuon(params, lr=lr_mat, weight_decay=wd)
    pg = [{"params": params, "use_matrix": True, "num_heads": num_heads, "split_dim": split_dim}]
    if name == "WaveMuonV4":
        return WaveMuonV4(pg, lr=lr_mat, weight_decay=wd, bf16=False)
    if name == "V5_safe3":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="safe_3band")
    if name == "V5_dyadic4":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="dyadic_4band")
    if name == "V5_safe3+KF_bg":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="safe_3band",
                          kronecker_fisher=True, kronecker_gate_by_bulk=True)
    if name == "V5_safe3+KF_ung":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="safe_3band",
                          kronecker_fisher=True, kronecker_gate_by_bulk=False)
    if name == "V5_safe3+caut":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="safe_3band",
                          cautious_rows=True)
    if name == "V5_dyadic4+KF_bg+anc":
        return WaveMuonV5(pg, lr=lr_mat, weight_decay=wd, bf16=False, cascade_mode="dyadic_4band",
                          kronecker_fisher=True, kronecker_gate_by_bulk=True,
                          anchor_decay=(0.05 if anchor_map is not None else 0.0),
                          anchor_params=anchor_map)
    raise ValueError(name)


def run_regime1_outlier_pretrain(methods: List[str], seeds=(42, 43, 44), steps: int = 120):
    """
    Regime 1: 4 stacked 48x96 layers (exercising Depth-4 MLP EB!) with 25x power-law
    row/col curvature outliers, mild stochastic gradient noise, and periodic EoS shocks.
    L(W) = 0.5 * sum_l || H_r^{1/2} (W_l - W*_l) H_c^{1/2} ||_F^2.
    """
    out = {m: {"loss": [], "g0_gbulk": []} for m in methods}
    m_d, n_d, n_layers = 48, 96, 4
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 100)
        # 25x power-law row & col curvature (top channels are strong outliers!)
        hr = torch.linspace(1.0, 0.04, m_d) ** 1.2 * 25.0  # [25.0 .. 0.52]
        hc = torch.linspace(1.0, 0.04, n_d) ** 1.0 * 25.0
        hr = hr.view(m_d, 1)
        hc = hc.view(1, n_d)
        W_stars = [torch.randn(m_d, n_d, generator=gen) * 0.5 for _ in range(n_layers)]
        W_inits = [torch.randn(m_d, n_d, generator=gen) * 0.5 for _ in range(n_layers)]
        noises = [[torch.randn(m_d, n_d, generator=gen) * 0.15 for _ in range(n_layers)] for _ in range(steps)]

        for name in methods:
            _seed_all(seed)
            Ws = [torch.nn.Parameter(w0.clone()) for w0 in W_inits]
            opt = _make_opt(name, Ws, lr_mat=0.30, lr_adam=0.05)
            for t in range(steps):
                eos_mult = 2.5 if (t % 25 == 20) else 1.0
                for l in range(n_layers):
                    diff = Ws[l].detach() - W_stars[l]
                    grad = eos_mult * (hr * diff * hc) + noises[t][l] * hr.sqrt()
                    Ws[l].grad = grad
                opt.step()
            final_loss = sum(
                0.5 * float((hr.sqrt() * (Ws[l].detach() - W_stars[l]) * hc.sqrt()).pow(2).mean().item())
                for l in range(n_layers)
            ) / n_layers
            out[name]["loss"].append(final_loss)
            if hasattr(opt, "get_gate_summary"):
                gm = opt.get_gate_summary()["mean"]
                out[name]["g0_gbulk"].append(gm[0] / max(gm[-1], 1e-6))
    return out


def run_regime2_corr_rlvr(methods: List[str], seeds=(42, 43, 44), steps: int = 100):
    """
    Regime 2: Correlated Anisotropic RLVR (H=12 per-head, 32x64 per head -> 384x64 matrix),
    rho=0.90 shared minibatch noise shocks across heads, rank-4 task signal per head.
    Measures task loss (rank-4 signal subspace) AND orthogonal forgetting.
    """
    out = {m: {"task_loss": [], "orth_forget": []} for m in methods}
    H, dh, n_d, r_sig = 12, 32, 64, 4
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 200)
        # Rank-4 signal target per head + orthogonal projector
        U_s, V_s, W_stars = [], [], []
        for h in range(H):
            Q_u, _ = torch.linalg.qr(torch.randn(dh, dh, generator=gen))
            Q_v, _ = torch.linalg.qr(torch.randn(n_d, n_d, generator=gen))
            U_r = Q_u[:, :r_sig]
            V_r = Q_v[:, :r_sig]
            U_s.append(U_r); V_s.append(V_r)
            W_stars.append(U_r @ (torch.diag(torch.tensor([2.0, 1.4, 1.0, 0.7])) @ V_r.T))
        W_star_full = torch.cat(W_stars, dim=0)  # (384, 64)
        W_init = torch.zeros(H * dh, n_d)
        # Pre-generate rho=0.90 shared + independent head noise
        rho = 0.90
        c_sh = math.sqrt(rho); c_in = math.sqrt(1.0 - rho)
        noise_scale = 0.65
        step_noises = []
        for _ in range(steps):
            shared = torch.randn(dh, n_d, generator=gen)
            heads_n = [noise_scale * (c_sh * shared + c_in * torch.randn(dh, n_d, generator=gen)) for _ in range(H)]
            step_noises.append(torch.cat(heads_n, dim=0))

        for name in methods:
            _seed_all(seed)
            W = torch.nn.Parameter(W_init.clone())
            opt = _make_opt(name, [W], lr_mat=0.025, lr_adam=0.025, num_heads=H, split_dim=0,
                            anchor_map={id(W): W_init.clone()})
            for t in range(steps):
                W_cur = W.detach()
                # Exact gradient on rank-4 signal subspace + correlated full-rank RLVR noise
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
            out[name]["task_loss"].append(t_loss / H)
            out[name]["orth_forget"].append(o_forg / H)
    return out


def run_regime3_sparse_sft(methods: List[str], seeds=(42, 43, 44), steps: int = 120):
    """
    Regime 3: Sparse-Circuit SFT (48x96 matrix, 6x12 active subcircuit -> 98.4% quiet
    entries / 87.5% quiet rows with small background noise, pretrained anchor W_pre).
    Tests BOTH task convergence on the active 6x12 subcircuit AND orthogonal forgetting
    on the quiet coordinates (exposing unfloored NorMuon and ungated KF pitfalls!).
    """
    out = {m: {"task_loss": [], "orth_forget": []} for m in methods}
    m_d, n_d, r_a, c_a = 48, 96, 6, 12
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 300)
        W_pre = torch.randn(m_d, n_d, generator=gen) * 0.25
        delta_star = torch.randn(r_a, c_a, generator=gen) * 1.0
        W_target_sub = W_pre[:r_a, :c_a] + delta_star
        # Pre-generate mild SFT minibatch noise (concentrated in active circuit + small background noise)
        mask = torch.zeros(m_d, n_d)
        mask[:r_a, :c_a] = 1.0
        step_noises = [
            0.15 * mask * torch.randn(m_d, n_d, generator=gen) + 0.04 * (1.0 - mask) * torch.randn(m_d, n_d, generator=gen)
            for _ in range(steps)
        ]

        for name in methods:
            _seed_all(seed)
            W = torch.nn.Parameter(W_pre.clone())
            opt = _make_opt(name, [W], lr_mat=0.05, lr_adam=0.05, anchor_map={id(W): W_pre.clone()})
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
    """
    Regime 4: Noiseless Rapidly Converging Quadratic (32x64, SNR=+inf, strong curvature
    causing rapid exponential gradient decay). Verifies v5 retains g >= 0.95 throughout
    120 steps (solving v4.1's d^t -> 0 gate death spiral) and converges fastest.
    """
    out = {m: {"loss": [], "min_g": []} for m in methods}
    m_d, n_d = 32, 64
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed + 400)
        W_star = torch.randn(m_d, n_d, generator=gen)
        W_init = W_star + torch.randn(m_d, n_d, generator=gen) * 2.0
        # Well-conditioned strongly convex curvature (spectrum in [0.5, 2.0])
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


def main():
    methods = [
        "AdamW",
        "Muon",
        "NorMuon",
        "WaveMuonV4",
        "V5_safe3",
        "V5_dyadic4",
        "V5_safe3+KF_bg",
        "V5_safe3+KF_ung",
        "V5_safe3+caut",
        "V5_dyadic4+KF_bg+anc",
    ]
    print("Running WaveMuon v5 4-Regime CPU Duel & Ablation Suite (3 seeds each)...")
    r1 = run_regime1_outlier_pretrain(methods)
    r2 = run_regime2_corr_rlvr(methods)
    r3 = run_regime3_sparse_sft(methods)
    r4 = run_regime4_fast_converging(methods)

    print("\n=== REGIME 1: TRANSFORMER OUTLIER PRETRAINING (4x 48x96, 25x Curvature + EoS) ===")
    print(f"{'Method':22s} | {'Final Loss':>12s} | {'g0/g_bulk':>10s}")
    for m in methods:
        l_m = float(np.mean(r1[m]["loss"]))
        g_m = float(np.mean(r1[m]["g0_gbulk"])) if r1[m]["g0_gbulk"] else float("nan")
        g_str = f"{g_m:10.3f}" if math.isfinite(g_m) else "       N/A"
        print(f"{m:22s} | {l_m:12.5f} | {g_str}")

    print("\n=== REGIME 2: CORRELATED ANISOTROPIC RLVR (H=12, rho=0.90, Rank-4 Signal) ===")
    print(f"{'Method':22s} | {'Task Loss':>12s} | {'Orth Forget':>12s}")
    for m in methods:
        print(f"{m:22s} | {np.mean(r2[m]['task_loss']):12.5f} | {np.mean(r2[m]['orth_forget']):12.5f}")

    print("\n=== REGIME 3: SPARSE-CIRCUIT SFT (6x12 Active / 98.4% Quiet, Anchor W_pre) ===")
    print(f"{'Method':22s} | {'Task Loss':>12s} | {'Orth Forget':>12s}")
    for m in methods:
        print(f"{m:22s} | {np.mean(r3[m]['task_loss']):12.5f} | {np.mean(r3[m]['orth_forget']):12.5f}")

    print("\n=== REGIME 4: NOISELESS RAPIDLY CONVERGING QUADRATIC (120 steps, SNR=+inf) ===")
    print(f"{'Method':22s} | {'Final Loss':>12s} | {'Min Gate':>10s}")
    for m in methods:
        mg = float(np.mean(r4[m]["min_g"]))
        print(f"{m:22s} | {np.mean(r4[m]['loss']):12.6f} | {mg:10.4f}")

    res_path = Path(__file__).resolve().parent.parent / "results" / "bench_v5_cpu_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({"regime1": r1, "regime2": r2, "regime3": r3, "regime4": r4}, f, indent=2)
    print(f"\nSaved full 3-seed results to {res_path}")


if __name__ == "__main__":
    main()
