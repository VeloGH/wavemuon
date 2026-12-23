"""
WaveMuon v4 Phase 1 Diagnostic CPU Stress-Test Suite (Zero-GPU).
Directly attacks all 5 v3 bottlenecks identified from A100 telemetry:
  T1: Clean Pretraining Mode-Count Bias + EoS Curvature (curing v3's g_0 inversion)
  T2: Extreme 3x Aggressive LR Shock (High-Pass Warm-Start + Lag-1 Overshoot Brake)
  T3: Correlated-Batch Multi-Head RLVR + Per-Head Polar Rank Inflation (Corr-EB + PH Cap)
  T4: Localized Rank-1 Wide-MLP Spike (Signed Block-Folded vs Stratified vs Block Sketch)
  T5: Active 2D Expert Bucketing + Zero-Sync 3D MoE Speedup + Blockwise int8 Momentum Parity
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from typing import Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wavemuon import WaveMuon, WaveMuonV3, WaveMuonV4


def mean_sd(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "sd": round(sd, 6)}


def make_opt(name: str, params, lr: float, **extra):
    if name == "muon":
        return WaveMuon(params, mode="muon", lr=lr, weight_decay=0.0, bf16=False, **extra)
    elif name == "v2":
        return WaveMuon(params, mode="wavemuon", lr=lr, weight_decay=0.0, bf16=False, **extra)
    elif name == "v3":
        return WaveMuonV3(params, lr=lr, weight_decay=0.0, bf16=False, **extra)
    elif name == "v4":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, **extra)
    elif name == "v4_no_ws":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, hp_warm_start=False, **extra)
    elif name == "v4_no_brake":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, overshoot_brake=False, **extra)
    elif name == "v4_no_phcap":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, ph_rms_cap=False, **extra)
    elif name == "v4_no_correb":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, corr_exact_eb=False, **extra)
    elif name == "v4_int8":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, mom_int8=True, **extra)
    elif name == "v4_fold":
        return WaveMuonV4(params, lr=lr, weight_decay=0.0, bf16=False, sketch_mode="block_fold", **extra)
    else:
        raise ValueError(name)


def run_t1_clean_eos(seeds=(0, 1, 2), steps=120) -> dict:
    """T1: Clean Pretraining Mode-Count Bias + EoS Curvature (64x128)."""
    m, n = 64, 128
    lr = 0.008
    methods = ["muon", "v2", "v3", "v4"]
    out: Dict[str, dict] = {}
    for meth in methods:
        final_losses, spike_losses, bulk_losses = [], [], []
        g0_means, g2_means, g_ratios = [], [], []
        for seed in seeds:
            torch.manual_seed(100 + seed)
            random.seed(100 + seed)
            U, _ = torch.linalg.qr(torch.randn(m, m))
            V, _ = torch.linalg.qr(torch.randn(n, m))
            # 3 steep EoS spike modes + 61 moderate bulk modes
            curv = torch.ones(m)
            curv[0], curv[1], curv[2] = 28.0, 18.0, 12.0
            W_star = (U * torch.linspace(1.5, 0.4, m).unsqueeze(0)) @ V.T
            W = torch.nn.Parameter(torch.zeros(m, n))
            opt = make_opt(meth, [{"params": [W], "use_matrix": True}], lr=lr)

            g_hist = []
            for t in range(steps):
                diff = W.detach() - W_star
                # Exact quadratic gradient in SVD basis: U diag(curv) U^T (W - W*)
                G_true = U @ (curv.unsqueeze(1) * (U.T @ diff))
                noise = 0.08 * torch.randn(m, n)
                W.grad = G_true + noise
                opt.step()
                if t >= 20 and meth != "muon":
                    g_hist.append(opt.state[W]["g"][0].tolist())

            diff = W.detach() - W_star
            proj = U.T @ diff
            tot_loss = 0.5 * float((curv.unsqueeze(1) * (proj ** 2)).sum().item())
            sp_loss = 0.5 * float((curv[:3].unsqueeze(1) * (proj[:3] ** 2)).sum().item())
            bk_loss = 0.5 * float((curv[3:].unsqueeze(1) * (proj[3:] ** 2)).sum().item())
            final_losses.append(tot_loss)
            spike_losses.append(sp_loss)
            bulk_losses.append(bk_loss)
            if g_hist:
                g0_m = statistics.mean(x[0] for x in g_hist)
                g2_m = statistics.mean(x[2] for x in g_hist)
                g0_means.append(g0_m)
                g2_means.append(g2_m)
                g_ratios.append(g0_m / max(g2_m, 1e-6))

        out[meth] = {
            "total_loss": mean_sd(final_losses),
            "spike_loss": mean_sd(spike_losses),
            "bulk_loss": mean_sd(bulk_losses),
            "g0_mean": mean_sd(g0_means) if g0_means else None,
            "g2_mean": mean_sd(g2_means) if g2_means else None,
            "g0_over_g2": mean_sd(g_ratios) if g_ratios else None,
        }
    return out


def run_t2_aggressive_lr(seeds=(0, 1, 2), steps=60) -> dict:
    """T2: Extreme 3x Aggressive LR Shock on RLVR-style rank-4 signal + bulk noise."""
    m, n = 64, 128
    lr = 0.045  # 3x aggressive LR!
    methods = ["muon", "v3", "v4_no_ws", "v4_no_brake", "v4"]
    out: Dict[str, dict] = {}
    for meth in methods:
        final_losses, step3_drifts, bulk_drifts = [], [], []
        for seed in seeds:
            torch.manual_seed(200 + seed)
            random.seed(200 + seed)
            U, _ = torch.linalg.qr(torch.randn(m, m))
            V, _ = torch.linalg.qr(torch.randn(n, m))
            # Rank-4 steep RLVR task subspace (curv=25) + 60 zero-signal noisy bulk modes (forgetting!)
            curv_sig = torch.tensor([30.0, 24.0, 18.0, 14.0])
            W_star = (U[:, :4] * torch.tensor([0.6, 0.5, 0.4, 0.3]).unsqueeze(0)) @ V[:, :4].T
            W = torch.nn.Parameter(torch.zeros(m, n))
            opt = make_opt(meth, [{"params": [W], "use_matrix": True}], lr=lr)

            s3_d = 0.0
            for t in range(steps):
                diff = W.detach() - W_star
                proj4 = U[:, :4].T @ diff
                G_sig = U[:, :4] @ (curv_sig.unsqueeze(1) * proj4)
                # Heavy isotropic RLVR rollout noise across all 64x128 modes
                G_noise = 0.65 * torch.randn(m, n)
                W.grad = G_sig + G_noise
                opt.step()
                if t == 2:
                    # Step-3 drift from reference W_0=0 (KL/policy-collapse proxy!)
                    s3_d = float(W.detach().norm().item())

            diff = W.detach() - W_star
            proj_all = U.T @ diff
            sig_l = 0.5 * float((curv_sig.unsqueeze(1) * (proj_all[:4] ** 2)).sum().item())
            # Forgetting = drift in orthogonal bulk subspace (where W_star = 0)
            bulk_d = float(proj_all[4:].norm().item())
            final_losses.append(sig_l + 0.5 * (bulk_d ** 2))
            step3_drifts.append(s3_d)
            bulk_drifts.append(bulk_d)

        out[meth] = {
            "combined_risk": mean_sd(final_losses),
            "step3_drift_norm": mean_sd(step3_drifts),
            "final_bulk_drift": mean_sd(bulk_drifts),
        }
    return out


def run_t3_correlated_perhead_rlvr(seeds=(0, 1, 2), steps=60) -> dict:
    """T3: Correlated-Batch Multi-Head RLVR (H=12, rho=0.90 shared shocks + rank-1 PH inflation)."""
    H = 12
    d_head = 32
    M = H * d_head  # 384
    N = 384
    lr = 0.008
    methods = ["muon", "v3", "v4_no_phcap", "v4_no_correb", "v4"]
    out: Dict[str, dict] = {}
    for meth in methods:
        early_op_maxes, final_risks, bulk_drifts = [], [], []
        for seed in seeds:
            torch.manual_seed(300 + seed)
            random.seed(300 + seed)
            # True coherent rank-1 RLVR target across attention heads + head-specific scaling
            u_true = torch.randn(M, 1); u_true /= u_true.norm()
            v_true = torch.randn(1, N); v_true /= v_true.norm()
            W_star = 0.4 * (u_true @ v_true)
            W = torch.nn.Parameter(torch.zeros(M, N))
            opt = make_opt(
                meth,
                [{"params": [W], "use_matrix": True, "num_heads": H, "split_dim": 0, "pool_groups": 1}],
                lr=lr,
            )

            max_step_op = 0.0
            for t in range(steps):
                W_prev = W.detach().clone()
                diff = W.detach() - W_star
                # Rank-1 signal gradient along (u_true, v_true)
                coeff = float((u_true.T @ diff @ v_true.T).item())
                G_sig = 12.0 * coeff * (u_true @ v_true)
                # Highly correlated shared minibatch shock (rho ~ 0.90 across all H heads!)
                # Same random direction across all heads (simulating shared prompt/GRPO advantage spike)
                shared_v = torch.randn(1, N) / math.sqrt(N)
                shared_u_h = torch.randn(d_head, 1) / math.sqrt(d_head)
                shared_shock = 3.5 * shared_u_h.repeat(H, 1) @ shared_v
                indep_noise = 0.15 * torch.randn(M, N)
                W.grad = G_sig + shared_shock + indep_noise
                opt.step()
                if t < 5:
                    step_d = W.detach() - W_prev
                    step_op = float(torch.linalg.matrix_norm(step_d, ord=2).item())
                    max_step_op = max(max_step_op, step_op)

            diff = W.detach() - W_star
            sig_err = float((u_true.T @ diff @ v_true.T).item()) ** 2
            # Orthogonal bulk drift = ||W - <W, u v^T> u v^T||_F
            w_proj = float((u_true.T @ W.detach() @ v_true.T).item()) * (u_true @ v_true)
            bulk_d = float((W.detach() - w_proj).norm().item())
            early_op_maxes.append(max_step_op)
            bulk_drifts.append(bulk_d)
            final_risks.append(6.0 * sig_err + 0.5 * (bulk_d ** 2))

        out[meth] = {
            "early_max_step_op": mean_sd(early_op_maxes),
            "final_bulk_drift": mean_sd(bulk_drifts),
            "combined_risk": mean_sd(final_risks),
        }
    return out


def run_t4_localized_wide_mlp(seeds=(0, 1, 2), steps=80) -> dict:
    """T4: Localized Rank-1 Wide-MLP Spike (64 x 2048, signal on 16 neurons inside 1 tile)."""
    m, n = 64, 2048
    lr = 0.005
    # Compare v2 (block), v3 (stratified), v4 (default stratified), v4_fold (opt-in block_fold)
    methods = ["v2", "v3", "v4", "v4_fold"]
    out: Dict[str, dict] = {}
    for meth in methods:
        g0_means, g0_stds, final_sig_errs, bulk_drifts = [], [], [], []
        for seed in seeds:
            torch.manual_seed(400 + seed)
            random.seed(400 + seed)
            u_s = torch.randn(m, 1); u_s /= u_s.norm()
            v_s = torch.zeros(1, n)
            # Localized 16-neuron active MLP feature inside cols 64..79 (single tile!)
            v_loc = torch.randn(1, 16); v_loc /= v_loc.norm()
            v_s[:, 64:80] = v_loc
            W_star = 1.5 * (u_s @ v_s)
            W = torch.nn.Parameter(torch.zeros(m, n))
            opt = make_opt(meth, [{"params": [W], "use_matrix": True}], lr=lr)

            g0_traj = []
            for t in range(steps):
                diff = W.detach() - W_star
                coeff = float((u_s.T @ diff @ v_s.T).item())
                G_sig = 8.0 * coeff * (u_s @ v_s)
                G_noise = 0.20 * torch.randn(m, n)
                W.grad = G_sig + G_noise
                opt.step()
                if t >= 10:
                    g0_traj.append(float(opt.state[W]["g"][0, 0].item()))

            diff = W.detach() - W_star
            sig_err = float((u_s.T @ diff @ v_s.T).item()) ** 2
            w_proj = float((u_s.T @ W.detach() @ v_s.T).item()) * (u_s @ v_s)
            bulk_d = float((W.detach() - w_proj).norm().item())
            g0_means.append(statistics.mean(g0_traj))
            g0_stds.append(statistics.stdev(g0_traj))
            final_sig_errs.append(sig_err)
            bulk_drifts.append(bulk_d)

        out[meth] = {
            "g0_mean": mean_sd(g0_means),
            "g0_temporal_sd": mean_sd(g0_stds),
            "final_sig_err": mean_sd(final_sig_errs),
            "final_bulk_drift": mean_sd(bulk_drifts),
        }
    return out


def run_t5_moe_speed_and_int8(steps=24) -> dict:
    """T5: Active 2D Expert Bucketing + Zero-Sync 3D MoE CPU Speed & int8 Momentum Parity."""
    # Part A: 4 layers x 16 experts 2D MoE (64 total 2D experts of shape 64x256, 8 active/step, noisy dead experts)
    n_experts = 64
    m, n = 64, 256
    res_2d = {}
    for meth in ["muon", "v3", "v4", "v4_int8"]:
        torch.manual_seed(500)
        random.seed(500)
        params = [torch.nn.Parameter(torch.randn(m, n) * 0.02) for _ in range(n_experts)]
        extra = {"bucket_max_mb": 256.0} if meth == "muon" else {}
        opt = make_opt(meth, [{"params": params, "use_matrix": True, "is_expert": True}], lr=1e-2, **extra)
        # Warmup 2 steps
        t0 = 0.0
        for st_i in range(steps):
            if st_i == 4:
                t0 = time.perf_counter()
            # 16 routed experts per step (experts 0..7 have signal, 8..15 are pure noise -> Auto-Sleep!)
            for ei in range(n_experts):
                if ei < 8:
                    params[ei].grad = 0.5 * torch.ones(m, n) / math.sqrt(m * n) + 0.05 * torch.randn(m, n)
                elif ei < 16:
                    params[ei].grad = 0.2 * torch.randn(m, n)
                else:
                    params[ei].grad = None
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / (steps - 4)
        summ = opt.get_gate_summary()
        res_2d[meth] = {
            "ms_per_step": round(elapsed_ms, 3),
            "sleep_skip_rate": round(float(summ.get("moe_sleep_skip_rate", 0.0)), 4),
            "total_skip_rate": round(float(summ.get("moe_total_skip_rate", 0.0)), 4),
        }

    # Part B: 32-Expert Fused 3D MoE (4 layers x (32, 64, 256), 6/32 routed per step)
    res_3d = {}
    for meth in ["muon", "v3", "v4", "v4_int8"]:
        torch.manual_seed(600)
        random.seed(600)
        params = [torch.nn.Parameter(torch.randn(32, m, n) * 0.02) for _ in range(4)]
        opt = make_opt(meth, [{"params": params, "use_matrix": True, "is_expert": True}], lr=1e-2)
        t0 = 0.0
        for st_i in range(steps):
            if st_i == 4:
                t0 = time.perf_counter()
            for p in params:
                G = torch.zeros_like(p)
                # 4 rotating signal experts + 4 pure-noise experts -> triggers sparse probing + Auto-Sleep
                act_sig = [(st_i + k) % 8 for k in range(4)]
                for ei in act_sig:
                    G[ei] = 0.5 * torch.ones(m, n) / math.sqrt(m * n) + 0.05 * torch.randn(m, n)
                for ei in range(8, 12):
                    G[ei] = 0.2 * torch.randn(m, n)
                p.grad = G
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / (steps - 4)
        summ = opt.get_gate_summary()
        # Calculate exact momentum state bytes
        mom_bytes = 0
        for p in params:
            M_st = opt.state[p]["M"]
            if isinstance(M_st, dict) and M_st.get("int8", False):
                mom_bytes += M_st["q"].numel() * M_st["q"].element_size() + M_st["scale"].numel() * M_st["scale"].element_size()
            else:
                mom_bytes += M_st.numel() * M_st.element_size()
        res_3d[meth] = {
            "ms_per_step": round(elapsed_ms, 3),
            "sleep_skip_rate": round(float(summ.get("moe_sleep_skip_rate", 0.0)), 4),
            "total_skip_rate": round(float(summ.get("moe_total_skip_rate", 0.0)), 4),
            "mom_mb": round(mom_bytes / 1e6, 3),
        }

    return {"moe_2d_64exp": res_2d, "moe_3d_32exp": res_3d}


def main():
    print("Running WaveMuon v4 Phase 1 Diagnostic CPU Stress Tests (CPU-only)...")
    results = {}
    t_start = time.perf_counter()

    print("\n--- T1: Clean Pretraining Mode-Count Bias + EoS Curvature ---")
    results["T1_clean_eos"] = run_t1_clean_eos()
    for k, v in results["T1_clean_eos"].items():
        g_str = f"g0={v['g0_mean']['mean']:.3f}, g2={v['g2_mean']['mean']:.3f}, g0/g2={v['g0_over_g2']['mean']:.2f}" if v["g0_mean"] else "N/A"
        print(f"  {k:8s}: total={v['total_loss']['mean']:.4f}+/-{v['total_loss']['sd']:.4f} "
              f"(spike={v['spike_loss']['mean']:.4f}, bulk={v['bulk_loss']['mean']:.4f}) | {g_str}")

    print("\n--- T2: Extreme 3x Aggressive LR Shock (RLVR) ---")
    results["T2_aggressive_lr"] = run_t2_aggressive_lr()
    for k, v in results["T2_aggressive_lr"].items():
        print(f"  {k:12s}: risk={v['combined_risk']['mean']:.4f}+/-{v['combined_risk']['sd']:.4f} "
              f"| step3_drift={v['step3_drift_norm']['mean']:.3f} | bulk_drift={v['final_bulk_drift']['mean']:.3f}")

    print("\n--- T3: Correlated-Batch Multi-Head RLVR (H=12, rho=0.90) ---")
    results["T3_correlated_ph_rlvr"] = run_t3_correlated_perhead_rlvr()
    for k, v in results["T3_correlated_ph_rlvr"].items():
        print(f"  {k:12s}: risk={v['combined_risk']['mean']:.4f}+/-{v['combined_risk']['sd']:.4f} "
              f"| early_max_op={v['early_max_step_op']['mean']:.4f} | bulk_drift={v['final_bulk_drift']['mean']:.3f}")

    print("\n--- T4: Localized Rank-1 Wide-MLP Spike (64x2048, 16 active neurons) ---")
    results["T4_localized_mlp"] = run_t4_localized_wide_mlp()
    for k, v in results["T4_localized_mlp"].items():
        print(f"  {k:8s}: g0={v['g0_mean']['mean']:.3f} (temp_sd={v['g0_temporal_sd']['mean']:.4f}) "
              f"| sig_err={v['final_sig_err']['mean']:.5f} | bulk_drift={v['final_bulk_drift']['mean']:.3f}")

    print("\n--- T5: Active 2D Expert Bucketing + Zero-Sync 3D MoE Speed & int8 Mom ---")
    results["T5_moe_speed_int8"] = run_t5_moe_speed_and_int8()
    for sub, d in results["T5_moe_speed_int8"].items():
        print(f"  [{sub}]")
        for k, v in d.items():
            extra = f", mom={v['mom_mb']:.2f}MB" if "mom_mb" in v else ""
            print(f"    {k:8s}: {v['ms_per_step']:6.2f} ms/step | sleep={v['sleep_skip_rate']*100:5.2f}%, tot_skip={v['total_skip_rate']*100:5.2f}%{extra}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v4_cpu_ablation_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
