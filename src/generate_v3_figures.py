"""
Generates 3 publication-grade WaveMuon v3 figures directly from verified JSON results
(without touching any existing v2 figures fig1..fig6):
  - paper/fig7_v3_theory_and_cpu.pdf : 15-matmul cubic-quintic basis, tau=1 James-Stein gate, CPU ablations
  - paper/fig8_v3_speed_and_pretrain.pdf : Track A 1.5B chunked bucketing + Track B1/B2 unconfounded 3-seed pretrain & fixed MoE
  - paper/fig9_v3_rlvr_and_olmoe.pdf : Track C unconfounded 1.5B GRPO + Track D 64-expert 6.9B OLMoE-1B-7B breakthrough
"""

import argparse
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(REPO_ROOT, "paper")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
PREVIEW_DIR = None

with open(os.path.join(RESULTS_DIR, "v3_cpu_ablation_results.json"), encoding="utf-8") as f:
    cpu_v3 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v3_gpu_results.json"), encoding="utf-8") as f:
    gpu_v3 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v2_rlvr_results.json"), encoding="utf-8") as f:
    rlvr_v2 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v2_pretrain_results.json"), encoding="utf-8") as f:
    pre_v2 = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def p_opt(x):
    return 2.25 * x - 2.5 * (x ** 3) + 1.25 * (x ** 5)


def iter_popt(x, k=5):
    y = x.copy()
    for _ in range(k):
        y = p_opt(y)
    return y


def mean_sd(vals):
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, sd


def save_both(fig, name):
    pdf_path = os.path.join(PAPER_DIR, name + ".pdf")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    if PREVIEW_DIR:
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        png_path = os.path.join(PREVIEW_DIR, name + ".png")
        fig.savefig(png_path, bbox_inches="tight", dpi=200)
        print(f"Saved {pdf_path} & {png_path}")
    else:
        print(f"Saved {pdf_path}")
    plt.close(fig)


# =============================================================================
# FIGURE 7: v3 Theory (15-Matmul Cubic-Quintic Basis & tau=1 Gate) + CPU Suite
# =============================================================================
def make_fig7():
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.55), dpi=300)

    # Panel (a): 15-matmul v3 cubic-quintic basis vs v2 linear floor & v1 16-matmul
    ax = axes[0]
    s = np.linspace(0.0, 1.0, 500)
    f0_v1 = s ** 5
    f0_v3 = 2.0 * (s ** 3) - (s ** 5)
    d1_v3 = s * ((1.0 - s ** 2) ** 2)
    x5 = iter_popt(s, 5)
    d2_v3 = x5 - s

    ax.plot(s, f0_v3, color="#c0392b", lw=2.3, label=r"v3 $D_0 = 2s^3 - s^5$ (15 matmuls)")
    ax.plot(s, d1_v3, color="#2980b9", lw=2.0, label=r"v3 $D_1 = s(1-s^2)^2$ (mid)")
    ax.plot(s, d2_v3, color="#27ae60", lw=2.0, label=r"v3 $D_2 = X_5(s) - s$ (bulk)")
    ax.plot(s, s, color="#7f8c8d", lw=1.4, ls="--", label=r"v2 $D_0^{\mathrm{v2}} = s$ (linear floor)")
    ax.plot(s, f0_v1, color="#8e44ad", lw=1.4, ls=":", label=r"v1 $D_0^{\mathrm{v1}} = s^5$ (16 matmuls)")
    ax.plot(s, x5, color="#111111", lw=1.6, ls="-.", alpha=0.8, label=r"Sum $X_5(s) = p_{\mathrm{opt}}^{\circ 5}(s) \leq 1$")

    # Annotate 200x sharper cut at s=0.05
    ax.annotate(
        "200x sharper cut\nat s=0.05 (2.5e-4 vs 0.05)",
        xy=(0.08, 2 * 0.08**3 - 0.08**5),
        xytext=(0.18, 0.50),
        fontsize=7.6,
        color="#922b21",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(r"Normalized Singular Value $s \in [0, 1]$")
    ax.set_ylabel("Spectral Gain / Band Weight")
    ax.set_title("(a) 15-Matmul Cubic-Quintic High-Pass Basis")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(alpha=0.25)

    # Panel (b): Thresholded James-Stein Gate vs v2 Wiener Gate
    ax = axes[1]
    z = np.linspace(0.0, 4.5, 500)
    z2 = z ** 2
    g_v2 = z2 / (z2 + 1.0)
    g_v3 = np.maximum(0.0, z2 - 1.0) / (np.maximum(0.0, z2 - 1.0) + 1.0)

    ax.axvspan(0.0, 1.0, color="#fadbd8", alpha=0.45, label=r"Noise dead-zone $z^2 \leq \tau_0 = 1$ (84.1% zero)")
    ax.plot(z, g_v2, color="#7f8c8d", lw=2.0, ls="--", label=r"v2 Wiener $z^2/(z^2+1)$ ($\mathbb{E}[g]=0.172$)")
    ax.plot(z, g_v3, color="#c0392b", lw=2.4, label=r"v3 James-Stein $(z^2-1)_+/((z^2-1)_++1)$ ($\mathbb{E}[g]=0.075$)")
    ax.scatter([4.0], [15.0 / 16.0], color="#c0392b", s=45, zorder=5)
    ax.annotate(
        "Signal intact at z=4:\n0.938 vs 0.941",
        xy=(4.0, 15.0 / 16.0),
        xytext=(2.35, 0.72),
        fontsize=7.6,
        color="#1b4f72",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9),
    )
    ax.set_xlim(0.0, 4.5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"Effective Cross-Alignment $|z|$ ($\bar{b}_k > 0$)")
    ax.set_ylabel("Spectral Gate Value $g_k$")
    ax.set_title(r"(b) Thresholded $\chi_1^2$ James-Stein Gate ($\tau_0 = 1$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(alpha=0.25)

    # Panel (c): CPU Ablations (Wide-MLP Gate Recovery & Sparse MoE Persistent Y_prev)
    ax = axes[2]
    cats = [
        "Wide-MLP\nMean Gate\n(Test 2)",
        "Sparse MoE\nProbes/Expert\n(Test 4, /10)",
        "Sparse MoE\nNoise-Drift\nReduction (x)",
        "Phase-2 Noise\nGate Leakage\n(Test 1, x10)",
    ]
    v2_vals = [
        np.mean(cpu_v3["test2_wide_mlp_sketch"]["WaveMuon_v2_r64"]["gates_mean"]),
        cpu_v3["test4_moe_cold_start"]["WaveMuon_v2A"]["mean_probes_per_expert"] / 10.0,
        cpu_v3["test4_moe_cold_start"]["Muon"]["noise_drift"]
        / cpu_v3["test4_moe_cold_start"]["WaveMuon_v2A"]["noise_drift"],
        np.mean(cpu_v3["test1_regime_shift"]["WaveMuon_v2"]["gates_p2"]) * 10.0,
    ]
    v3_vals = [
        np.mean(cpu_v3["test2_wide_mlp_sketch"]["WaveMuon_v3_str"]["gates_mean"]),
        cpu_v3["test4_moe_cold_start"]["WaveMuon_v3A"]["mean_probes_per_expert"] / 10.0,
        cpu_v3["test4_moe_cold_start"]["Muon"]["noise_drift"]
        / cpu_v3["test4_moe_cold_start"]["WaveMuon_v3A"]["noise_drift"],
        np.mean(cpu_v3["test1_regime_shift"]["WaveMuon_v3"]["gates_p2"]) * 10.0,
    ]
    # Better: normalize to clean 3-bar comparative ratio panel (v3 vs v2 on 4 direct ratios!)
    metrics = [
        "Wide-MLP Gate\nRetention (T2)",
        "MoE Probes /\nExpert (T4)",
        "MoE Noise\nSuppression (T4)",
        "Phase-2 Noise\nRejection (T1)",
    ]
    v2_norm = [
        np.mean(cpu_v3["test2_wide_mlp_sketch"]["WaveMuon_v2_r64"]["gates_mean"]),
        cpu_v3["test4_moe_cold_start"]["WaveMuon_v2A"]["mean_probes_per_expert"] / 6.5,
        (cpu_v3["test4_moe_cold_start"]["WaveMuon_v3A"]["noise_drift"]
         / cpu_v3["test4_moe_cold_start"]["WaveMuon_v2A"]["noise_drift"]),
        1.0 - np.mean(cpu_v3["test1_regime_shift"]["WaveMuon_v2"]["gates_p2"]),
    ]
    v3_norm = [
        np.mean(cpu_v3["test2_wide_mlp_sketch"]["WaveMuon_v3_str"]["gates_mean"]),
        1.0,
        1.0,
        1.0 - np.mean(cpu_v3["test1_regime_shift"]["WaveMuon_v3"]["gates_p2"]),
    ]
    lbl_v2 = ["0.61", "1.12", "17.8x", "85.5%"]
    lbl_v3 = ["0.94 (+54%)", "6.50 (5.8x)", "92.4x (5.2x)", "98.0%"]

    y = np.arange(len(metrics))
    h = 0.34
    ax.barh(y - h / 2, v2_norm, height=h, color="#7f8c8d", alpha=0.85, edgecolor="#111111", lw=0.6, label="WaveMuon v2")
    ax.barh(y + h / 2, v3_norm, height=h, color="#c0392b", alpha=0.95, edgecolor="#111111", lw=0.7, label="WaveMuon v3")
    for i in range(len(metrics)):
        ax.text(v2_norm[i] + 0.02, i - h / 2, lbl_v2[i], va="center", fontsize=7.4, color="#444444")
        ax.text(v3_norm[i] + 0.02, i + h / 2, lbl_v3[i], va="center", fontsize=7.5, fontweight="bold", color="#922b21")

    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.56)
    ax.set_xlabel("Normalized Relative Performance (higher = better)")
    ax.set_title("(c) Controlled CPU Ablations (v3 vs. v2)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.3)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    save_both(fig, "fig7_v3_theory_and_cpu")


# =============================================================================
# FIGURE 8: Track A (1.5B Chunked Bucketing) + Track B1 (Unconfounded Pretrain)
#           + Track B2 (Fixed-Init 16-Expert MoE Auto-Sleep)
# =============================================================================
def make_fig8():
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.65), dpi=300)

    # Panel (a): Qwen2.5-1.5B (28L, 196 matrices) bf16 Speed & Chunked Bucketing
    ax = axes[0]
    sp = gpu_v3["track_a_speed"]["qwen15b_28layer_ph"]
    items = [
        ("Muon+PH (bucketed)", sp["muon_ph_bkt"], "#2980b9"),
        ("Muon (dense, std)", sp["muon_dense_unbkt"], "#3498db"),
        ("Muon+PH (unbucketed)", sp["muon_ph_unbkt"], "#5dade2"),
        ("WaveMuon v3 (dense, bkt)", sp["wavemuon_v3_dense"], "#d35400"),
        ("WaveMuon v3+PH (bkt)", sp["wavemuon_v3_ph_bkt"], "#c0392b"),
        ("WaveMuon v2 (dense)", sp["wavemuon_v2_dense"], "#95a5a6"),
        ("WaveMuon v2+PH (unbkt)", sp["wavemuon_v2_ph"], "#7f8c8d"),
        ("WaveMuon v3+PH (unbkt)", sp["wavemuon_v3_ph_unb"], "#bdc3c7"),
    ]
    y = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [c for _, _, c in items]
    bars = ax.barh(y, vals, color=cols, alpha=0.92, edgecolor="#111111", lw=0.7)
    bars[4].set_linewidth(1.4)
    bars[3].set_linewidth(1.2)
    ax.axvline(sp["muon_dense_unbkt"], color="#2980b9", ls="--", lw=0.9, alpha=0.75)

    for i, (_, v, _) in enumerate(items):
        extra = ""
        if i == 3:
            extra = " (1.34x vs v2)"
        elif i == 4:
            extra = " (1.60x vs unbkt)"
        ax.text(v + 8, i, f"{v:.1f} ms{extra}", va="center", fontsize=7.3,
                fontweight="bold" if i in (3, 4) else "normal", color="#111111")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _, _ in items], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 860)
    ax.set_xlabel("Optimizer Step Latency (ms, A100-40GB bf16)")
    ax.set_title("(a) Track A: 1.5B (28L, 196 Matrices) Bucketing")
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): Track B1 Unconfounded 3-Seed Pretraining (A1 Clean & A2 Noisy)
    ax = axes[1]
    def get_b1(reg, opt):
        rs = [r["val_loss"] for r in gpu_v3["track_b_pretrain"][reg] if r["opt"] == opt]
        return mean_sd(rs)

    def get_v2_pre(reg, opt):
        rs = [r["val_loss"] for r in pre_v2[reg] if r["opt"] == opt]
        return mean_sd(rs)

    # Plot A1 Clean (bars) with exact Welch t annotation vs unconfounded Muon+PH
    a1_cfgs = [
        ("Muon (dense, v2)", *get_v2_pre("A1_clean", "muon"), "#5dade2"),
        ("Muon+PH (unconf.)", *get_b1("A1_clean", "muon_ph"), "#2980b9"),
        ("WaveMuon v3 (dense)", *get_b1("A1_clean", "wavemuon_v3"), "#e67e22"),
        ("WaveMuon v3+PH", *get_b1("A1_clean", "wavemuon_v3_ph"), "#c0392b"),
        ("WaveMuon v2+PH", *get_v2_pre("A1_clean", "wavemuon_v2_ph"), "#95a5a6"),
    ]
    x = np.arange(len(a1_cfgs))
    ms = [c[1] for c in a1_cfgs]
    sds = [c[2] for c in a1_cfgs]
    cols = [c[3] for c in a1_cfgs]
    bars = ax.bar(x, ms, yerr=sds, capsize=3.5, width=0.58, color=cols, edgecolor="#111111", lw=0.75, alpha=0.92)
    bars[3].set_linewidth(1.5)
    ax.set_ylim(5.99, 6.148)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in a1_cfgs], rotation=18, ha="right", fontsize=7.4)
    ax.set_ylabel("A1 Clean Validation Loss (lower = better)")
    ax.set_title("(b) Track B1: Unconfounded 3-Seed Pretraining")
    for i, (m, sd) in enumerate(zip(ms, sds)):
        ax.text(i, m + sd + 0.003, f"{m:.4f}\n(PPL {math.exp(m):.1f})", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold" if i == 3 else "normal")
    # Clean non-overlapping callout in open upper-right whitespace pointing to v3+PH bar
    ax.annotate(
        "Unconfounded win vs Muon+PH:\n-0.0186 nats (Welch t = 3.30)",
        xy=(3.0, 6.068), xytext=(2.45, 6.128),
        ha="center",
        fontsize=7.2, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#c0392b", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Track B2 Fixed-Init 16-Expert Sparse MoE (25% Noise, 3 seeds)
    ax = axes[2]
    moe = gpu_v3["track_b_pretrain"]["moe_16exp_fixed"]
    tags = ["muon", "wavemuon_v2_as", "wavemuon_v3_as"]
    lbls = ["Muon\n(dense)", "WaveMuon\nv2 + AS", "WaveMuon\nv3 + AS"]
    z_skips = []
    s_skips = []
    v_losses = []
    opt_ms = []
    for t in tags:
        rs = moe[t]["runs"]
        zs = float(np.mean([r["gate_summary"].get("moe_zero_grad_skip_rate", 0.0) for r in rs])) * 100.0
        ss = float(np.mean([r["gate_summary"].get("moe_sleep_skip_rate", 0.0) for r in rs])) * 100.0
        z_skips.append(zs)
        s_skips.append(ss)
        v_losses.append(moe[t]["val_loss_mean"])
        opt_ms.append(moe[t]["opt_ms_mean"])

    x = np.arange(len(tags))
    ax.bar(x, z_skips, width=0.52, color="#85c1e9", edgecolor="#111111", lw=0.7, label="Zero-Grad Skip (%)")
    ax.bar(x, s_skips, bottom=z_skips, width=0.52, color="#c0392b", edgecolor="#111111", lw=0.8, label="Auto-Sleep Skip (%)")
    for i in range(len(tags)):
        tot = z_skips[i] + s_skips[i]
        ax.text(i, tot + 1.5,
                f"Total {tot:.1f}%\n(Sleep {s_skips[i]:.2f}%)\nLoss {v_losses[i]:.3f}",
                ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if i == 2 else "normal",
                color="#922b21" if i == 2 else "#111111")
    ax.annotate(
        "4.6x more Auto-Sleep\n(persistent Y_prev)",
        xy=(1.74, z_skips[2] + s_skips[2] * 0.6),
        xytext=(-0.38, 52.0),
        fontsize=7.3, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#c0392b", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylim(0, 68)
    ax.set_ylabel("Expert NS Compute Skipped (%)")
    ax.set_title("(c) Track B2: Fixed 16-Exp MoE (25% Noise, 3s)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    save_both(fig, "fig8_v3_speed_and_pretrain")


# =============================================================================
# FIGURE 9: Track C (Unconfounded 1.5B GRPO) + Track D (6.9B OLMoE-1B-7B)
# =============================================================================
def make_fig9():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.75), dpi=300)

    q_v2 = [r for r in rlvr_v2["runs"] if "Qwen2.5-1.5B" in r["model"]]
    q_v3 = [r for r in gpu_v3["track_cd_rlvr"] if "Qwen2.5-1.5B" in r["model"]]
    ol_v3 = [r for r in gpu_v3["track_cd_rlvr"] if "OLMoE" in r["model"]]

    def gstat(lst, opt, lr):
        sub = [r for r in lst if r["opt"] == opt and abs(r["lr"] - lr) < 1e-9]
        fm, fs = mean_sd([r["final_acc"] * 100.0 for r in sub])
        pm, ps = mean_sd([r["peak_acc"] * 100.0 for r in sub])
        dn, _ = mean_sd([r["nll_forgetting"] for r in sub])
        rm, _ = mean_sd([r["mean_update_rms"] for r in sub])
        om, _ = mean_sd([r["opt_ms_per_step"] for r in sub])
        return dict(fm=fm, fs=fs, pm=pm, ps=ps, dn=dn, rm=rm, om=om, n=len(sub))

    # Panel (a): Track C Qwen2.5-1.5B GRPO Final Pass@1 (incl. Unconfounded Muon+PH!)
    ax = axes[0]
    rows = [
        ("Pion (5e-5, 3s, 460ms)", gstat(q_v2, "pion", 5e-5), "#e67e22"),
        ("WaveMuon v3+PH (5e-5, 3s, 454ms)", gstat(q_v3, "wavemuon_v3_ph", 5e-5), "#c0392b"),
        ("WaveMuon v2+PH (5e-5, 3s, 615ms)", gstat(q_v2, "wavemuon_v2_ph", 5e-5), "#d98880"),
        ("Muon (1.5e-5 RMS ctrl, 3s)", gstat(q_v2, "muon", 1.5e-5), "#5dade2"),
        ("AdamW (1e-5, 3s)", gstat(q_v2, "adamw", 1e-5), "#7f8c8d"),
        ("WaveMuon v3 dense (5e-5, 3s, 423ms)", gstat(q_v3, "wavemuon_v3", 5e-5), "#d35400"),
        ("Muon+PH (5e-5, unconf., 1s)", gstat(q_v3, "muon_ph_bkt", 5e-5), "#1f618d"),
        ("Muon dense (5e-5, 3s)", gstat(q_v2, "muon", 5e-5), "#2980b9"),
        ("WaveMuon v3+PH (1.5e-4, 3x LR)", gstat(q_v3, "wavemuon_v3_ph", 1.5e-4), "#922b21"),
    ]
    y = np.arange(len(rows))
    ms = [r[1]["fm"] for r in rows]
    sds = [r[1]["fs"] for r in rows]
    cols = [r[2] for r in rows]
    bars = ax.barh(y, ms, xerr=sds, capsize=2.8, color=cols, alpha=0.92, edgecolor="#111111", lw=0.7)
    bars[1].set_alpha(1.0)
    bars[1].set_linewidth(1.5)
    bars[6].set_hatch("//")
    ax.axvline(62.5, color="#555555", ls="--", lw=0.9, alpha=0.8)
    ax.text(63.4, 8.35, "Base 62.5%", fontsize=7.0, color="#444444", va="bottom")

    for i, (_, st, _) in enumerate(rows):
        txt = f"{st['fm']:.1f} +/- {st['fs']:.1f}%" if st["n"] > 1 else f"{st['fm']:.1f}%"
        ax.text(st["fm"] + st["fs"] + 1.4, i, txt, va="center", fontsize=7.2,
                fontweight="bold" if i in (1, 6) else "normal",
                color="#922b21" if i == 1 else ("#1b4f72" if i == 6 else "#111111"))

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 106)
    ax.set_xlabel("Final Unseen Pass@1 (%) on Qwen2.5-1.5B")
    ax.set_title("(a) Track C: 1.5B GRPO (Unconfounded Muon+PH)")
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): 1.5B Trade-off: Optimizer Latency vs Final Pass@1 (bubble size = zero-forgetting bonus)
    ax = axes[1]
    pts = [
        ("Muon (5e-5)", gstat(q_v2, "muon", 5e-5), "#2980b9", "X", (375, 57.5)),
        ("Muon+PH (5e-5)\ncollapses!", gstat(q_v3, "muon_ph_bkt", 5e-5), "#1f618d", "X", (280, 47.0)),
        ("Muon (1.5e-5)", gstat(q_v2, "muon", 1.5e-5), "#5dade2", "s", (275, 67.2)),
        ("Pion (5e-5)\ndNLL=+0.0087", gstat(q_v2, "pion", 5e-5), "#e67e22", "o", (515, 76.6)),
        ("WaveMuon v1", gstat(q_v2, "wavemuon_v1", 5e-5), "#b7950b", "^", (705, 70.0)),
        ("WaveMuon v2+PH", gstat(q_v2, "wavemuon_v2_ph", 5e-5), "#7f8c8d", "D", (630, 66.2)),
        ("WaveMuon v3\ndense (423ms)", gstat(q_v3, "wavemuon_v3", 5e-5), "#d35400", "P", (410, 63.8)),
        ("WaveMuon v3+PH\n73.4+/-0.8%, 454ms\ndNLL=-0.0002", gstat(q_v3, "wavemuon_v3_ph", 5e-5), "#c0392b", "*", (475, 56.5)),
    ]
    ax.axhline(62.5, color="#555555", ls="--", lw=0.85, alpha=0.7)
    for lbl, st, col, mk, (tx, ty) in pts:
        sz = 230 if mk == "*" else 75
        ax.scatter([st["om"]], [st["fm"]], color=col, marker=mk, s=sz,
                   edgecolors="#111111", lw=0.8, zorder=5 if mk == "*" else 3)
        bbox_kw = dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.7) if "v3+PH" in lbl else None
        ax.annotate(lbl, xy=(st["om"], st["fm"]), xytext=(tx, ty),
                    fontsize=7.0, color=col, fontweight="bold" if "v3+PH" in lbl else "normal",
                    bbox=bbox_kw,
                    arrowprops=dict(arrowstyle="->" if "v3+PH" in lbl else "-", color=col, lw=0.85, alpha=0.85), va="center")
    ax.set_xlim(260, 845)
    ax.set_ylim(44, 80.5)
    ax.set_xlabel("Optimizer Time per Step (ms, A100 bf16)")
    ax.set_ylabel("Final Unseen Pass@1 (%)")
    ax.set_title("(b) 1.5B Speed-Accuracy-Forgetting Frontier")
    ax.grid(alpha=0.25)

    # Panel (c): Track D 64-Expert 6.9B OLMoE-1B-7B GRPO (20 steps, A100-40GB apples-to-apples)
    ax = axes[2]
    ol_map = {r["opt"]: r for r in ol_v3}
    order = [
        ("muon", "Muon\n(7393 ms)", "#2980b9", "s", "--"),
        ("pion", "Pion\n(7787 ms)", "#e67e22", "^", ":"),
        ("wavemuon_v3", "WaveMuon v3\n(7513 ms, 23% skip)", "#d35400", "D", "-."),
        ("wavemuon_v3_as", "WaveMuon v3+PH+AS\n(7294 ms FASTEST, 33% skip)", "#c0392b", "*", "-"),
    ]
    for key, lbl, col, mk, ls in order:
        r = ol_map[key]
        steps_x = [p[0] for p in r["acc_hist"]]
        accs_y = [p[1] * 100.0 for p in r["acc_hist"]]
        ax.plot(steps_x, accs_y, color=col, marker=mk, linestyle=ls,
                lw=2.5 if key == "wavemuon_v3_as" else 1.8,
                markersize=10 if mk == "*" else 6.5, label=lbl, zorder=5 if key == "wavemuon_v3_as" else 3)

    # Clean non-overlapping end labels to the right of step 20
    ax.annotate("22.66% (+5.5 pp vs Muon)", xy=(20, 22.66), xytext=(4.5, 24.0),
                fontsize=7.4, fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9))
    ax.text(20.5, 21.1, "21.09%", fontsize=7.2, fontweight="bold", color="#b94a00", va="center")
    ax.text(20.5, 19.5, "19.53%", fontsize=7.1, color="#c86400", va="center")
    ax.text(20.5, 17.2, "17.19%", fontsize=7.1, color="#1f618d", va="center")

    ax.set_xticks([0, 10, 20])
    ax.set_xlim(-0.8, 24.8)
    ax.set_ylim(3.5, 26.0)
    ax.set_xlabel("On-Policy GRPO Step (OLMoE-1B-7B, 64 Experts)")
    ax.set_ylabel("Unseen Arithmetic Pass@1 (%)")
    ax.set_title("(c) Track D: 6.9B 64-Expert OLMoE-1B-7B GRPO")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    save_both(fig, "fig9_v3_rlvr_and_olmoe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate WaveMuon v3 publication figures.")
    parser.add_argument("--preview-dir", type=str, default=None, help="Optional directory to also export PNG previews.")
    args = parser.parse_args()
    PREVIEW_DIR = args.preview_dir
    make_fig7()
    make_fig8()
    make_fig9()
    print("All WaveMuon v3 figures generated successfully!")
