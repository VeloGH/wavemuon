"""
Generates 3 publication-grade WaveMuon v4 / v4.1 vector PDF figures directly from verified
JSON results (without modifying any existing v1/v2/v3 figures fig1..fig9):
  - paper/fig10_v4_theory_and_cpu.pdf  : Correlation-exact EB & brake/EB curves + CPU T2-T5 ablations
  - paper/fig11_v4_speed_and_pretrain.pdf : A100-40GB Track A speed/compile/int8 + Track B1/B2 30M GPT & 16-Exp MoE
  - paper/fig12_v4_rlvr_and_olmoe.pdf  : 3x-LR shock survival (L4 & A100) + 60-step 1.5B GRPO vs AdamW + 6.9B OLMoE int8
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

with open(os.path.join(RESULTS_DIR, "v4_cpu_ablation_results.json"), encoding="utf-8") as f:
    cpu_v4 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v4_gpu_results.json"), encoding="utf-8") as f:
    gpu_l4 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v41_gpu_results.json"), encoding="utf-8") as f:
    gpu_a40 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v41_final_a100_results.json"), encoding="utf-8") as f:
    gpu_a80 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v3_gpu_results.json"), encoding="utf-8") as f:
    gpu_v3 = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def mean_sd(vals):
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, sd


def save_fig(fig, name):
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
# FIGURE 10: v4 Theory (Correlation-Exact EB, Brake & Energy Scaling) + CPU T2-T5
# =============================================================================
def make_fig10():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), dpi=300)

    # Panel (a): Equicorrelated pooled-variance inflation + lag-1 overshoot brake inset
    ax = axes[0]
    rho = np.linspace(0.0, 1.0, 300)
    for G, col, ls in [(6, "#2980b9", "--"), (12, "#d35400", "-"), (16, "#c0392b", "-")]:
        infl = 1.0 + (G - 1.0) * rho
        ax.plot(rho, infl, color=col, lw=2.1, ls=ls, label=f"$G={G}$ heads: $1+(G-1)\\rho$")
    ax.axhline(1.0, color="#7f8c8d", lw=1.3, ls=":", label="v3 indep. assumption ($\\rho=0$)")
    ax.fill_between(rho, 1.0, 1.0 + 15.0 * rho, color="#c0392b", alpha=0.07)
    ax.annotate(
        "v3 underestimates $\\mathrm{SE}_{\\mathrm{pool}}^2$\nby up to $16\\times$ under shared\nminibatch GRPO noise",
        xy=(0.72, 1.0 + 15 * 0.72),
        xytext=(0.14, 11.4),
        fontsize=7.4,
        color="#922b21",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.5, 17.0)
    ax.set_xlabel(r"Cross-Head Minibatch Noise Correlation $\rho \in [0, 1]$")
    ax.set_ylabel(r"True / Assumed Pooled Variance Ratio")
    ax.set_title("(a) Correlation-Exact EB Variance Inflation (Thm M)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(alpha=0.25)

    # Panel (b): Controlled CPU T3 (Correlated Per-Head RLVR) & T2 (Early Shock)
    ax = axes[1]
    t3 = cpu_v4["T3_correlated_ph_rlvr"]
    t2 = cpu_v4["T2_aggressive_lr"]
    labels = ["Muon", "v3", "v4\n(no PH cap)", "v4\n(no corrEB)", "v4\n(full)"]
    keys_t3 = ["muon", "v3", "v4_no_phcap", "v4_no_correb", "v4"]
    risks = [t3[k]["combined_risk"]["mean"] for k in keys_t3]
    risk_sds = [t3[k]["combined_risk"]["sd"] for k in keys_t3]
    early_op = [t3[k]["early_max_step_op"]["mean"] for k in keys_t3]
    colors = ["#7f8c8d", "#3498db", "#e67e22", "#9b59b6", "#c0392b"]
    x = np.arange(len(labels))
    bars = ax.bar(x, risks, yerr=risk_sds, capsize=3, width=0.58, color=colors, edgecolor="#222", lw=0.7, alpha=0.9)
    for xi, r, rsd, op in zip(x, risks, risk_sds, early_op):
        ax.text(xi, r + rsd + 3.5, f"{r:.1f}\n(op={op:.3f})", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 228)
    ax.set_ylabel("Combined Risk (Down = Better)")
    ax.set_title("(b) CPU T3: Correlated Per-Head RLVR Ablation")
    ax.annotate(
        f"-35.3% risk vs v3\n1.83x lower early op\n(T2 step-3 drift: {t2['v3']['step3_drift_norm']['mean']:.2f}->{t2['v4']['step3_drift_norm']['mean']:.2f})",
        xy=(4, risks[4] + risk_sds[4] + 24),
        xytext=(1.75, 178),
        fontsize=7.2,
        color="#922b21",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): CPU T4 (Localized Spike Block-Fold) + T5 (64-Exp 2D MoE Speed)
    ax = axes[2]
    t4 = cpu_v4["T4_localized_mlp"]
    t5 = cpu_v4["T5_moe_speed_int8"]["moe_2d_64exp"]
    x_pos = np.array([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])
    # Left group: T4 mean g0 (scaled x10 to share clean twin axis) -> use clean twinx!
    x_left = np.array([0.0, 0.9, 1.8, 2.7])
    g0_vals = [t4["v2"]["g0_mean"]["mean"], t4["v3"]["g0_mean"]["mean"], t4["v4"]["g0_mean"]["mean"], t4["v4_fold"]["g0_mean"]["mean"]]
    g0_sds = [t4["v2"]["g0_mean"]["sd"], t4["v3"]["g0_mean"]["sd"], t4["v4"]["g0_mean"]["sd"], t4["v4_fold"]["g0_mean"]["sd"]]
    c_left = ["#7f8c8d", "#3498db", "#e67e22", "#27ae60"]
    ax.bar(x_left, g0_vals, yerr=g0_sds, capsize=2.5, width=0.68, color=c_left, edgecolor="#222", lw=0.7)
    for xi, v, vsd in zip(x_left, g0_vals, g0_sds):
        ax.text(xi, v + vsd + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel(r"T4 Localized Spike Gate $g_0$ ($\uparrow$)", color="#1e8449")
    ax.tick_params(axis="y", colors="#1e8449")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    x_right = np.array([4.0, 4.9, 5.8, 6.7])
    ms_vals = [t5["muon"]["ms_per_step"], t5["v3"]["ms_per_step"], t5["v4"]["ms_per_step"], t5["v4_int8"]["ms_per_step"]]
    c_right = ["#7f8c8d", "#3498db", "#c0392b", "#8e44ad"]
    ax2.bar(x_right, ms_vals, width=0.68, color=c_right, edgecolor="#222", lw=0.7, alpha=0.88)
    for xi, v in zip(x_right, ms_vals):
        ax2.text(xi, v + 0.35, f"{v:.1f}ms", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#641e16")
    ax2.set_ylim(0, 18.5)
    ax2.set_ylabel("T5 64-Exp 2D MoE CPU Latency (ms, $\\downarrow$)", color="#922b21")
    ax2.tick_params(axis="y", colors="#922b21")
    ax.axvline(3.35, color="#999", ls="--", lw=1.0)
    ax.set_xticks(np.concatenate([x_left, x_right]))
    ax.set_xticklabels(["v2", "v3", "v4\nstrat", "v4\nfold", "Muon", "v3", "v4\nbkt", "v4\nint8"], fontsize=7.5)
    ax.set_title("(c) CPU T4: Block-Fold Spike & T5: 2D MoE Speed")
    ax.text(1.35, 1.07, "T4: 20.5x lower err", ha="center", fontsize=7.2, color="#1e8449", fontweight="bold")
    ax2.text(5.35, 16.8, "T5: 2.15x faster (1.00x Muon)", ha="center", fontsize=7.2, color="#922b21", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig10_v4_theory_and_cpu")


# =============================================================================
# FIGURE 11: A100-40GB Track A Speed/Compile/int8 + Track B1/B2 Pretrain & MoE
# =============================================================================
def make_fig11():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.65), dpi=300)

    # Panel (a): Track A Speedup Ratio vs Bucketed Muon across 7B MLP, 1.5B PH, 16-Exp 2D MoE
    ax = axes[0]
    ta = gpu_a40["track_a_speed"]
    b2 = gpu_a40["track_b_pretrain"]["moe_16exp_2d"]

    groups = ["7B MLP\n(4L bf16)", "1.5B PH\n(196 mats)", "16-Exp 2D MoE\n(A100 bf16)"]
    muon_base = [ta["7b_4layer"]["7B_MLP_4096x11008"]["muon_bkt"]["ms"],
                 ta["qwen15b_28layer_ph"]["muon_ph_bkt"]["ms"],
                 b2["muon_bkt"]["opt_ms_mean"]]
    v3_ms = [ta["7b_4layer"]["7B_MLP_4096x11008"]["wavemuon_v3_bkt"]["ms"],
             ta["qwen15b_28layer_ph"]["wavemuon_v3_ph"]["ms"],
             b2["wavemuon_v3_as"]["opt_ms_mean"]]
    v41_ms = [ta["7b_4layer"]["7B_MLP_4096x11008"]["wavemuon_v41_bkt"]["ms"],
              ta["qwen15b_28layer_ph"]["wavemuon_v41_ph"]["ms"],
              b2["wavemuon_v41_as"]["opt_ms_mean"]]
    v41_cmp_or_i8 = [ta["7b_4layer"]["7B_MLP_4096x11008"]["wavemuon_v41_cmp"]["ms"],
                     ta["qwen15b_28layer_ph"]["wavemuon_v41_ph_cmp"]["ms"],
                     b2["wavemuon_v41_i8"]["opt_ms_mean"]]

    # Plot normalized ratio vs Muon (with raw ms labels!)
    r_v3 = [v / m for v, m in zip(v3_ms, muon_base)]
    r_v41 = [v / m for v, m in zip(v41_ms, muon_base)]
    r_sp = [v / m for v, m in zip(v41_cmp_or_i8, muon_base)]

    x = np.arange(len(groups))
    w = 0.25
    ax.axhline(1.0, color="#2c3e50", ls="--", lw=1.2, label="Bucketed Muon (1.00x)")
    ax.bar(x - w, r_v3, width=w, color="#3498db", edgecolor="#222", lw=0.7, label="WaveMuon v3")
    ax.bar(x, r_v41, width=w, color="#c0392b", edgecolor="#222", lw=0.7, label="WaveMuon v4.1 (bkt)")
    ax.bar(x + w, r_sp, width=w, color="#27ae60", edgecolor="#222", lw=0.7, label="v4.1 + compile (A) / int8 (MoE)")

    for i in range(len(groups)):
        ax.text(x[i] - w, r_v3[i] + 0.16, f"{r_v3[i]:.2f}x\n{v3_ms[i]:.0f}ms", ha="center", va="bottom", fontsize=6.1)
        ax.text(x[i], r_v41[i] + 0.16, f"{r_v41[i]:.2f}x\n{v41_ms[i]:.0f}ms", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#922b21")
        ax.text(x[i] + w, r_sp[i] + 0.16, f"{r_sp[i]:.2f}x\n{v41_cmp_or_i8[i]:.0f}ms", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1e8449")

    ax.annotate(
        "5.60x faster 2D MoE\n(168.7 -> 30.1 ms!)",
        xy=(2.0, r_v41[2] + 1.35),
        xytext=(0.82, 7.6),
        fontsize=7.5,
        color="#922b21",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Optimizer Latency / Bucketed Muon ($\\downarrow$)")
    ax.set_title("(a) A100-40GB bf16 Speedup & 2D MoE Bucketing")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Track B1 3-seed A1 Clean & A2 Noisy (PPL delta vs Muon+PH)
    ax = axes[1]
    def get_b1(reg, opt_tag):
        rs = [r["val_loss"] for r in gpu_a40["track_b_pretrain"][reg] if r["opt"] == opt_tag]
        return mean_sd(rs)

    opts_b = ["muon_ph", "wavemuon_v3_ph", "wavemuon_v40_ph", "wavemuon_v41_ph"]
    opt_names = ["Muon+PH", "v3+PH", "v4.0+PH\n(sign-safe)", "v4.1+PH"]
    a1_m, a1_s = zip(*[get_b1("A1_clean", o) for o in opts_b])
    a2_m, a2_s = zip(*[get_b1("A2_noisy", o) for o in opts_b])

    # Plot A2 Noisy PPL on primary axis and A1 Clean PPL on secondary axis (clean grouped layout)
    x = np.arange(len(opts_b))
    w = 0.36
    p1 = [math.exp(m) for m in a1_m]
    p1_err = [math.exp(m) * s for m, s in zip(a1_m, a1_s)]
    p2 = [math.exp(m) for m in a2_m]
    p2_err = [math.exp(m) * s for m, s in zip(a2_m, a2_s)]

    ax.bar(x - w / 2, p1, yerr=p1_err, capsize=2.5, width=w, color="#2980b9", edgecolor="#222", lw=0.7, label="A1 Clean PPL ($\\downarrow$, left)")
    for xi, pv, pe in zip(x - w / 2, p1, p1_err):
        ax.text(xi, pv + pe + 0.6, f"{pv:.1f}", ha="center", va="bottom", fontsize=6.9, color="#1a5276", fontweight="bold")
    ax.set_ylim(412, 439)
    ax.set_ylabel("A1 Clean Validation PPL ($\\downarrow$)", color="#1a5276")
    ax.tick_params(axis="y", colors="#1a5276")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x + w / 2, p2, yerr=p2_err, capsize=2.5, width=w, color="#c0392b", edgecolor="#222", lw=0.7, alpha=0.88, label="A2 Noisy PPL ($\\downarrow$, right)")
    for xi, pv, pe in zip(x + w / 2, p2, p2_err):
        ax2.text(xi, pv + pe + 4.0, f"{pv:.0f}", ha="center", va="bottom", fontsize=6.9, color="#922b21", fontweight="bold")
    ax2.set_ylim(1255, 1425)
    ax2.set_ylabel("A2 Noisy Validation PPL ($\\downarrow$)", color="#922b21")
    ax2.tick_params(axis="y", colors="#922b21")

    ax.set_xticks(x)
    ax.set_xticklabels(opt_names, fontsize=8.0)
    ax.set_title("(b) Track B1: 3-Seed 30M GPT (A1 Clean & A2 Noisy)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(axis="y", alpha=0.2)

    # Panel (c): Track B2 16-Expert 2D MoE Quality vs Latency (A100-40GB, 3 seeds)
    ax = axes[2]
    moe_cfg = [
        ("muon_bkt", "Muon (bkt)", "#7f8c8d", "s"),
        ("wavemuon_v3_as", "v3 + AS\n(unbkt 2D)", "#3498db", "^"),
        ("wavemuon_v41_as", "v4.1 + AS\n(2D bkt)", "#e67e22", "D"),
        ("wavemuon_v41_i8", "v4.1 + int8\n(#1 loss!)", "#c0392b", "o"),
    ]
    lbl_pos = {
        "muon_bkt": (5, 7.368),
        "wavemuon_v3_as": (122, 7.475),
        "wavemuon_v41_as": (42, 7.474),
        "wavemuon_v41_i8": (68, 7.372),
    }
    for key, lbl, col, mk in moe_cfg:
        d = b2[key]
        ms_v = d["opt_ms_mean"]
        vl_m = d["val_loss_mean"]
        vl_s = d["val_loss_sd"]
        ax.errorbar(ms_v, vl_m, yerr=vl_s, fmt=mk, color=col, markersize=9.5, capsize=4, lw=1.6, markeredgecolor="#111", label=lbl)
        tx, ty = lbl_pos[key]
        ax.annotate(
            f"{lbl.splitlines()[0]}\n{vl_m:.4f} ({ms_v:.1f}ms)",
            xy=(ms_v, vl_m), xytext=(tx, ty),
            fontsize=7.0, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )
    ax.annotate(
        "",
        xy=(35.0, b2["wavemuon_v41_as"]["val_loss_mean"]),
        xytext=(163.0, b2["wavemuon_v3_as"]["val_loss_mean"]),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.6, ls="--"),
    )
    ax.text(102, 7.434, "5.60x faster", ha="center", fontsize=7.5, color="#922b21", fontweight="bold")
    ax.set_xlim(-2, 198)
    ax.set_ylim(7.345, 7.498)
    ax.set_xlabel("Optimizer Step Latency on A100-40GB (ms, $\\downarrow$)")
    ax.set_ylabel("Validation Loss (3-Seed Mean $\\pm$ SD, $\\downarrow$)")
    ax.set_title("(c) Track B2: 16-Exp 2D MoE Frontier (A100-40GB)")
    ax.grid(alpha=0.25)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig11_v4_speed_and_pretrain")


# =============================================================================
# FIGURE 12: 3x-LR Shock Survival + 60-Step GRPO vs AdamW + 6.9B OLMoE int8
# =============================================================================
def make_fig12():
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.7), dpi=300)

    # Panel (a): Extreme 3x LR Shock Survival (lr=1.5e-4, 3 seeds, L4 & A100-40GB)
    ax = axes[0]
    def get_rl(src, key_list, opt, lr, steps=30):
        rows = [r for r in src[key_list] if r["opt"] == opt and abs(r["lr"] - lr) < 1e-9 and r.get("steps", 30) == steps]
        fm, fsd = mean_sd([r["final_acc"] * 100.0 for r in rows])
        kl3, _ = mean_sd([r["kl_step3"] for r in rows])
        return fm, fsd, kl3

    l4_v3 = get_rl(gpu_l4, "track_c_rlvr", "wavemuon_v3_ph", 1.5e-4)
    l4_v4 = get_rl(gpu_l4, "track_c_rlvr", "wavemuon_v4_ph", 1.5e-4)
    a4_v3 = get_rl(gpu_a40, "track_c_rlvr", "wavemuon_v3_ph", 1.5e-4)
    a4_v41 = get_rl(gpu_a40, "track_c_rlvr", "wavemuon_v41_ph", 1.5e-4)

    cats = ["NVIDIA L4 (24 GB)\n(3 seeds, 3x LR)", "NVIDIA A100 (40 GB)\n(3 seeds, 3x LR)"]
    x = np.arange(2)
    w = 0.34
    v3_means = [l4_v3[0], a4_v3[0]]
    v3_sds = [l4_v3[1], a4_v3[1]]
    v4_means = [l4_v4[0], a4_v41[0]]
    v4_sds = [l4_v4[1], a4_v41[1]]

    ax.axhline(62.5, color="#555", ls="--", lw=1.2, label="Base Model (62.5%)")
    ax.bar(x - w / 2, v3_means, yerr=v3_sds, capsize=4, width=w, color="#3498db", edgecolor="#222", lw=0.8, label="WaveMuon v3+PH (3x LR)")
    ax.bar(x + w / 2, v4_means, yerr=v4_sds, capsize=4, width=w, color="#c0392b", edgecolor="#222", lw=0.8, label="WaveMuon v4 / v4.1+PH (3x LR)")

    ax.text(x[0] - w / 2, v3_means[0] + v3_sds[0] + 2.0, f"{v3_means[0]:.2f}%\nKL3={l4_v3[2]:.3f}", ha="center", va="bottom", fontsize=6.9, color="#1a5276")
    ax.text(x[0] + w / 2, v4_means[0] + v4_sds[0] + 2.0, f"{v4_means[0]:.2f}%\nKL3={l4_v4[2]:.3f}", ha="center", va="bottom", fontsize=7.0, color="#922b21", fontweight="bold")
    ax.text(x[1] - w / 2, v3_means[1] + v3_sds[1] + 2.0, f"{v3_means[1]:.2f}%\nKL3={a4_v3[2]:.3f}", ha="center", va="bottom", fontsize=6.9, color="#1a5276")
    ax.text(x[1] + w / 2, v4_means[1] + v4_sds[1] + 2.0, f"{v4_means[1]:.2f}%\nKL3={a4_v41[2]:.3f}", ha="center", va="bottom", fontsize=7.0, color="#922b21", fontweight="bold")

    ax.annotate("+37.76 pts\n5.02x lower KL3", xy=(1 + w / 2, v4_means[1] - 8), xytext=(0.14, 10.5),
                fontsize=7.3, color="#922b21", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#c0392b", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.1))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Final Pass@1 Accuracy (%, $\\uparrow$)")
    ax.set_title("(a) Track C2: 3x-LR Shock Survival (lr=1.5e-4)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): 60-Step Qwen2.5-1.5B GRPO Trajectory (AdamW vs v3+PH vs v4.1+PH, seeds 42 & 43)
    ax = axes[1]
    ck_steps = [0, 15, 30, 45, 60]
    def get_traj(rows):
        means, sds = [], []
        for s in ck_steps:
            vals = [dict(r["acc_hist"])[s] * 100.0 for r in rows]
            m, sd = mean_sd(vals)
            means.append(m)
            sds.append(sd)
        return np.array(means), np.array(sds)

    adm_rows = gpu_a80["track1_qwen15b_60step_adamw"]
    v3_60 = [r for r in gpu_a40["track_c_rlvr"] if r.get("steps") == 60 and r["opt"] == "wavemuon_v3_ph"]
    v41_60 = [r for r in gpu_a40["track_c_rlvr"] if r.get("steps") == 60 and r["opt"] == "wavemuon_v41_ph"]

    m_ad, s_ad = get_traj(adm_rows)
    m_v3, s_v3 = get_traj(v3_60)
    m_v41, s_v41 = get_traj(v41_60)

    ax.plot(ck_steps, m_ad, "-s", color="#7f8c8d", lw=2.0, markersize=6, label="AdamW (1e-5, KL3=0.054, 17.4 GiB)")
    ax.fill_between(ck_steps, m_ad - s_ad, m_ad + s_ad, color="#7f8c8d", alpha=0.14)
    ax.plot(ck_steps, m_v3, "--^", color="#3498db", lw=2.0, markersize=6, label="v3+PH (5e-5, KL3=0.014, 18.3 GiB)")
    ax.fill_between(ck_steps, m_v3 - s_v3, m_v3 + s_v3, color="#3498db", alpha=0.14)
    ax.plot(ck_steps, m_v41, "-o", color="#c0392b", lw=2.3, markersize=6.5, label="v4.1+PH (5e-5, KL3=0.005, 18.3 GiB)")
    ax.fill_between(ck_steps, m_v41 - s_v41, m_v41 + s_v41, color="#c0392b", alpha=0.14)

    ax.annotate("v4.1 beats AdamW\nat ALL 4 checkpoints\n(10.0x lower KL3)",
                xy=(15, m_v41[1]), xytext=(16.5, 63.8),
                fontsize=7.3, color="#922b21", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0))
    ax.set_xticks(ck_steps)
    ax.set_xlim(-2, 63)
    ax.set_ylim(61.0, 82.0)
    ax.set_xlabel("GRPO Training Step (Seeds 42 & 43)")
    ax.set_ylabel("Eval Pass@1 Accuracy (%, $\\uparrow$)")
    ax.set_title("(b) 60-Step 1.5B GRPO: v4.1+PH vs AdamW & v3+PH")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(alpha=0.25)

    # Panel (c): 6.9B 64-Expert OLMoE Native GPU int8 Showcase vs v3 CPU-Offload
    ax = axes[2]
    v3_ol = {r["opt"]: r for r in gpu_v3["track_cd_rlvr"] if "olmoe" in r["model"].lower()}
    a80_ol = {r["opt"]: r for r in gpu_a80["track2_olmoe_native_int8"]}

    entries = [
        ("Muon\n(v3 offl.)", v3_ol["muon"]["opt_ms_per_step"] / 1000.0, v3_ol["muon"]["final_acc"] * 100, v3_ol["muon"]["mean_kl_last15"], "#95a5a6", True),
        ("v3+AS\n(v3 offl.)", v3_ol["wavemuon_v3_as"]["opt_ms_per_step"] / 1000.0, v3_ol["wavemuon_v3_as"]["final_acc"] * 100, v3_ol["wavemuon_v3_as"]["mean_kl_last15"], "#5dade2", True),
        ("Muon i8\n(GPU 0 offl)", a80_ol["muon_i8"]["opt_ms_per_step"] / 1000.0, a80_ol["muon_i8"]["final_acc"] * 100, a80_ol["muon_i8"]["mean_kl_last15"], "#566573", False),
        ("v4.1 i8\n(GPU 0 offl)", a80_ol["wavemuon_v41_i8"]["opt_ms_per_step"] / 1000.0, a80_ol["wavemuon_v41_i8"]["peak_acc"] * 100, a80_ol["wavemuon_v41_i8"]["mean_kl_last15"], "#e67e22", False),
        ("v4.1+AS i8\n(GPU 0 offl)", a80_ol["wavemuon_v41_as_i8"]["opt_ms_per_step"] / 1000.0, a80_ol["wavemuon_v41_as_i8"]["final_acc"] * 100, a80_ol["wavemuon_v41_as_i8"]["mean_kl_last15"], "#c0392b", False),
    ]
    x = np.arange(len(entries))
    opt_s = [e[1] for e in entries]
    cols = [e[4] for e in entries]
    hatches = ["//" if e[5] else "" for e in entries]
    bars = ax.bar(x, opt_s, width=0.58, color=cols, edgecolor="#222", lw=0.8)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    for i, e in enumerate(entries):
        if i == 3:
            sub = f"{e[1]:.2f}s\npk:{e[2]:.1f}%/f:16.4%\nKL:{e[3]:.2f}"
        else:
            sub = f"{e[1]:.2f}s\n{e[2]:.1f}%\nKL:{e[3]:.2f}"
        ax.text(i, e[1] + 0.18, sub, ha="center", va="bottom", fontsize=6.5, fontweight="bold" if i == 4 else "normal")

    ax.annotate(
        "3.55x faster opt (2.05s vs 7.29s)\n1.00x Muon i8 | 6.92 GB GPU mom\n0 MB CPU offload | 30% MoE skip",
        xy=(4, 2.055), xytext=(1.72, 5.15),
        fontsize=7.0, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="#fdf2e9", ec="#c0392b", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.2)
    ax.set_ylim(0, 9.5)
    ax.set_ylabel("Optimizer Latency per Step (seconds, $\\downarrow$)")
    ax.set_title("(c) 6.9B 64-Exp OLMoE: Native GPU int8 Showcase")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig12_v4_rlvr_and_olmoe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=str, default=None, help="Optional scratch directory for PNG previews")
    args = parser.parse_args()
    PREVIEW_DIR = args.preview_dir
    make_fig10()
    make_fig11()
    make_fig12()
    print("All WaveMuon v4 / v4.1 vector figures generated successfully!")
