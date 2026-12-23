"""
Generates 3 publication-grade WaveMuon v5 vector PDF figures directly from verified
JSON results (without modifying any existing v1/v2/v3/v4 figures fig1..fig12):
  - paper/fig13_v5_theory_and_cpu.pdf    : Tangent-quintic cascades & bf16 basin + 4-band filtration + 4-regime CPU duel
  - paper/fig14_v5_syrk_and_pretrain.pdf : Blackwell Track 0 Triton SYRK/latency/int8 + Track 1A 30M GPT + Track 1B 16-Exp MoE
  - paper/fig15_v5_rlvr_and_olmoe.pdf    : Track 2 60-step & 3x-LR 1.5B GRPO + Track 3 6.9B OLMoE <40 GiB native int8 showcase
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

with open(os.path.join(RESULTS_DIR, "bench_v5_cpu_results.json"), encoding="utf-8") as f:
    cpu_v5 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v5_gpu_results.json"), encoding="utf-8") as f:
    gpu_v5 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v41_gpu_results.json"), encoding="utf-8") as f:
    gpu_a40 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v41_final_a100_results.json"), encoding="utf-8") as f:
    gpu_a80 = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.1,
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


def eval_poly(x, coeffs):
    a, b, c = coeffs
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def eval_cascade(s, step_list):
    x = s.copy()
    outs = []
    for c in step_list:
        x = eval_poly(x, c)
        outs.append(x.copy())
    return outs


# Exact v5 polynomial definitions matching src/wavemuon.py
P_MUON = (3.4445, -4.7750, 2.0315)
P_OPT = (2.25, -2.5, 1.25)
P_NS = (1.875, -1.25, 0.375)
Q_5_12 = (5477.0 / 1445.0, -328896.0 / 36125.0, 228096.0 / 36125.0)
Q_1_2 = (29.0 / 9.0, -52.0 / 9.0, 32.0 / 9.0)
Q_3_5 = (353.0 / 128.0, -6475.0 / 1728.0, 6875.0 / 3456.0)


# =============================================================================
# FIGURE 13: v5 Theory (Tangent-Quintic Cascades + 4-Band Filtration) & CPU Duel
# =============================================================================
def make_fig13():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.75), dpi=300)

    # Panel (a): 5-step polar transfer profiles + bf16 contraction edge at s = 1.02
    ax = axes[0]
    s = np.linspace(0.0, 1.03, 600)
    y_muon = eval_cascade(s, [P_MUON] * 5)[-1]
    y_v4 = eval_cascade(s, [P_OPT] * 5)[-1]
    y_safe3 = eval_cascade(s, [P_OPT, Q_5_12, P_NS, Q_1_2, P_NS])[-1]
    y_dy4 = eval_cascade(s, [P_OPT, Q_1_2, P_NS, Q_1_2, P_NS])[-1]
    y_casc = eval_cascade(s, [P_OPT, Q_5_12, Q_1_2, Q_3_5, P_NS])[-1]

    ax.axhline(1.0, color="#7f8c8d", ls=":", lw=1.0)
    ax.axvline(1.0, color="#95a5a6", ls="--", lw=0.9)
    ax.axvspan(1.0, 1.03, color="#fadbd8", alpha=0.35, label=r"$\mathrm{bf16}$ overshoot zone ($s>1$)")

    ax.plot(s, y_muon, color="#7f8c8d", lw=1.5, ls="--", label="Muon $\\mathrm{NS}_5$ (oscillatory)")
    ax.plot(s, y_v4, color="#3498db", lw=1.8, label="v3/v4 $p_{\\mathrm{opt}}^{\\circ 5}$ (slope $57.7\\times$)")
    ax.plot(s, y_dy4, color="#27ae60", lw=2.0, label="v5 dyadic_4band ($81.0\\times$, $\\leq 1$)")
    ax.plot(s, y_safe3, color="#c0392b", lw=2.2, label="v5 safe_3band ($96.6\\times$, default)")
    ax.plot(s, y_casc, color="#8e44ad", lw=1.5, ls="-.", label="v5 cascade_3band ($142.1\\times$, opt-in)")

    # Small zoom inset around s in [0.0, 0.14] showing sharper low-mode lift
    ax_in = ax.inset_axes([0.38, 0.14, 0.56, 0.44])
    m_z = s <= 0.14
    ax_in.plot(s[m_z], y_muon[m_z], color="#7f8c8d", lw=1.2, ls="--")
    ax_in.plot(s[m_z], y_v4[m_z], color="#3498db", lw=1.4)
    ax_in.plot(s[m_z], y_dy4[m_z], color="#27ae60", lw=1.6)
    ax_in.plot(s[m_z], y_safe3[m_z], color="#c0392b", lw=1.8)
    ax_in.plot(s[m_z], y_casc[m_z], color="#8e44ad", lw=1.3, ls="-.")
    ax_in.axhline(1.0, color="#7f8c8d", ls=":", lw=0.8)
    ax_in.set_xlim(0.0, 0.14)
    ax_in.set_ylim(0.0, 1.15)
    ax_in.set_title("Low-$s$ lift ($s\\in[0,0.14]$)", fontsize=7.2, pad=2)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(alpha=0.25)

    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 1.24)
    ax.set_xlabel(r"Normalized Singular Value $s = \sigma / (\epsilon_s \|M\|_{S_8})$")
    ax.set_ylabel(r"5-Step Spectral Transfer $\Phi(s)$")
    ax.set_title("(a) Tangent-Quintic Cascades (Thm Q, 15 Matmuls)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4, bbox_to_anchor=(0.01, 0.99))
    ax.grid(alpha=0.25)

    # Panel (b): dyadic_4band 4-band non-negative wavelet filtration (0 <= F0 <= s <= Y3 <= Y5 <= 1)
    ax = axes[1]
    s1 = np.linspace(0.0, 1.0, 500)
    f0 = 2.0 * (s1 ** 3) - (s1 ** 5)
    outs_dy4 = eval_cascade(s1, [P_OPT, Q_1_2, P_NS, Q_1_2, P_NS])
    y3 = outs_dy4[2]
    y5 = outs_dy4[4]

    d0 = f0
    d1 = s1 - f0
    d2 = y3 - s1
    d3 = y5 - y3

    ax.fill_between(s1, 0, d0, color="#c0392b", alpha=0.14)
    ax.fill_between(s1, 0, d1, color="#e67e22", alpha=0.14)
    ax.fill_between(s1, 0, d2, color="#2980b9", alpha=0.14)
    ax.fill_between(s1, 0, d3, color="#27ae60", alpha=0.16)

    ax.plot(s1, d0, color="#c0392b", lw=2.1, label=r"$D_0 = 2s^3 - s^5$ (Spike high-pass)")
    ax.plot(s1, d1, color="#e67e22", lw=2.0, label=r"$D_1 = s(1-s^2)^2$ (Upper-mid)")
    ax.plot(s1, d2, color="#2980b9", lw=2.1, label=r"$D_2 = Y_3(s) - s$ (Mid-rank adapt.)")
    ax.plot(s1, d3, color="#27ae60", lw=2.2, label=r"$D_3 = Y_5(s) - Y_3(s)$ (Deep MP bulk)")
    ax.plot(s1, y5, color="#2c3e50", lw=1.4, ls="--", label=r"$\sum_{k=0}^3 D_k = Y_5(s) \leq 1$")

    ax.annotate(
        "Decouples mid-rank\nfrom deep MP noise\nin 15 matmuls!",
        xy=(0.06, float(d3[np.argmax(d3)])),
        xytext=(0.24, 0.72),
        fontsize=7.1,
        color="#1e8449",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec="#27ae60", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.0),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Normalized Singular Value $s \in [0, 1]$")
    ax.set_ylabel(r"Non-Negative Band Response $D_k(s)$")
    ax.set_title("(b) dyadic_4band Filtration (Lean 4 Thms Q & R)")
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.grid(alpha=0.25)

    # Panel (c): 3-Seed 4-Regime CPU Duel (R2 Corr-RLVR & R3 Sparse SFT Forgetting + R1/R4 summary)
    ax = axes[2]
    # Plot R2 (Correlated RLVR) and R3 (Sparse SFT) Normalized Orthogonal Forgetting vs AdamW=100%,
    # with exact task loss annotated on top of each bar!
    methods = ["AdamW", "Muon", "WaveMuonV4", "V5_safe3", "V5_dyadic4"]
    m_labels = ["AdamW", "Muon", "v4.1", "v5\nsafe3", "v5\ndyadic4"]
    cols = ["#7f8c8d", "#566573", "#3498db", "#c0392b", "#27ae60"]

    r2_base = np.mean(cpu_v5["regime2"]["AdamW"]["orth_forget"])
    r3_base = np.mean(cpu_v5["regime3"]["AdamW"]["orth_forget"])

    r2_f = [np.mean(cpu_v5["regime2"][m]["orth_forget"]) / r2_base * 100.0 for m in methods]
    r2_fsd = [np.std(cpu_v5["regime2"][m]["orth_forget"], ddof=1) / r2_base * 100.0 for m in methods]
    r2_tl = [np.mean(cpu_v5["regime2"][m]["task_loss"]) for m in methods]

    r3_f = [np.mean(cpu_v5["regime3"][m]["orth_forget"]) / r3_base * 100.0 for m in methods]
    r3_fsd = [np.std(cpu_v5["regime3"][m]["orth_forget"], ddof=1) / r3_base * 100.0 for m in methods]
    r3_tl = [np.mean(cpu_v5["regime3"][m]["task_loss"]) for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, r2_f, yerr=r2_fsd, capsize=2.5, width=w, color="#d35400", alpha=0.86,
                edgecolor="#222", lw=0.7, label="R2 Corr-RLVR Forget (% of AdamW)")
    b2 = ax.bar(x + w / 2, r3_f, yerr=r3_fsd, capsize=2.5, width=w, color="#1f618d", alpha=0.88,
                edgecolor="#222", lw=0.7, label="R3 Sparse-SFT Forget (% of AdamW)")

    for i in range(len(methods)):
        tag2 = f"{r2_f[i]:.0f}%\n({r2_tl[i]:.3f})"
        if i == 2:  # v4.1 stalled in R2
            tag2 = f"{r2_f[i]:.0f}%\n(stall\n0.51)"
        ax.text(x[i] - w / 2, r2_f[i] + r2_fsd[i] + 2.0, tag2, ha="center", va="bottom",
                fontsize=5.8, color="#935116", fontweight="bold" if i == 3 else "normal")
        ax.text(x[i] + w / 2, r3_f[i] + r3_fsd[i] + 2.0, f"{r3_f[i]:.0f}%\n({r3_tl[i]:.4f})",
                ha="center", va="bottom", fontsize=5.8, color="#154360", fontweight="bold" if i == 4 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=7.8)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Orthogonal Forgetting (% of AdamW, $\\downarrow$)")
    ax.set_title("(c) 3-Seed CPU Duel: R2 RLVR & R3 SFT (Task Loss)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.1)
    save_fig(fig, "fig13_v5_theory_and_cpu")


# =============================================================================
# FIGURE 14: Blackwell Track 0 SYRK/VRAM + Track 1A 30M GPT + Track 1B 16-Exp MoE
# =============================================================================
def make_fig14():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.75), dpi=300)

    # Panel (a): Track 0 Full 28-Layer Qwen2.5-1.5B Latency (ms) & Total GPU State (GB)
    ax = axes[0]
    q_lat = gpu_v5["track0_syrk_latency"]["qwen15b_latency_ms"]
    keys = [
        ("muon_ph_bkt", "Muon+PH\n(bkt)", "#566573"),
        ("wavemuon_v41_ph", "v4.1+PH\n(cuBLAS)", "#3498db"),
        ("v5_safe3_ph_cublas", "v5 safe3\n(cuBLAS)", "#e67e22"),
        ("v5_safe3_ph_syrk", "v5 safe3\n(SYRK)", "#c0392b"),
        ("v5_safe3_ph_syrk_alt", "v5 safe3\n(SYRK+alt)", "#922b21"),
        ("v5_dyadic4_ph_syrk", "v5 dy4\n(SYRK)", "#27ae60"),
        ("v5_safe3_ph_i8", "v5 safe3\n(all int8)", "#8e44ad"),
    ]
    ms_vals = [q_lat[k]["ms"] for k, _, _ in keys]
    gb_vals = [q_lat[k]["state_mem"]["total_gpu_mb"] / 1024.0 for k, _, _ in keys]
    lbls = [l for _, l, _ in keys]
    cols = [c for _, _, c in keys]
    muon_ms = ms_vals[0]

    x = np.arange(len(keys))
    bars = ax.bar(x, ms_vals, width=0.58, color=cols, edgecolor="#222", lw=0.75, alpha=0.90)
    ax.axhline(muon_ms, color="#2c3e50", ls="--", lw=1.1, label=f"Muon+PH ({muon_ms:.1f} ms)")
    for i, (ms_v, gb_v) in enumerate(zip(ms_vals, gb_vals)):
        ratio = ms_v / muon_ms
        top_txt = f"{ms_v:.0f}ms\n({ratio:.2f}x)"
        ax.text(i, ms_v + 5.0, top_txt, ha="center", va="bottom", fontsize=6.1,
                fontweight="bold" if i in (3, 4, 5, 6) else "normal")
        # Show GPU state GiB inside bar
        ax.text(i, ms_v * 0.48, f"{gb_v:.2f}\nGiB", ha="center", va="center",
                fontsize=6.2, color="white", fontweight="bold")

    ax.annotate(
        "Triton SYRK kernels:\n1.545x MLP | 1.403x Attn\nAll-int8: 2.02 GiB (3.43x < Muon)",
        xy=(4, ms_vals[4] + 30),
        xytext=(0.12, 315),
        fontsize=6.7,
        color="#641e16",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.8)
    ax.set_ylim(0, 385)
    ax.set_ylabel("28-Layer 1.5B Optimizer Step (ms, $\\downarrow$)")
    ax.set_title("(a) Track 0: Blackwell SYRK Latency & State GiB")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Track 1A 3-Seed 30M GPT Pretraining (A1 Clean & A2 Noisy)
    ax = axes[1]
    t1a = gpu_v5["track1_gpt30m"]
    opts_1a = [
        ("muon_ph", "Muon+PH"),
        ("v41_ph", "v4.1+PH"),
        ("v5_safe3_ph_nosn", "v5 safe3\n(no SN)"),
        ("v5_safe3_ph", "v5 safe3\n+PH"),
        ("v5_dyadic4_ph", "v5 dy4\n+PH"),
    ]
    a1_l = [t1a["A1_clean"][k]["val_loss_mean"] for k, _ in opts_1a]
    a1_s = [t1a["A1_clean"][k]["val_loss_sd"] for k, _ in opts_1a]
    a2_l = [t1a["A2_noisy"][k]["val_loss_mean"] for k, _ in opts_1a]
    a2_s = [t1a["A2_noisy"][k]["val_loss_sd"] for k, _ in opts_1a]

    p1 = [math.exp(m) for m in a1_l]
    p1e = [math.exp(m) * s for m, s in zip(a1_l, a1_s)]
    p2 = [math.exp(m) for m in a2_l]
    p2e = [math.exp(m) * s for m, s in zip(a2_l, a2_s)]

    x = np.arange(len(opts_1a))
    w = 0.36
    ax.bar(x - w / 2, p1, yerr=p1e, capsize=2.5, width=w, color="#2980b9", edgecolor="#222", lw=0.7,
           label="A1 Clean PPL ($\\downarrow$, left)")
    for xi, pv, pe in zip(x - w / 2, p1, p1e):
        ax.text(xi, pv + pe + 0.9, f"{pv:.1f}", ha="center", va="bottom", fontsize=6.4,
                color="#1a5276", fontweight="bold")
    ax.set_ylim(520, 598)
    ax.set_ylabel("A1 Clean Validation PPL ($\\downarrow$)", color="#1a5276")
    ax.tick_params(axis="y", colors="#1a5276")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x + w / 2, p2, yerr=p2e, capsize=2.5, width=w, color="#c0392b", edgecolor="#222", lw=0.7, alpha=0.88,
            label="A2 Noisy PPL ($\\downarrow$, right)")
    for xi, pv, pe in zip(x + w / 2, p2, p2e):
        ax2.text(xi, pv + pe + 3.0, f"{pv:.0f}", ha="center", va="bottom", fontsize=6.4,
                 color="#922b21", fontweight="bold")
    ax2.set_ylim(1215, 1385)
    ax2.set_ylabel("A2 Noisy Validation PPL ($\\downarrow$)", color="#922b21")
    ax2.tick_params(axis="y", colors="#922b21")

    ax.annotate(
        "-6.94 PPL from\nscale_norm_probe",
        xy=(3 - w / 2, p1[3] + p1e[3] + 7),
        xytext=(1.75, 581),
        fontsize=6.7, color="#1a5276", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1a5276", lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in opts_1a], fontsize=7.2)
    ax.set_title("(b) Track 1A: 3-Seed 30M GPT Pretraining (G4)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3)
    ax.grid(axis="y", alpha=0.2)

    # Panel (c): Track 1B 16-Expert 2D MoE (25% Label Noise, 3 seeds)
    ax = axes[2]
    t1b = gpu_v5["track1_moe16"]
    opts_1b = [
        ("muon_bkt", "Muon\n(bkt)", "#566573"),
        ("v41_as", "v4.1+AS", "#3498db"),
        ("v5_safe3_as", "v5 safe3\n+AS", "#e67e22"),
        ("v5_safe3_as_i8", "v5 safe3\n+AS+i8*", "#c0392b"),
        ("v5_dyadic4_as", "v5 dy4\n+AS", "#27ae60"),
    ]
    m_1b = [t1b[k]["val_loss_mean"] for k, _, _ in opts_1b]
    s_1b = [t1b[k]["val_loss_sd"] for k, _, _ in opts_1b]
    x = np.arange(len(opts_1b))
    ax.bar(x, m_1b, yerr=s_1b, capsize=3.5, width=0.56, color=[c for _, _, c in opts_1b],
           edgecolor="#222", lw=0.8, alpha=0.90)
    for i, (mv, sv) in enumerate(zip(m_1b, s_1b)):
        ppl_v = math.exp(mv)
        ax.text(i, mv + sv + 0.004, f"{mv:.4f}\n({ppl_v:.0f})", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold" if i == 3 else "normal",
                color="#922b21" if i == 3 else "#222")

    ax.axhline(m_1b[0], color="#566573", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in opts_1b], fontsize=7.4)
    ax.set_ylim(7.32, 7.515)
    ax.set_ylabel("Validation Loss (3-Seed Mean $\\pm$ SD, $\\downarrow$)")
    ax.set_title("(c) Track 1B: 16-Exp 2D MoE (25% Noise, G4)")
    ax.annotate(
        "#1 Overall Loss (7.4046)\nwith all-int8 state!",
        xy=(3, m_1b[3] + s_1b[3] + 0.025),
        xytext=(0.8, 7.492),
        fontsize=6.9, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fdf2e9", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.1)
    save_fig(fig, "fig14_v5_syrk_and_pretrain")


# =============================================================================
# FIGURE 15: Track 2 60-Step & 3x-LR 1.5B GRPO + Track 3 6.9B OLMoE <40 GiB
# =============================================================================
def make_fig15():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.75), dpi=300)

    t2 = gpu_v5["track2_qwen15b_grpo"]
    ck60 = [0, 15, 30, 45, 60]

    def get_traj(rows, cks):
        means, sds = [], []
        for s in cks:
            vals = [dict(r["acc_hist"])[s] * 100.0 for r in rows]
            m, sd = mean_sd(vals)
            means.append(m)
            sds.append(sd)
        return np.array(means), np.array(sds)

    # Panel (a): 60-Step Qwen2.5-1.5B GRPO (Safe LR)
    ax = axes[0]
    adm_rows = gpu_a80["track1_qwen15b_60step_adamw"]
    v41_rows = [r for r in gpu_a40["track_c_rlvr"] if r.get("steps") == 60 and r["opt"] == "wavemuon_v41_ph"]
    v5_s3_rows = [r for r in t2 if r["steps"] == 60 and r["opt"] == "v5_safe3_ph"]
    v5_d4_rows = [r for r in t2 if r["steps"] == 60 and r["opt"] == "v5_dyadic4_ph"]

    m_ad, s_ad = get_traj(adm_rows, ck60)
    m_41, s_41 = get_traj(v41_rows, ck60)
    m_s3, s_s3 = get_traj(v5_s3_rows, ck60)
    m_d4, _ = get_traj(v5_d4_rows, ck60)

    ax.plot(ck60, m_ad, "-s", color="#7f8c8d", lw=1.8, markersize=5.5, label="AdamW (A100, 2s: 75.39%)")
    ax.fill_between(ck60, m_ad - s_ad, m_ad + s_ad, color="#7f8c8d", alpha=0.12)
    ax.plot(ck60, m_41, "--^", color="#3498db", lw=1.9, markersize=5.5, label="v4.1+PH (A100, 2s: 77.34%)")
    ax.fill_between(ck60, m_41 - s_41, m_41 + s_41, color="#3498db", alpha=0.12)
    ax.plot(ck60, m_s3, "-o", color="#c0392b", lw=2.2, markersize=6.0, label="v5 safe3+PH (G4, 2s: 75.78%)")
    ax.fill_between(ck60, m_s3 - s_s3, m_s3 + s_s3, color="#c0392b", alpha=0.14)
    ax.plot(ck60, m_d4, "-D", color="#27ae60", lw=1.9, markersize=5.5, label="v5 dy4+PH (G4, s42: 74.22%, dNLL=-.005)")

    ax.annotate(
        "s=43 hits 78.91%\nKL3=0.0051 (10.7x < AdamW)",
        xy=(60, m_s3[-1]), xytext=(21, 63.4),
        fontsize=6.8, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xticks(ck60)
    ax.set_xlim(-2, 63)
    ax.set_ylim(61.0, 82.8)
    ax.set_xlabel("GRPO Training Step")
    ax.set_ylabel("Eval Pass@1 Accuracy (%, $\\uparrow$)")
    ax.set_title("(a) Track 2A: 60-Step 1.5B GRPO (Safe LR)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)
    ax.grid(alpha=0.25)

    # Panel (b): 30-Step 3x-LR Shock Test (lr=1.5e-4, Seed 42)
    ax = axes[1]
    ck30 = [0, 15, 30]
    r_v3_3x = [r for r in gpu_a40["track_c_rlvr"] if r["opt"] == "wavemuon_v3_ph" and abs(r["lr"] - 1.5e-4) < 1e-9 and r["seed"] == 42]
    r_v41_3x = [r for r in gpu_a40["track_c_rlvr"] if r["opt"] == "wavemuon_v41_ph" and abs(r["lr"] - 1.5e-4) < 1e-9 and r["seed"] == 42]
    r_s3_3x = [r for r in t2 if r["opt"] == "v5_safe3_ph" and abs(r["lr"] - 1.5e-4) < 1e-9]
    r_d4_3x = [r for r in t2 if r["opt"] == "v5_dyadic4_ph" and abs(r["lr"] - 1.5e-4) < 1e-9]

    y_v3_3x, _ = get_traj(r_v3_3x, ck30)
    y_v41_3x, _ = get_traj(r_v41_3x, ck30)
    y_s3_3x, _ = get_traj(r_s3_3x, ck30)
    y_d4_3x, _ = get_traj(r_d4_3x, ck30)

    ax.axhline(62.5, color="#555", ls=":", lw=1.1, label="Base Model (62.50%)")
    ax.plot(ck30, y_v3_3x, ":x", color="#7f8c8d", lw=1.8, markersize=6.5, label="v3+PH (A100: 1.56% collapse)")
    ax.plot(ck30, y_v41_3x, "--^", color="#3498db", lw=2.0, markersize=6.0, label="v4.1+PH (A100: 67.97%)")
    ax.plot(ck30, y_d4_3x, "-D", color="#27ae60", lw=1.9, markersize=5.8, label="v5 dy4+PH (G4: 70.31% -> 56.25%)")
    ax.plot(ck30, y_s3_3x, "-o", color="#c0392b", lw=2.4, markersize=6.5, label="v5 safe3+PH (G4: 70.31% #1)")

    ax.annotate(
        "v5 safe3 #1: 70.31%\n(+2.34 pp vs v4.1,\n+68.75 pp vs v3!)",
        xy=(30, y_s3_3x[-1]), xytext=(11.5, 25.0),
        fontsize=6.9, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
    )
    ax.set_xticks(ck30)
    ax.set_xlim(-1.5, 32)
    ax.set_ylim(-3, 86)
    ax.set_xlabel("GRPO Step (3x-LR Shock, lr=1.5e-4, Seed 42)")
    ax.set_ylabel("Eval Pass@1 Accuracy (%, $\\uparrow$)")
    ax.set_title("(b) Track 2B: 3x-LR Shock Survival (Seed 42)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax.grid(alpha=0.25)

    # Panel (c): Track 3 6.9B 64-Expert OLMoE Native <40 GiB GPU int8 Showcase
    ax = axes[2]
    a80_ol = {r["opt"]: r for r in gpu_a80["track2_olmoe_native_int8"]}
    v5_ol = {r["opt"]: r for r in gpu_v5["track3_olmoe_v5_native_int8"]}

    entries = [
        ("Muon i8\n(A100 ref)", a80_ol["muon_i8"]["final_acc"] * 100.0, a80_ol["muon_i8"]["peak_vram_mb"] / 1024.0,
         a80_ol["muon_i8"]["mean_kl_last15"], "#566573"),
        ("v4.1+AS i8\n(A100 ref)", a80_ol["wavemuon_v41_as_i8"]["final_acc"] * 100.0, a80_ol["wavemuon_v41_as_i8"]["peak_vram_mb"] / 1024.0,
         a80_ol["wavemuon_v41_as_i8"]["mean_kl_last15"], "#3498db"),
        ("v5 safe3+AS\n(G4, all-i8)", v5_ol["v5_as_i8"]["final_acc"] * 100.0, v5_ol["v5_as_i8"]["peak_vram_mb"] / 1024.0,
         v5_ol["v5_as_i8"]["mean_kl_last15"], "#e67e22"),
        ("v5 dy4+AS\n(G4, all-i8)", v5_ol["v5_dyadic4_as_i8"]["final_acc"] * 100.0, v5_ol["v5_dyadic4_as_i8"]["peak_vram_mb"] / 1024.0,
         v5_ol["v5_dyadic4_as_i8"]["mean_kl_last15"], "#c0392b"),
    ]
    x = np.arange(len(entries))
    w = 0.36
    accs = [e[1] for e in entries]
    vrams = [e[2] for e in entries]
    kls = [e[3] for e in entries]
    cols = [e[4] for e in entries]

    ax.bar(x - w / 2, accs, width=w, color=cols, edgecolor="#222", lw=0.8, alpha=0.92, label="Final Pass@1 (%, left)")
    for i, (ac, kl) in enumerate(zip(accs, kls)):
        extra = "\n(pk 21.9)" if i == 2 else ""
        ax.text(x[i] - w / 2, ac + 0.45, f"{ac:.2f}%{extra}\nKL:{kl:.2f}", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold" if i == 3 else "normal", color="#922b21" if i == 3 else "#222")
    ax.set_ylim(0, 33.5)
    ax.set_ylabel("Final Pass@1 Accuracy (%, $\\uparrow$)", color="#922b21")
    ax.tick_params(axis="y", colors="#922b21")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    vram_cols = ["#95a5a6", "#e74c3c", "#27ae60", "#1e8449"]
    ax2.bar(x + w / 2, vrams, width=w, color=vram_cols, edgecolor="#222", lw=0.8, alpha=0.80, hatch="//",
            label="Peak VRAM (GiB, right)")
    ax2.axhline(40.0, color="#c0392b", ls="--", lw=1.3, label="40.0 GiB Single-GPU Cap")
    for i, vr in enumerate(vrams):
        y_off = 0.28 if vr > 40.0 else -1.85
        t_col = "#922b21" if vr > 40.0 else "white"
        ax2.text(x[i] + w / 2, vr + y_off, f"{vr:.2f}\nGiB", ha="center", va="bottom" if vr > 40.0 else "top",
                 fontsize=6.0, fontweight="bold", color=t_col)
    ax2.set_ylim(24.5, 45.8)
    ax2.set_ylabel("Peak Training VRAM (GiB, $\\downarrow$)", color="#145a32")
    ax2.tick_params(axis="y", colors="#145a32")

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.0)
    ax.set_title("(c) Track 3: 6.9B OLMoE <40 GiB Showcase (s=42)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout(w_pad=2.1)
    save_fig(fig, "fig15_v5_rlvr_and_olmoe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=str, default=None, help="Optional scratch directory for PNG previews")
    args = parser.parse_args()
    PREVIEW_DIR = args.preview_dir
    make_fig13()
    make_fig14()
    make_fig15()
    print("All WaveMuon v5 vector figures generated successfully!")
