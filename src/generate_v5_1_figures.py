"""
Generates 3 publication-grade WaveMuon v5.1.0 vector PDF figures directly from verified
JSON results (without modifying any existing v1-v5.0 figures fig1..fig15):
  - paper/fig16_v5_1_theory_and_cpu.pdf       : 3-step N3 cubic-stabilized nonic cascade + octave 4-band pyramid + 3-seed CPU ablation
  - paper/fig17_v5_1_roofline_and_pretrain.pdf: A100 Track 0 kernel speedups + 1.5B/7B latency & state + Track 1A/1B 3-seed pretraining & MoE
  - paper/fig18_v5_1_rlvr_and_olmoe.pdf       : A100 Track 2A Qwen2.5-1.5B 60-step GRPO + 3x-LR shock + Track 3 6.9B OLMoE <40 GiB int8 GRPO
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(REPO_ROOT, "paper")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
PREVIEW_DIR = None

with open(os.path.join(RESULTS_DIR, "bench_v5_1_cpu_results.json"), encoding="utf-8") as f:
    cpu_v51 = json.load(f)
with open(os.path.join(RESULTS_DIR, "exp_v5_1_gpu_results.json"), encoding="utf-8") as f:
    gpu_v51 = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.9,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.6,
    "legend.fontsize": 6.8,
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
        fig.savefig(png_path, bbox_inches="tight", dpi=180)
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
    for c in step_list:
        x = eval_poly(x, c)
    return x


def eval_n3_step(x, d3, d4):
    e = 1.0 - x * x
    e2 = e * e
    return x * (1.0 + 0.5 * e + 0.375 * e2 + e2 * (d3 * e + d4 * e2))


# Exact polynomial constants matching src/wavemuon.py & lean/WaveMuon.lean
P_MUON = (3.4445, -4.7750, 2.0315)
P_OPT = (2.25, -2.5, 1.25)
P_NS = (1.875, -1.25, 0.375)
Q_5_12 = (5477.0 / 1445.0, -328896.0 / 36125.0, 228096.0 / 36125.0)
Q_1_2 = (29.0 / 9.0, -52.0 / 9.0, 32.0 / 9.0)

N3_D3_THIRD = -135.0 / 16.0
N3_D4_THIRD = 23571.0 / 2048.0
N3_D3_HALF = -35.0 / 27.0
N3_D4_HALF = 82.0 / 27.0


# =============================================================================
# FIGURE 16: v5.1.0 Theory (N3 Nonic Cascade + Octave 4-Band) & CPU Ablation
# =============================================================================
def make_fig16():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.85), dpi=300)

    # Panel (a): Transfer curves on [0, 1.08]
    ax = axes[0]
    s = np.linspace(0.0, 1.08, 700)
    y_muon = eval_cascade(s, [P_MUON] * 5)
    y_safe3 = eval_cascade(s, [P_OPT, Q_5_12, P_NS, Q_1_2, P_NS])
    y_dy4 = eval_cascade(s, [P_OPT, Q_1_2, P_NS, Q_1_2, P_NS])
    y1 = eval_n3_step(s, N3_D3_THIRD, N3_D4_THIRD)
    y2 = eval_n3_step(y1, N3_D3_THIRD, N3_D4_THIRD)
    y_n3 = eval_n3_step(y2, N3_D3_HALF, N3_D4_HALF)

    ax.axhline(1.0, color="#7f8c8d", ls=":", lw=1.0)
    ax.axvline(1.0, color="#95a5a6", ls="--", lw=0.9)
    ax.axvspan(1.0, 1.08, color="#fadbd8", alpha=0.35, label=r"$\mathrm{bf16}$ overshoot zone ($s > 1$)")

    ax.plot(s, y_muon, color="#7f8c8d", lw=1.4, ls="--", label=r"Muon $\mathrm{NS}_5$ (oscillatory)")
    ax.plot(s, y_dy4, color="#3498db", lw=1.7, label=r"v5.0 dyadic_4band ($81.0\times$)")
    ax.plot(s, y_safe3, color="#e67e22", lw=1.8, ls="-.", label=r"v5.0 safe_3band ($96.6\times$)")
    ax.plot(s, y_n3, color="#c0392b", lw=2.3, label=r"v5.1 $\mathbf{N3}$ ($88.5\times$, 3 steps, $\leq 1$)")

    # Zoom inset on low singular values [0, 0.12]
    ax_in = ax.inset_axes([0.39, 0.13, 0.56, 0.45])
    mz = s <= 0.12
    ax_in.plot(s[mz], y_muon[mz], color="#7f8c8d", lw=1.2, ls="--")
    ax_in.plot(s[mz], y_dy4[mz], color="#3498db", lw=1.4)
    ax_in.plot(s[mz], y_safe3[mz], color="#e67e22", lw=1.4, ls="-.")
    ax_in.plot(s[mz], y_n3[mz], color="#c0392b", lw=1.9)
    ax_in.axhline(1.0, color="#7f8c8d", ls=":", lw=0.8)
    ax_in.set_xlim(0.0, 0.12)
    ax_in.set_ylim(0.0, 1.15)
    ax_in.set_title(r"Low-$s$ lift ($s \in [0, 0.12]$)", fontsize=7.1, pad=2)
    ax_in.tick_params(labelsize=6.6)
    ax_in.grid(alpha=0.25)

    ax.annotate(
        r"$|Y_3(1.05)-1| = 1.45{\times}10^{-11}$",
        xy=(1.05, 1.0), xytext=(0.39, 0.80),
        fontsize=6.5, color="#922b21", fontweight="bold", zorder=10,
        bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#c0392b", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    ax.set_xlim(0.0, 1.08)
    ax.set_ylim(0.0, 1.28)
    ax.set_xlabel(r"Normalized Singular Value $s = \sigma / (\epsilon_s \|M\|_{S_8})$")
    ax.set_ylabel(r"Spectral Transfer $\Phi(s)$")
    ax.set_title("(a) 3-Step N3 Nonic Cascade (Lean 4 Thm U)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.grid(alpha=0.25)

    # Panel (b): Unified Octave 4-Band Pyramid [F0, s, Y2, Y3]
    ax = axes[1]
    s1 = np.linspace(0.0, 1.0, 500)
    f0 = 2.0 * (s1 ** 3) - (s1 ** 5)
    y1_1 = eval_n3_step(s1, N3_D3_THIRD, N3_D4_THIRD)
    y2_1 = eval_n3_step(y1_1, N3_D3_THIRD, N3_D4_THIRD)
    y3_1 = eval_n3_step(y2_1, N3_D3_HALF, N3_D4_HALF)

    d0 = f0
    d1 = s1 - f0
    d2 = y2_1 - s1
    d3 = y3_1 - y2_1

    ax.fill_between(s1, 0, d0, color="#c0392b", alpha=0.14)
    ax.fill_between(s1, 0, d1, color="#e67e22", alpha=0.14)
    ax.fill_between(s1, 0, d2, color="#2980b9", alpha=0.14)
    ax.fill_between(s1, 0, d3, color="#27ae60", alpha=0.18)

    ax.plot(s1, d0, color="#c0392b", lw=2.0, label=r"$D_0 = 2s^3 - s^5$ (Spike)")
    ax.plot(s1, d1, color="#e67e22", lw=2.0, label=r"$D_1 = s(1-s^2)^2$ (Upper-mid)")
    ax.plot(s1, d2, color="#2980b9", lw=2.1, label=r"$D_2 = Y_2(s) - s$ (Mid, $24.5\times$)")
    ax.plot(s1, d3, color="#27ae60", lw=2.2, label=r"$D_3 = Y_3(s) - Y_2(s)$ (Deep MP, $88.5\times$)")
    ax.plot(s1, y3_1, color="#2c3e50", lw=1.4, ls="--", label=r"$\sum_{k=0}^3 D_k = Y_3(s) \leq 1$")

    ax.annotate(
        "Exact 4-band ordering\n" r"$0 \leq F_0 \leq s \leq Y_2 \leq Y_3 \leq 1$" "\n(min$_{[0.02,1]} Y_3 = 0.9693$)",
        xy=(0.04, float(d3[np.argmax(d3)])),
        xytext=(0.24, 0.72),
        fontsize=6.7, color="#1e8449", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec="#27ae60", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.0),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Normalized Singular Value $s \in [0, 1]$")
    ax.set_ylabel(r"Non-Negative Band Response $D_k(s)$")
    ax.set_title("(b) N3 Octave 4-Band Pyramid (Thms U & V)")
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.grid(alpha=0.25)

    # Panel (c): 3-Seed CPU Ablation — R2 Corr-RLVR & R2_3xLR Orthogonal Forgetting (% of AdamW)
    ax = axes[2]
    methods = ["AdamW", "Muon", "Muon_N3", "NorMuon", "V5_safe3", "V51_n3_only", "V51_full"]
    m_lbls = ["AdamW", "Muon\nNS5", "Muon\nN3", "Nor\nMuon", "v5.0\nsafe3", "v5.1\nN3-only", "v5.1\nfull"]

    r2_base = float(np.mean(cpu_v51["regime2"]["AdamW"]["orth_forget"]))
    r2s_base = float(np.mean(cpu_v51["regime2_3xLR"]["AdamW"]["orth_forget"]))

    r2_m = [mean_sd(cpu_v51["regime2"][m]["orth_forget"])[0] / r2_base * 100.0 for m in methods]
    r2_s = [mean_sd(cpu_v51["regime2"][m]["orth_forget"])[1] / r2_base * 100.0 for m in methods]
    r2s_m = [mean_sd(cpu_v51["regime2_3xLR"][m]["orth_forget"])[0] / r2s_base * 100.0 for m in methods]
    r2s_s = [mean_sd(cpu_v51["regime2_3xLR"][m]["orth_forget"])[1] / r2s_base * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.37
    ax.bar(x - w / 2, r2_m, yerr=r2_s, capsize=2.0, width=w, color="#1f618d", alpha=0.88,
           edgecolor="#222", lw=0.65, label="R2 Corr-RLVR (% of AdamW)")
    ax.bar(x + w / 2, r2s_m, yerr=r2s_s, capsize=2.0, width=w, color="#c0392b", alpha=0.86,
           edgecolor="#222", lw=0.65, label=r"R2 $3\times$-LR (% of AdamW)")

    for i in range(len(methods)):
        ax.text(x[i] - w / 2, r2_m[i] + r2_s[i] + 1.8, f"{r2_m[i]:.0f}%", ha="center", va="bottom",
                fontsize=5.6, color="#154360", fontweight="bold" if i == 6 else "normal")
        ax.text(x[i] + w / 2, r2s_m[i] + r2s_s[i] + 1.8, f"{r2s_m[i]:.0f}%", ha="center", va="bottom",
                fontsize=5.6, color="#922b21", fontweight="bold" if i == 6 else "normal")

    ax.annotate(
        r"$10.2\times$ less forget" "\nvs AdamW",
        xy=(6 + w / 2, r2s_m[6] + r2s_s[6] + 7.5),
        xytext=(4.75, 42),
        fontsize=6.5, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#c0392b", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=7.0)
    ax.set_ylim(0, 122)
    ax.set_ylabel(r"Orthogonal Forgetting (% of AdamW, $\downarrow$)")
    ax.set_title("(c) 3-Seed CPU Ablation: R2 & R2 $3\\times$-LR Forget")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    save_fig(fig, "fig16_v5_1_theory_and_cpu")


# =============================================================================
# FIGURE 17: A100 Track 0 Kernel Speedups + 1.5B/7B Roofline + Track 1A/1B
# =============================================================================
def make_fig17():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.95), dpi=300)

    t0 = gpu_v51["track0_v51_roofline"]

    # Panel (a): Standalone Kernel Speedups (N3-Triton vs NS5 + Triton Quant vs PyTorch Eager)
    ax = axes[0]
    n3_b = t0["n3_kernel_bench"]
    tq_b = t0["triton_quant_bench"]

    labels_n3 = [
        ("1.5B_MLP_8x1536x8960", "N3: 1.5B MLP"),
        ("7B_MLP_4x4096x11008", "N3: 7B MLP"),
        ("OLMoE_Exp_16x1024x2048", "N3: OLMoE Exp"),
        ("1.5B_Attn_28x1536x1536", "N3: 1.5B Attn"),
        ("1.5B_PH_64x128x1536", "N3: 1.5B PH*"),
    ]
    labels_tq = [
        ("OLMoE_16x1024x2048_r64", "Q: OLMoE i8"),
        ("7B_Attn_4096x4096_r128", "Q: 7B Attn i8"),
        ("MLP_1536x8960_contig", "Q: 1.5B MLP"),
        ("Embed_151936x1536_aux_i8", "Q: 152k Embed"),
        ("MLP_8960x1536_pre_tr", "Q: MLP pre-T"),
    ]

    all_lbls = [l for _, l in labels_n3] + [l for _, l in labels_tq]
    all_sp = [n3_b[k]["speedup_vs_ns5"] for k, _ in labels_n3] + [tq_b[k]["speedup"] for k, _ in labels_tq]
    all_cols = ["#c0392b" if v >= 1.0 else "#95a5a6" for v in all_sp[:5]] + ["#1f618d"] * 5

    y = np.arange(len(all_lbls))
    ax.barh(y, all_sp, height=0.66, color=all_cols, edgecolor="#222", lw=0.65, alpha=0.90)
    ax.axvline(1.0, color="#2c3e50", ls="--", lw=1.0, label="Baseline (1.0x)")
    ax.axhline(4.5, color="#bdc3c7", ls=":", lw=0.9)

    for i, v in enumerate(all_sp):
        ax.text(v + 0.35, i, f"{v:.2f}x", va="center", ha="left", fontsize=6.5, fontweight="bold",
                color="#7b241c" if i < 4 else ("#566573" if i == 4 else "#154360"))

    ax.set_yticks(y)
    ax.set_yticklabels(all_lbls, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 21.2)
    ax.set_xlabel(r"Speedup Factor ($\times$, higher is faster)")
    ax.set_title("(a) A100 Track 0: Standalone Triton Speedups")
    ax.text(10.6, 0.65, "N3-Triton vs cuBLAS NS5\n(*m=128 launch-bound)", fontsize=5.8, color="#7b241c",
            bbox=dict(boxstyle="round,pad=0.18", fc="#fdedec", ec="#c0392b", lw=0.6))
    ax.text(12.2, 9.0, "Triton int8 / log2-u8\nvs PyTorch eager", fontsize=5.8, color="#154360",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ebf5fb", ec="#1f618d", lw=0.6))
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): Track 0 Full 1.5B (28L) & 7B (4L-slice) Step Latency + State GB
    ax = axes[1]
    q15 = t0["qwen15b_latency_ms"]
    l7b = t0["llama7b_slice_latency_ms"]
    cfg_rows = [
        ("muon_ph_bkt", "Muon\nNS5", "#566573"),
        ("muon_n3_ph_bkt", "Muon\nN3", "#7f8c8d"),
        ("v5_safe3_ph_cu", "v5.0\nsafe3", "#e67e22"),
        ("v5_safe3_ph_i8", "v5.0\ni8", "#d35400"),
        ("v51_ph_triton", "v5.1\nfp32", "#3498db"),
        ("v51_ph_i8_fused", "v5.1\ni8-fused", "#c0392b"),
    ]
    l7_key_map = {
        "muon_ph_bkt": "muon_ph_bkt",
        "muon_n3_ph_bkt": "muon_n3_ph_bkt",
        "v5_safe3_ph_cu": "v5_safe3_ph",
        "v5_safe3_ph_i8": None,
        "v51_ph_triton": "v51_ph_triton",
        "v51_ph_i8_fused": "v51_ph_i8_fused",
    }

    x = np.arange(len(cfg_rows))
    w = 0.37
    ms_15 = [q15[k]["ms"] for k, _, _ in cfg_rows]
    gb_15 = [q15[k]["state_mem"]["total_gpu_mb"] / 1024.0 for k, _, _ in cfg_rows]
    ms_7b = [l7b[l7_key_map[k]]["ms_4layers"] if l7_key_map[k] else 0.0 for k, _, _ in cfg_rows]

    bars1 = ax.bar(x - w / 2, ms_15, width=w, color="#1f618d", alpha=0.88, edgecolor="#222", lw=0.65, label="1.5B (28L) step ms")
    bars2 = ax.bar(x + w / 2, ms_7b, width=w, color="#c0392b", alpha=0.86, edgecolor="#222", lw=0.65, label="7B (4L slice) step ms")

    for i in range(len(cfg_rows)):
        ax.text(x[i] - w / 2, ms_15[i] + 6, f"{ms_15[i]:.0f}\n({gb_15[i]:.1f}Gi)", ha="center", va="bottom",
                fontsize=5.3, color="#154360", fontweight="bold" if i == 5 else "normal")
        if ms_7b[i] > 0:
            ax.text(x[i] + w / 2, ms_7b[i] + 6, f"{ms_7b[i]:.0f}", ha="center", va="bottom",
                    fontsize=5.6, color="#922b21", fontweight="bold" if i in (1, 5) else "normal")

    ax.axhline(l7b["muon_ph_bkt"]["ms_4layers"], color="#c0392b", ls=":", lw=0.85, alpha=0.55)
    ax.annotate(
        "7B: 1.13x faster than NS5\n(3.34x smaller state)",
        xy=(5 + w / 2, ms_7b[5] + 24), xytext=(3.60, 442),
        fontsize=5.8, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fdedec", ec="#c0392b", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in cfg_rows], fontsize=6.9)
    ax.set_ylim(0, 520)
    ax.set_ylabel(r"Optimizer Step Latency (ms, $\downarrow$)")
    ax.set_title("(b) A100 Track 0: 1.5B & 7B Latency (State GiB)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Track 1A & 1B Same-Hardware A100 3-Seed Pretraining (Delta vs Muon+PH)
    ax = axes[2]
    a1 = gpu_v51["track1_gpt30m"]["A1_clean"]
    a2 = gpu_v51["track1_gpt30m"]["A2_noisy"]
    moe = gpu_v51["track1_moe16"]

    opts_c = [
        ("adamw", "AdamW\n(best)"),
        ("muon_ph", "Muon\nNS5"),
        ("muon_n3_ph", "Muon\nN3"),
        ("v5_safe3_ph", "v5.0\nsafe3"),
        ("v51_ph", "v5.1\nfp32"),
        ("v51_ph_i8", "v5.1\ni8"),
    ]
    a1_keys = ["adamw_1e-3", "muon_ph", "muon_n3_ph", "v5_safe3_ph", "v51_ph", "v51_ph_i8"]
    a2_keys = ["adamw_3e-4", "muon_ph", "muon_n3_ph", "v5_safe3_ph", "v51_ph", "v51_ph_i8"]
    moe_keys = ["adamw_1e-3", "muon_bkt", "muon_n3_bkt", "v5_safe3_as", "v51_as", "v51_as_i8"]

    # Plot Delta Val Loss relative to Muon (NS5) so all 3 regimes share one crisp scale!
    base_a1 = a1["muon_ph"]["val_loss_mean"]
    base_a2 = a2["muon_ph"]["val_loss_mean"]
    base_m = moe["muon_bkt"]["val_loss_mean"]

    d_a1 = [a1[k]["val_loss_mean"] - base_a1 for k in a1_keys]
    s_a1 = [a1[k]["val_loss_sd"] for k in a1_keys]
    d_a2 = [a2[k]["val_loss_mean"] - base_a2 for k in a2_keys]
    s_a2 = [a2[k]["val_loss_sd"] for k in a2_keys]
    d_m = [moe[k]["val_loss_mean"] - base_m for k in moe_keys]
    s_m = [moe[k]["val_loss_sd"] for k in moe_keys]

    xc = np.arange(len(opts_c))
    wc = 0.26
    ax.axhline(0.0, color="#2c3e50", ls="--", lw=0.9)
    ax.bar(xc - wc, d_a1, yerr=s_a1, capsize=1.8, width=wc, color="#27ae60", alpha=0.88, edgecolor="#222", lw=0.6, label="A1 Clean (vs Muon+PH)")
    ax.bar(xc, d_a2, yerr=s_a2, capsize=1.8, width=wc, color="#2980b9", alpha=0.88, edgecolor="#222", lw=0.6, label="A2 Noisy (vs Muon+PH)")
    ax.bar(xc + wc, d_m, yerr=s_m, capsize=1.8, width=wc, color="#8e44ad", alpha=0.86, edgecolor="#222", lw=0.6, label="16-Exp MoE (vs Muon)")

    # Clip AdamW bar top for visual clarity and annotate exact value
    ax.annotate(f"A1: +{d_a1[0]:.2f}\nA2: +{d_a2[0]:.2f}\nMoE: +{d_m[0]:.2f}",
                xy=(0, 0.125), xytext=(0.45, 0.088),
                fontsize=5.6, color="#34495e",
                bbox=dict(boxstyle="round,pad=0.15", fc="#f4f6f7", ec="#7f8c8d", lw=0.6))
    ax.annotate("v5.1 #1 A1 (-0.067)\n& #1 MoE (-0.005)",
                xy=(4 - wc, d_a1[4] - 0.003), xytext=(2.85, -0.105),
                fontsize=5.8, color="#1e8449", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec="#27ae60", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.85))

    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in opts_c], fontsize=6.9)
    ax.set_ylim(-0.122, 0.135)
    ax.set_ylabel(r"$\Delta$ Val Loss vs Muon NS5 ($\downarrow$ better)")
    ax.set_title("(c) A100 Track 1: 3-Seed Pretrain & 16-Exp MoE")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    save_fig(fig, "fig17_v5_1_roofline_and_pretrain")


# =============================================================================
# FIGURE 18: A100 Track 2 Qwen2.5-1.5B GRPO + 3x-LR Shock + Track 3 OLMoE
# =============================================================================
def make_fig18():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.95), dpi=300)

    grpo = gpu_v51["track2_qwen15b_grpo"]
    olmoe = gpu_v51["track3_olmoe_v51_native_int8"]

    def find_run(opt, lr, seed=42):
        for r in grpo:
            if r["opt"] == opt and abs(r["lr"] - lr) < 1e-8 and r["seed"] == seed:
                return r
        raise KeyError((opt, lr, seed))

    # Panel (a): Track 2A Qwen2.5-1.5B 60-step GRPO (s=42)
    ax = axes[0]
    rows_2a = [
        ("v51_ph_i8", 5e-5, "v5.1\ni8", "#c0392b"),
        ("v51_ph", 5e-5, "v5.1\nfp32", "#e74c3c"),
        ("v5_safe3_ph", 5e-5, "v5.0\nsafe3", "#e67e22"),
        ("adamw_8bit", 1e-5, "bnb\n8b-AW", "#2980b9"),
        ("adamw_fused", 1e-5, "AdamW\n1e-5", "#5dade2"),
        ("normuon", 5e-5, "Nor\nMuon", "#8e44ad"),
        ("muon_ph", 5e-5, "Muon\nNS5", "#7f8c8d"),
        ("muon_n3_ph", 5e-5, "Muon\nN3", "#566573"),
        ("adamw_fused", 3e-5, "AdamW\n3e-5", "#bdc3c7"),
    ]
    finals = [find_run(o, lr)["final_acc"] * 100.0 for o, lr, _, _ in rows_2a]
    vrams = [find_run(o, lr)["peak_train_vram_mb"] / 1024.0 for o, lr, _, _ in rows_2a]
    cols = [c for _, _, _, c in rows_2a]
    lbls = [l for _, _, l, _ in rows_2a]

    x = np.arange(len(rows_2a))
    ax.bar(x, finals, width=0.68, color=cols, edgecolor="#222", lw=0.65, alpha=0.90)
    ax.axhline(62.50, color="#2c3e50", ls="--", lw=1.0, label="Base model (62.50%)")

    for i, (fv, vr) in enumerate(zip(finals, vrams)):
        lbl = f"{fv:.1f}%"
        if i in (0, 3):
            lbl = f"{fv:.1f}%\n{vr:.1f}GiB"
        ax.text(i, fv + 1.4, lbl, ha="center", va="bottom", fontsize=5.3,
                fontweight="bold" if i in (0, 1) else "normal",
                color="#922b21" if i in (0, 1) else "#2c3e50")

    ax.annotate(
        "s=43: 75.0%\n(2-seed: 77.0%)",
        xy=(1, 78.9), xytext=(2.4, 88.5),
        fontsize=5.6, color="#922b21",
        bbox=dict(boxstyle="round,pad=0.16", fc="#fdedec", ec="#c0392b", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.2)
    ax.set_ylim(0, 99)
    ax.set_ylabel(r"Final Pass@1 Accuracy (%, $\uparrow$)")
    ax.set_title("(a) A100 Track 2A: Qwen2.5-1.5B GRPO (60 steps)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Track 2A 3x-LR Shock (1.5e-4, T=30, s=42)
    ax = axes[1]
    shock_rows = [
        ("v51_ph", "v5.1\nfp32", "#c0392b"),
        ("v5_safe3_ph", "v5.0\nsafe3", "#e67e22"),
        ("muon_n3_ph", "Muon\nN3", "#566573"),
    ]
    sh_final = [find_run(o, 1.5e-4)["final_acc"] * 100.0 for o, _, _ in shock_rows]
    sh_kl15 = [find_run(o, 1.5e-4)["mean_kl_last15"] for o, _, _ in shock_rows]
    sh_dnll = [find_run(o, 1.5e-4)["nll_forgetting"] for o, _, _ in shock_rows]
    sh_lbl = [l for _, l, _ in shock_rows]
    sh_col = [c for _, _, c in shock_rows]

    xs = np.arange(len(shock_rows))
    ax.bar(xs - 0.19, sh_final, width=0.36, color=sh_col, edgecolor="#222", lw=0.7, alpha=0.92, label=r"Final Pass@1 (%, $\uparrow$)")
    ax.axhline(62.50, color="#2c3e50", ls="--", lw=1.0, label="Base (62.50%)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xs + 0.19, sh_kl15, width=0.36, color="#2e86c1", edgecolor="#222", lw=0.7, alpha=0.78, hatch="//", label=r"Mean $\mathrm{KL}_{15}$ ($\downarrow$)")

    for i in range(len(shock_rows)):
        ax.text(xs[i] - 0.19, sh_final[i] + 1.5, f"{sh_final[i]:.1f}%\nΔ{sh_dnll[i]:+.3f}", ha="center", va="bottom",
                fontsize=6.1, fontweight="bold" if i == 0 else "normal", color="#922b21" if i == 0 else "#2c3e50")
        ax2.text(xs[i] + 0.19, sh_kl15[i] + 0.015, f"{sh_kl15[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.1, color="#154360", fontweight="bold" if i == 0 else "normal")

    ax.annotate(
        "+18.8 pp & ~2x\nlower KL vs v5.0",
        xy=(0 - 0.19, sh_final[0] + 9.0), xytext=(0.35, 69),
        fontsize=6.2, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#c0392b", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(sh_lbl, fontsize=7.6)
    ax.set_ylim(0, 82)
    ax2.set_ylim(0, 0.80)
    ax.set_ylabel(r"Final Pass@1 Accuracy (%)")
    ax2.set_ylabel(r"Mean $\mathrm{KL}_{15}$ Divergence", color="#154360")
    ax2.tick_params(axis="y", labelcolor="#154360")
    ax.set_title(r"(b) A100 $3\times$-LR Shock ($1.5{\times}10^{-4}$, 30 steps)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Track 3 6.9B OLMoE Native <40 GiB int8 GRPO (0 MB CPU offload)
    ax = axes[2]
    om_map = {r["opt"]: r for r in olmoe}
    om_rows = [
        ("v51_as_i8", "v5.1\nas_i8\n(8.1 GB st.)", "#c0392b"),
        ("v5_as_i8", "v5.0\nas_i8\n(8.6 GB st.)", "#e67e22"),
        ("adamw_8bit", "bnb\n8b-AdamW\n(14.1 GB st.)", "#2980b9"),
    ]
    om_final = [om_map[k]["final_acc"] * 100.0 for k, _, _ in om_rows]
    om_train = [om_map[k]["peak_train_vram_mb"] / 1024.0 for k, _, _ in om_rows]
    om_peak = [om_map[k]["peak_vram_mb"] / 1024.0 for k, _, _ in om_rows]
    om_kl = [om_map[k]["mean_kl_last15"] for k, _, _ in om_rows]
    om_lbl = [l for _, l, _ in om_rows]

    xo = np.arange(len(om_rows))
    ax.bar(xo - 0.19, om_train, width=0.34, color="#27ae60", alpha=0.86, edgecolor="#222", lw=0.7, label="Live Train VRAM (GiB)")
    ax.bar(xo + 0.19, om_peak, width=0.34, color="#145a32", alpha=0.86, edgecolor="#222", lw=0.7, label="Peak VRAM (GiB)")
    ax.axhline(40.0, color="#c0392b", ls="--", lw=1.2, label="40.0 GiB Single-GPU Wall")

    for i in range(len(om_rows)):
        ax.text(xo[i] - 0.19, om_train[i] + 0.4, f"{om_train[i]:.2f}", ha="center", va="bottom", fontsize=5.8, color="#196f3d", fontweight="bold" if i == 0 else "normal")
        ax.text(xo[i] + 0.19, om_peak[i] + 0.4, f"{om_peak[i]:.2f}", ha="center", va="bottom", fontsize=5.8, color="#0b5345", fontweight="bold" if i == 0 else "normal")
        ax.text(xo[i], 28.0, f"Pass@1\n{om_final[i]:.2f}%\nKL15={om_kl[i]:.2f}", ha="center", va="center",
                fontsize=6.1, fontweight="bold", color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.22", fc="#2c3e50", ec="#1c2833", lw=0.6, alpha=0.88))

    ax.annotate(
        "-5.53 GiB train VRAM\n& 2.73x lower KL\nvs 8-bit AdamW",
        xy=(0 - 0.19, om_train[0] + 2.2), xytext=(-0.18, 42.3),
        fontsize=6.0, color="#145a32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec="#27ae60", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#145a32", lw=0.9),
    )

    ax.set_xticks(xo)
    ax.set_xticklabels(om_lbl, fontsize=6.9)
    ax.set_ylim(22, 46.8)
    ax.set_ylabel("GPU VRAM Usage (GiB, 0 MB CPU offload)")
    ax.set_title("(c) A100 Track 3: 6.9B OLMoE Native int8 GRPO")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=2.1)
    save_fig(fig, "fig18_v5_1_rlvr_and_olmoe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=str, default=None)
    args = parser.parse_args()
    PREVIEW_DIR = args.preview_dir
    make_fig16()
    make_fig17()
    make_fig18()
