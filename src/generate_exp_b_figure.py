"""
Generates publication-grade Figure 4 from live Colab Tesla T4 Experiment B results
(results/exp_b_rlvr_results.json) on Qwen/Qwen2.5-0.5B-Instruct RLVR/GRPO:
  (a) Peak Verifiable Pass@1 vs. WikiText-2 Catastrophic Forgetting (dNLL) across all 7 optimizers
  (b) Learning-Rate & Update-RMS Controlled Comparison: Forgetting & Policy Survival at 5e-5 and 1.5e-4
  (c) WaveMuon's Autonomous 24-Layer Depth-Resolved Spectral Gate Self-Regulation across 6x LR span
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(REPO_ROOT, "results", "exp_b_rlvr_results.json")
PAPER_DIR = os.path.join(REPO_ROOT, "paper")

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

runs = data["runs"]
print(f"Model: {data['model']} | Base acc={data['base_acc']:.4f} | Base NLL={data['base_nll']:.4f} | Runs={len(runs)}")
print(f"{'Opt':10s} {'LR':>8s} {'Peak':>7s} {'Final':>7s} {'KL15':>7s} {'MaxKL':>7s} {'dNLL':>8s} {'RMS':>9s} {'OptMs':>7s} {'s/stp':>6s}")
for r in runs:
    print(
        f"{r['opt']:10s} {r['lr']:8.1e} {r['peak_acc']:7.4f} {r['final_acc']:7.4f} "
        f"{r['mean_kl_last15']:7.4f} {r['max_kl']:7.4f} {r['nll_forgetting']:+8.4f} "
        f"{r['mean_update_rms']:9.2e} {r['opt_ms_per_step']:7.0f} {r['sec_per_step']:6.2f}"
    )

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6), dpi=300)

COLORS = {
    "wavemuon":  "#c0392b",
    "muon":      "#2980b9",
    "pion":      "#e67e22",
    "bulkboost": "#8e44ad",
    "stm_below": "#16a085",
    "stm_above": "#2ecc71",
    "adamw":     "#7f8c8d",
}

def find_run(opt, lr):
    for r in runs:
        if r["opt"] == opt and abs(r["lr"] - lr) / max(lr, 1e-12) < 1e-3:
            return r
    raise KeyError((opt, lr))

# -------------------------------------------------------------------------
# Panel (a): RLVR Peak Accuracy vs. WikiText-2 Catastrophic Forgetting (dNLL)
#            (Matched spectral lr=5e-5 + low-LR controls + AdamW 1e-5)
# -------------------------------------------------------------------------
ax = axes[0]
panel_a_points = [
    ("wavemuon",  5.0e-5, "WaveMuon (5e-5)\n82.8% peak / 69.5% final", (0.017, 0.840)),
    ("wavemuon",  2.5e-5, "WaveMuon (2.5e-5)",  (0.024, 0.742)),
    ("adamw",     1.0e-5, "AdamW (1e-5)",       (0.008, 0.790)),
    ("muon",      1.5e-5, "Muon (1.5e-5)",      (0.043, 0.818)),
    ("pion",      5.0e-5, "Pion (5e-5)",        (0.068, 0.842)),
    ("stm_above", 5.0e-5, "STM-Above (5e-5)",   (0.052, 0.768)),
    ("stm_below", 5.0e-5, "STM-Below (5e-5)",   (0.062, 0.722)),
    ("bulkboost", 5.0e-5, "BulkBoost (5e-5)",   (0.025, 0.652)),
    ("muon",      5.0e-5, "Muon (5e-5)",        (0.025, 0.495)),
    ("pion",      1.5e-4, "Pion (1.5e-4)",      (0.064, 0.600)),
]

# Highlight desired upper-left Pareto region
ax.axvspan(-0.002, 0.020, ymin=0.68, ymax=1.0, color="#c0392b", alpha=0.06, zorder=0)
ax.axhline(data["base_acc"], color="#555555", linestyle=":", linewidth=0.9)

for opt, lr, lbl, (tx, ty) in panel_a_points:
    r = find_run(opt, lr)
    x = r["nll_forgetting"]
    yp, yf = r["peak_acc"], r["final_acc"]
    is_wm = (opt == "wavemuon")
    marker = "*" if is_wm else ("s" if opt == "adamw" else "o")
    sz = 175 if is_wm else 52
    # Connect Peak (hollow) -> Final (filled) whenever Peak != Final for full transparency!
    if abs(yp - yf) > 1e-4:
        ax.plot([x, x], [yf, yp], color=COLORS[opt], lw=1.2, alpha=0.75, zorder=3)
        ax.scatter([x], [yp], facecolors="white", edgecolors=COLORS[opt], marker=marker, s=sz * 0.75, linewidths=1.1, zorder=5)
    ax.scatter(
        [x], [yf], color=COLORS[opt], marker=marker, s=sz,
        edgecolors="#111111", linewidths=0.8 if is_wm else 0.6,
        zorder=6 if is_wm else 4,
    )
    ax.annotate(
        lbl, xy=(x, yp if abs(yp - yf) > 0.05 else yf), xytext=(tx, ty),
        fontsize=6.9, color=COLORS[opt], fontweight="bold" if is_wm else "normal",
        arrowprops=dict(arrowstyle="-", color=COLORS[opt], lw=0.65, alpha=0.75),
        va="center",
    )

# Add small arrow note pointing off-scale to collapsed Muon 1.5e-4
ax.annotate(
    "Muon (1.5e-4): 0.0% final\n(dNLL = +0.581, off-scale)",
    xy=(0.098, 0.48), xytext=(0.045, 0.48),
    fontsize=7.0, color=COLORS["muon"], style="italic",
    arrowprops=dict(arrowstyle="->", color=COLORS["muon"], lw=1.0),
    va="center", bbox=dict(boxstyle="round,pad=0.25", fc="#ebf5fb", ec=COLORS["muon"], lw=0.6),
)

ax.set_xlim(-0.002, 0.102)
ax.set_ylim(0.43, 0.875)
ax.set_xlabel(r"WikiText-2 Catastrophic Forgetting $\Delta$NLL ($\downarrow$ better)")
ax.set_ylabel(r"Pass@1: Filled = Final, Hollow = Peak ($\uparrow$)")
ax.set_title("(a) RLVR Final & Peak Pass@1 vs. Forgetting")
ax.grid(alpha=0.25)

# -------------------------------------------------------------------------
# Panel (b): Matched-LR (5e-5) Forgetting vs Update RMS & Aggressive-LR (1.5e-4) Survival
# -------------------------------------------------------------------------
ax = axes[1]
comp_keys = [
    ("wavemuon",  5.0e-5, "WaveMuon\n5e-5"),
    ("wavemuon",  1.5e-4, "WaveMuon\n1.5e-4"),
    ("muon",      1.5e-5, "Muon\n1.5e-5"),
    ("stm_above", 5.0e-5, "STM-Above\n5e-5"),
    ("bulkboost", 5.0e-5, "BulkBoost\n5e-5"),
    ("stm_below", 5.0e-5, "STM-Below\n5e-5"),
    ("pion",      5.0e-5, "Pion\n5e-5"),
    ("pion",      1.5e-4, "Pion\n1.5e-4"),
    ("muon",      1.5e-4, "Muon\n1.5e-4"),
]
x_pos = np.arange(len(comp_keys))
dnlls = [find_run(o, l)["nll_forgetting"] for o, l, _ in comp_keys]
rmss = [find_run(o, l)["mean_update_rms"] for o, l, _ in comp_keys]
cols = [COLORS[o] for o, _, _ in comp_keys]
lbls = [lb for _, _, lb in comp_keys]

bars = ax.bar(x_pos, dnlls, width=0.72, color=cols, alpha=0.88, edgecolor="#111111", linewidth=0.6)
bars[0].set_alpha(1.0); bars[0].set_linewidth(1.3)
bars[1].set_alpha(1.0); bars[1].set_linewidth(1.3)
ax.set_yscale("log")
ax.set_ylim(0.005, 1.45)
ax.set_xticks(x_pos)
ax.set_xticklabels(lbls, fontsize=7.0, rotation=28, ha="right")
for i, (val, rms) in enumerate(zip(dnlls, rmss)):
    fw = "bold" if i < 2 else "normal"
    ax.text(i, val * 1.16, f"+{val:.3f}\n({rms*1e6:.2f}e-6)", ha="center", va="bottom", fontsize=5.8, fontweight=fw, color="#111111")

ax.text(0.03, 0.94, "Bar labels: ΔNLL\n(Update RMS)", transform=ax.transAxes,
        fontsize=7.2, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#bdc3c7", lw=0.6))
ax.set_ylabel(r"WikiText-2 Forgetting $\Delta$NLL (log scale, $\downarrow$)")
ax.set_title(r"(b) Spectral Forgetting & Update-RMS Control")
ax.grid(axis="y", alpha=0.25, which="both")

# -------------------------------------------------------------------------
# Panel (c): WaveMuon's Autonomous 24-Layer Spectral Gate Profile Across 6x LR Span
# -------------------------------------------------------------------------
ax = axes[2]
depths = np.arange(24)

def get_depth_mean_bulk_and_all(lr):
    r = find_run( "wavemuon", lr)
    da = r["layer_group_gates"]["by_depth_attn"]
    dm = r["layer_group_gates"]["by_depth_mlp"]
    g0, g1, g2 = [], [], []
    for i in range(24):
        va = np.array(da[str(i)])
        vm = np.array(dm[str(i)])
        avg = 0.5 * (va + vm)
        g0.append(avg[0]); g1.append(avg[1]); g2.append(avg[2])
    return np.array(g0), np.array(g1), np.array(g2)

g0_lo, g1_lo, g2_lo = get_depth_mean_bulk_and_all(2.5e-5)
g0_md, g1_md, g2_md = get_depth_mean_bulk_and_all(5.0e-5)
g0_hi, g1_hi, g2_hi = get_depth_mean_bulk_and_all(1.5e-4)

# Plot mean bulk lift gate g2 across all 3 LRs + spike gate g0 at 5e-5
ax.plot(depths, g2_lo, color="#27ae60", lw=1.8, marker="o", ms=3.2, label=r"$g_2$ Bulk (lr=$2.5\times 10^{-5}$)")
ax.plot(depths, g2_md, color="#c0392b", lw=2.0, marker="s", ms=3.5, label=r"$g_2$ Bulk (lr=$5\times 10^{-5}$)")
ax.plot(depths, g0_md, color="#e67e22", lw=1.5, ls="--", marker="^", ms=3.0, label=r"$g_0$ Spikes (lr=$5\times 10^{-5}$)")
ax.plot(depths, g2_hi, color="#2c3e50", lw=2.0, marker="v", ms=3.5, label=r"$g_2$ Bulk (lr=$1.5\times 10^{-4}$)")

# Shade middle layers 8-15 where secant brake freezes aggressive LR
ax.axvspan(8, 15, color="#2c3e50", alpha=0.09)
ax.annotate(
    "Secant Brake (lr=1.5e-4):\nLayers 8–15 clamped < 0.01",
    xy=(11.5, 0.01), xytext=(11.5, 0.30),
    ha="center", va="center", fontsize=6.9, color="#2c3e50", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0),
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2c3e50", lw=0.7, alpha=0.92),
)

ax.set_xlim(-0.5, 23.5)
ax.set_ylim(-0.04, 1.18)
ax.set_xlabel("Qwen2.5-0.5B Transformer Layer Depth")
ax.set_ylabel(r"Autonomous Learned Gate $g_k \in [0, 1]$")
ax.set_title("(c) Depth-Resolved Self-Regulation Across 6x LR")
ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7, columnspacing=0.9)
ax.grid(alpha=0.25)

plt.tight_layout()
out_pdf = os.path.join(PAPER_DIR, "fig4_gpu_rlvr.pdf")
out_png = os.path.join(PAPER_DIR, "fig4_gpu_rlvr.png")
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, bbox_inches="tight", dpi=250)
print(f"\nSaved {out_pdf} and {out_png}")
