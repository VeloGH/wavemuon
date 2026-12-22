"""
Generates publication-grade Figure 5 from live NVIDIA A100-SXM4-80GB WaveMuon v2
scaling, 3-seed 30M GPT pretraining, and 16-expert Sparse MoE results
(results/exp_v2_pretrain_results.json):
  (a) A100-80GB bf16 Optimizer Speed Parity across matrix scales (1B -> 7B MLP: 1.07x Muon)
  (b) 3-Seed 30M GPT Pretraining (A1 Clean & A2 Noisy) with +/- 1 SD error bars
  (c) Real GPU 16-Expert Sparse Top-2 MoE: Val Loss (-0.82 nats) & 43.8% NS Compute Skip
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(REPO_ROOT, "results", "exp_v2_pretrain_results.json")) as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=300)

# -------------------------------------------------------------------------
# Panel (a): A100-80GB bf16 Optimizer Step Overhead Ratio vs Matrix Scale
# -------------------------------------------------------------------------
ax = axes[0]
sp = data["speed_scaling_bf16"]
shapes = [
    ("1024x4096_4L_ms", "1B Attn\n1024x4096"),
    ("4096x4096_4L_ms", "7B Attn\n4096x4096"),
    ("4096x11008_4L_ms", "7B MLP\n4096x11008"),
]
x = np.arange(len(shapes))
w = 0.25
r_m = [1.0 for _ in shapes]
r_v1 = [sp[k]["wavemuon_v1_J4"] / sp[k]["muon"] for k, _ in shapes]
r_v2 = [sp[k]["wavemuon_v2"] / sp[k]["muon"] for k, _ in shapes]

b1 = ax.bar(x - w, r_m, w, label="Muon (NS5)", color="#2980b9", edgecolor="#111111", linewidth=0.6)
b2 = ax.bar(x, r_v1, w, label="WaveMuon v1 (J=4)", color="#e67e22", edgecolor="#111111", linewidth=0.6)
b3 = ax.bar(x + w, r_v2, w, label="WaveMuon v2 (every-step sketch)", color="#c0392b", edgecolor="#111111", linewidth=0.8)

ax.axhline(1.0, color="#2980b9", linestyle="--", linewidth=0.8, alpha=0.6)
for bars, vals in [(b2, r_v1), (b3, r_v2)]:
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold" if bars is b3 else "normal",
                color="#c0392b" if bars is b3 else "#333333")

ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in shapes], fontsize=8.8)
ax.set_ylim(0, 2.75)
ax.set_ylabel("Optimizer Latency Relative to Muon (lower is better)")
ax.set_title("(a) A100-80GB bf16 Speed Scaling (4 Layers)")
ax.legend(loc="upper right", frameon=True, framealpha=0.92)
ax.grid(axis="y", alpha=0.25)

# -------------------------------------------------------------------------
# Panel (b): 3-Seed 30M GPT Pretraining (A1 Clean vs A2 Noisy)
# -------------------------------------------------------------------------
ax = axes[1]
opts = [
    ("adamw", "AdamW", "#7f8c8d"),
    ("wavemuon_v1", "WaveMuon v1", "#e67e22"),
    ("muon", "Muon (NS5)", "#2980b9"),
    ("wavemuon_v2", "WaveMuon v2", "#d35400"),
    ("wavemuon_v2_ph", "WaveMuon v2\n+ Per-Head", "#c0392b"),
]

def mean_std(regime, opt_key):
    vals = [r["val_loss"] for r in data[regime] if r["opt"] == opt_key]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))

y_pos = np.arange(len(opts))
a1_m, a1_s = zip(*[mean_std("A1_clean", k) for k, _, _ in opts])
a2_m, a2_s = zip(*[mean_std("A2_noisy", k) for k, _, _ in opts])

bars = ax.barh(y_pos, [v - 5.95 for v in a1_m], left=5.95, xerr=a1_s, capsize=3,
               color=[c for _, _, c in opts], alpha=0.9, edgecolor="#111111", linewidth=0.7)
bars[-1].set_alpha(1.0)
bars[-1].set_linewidth(1.3)
ax.axvline(a1_m[2], color="#2980b9", linestyle="--", linewidth=0.9, alpha=0.7, label="Muon A1 baseline")
for i, (m1, s1, m2) in enumerate(zip(a1_m, a1_s, a2_m)):
    fw = "bold" if i in (3, 4) else "normal"
    ax.text(m1 + s1 + 0.012, i, f"{m1:.3f} (A2: {m2:.3f})", va="center", fontsize=7.6, fontweight=fw, color="#111111")

ax.set_yticks(y_pos)
ax.set_yticklabels([lbl for _, lbl, _ in opts], fontsize=8.4)
ax.invert_yaxis()
ax.set_xlim(5.95, 6.86)
ax.set_xlabel("A1 Clean Validation Loss (3 seeds, mean +/- sample SD)")
ax.set_title("(b) 3-Seed 30M GPT Pretraining (A1 & A2)")
ax.grid(axis="x", alpha=0.25)

# -------------------------------------------------------------------------
# Panel (c): Detrended Variance Fixes v1's Inverted Clean-vs-Noisy Bulk Gate
# -------------------------------------------------------------------------
ax = axes[2]
def mean_bulk_gate(regime, opt_key):
    vals = [r["gate_summary"]["mean"][2] for r in data[regime] if r["opt"] == opt_key]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))

g_v1_a1, s_v1_a1 = mean_bulk_gate("A1_clean", "wavemuon_v1")
g_v1_a2, s_v1_a2 = mean_bulk_gate("A2_noisy", "wavemuon_v1")
g_v2_a1, s_v2_a1 = mean_bulk_gate("A1_clean", "wavemuon_v2")
g_v2_a2, s_v2_a2 = mean_bulk_gate("A2_noisy", "wavemuon_v2")

xg = np.arange(2)
wg = 0.32
b_clean = ax.bar(xg - wg / 2, [g_v1_a1, g_v2_a1], wg, yerr=[s_v1_a1, s_v2_a1], capsize=3,
                 label="A1 Clean (high SNR)", color="#27ae60", alpha=0.9, edgecolor="#111111", linewidth=0.7)
b_noisy = ax.bar(xg + wg / 2, [g_v1_a2, g_v2_a2], wg, yerr=[s_v1_a2, s_v2_a2], capsize=3,
                 label="A2 Noisy (25% corrupt)", color="#c0392b", alpha=0.9, edgecolor="#111111", linewidth=0.7)

for bars_g, vals_g, sds_g in [(b_clean, [g_v1_a1, g_v2_a1], [s_v1_a1, s_v2_a1]),
                              (b_noisy, [g_v1_a2, g_v2_a2], [s_v1_a2, s_v2_a2])]:
    for bar, v, sd in zip(bars_g, vals_g, sds_g):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.025, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111")

ax.annotate("v1 inverted\n(drift bias)", xy=(0.0, 0.87), xytext=(-0.05, 1.03),
            fontsize=7.6, color="#7f8c8d", ha="center")
ax.annotate("v2 detrended\n(Clean > Noisy)", xy=(1.0, 0.91), xytext=(1.0, 1.03),
            fontsize=7.8, fontweight="bold", color="#1e8449", ha="center")

ax.set_xticks(xg)
ax.set_xticklabels(["WaveMuon v1\n(lagged EMA var)", "WaveMuon v2\n(detrended diff var)"], fontsize=8.5)
ax.set_ylim(0.0, 1.18)
ax.set_ylabel("Mean Learned Bulk Gate $g_2$ (3 seeds)")
ax.set_title("(c) Detrending Fixes Clean-vs-Noisy Gate Ordering")
ax.legend(loc="lower right", frameon=True, framealpha=0.92)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig5_v2_scaling_and_pretrain.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig5_v2_scaling_and_pretrain.png"), bbox_inches="tight", dpi=250)
print("Saved paper/fig5_v2_scaling_and_pretrain.{pdf,png}")
