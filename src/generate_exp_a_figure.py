"""
Generates publication-grade Figure 3 from live Colab Tesla T4 Experiment A results
(results/exp_a_pretrain_results.json):
  (a) Validation Perplexity across all 8 optimizers in Clean (A1) vs Noisy Small-Batch (A2)
  (b) Efficiency-Quality Pareto Frontier on Noisy Small-Batch (A2): Opt ms/step vs Val Loss
  (c) Heatmap of WaveMuon's autonomously discovered per-layer spectral gates (g_spike, g_mid, g_bulk)
      across Transformer Blocks 0-5 (Attention vs MLP) in Clean Pretraining (A1)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(REPO_ROOT, "results", "exp_a_pretrain_results.json")) as f:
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

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=300)

# Order & labels
order = [
    ("wavemuon",      "WaveMuon (Ours)",    "#c0392b"),
    ("muon",          "Muon (NS5)",         "#2980b9"),
    ("polar_express", "Polar Express",      "#3498db"),
    ("bulkboost",     "BulkBoost (2610.07)", "#8e44ad"),
    ("stm_below",     "STM-Below (2610.10)", "#16a085"),
    ("stm_above",     "STM-Above (2610.10)", "#2ecc71"),
    ("adamw",         "AdamW",              "#7f8c8d"),
    ("pion",          "Pion (2605.19)",     "#e67e22"),
]

# -------------------------------------------------------------------------
# Panel (a): Grouped Bar Comparison on A2 Noisy Small-Batch Val Loss (Zoomed!)
# -------------------------------------------------------------------------
ax = axes[0]
# Sort by A2 val loss ascending (WaveMuon #1 at top!)
order_a2 = sorted(order, key=lambda item: data["A2_noisy_small_batch"][item[0]]["best"]["final_val_loss"])
y_pos = np.arange(len(order_a2))
a2_vals = [data["A2_noisy_small_batch"][k]["best"]["final_val_loss"] for k, _, _ in order_a2]
a1_vals = [data["A1_clean_large_batch"][k]["best"]["final_val_loss"] for k, _, _ in order_a2]
bar_cols = [c for _, _, c in order_a2]
bar_lbls = [l for _, l, _ in order_a2]

bars = ax.barh(y_pos, [v - 7.05 for v in a2_vals], left=7.05, color=bar_cols, alpha=0.88, edgecolor="#111111", linewidth=0.6)
bars[0].set_alpha(1.0)
bars[0].set_linewidth(1.3)
ax.set_yticks(y_pos)
ax.set_yticklabels(bar_lbls, fontsize=8.3)
ax.invert_yaxis()
ax.set_xlim(7.05, 7.56)
for i, (v2, v1) in enumerate(zip(a2_vals, a1_vals)):
    fw = "bold" if i == 0 else "normal"
    ax.text(v2 + 0.008, i, f"{v2:.4f} (A1: {v1:.2f})", va="center", fontsize=7.6, fontweight=fw, color="#111111")
ax.set_xlabel("Noisy Small-Batch Val Loss (A2, lower is better)")
ax.set_title("(a) 30M GPT Pretraining Across All 8 Optimizers")
ax.grid(axis="x", alpha=0.25)

# -------------------------------------------------------------------------
# Panel (b): Optimizer Step Latency vs Noisy Small-Batch Val Loss (A2)
# -------------------------------------------------------------------------
ax = axes[1]
for key, label, col in order:
    a2_r = data["A2_noisy_small_batch"][key]["best"]
    opt_ms = a2_r["opt_ms_per_step"]
    loss = a2_r["final_val_loss"]
    marker = "*" if key == "wavemuon" else "o"
    ms = 14 if key == "wavemuon" else 7.2
    ax.scatter([opt_ms], [loss], color=col, marker=marker, s=ms**2, zorder=5 if key == "wavemuon" else 3, edgecolors="#111111", linewidths=0.7)

# Clean non-overlapping callouts with thin leader lines!
callout_pos = {
    "wavemuon":      (105.0, 7.068),
    "muon":          (13.0,  7.145),
    "polar_express": (12.0,  7.088),
    "bulkboost":     (160.0, 7.162),
    "stm_below":     (145.0, 7.095),
    "stm_above":     (145.0, 7.133),
    "adamw":         (13.5,  7.245),
    "pion":          (95.0,  7.435),
}
for key, label, col in order:
    a2_r = data["A2_noisy_small_batch"][key]["best"]
    opt_ms = a2_r["opt_ms_per_step"]
    loss = a2_r["final_val_loss"]
    tx, ty = callout_pos[key]
    weight = "bold" if key == "wavemuon" else "normal"
    ax.annotate(
        label,
        xy=(opt_ms, loss),
        xytext=(tx, ty),
        fontsize=7.6,
        color=col,
        fontweight=weight,
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.75),
        va="center",
    )

ax.set_xscale("log")
ax.set_xlim(7.5, 950.0)
ax.set_ylim(7.055, 7.475)
ax.set_xlabel("Optimizer step latency on Tesla T4 (ms/step, log scale)")
ax.set_ylabel("Noisy Small-Batch Val Loss (A2)")
ax.set_title("(b) Pareto Frontier: Speed vs. Noisy Pretraining Loss")
ax.grid(alpha=0.25, which="both")

# -------------------------------------------------------------------------
# Panel (c): Heatmap of WaveMuon Learned Per-Layer Gates in Clean GPT (A1)
# -------------------------------------------------------------------------
ax = axes[2]
lg = data["A1_clean_large_batch"]["wavemuon"]["best"]["layer_gates"]
# Group into 6 blocks x 2 module types (Attn avg vs MLP avg) -> 12 rows x 3 bands!
rows = []
row_labels = []
for blk in range(6):
    g_attn = np.mean([lg[f"blocks.{blk}.attn.qkv.weight"], lg[f"blocks.{blk}.attn.proj.weight"]], axis=0)
    g_mlp = np.mean([lg[f"blocks.{blk}.mlp.fc1.weight"], lg[f"blocks.{blk}.mlp.fc2.weight"]], axis=0)
    rows.append(g_attn)
    row_labels.append(f"Blk {blk} Attn")
    rows.append(g_mlp)
    row_labels.append(f"Blk {blk} MLP")

mat = np.array(rows)
im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels([r"$g_0$ (Spikes)", r"$g_1$ (Mid)", r"$g_2$ (Bulk)"])
ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels, fontsize=8.0)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_col = "white" if (val < 0.25 or val > 0.80) else "#111111"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Learned Gate $g_k$", fontsize=8.5)
ax.set_title("(c) Emergent Depth/Module Gates (30M GPT, A1)")

plt.tight_layout()
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig3_gpu_pretraining.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig3_gpu_pretraining.png"), bbox_inches="tight", dpi=250)
print("Saved fig3_gpu_pretraining.{pdf,png}")
