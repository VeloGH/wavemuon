"""
Generates publication-grade Figure 6 from live NVIDIA A100-SXM4-80GB Experiment B v2
results (results/exp_v2_rlvr_results.json):
  (a) 3-Seed Qwen2.5-1.5B-Instruct GRPO Final Pass@1 (+/- 1 SD) + 1.5e-4 Collapse Test
  (b) Refuting the EchoMuon LR Confound (1.5B): Update RMS vs. WikiText-2 Forgetting dNLL
  (c) Real LLM Optimizer Speed & 64-Expert OLMoE-1B-7B KL/Auto-Sleep Telemetry
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(REPO_ROOT, "results", "exp_v2_rlvr_results.json")) as f:
    data = json.load(f)

runs = data["runs"]
qwen = [r for r in runs if "Qwen2.5-1.5B" in r["model"]]
olmoe = [r for r in runs if "OLMoE" in r["model"]]

def group_stats(run_list, opt, lr):
    sub = [r for r in run_list if r["opt"] == opt and abs(r["lr"] - lr) < 1e-9]
    ddof = 1 if len(sub) > 1 else 0
    return {
        "n": len(sub),
        "final_m": float(np.mean([r["final_acc"] for r in sub])) * 100.0,
        "final_s": float(np.std([r["final_acc"] for r in sub], ddof=ddof)) * 100.0,
        "peak_m": float(np.mean([r["peak_acc"] for r in sub])) * 100.0,
        "kl_m": float(np.mean([r["mean_kl_last15"] for r in sub])),
        "dnll_m": float(np.mean([r["nll_forgetting"] for r in sub])),
        "dnll_s": float(np.std([r["nll_forgetting"] for r in sub], ddof=ddof)),
        "rms_m": float(np.mean([r["mean_update_rms"] for r in sub])),
        "opt_m": float(np.mean([r["opt_ms_per_step"] for r in sub])),
    }

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=300)

# -------------------------------------------------------------------------
# Panel (a): 3-Seed Qwen2.5-1.5B GRPO Final Pass@1 + Aggressive 1.5e-4 Test
# -------------------------------------------------------------------------
ax = axes[0]
cfg_a = [
    ("pion",           5.0e-5, "Pion (5e-5, 3s)",          "#e67e22"),
    ("wavemuon_v2_ph", 5.0e-5, "WaveMuon v2+PH (5e-5, 3s)","#c0392b"),
    ("muon",           1.5e-5, "Muon (1.5e-5 RMS ctrl, 3s)","#3498db"),
    ("adamw",          1.0e-5, "AdamW (1e-5, 3s)",         "#7f8c8d"),
    ("muon",           5.0e-5, "Muon (5e-5, 3s)",          "#2980b9"),
    ("wavemuon_v2_ph", 1.5e-4, "WaveMuon v2+PH (1.5e-4)",  "#a93226"),
    ("muon",           1.5e-4, "Muon (1.5e-4 collapse)",   "#1b4f72"),
]
y_pos = np.arange(len(cfg_a))
means = [group_stats(qwen, o, lr)["final_m"] for o, lr, _, _ in cfg_a]
sds = [group_stats(qwen, o, lr)["final_s"] for o, lr, _, _ in cfg_a]
cols = [c for _, _, _, c in cfg_a]

bars = ax.barh(y_pos, means, xerr=sds, capsize=3, color=cols, alpha=0.9, edgecolor="#111111", linewidth=0.7)
bars[1].set_alpha(1.0)
bars[1].set_linewidth(1.4)
bars[5].set_linewidth(1.2)
ax.axvline(62.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.8)
ax.text(63.3, 6.32, "Base\n62.5%", fontsize=7.5, color="#444444", va="bottom")

for i, (m, s) in enumerate(zip(means, sds)):
    txt = f"{m:.1f}% +/- {s:.1f}%" if s > 0 else f"{m:.1f}%"
    ax.text(m + s + 1.5, i, txt, va="center", fontsize=7.6,
            fontweight="bold" if i in (1, 5) else "normal", color="#111111")

ax.set_yticks(y_pos)
ax.set_yticklabels([lbl for _, _, lbl, _ in cfg_a], fontsize=7.8)
ax.invert_yaxis()
ax.set_xlim(0, 102)
ax.set_xlabel("Final Unseen Pass@1 (%) on Qwen2.5-1.5B")
ax.set_title("(a) 3-Seed 1.5B GRPO & 1.5e-4 Collapse Test")
ax.grid(axis="x", alpha=0.25)

# -------------------------------------------------------------------------
# Panel (b): Refuting the EchoMuon LR Confound (Update RMS vs Forgetting)
# -------------------------------------------------------------------------
ax = axes[1]
pts = [
    ("pion",           5.0e-5, "Pion (5e-5)",        "#e67e22", "o", (1.6e-7,  0.024)),
    ("muon",           1.5e-5, "Muon (1.5e-5 ctrl)", "#3498db", "s", (2.4e-7,  0.038)),
    ("wavemuon_v2",    5.0e-5, "WaveMuon v2",        "#d35400", "D", (1.5e-7, -0.0062)),
    ("wavemuon_v1",    5.0e-5, "WaveMuon v1",        "#d68910", "^", (6.2e-7,  0.023)),
    ("adamw",          1.0e-5, "AdamW (1e-5)",       "#666666", "v", (1.3e-6,  0.038)),
    ("wavemuon_v2_ph", 5.0e-5, "WaveMuon v2+PH\n(5e-5, 3s)", "#c0392b", "*", (2.5e-6, -0.0052)),
    ("muon",           5.0e-5, "Muon (5e-5, 3s)",    "#2980b9", "X", (4.5e-6,  0.023)),
    ("wavemuon_v2_ph", 1.5e-4, "v2+PH (1.5e-4)",     "#a93226", "*", (4.6e-6,  0.0085)),
    ("muon",           1.5e-4, "Muon (1.5e-4)\n0% collapse", "#1b4f72", "X", (2.5e-6, 0.068)),
]
ax.axhline(0.0, color="#27ae60", linestyle="--", linewidth=0.9, alpha=0.75)
ax.text(1.32e-7, 0.0014, "Zero Forgetting", fontsize=7.2, color="#1e8449", va="bottom", ha="left")

for opt, lr, lbl, col, mk, (tx, ty) in pts:
    st = group_stats(qwen, opt, lr)
    sz = 180 if mk == "*" else 65
    ax.scatter([st["rms_m"]], [st["dnll_m"]], color=col, marker=mk, s=sz,
               edgecolors="#111111", linewidths=0.7, zorder=5 if mk == "*" else 3)
    ax.annotate(lbl, xy=(st["rms_m"], st["dnll_m"]), xytext=(tx, ty),
                fontsize=7.3, color=col, fontweight="bold" if "v2+PH" in lbl else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.75), va="center")

ax.set_xscale("log")
ax.set_xlim(1.2e-7, 2.2e-5)
ax.set_ylim(-0.0085, 0.080)
ax.set_xlabel("Mean 6-Layer Parameter Update RMS (log scale)")
ax.set_ylabel("WikiText-2 Forgetting dNLL (lower is better)")
ax.set_title("(b) LR-Confound Control: Large RMS, Zero Forgetting")
ax.grid(alpha=0.25, which="both")

# -------------------------------------------------------------------------
# Panel (c): Real LLM Speed (1.5B & 6.9B OLMoE) + OLMoE-1B-7B KL Control
# -------------------------------------------------------------------------
ax = axes[2]
# Grouped relative latency comparison: 1.5B dense vs 6.9B 64-Expert OLMoE
q_muon = group_stats(qwen, "muon", 5.0e-5)["opt_m"]
q_pion = group_stats(qwen, "pion", 5.0e-5)["opt_m"]
q_v1 = group_stats(qwen, "wavemuon_v1", 5.0e-5)["opt_m"]
q_v2 = group_stats(qwen, "wavemuon_v2", 5.0e-5)["opt_m"]
q_v2ph = group_stats(qwen, "wavemuon_v2_ph", 5.0e-5)["opt_m"]

o_muon = group_stats(olmoe, "muon", 5.0e-5)["opt_m"]
o_v2 = group_stats(olmoe, "wavemuon_v2", 5.0e-5)["opt_m"]
o_v2ph = group_stats(olmoe, "wavemuon_v2_ph", 5.0e-5)["opt_m"]

labels_c = [
    "1.5B\nMuon", "1.5B\nPion", "1.5B\nv1", "1.5B\nv2", "1.5B\nv2+PH",
    "6.9B\nMuon", "6.9B\nv2", "6.9B\nv2+AS"
]
ratios_c = [
    1.0, q_pion / q_muon, q_v1 / q_muon, q_v2 / q_muon, q_v2ph / q_muon,
    1.0, o_v2 / o_muon, o_v2ph / o_muon
]
cols_c = [
    "#2980b9", "#e67e22", "#f39c12", "#d35400", "#c0392b",
    "#2980b9", "#d35400", "#8e44ad"
]
xc = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.2, 6.2, 7.2])
bc = ax.bar(xc, ratios_c, width=0.66, color=cols_c, alpha=0.92, edgecolor="#111111", linewidth=0.7)
bc[3].set_linewidth(1.3)
bc[7].set_linewidth(1.3)
ax.axhline(1.0, color="#2980b9", linestyle="--", linewidth=0.8, alpha=0.6)
ax.axvline(4.6, color="#888888", linestyle=":", linewidth=1.0)

for i, (bar, v) in enumerate(zip(bc, ratios_c)):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold" if i in (3, 7) else "normal", color="#111111")

# Add concise, strictly JSON-logged OLMoE summary box inside Panel (c)
ax.text(
    6.2, 2.28,
    "OLMoE-1B-7B (64-Exp):\n"
    "v2 KL15: -44% vs Muon\n"
    "v2+AS: 16.0% NS skip\n"
    "(Muon: 20.3% vs 19.5%)",
    fontsize=7.2, ha="center", va="top",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#8e44ad", linewidth=0.9),
)

ax.set_xticks(xc)
ax.set_xticklabels(labels_c, fontsize=7.3)
ax.set_ylim(0, 2.75)
ax.set_ylabel("Optimizer Step Latency Relative to Muon")
ax.set_title("(c) Real 1.5B & 6.9B 64-Expert MoE Latency")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig6_v2_rlvr_and_olmoe.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(REPO_ROOT, "paper", "fig6_v2_rlvr_and_olmoe.png"), bbox_inches="tight", dpi=250)
print("Saved paper/fig6_v2_rlvr_and_olmoe.{pdf,png}")
