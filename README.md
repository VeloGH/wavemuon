# WaveMuon v2: Distribution-Free, Zero-Overhead Spectral Wavelet Gating Unifying Matrix Optimization Across Pretraining, RLVR, and MoE

[![Paper](https://img.shields.io/badge/Paper-22%20Pages%20PDF-b31b1b.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-71%20Theorems%20%7C%200%20sorry-2e7d32.svg)](lean/WaveMuon.lean)
[![Verification](https://img.shields.io/badge/CPU%20Audit-29%2F29%20PASS-1565c0.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Author:** VeloGH

---

## Overview

Spectral matrix optimizers such as **Muon** and **Polar Express** deliver major speedups over AdamW in clean large-batch LLM pretraining, yet exhibit severe variance amplification, KL drift, catastrophic forgetting, and policy collapse under low-SNR post-training regimes such as RLVR/GRPO. Recent 2026 spectral-band filters point in directly opposite directions:

- **Pion** (Fan et al., `arXiv:2605.19282`): fixed high-pass Newton–Schulz filter stabilizing RLVR at the cost of severe pretraining degradation.
- **BulkBoost** (Chaitanya, Zhou & Gionis, `arXiv:2610.07497`): two-band bulk boost calibrated with an isotropic Marchenko–Pastur edge—strong in pretraining, but degrades under RLVR/anisotropic noise and incurs heavy full-SVD overhead when computed exactly.
- **Spectrally Targeted Muon (STM)** (Goyal & Ramkumar, `arXiv:2610.10965`): shifted-Gram Newton–Schulz orthogonalization above or below a manually fixed threshold $\tau$—where `STM-Below` wins in pretraining and `STM-Above` wins in RLVR.

Building directly on this spectral-band shaping literature rather than claiming to invent band equalization, **WaveMuon v2** investigates a distribution-free, real-time automatic spectral gating mechanism through:

1. **Dual-Geometry Spectral Descent Theory (Theorem 1):** Under a dual spectral-plus-per-mode curvature smoothness surrogate in the singular basis of $M$, proves that the unique maximizer over mode gains is *Water-Filling Soft-Polar Shrinkage* $`\phi_i^* = \mathrm{sign}(c_i)\min(|c_i|/h_i, R^*)`$ with exact value $`\mathcal{D}(\phi^*) = \frac{1}{2}\sum_i \phi_i^* c_i = \frac{1}{2}\sum_i |\phi_i^*|\,|c_i|`$, unifying Muon, Pion, BulkBoost, and RIE while proving an exact $`\Omega(m/r)`$ surrogate collapse and negative-certificate (exact quadratic divergence) window for vanilla Muon on rank $`r`$ noisy gradients.
2. **Exact Odd-Monomial Matrix Divergence & Kronecker Anisotropy Bias (Theorem 2):** Proves $`\operatorname{div}_M(M(M^\top M)^k) = (m+n+k)t_k + \sum_{r=1}^{k-1} t_r t_{k-r}`$ and shows that isotropic Matrix Stein suffers a strictly positive $`\sigma^4 mn[n(\kappa_R-1) + m(\kappa_C-1) + (\kappa_R\kappa_C-1)]`$ false-signal bias under row/column heteroscedasticity.
3. **Distribution-Free Temporal Cross-Alignment & Implicit Secant Brake (Theorem 3):** Evaluates $`\langle G_t, D_k(M_{t-1})\rangle_F`$ before updating $`M_{t-1}`$—strictly unbiased under arbitrary anisotropic/heavy-tailed/GRPO noise, and automatically braking oscillating high-curvature spikes.
4. **Extremal Monotone Dyadic Quintic & 15-Matmul Filtration (Theorems 4 & 5):** Proves $`p_{\mathrm{opt}}(x) = \frac{9}{4}x - \frac{5}{2}x^3 + \frac{5}{4}x^5`$ uniquely maximizes initial lift slope among monotone odd quintics on $`[0,1]`$ (exact 4-bit dyadic rationals, zero `bfloat16` rounding error, zero overshoot). Reusing intermediate iterates $`(F_0, F_1, F_2) = (X_0, X_1, X_5)`$ gives an exact zero-endpoint mid-band $`D_1(s) = \frac{5}{4}s(1-s^2)^2`$ in **15 matrix multiplications** (matching vanilla Muon `NS5`, trading v1's 16-matmul super-linear high-pass $`D_0 = s^5`$ for a linear floor $`D_0^{\mathrm{v2}} = s`$).
5. **Remainder-Absorbing Block Sketch, 800×/722× Detrended Variance & Confidence-Gated Redistribution (Theorems 6 & 7):** An $`O(1)`$-view stratified disjoint block sketch (memory $`3r/\max(m,n)`$) eliminates v1's second Newton–Schulz pass (`1.07×` Muon at 7B `4096×11008` `bf16`), von Neumann first-difference variance cuts smooth drift inflation by **800× vs pre-update EMA (722× vs post-update)** at $`d=0.95`$, and confidence-gated redistribution ($`w_{\mathrm{conf}} = \max(0, 2g_{\max}-1)^2`$, capped at $`\rho_{\max} = 5/4`$) activates only when $`g_{\max} > 1/2`$, preserving $`\|\Delta\|_{\mathrm{op}} \le 1`$ in low-SNR RLVR.
6. **1-Line Drop-In API with Per-Head Attention Gating & MoE Auto-Sleep:** `WaveMuon.from_model(model, lr=..., per_head=True, per_expert=True)` auto-detects `nn.Linear` & GPT-2 `Conv1D` attention projections (batched 3D NS), 2D/3D MoE experts (zero-grad fast-skip + 2-step wake-window Auto-Sleep), dense hidden matrices, and auxiliary AdamW parameters, with direct Hugging Face **TRL (`GRPOTrainer`)** integration.

---

## 1-Line Usage & TRL (`GRPOTrainer`) Integration

```bash
pip install -e .
```

```python
from wavemuon import WaveMuon

# Automatically partitions Attention (per-head 3D NS), MoE experts (Auto-Sleep),
# dense 2D matrices, and auxiliary AdamW params (embeddings, norms, lm_head, routers).
optimizer = WaveMuon.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
)
```

For full Hugging Face TRL GRPO post-training, see [`examples/trl_grpo_wavemuon.py`](examples/trl_grpo_wavemuon.py).

---

## Key Empirical Results (Live NVIDIA A100-SXM4-80GB `bf16` & Tesla T4)

All multi-seed standard deviations below report unbiased sample SD (`ddof=1`).

### 1. A100-80GB `bf16` Speed Scaling & 3-Seed 30M GPT Pretraining (Experiment C)

| Optimizer (`A100-80GB bf16`) | A1 Clean (3s) Val Loss ↓ | A1 PPL ↓ | A2 Noisy (3s) Val Loss ↓ | A1 / A2 Mean Bulk Gate $g_2$ | 7B MLP (`4096×11008`, 4L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AdamW | `6.5612 ± 0.0122` | 707.1 | `7.2862 ± 0.0148` | — | — |
| Muon (`NS5`) | `6.0733 ± 0.0099` | 434.1 | `7.1877 ± 0.0216` | `1.000 / 1.000` | **`80.99 ms` (`1.00×`)** |
| WaveMuon v1 (`J=4`) | `6.1193 ± 0.0061` | 454.5 | `7.1862 ± 0.0287` | `0.683 / 0.855` | `166.18 ms` (`2.05×`) |
| **WaveMuon v2 (Ours)** | `6.0856 ± 0.0108` | 439.5 | **`7.1727 ± 0.0280`** | **`0.895 / 0.694`** | `86.92 ms` (`1.07×`) |
| **WaveMuon v2 + Per-Head**† | **`6.0284 ± 0.0125`** | **415.1** | `7.1893 ± 0.0152` | `0.785 / 0.541` | — |

- **7B-scale `bf16` speed parity (`src/bench_v2_speed.py`):** On `4096×4096` (`41.92` vs `38.95 ms`, **`1.08×`**) and `4096×11008` (`86.92` vs `80.99 ms`, **`1.07×`**), matrix-level WaveMuon v2 runs **`1.91×` faster than v1** while probing **every single step**.
- **Detrending fixes v1's bulk-gate inversion:** First-difference detrending flips v1's drift-inflated inversion (`A1 0.683 < A2 0.855`) into the right regime ordering (`A1 0.895 > A2 0.694`), closing 73% of v1's clean pretraining gap (`6.1193 → 6.0856`, still slightly behind vanilla Muon's `6.0733`) while ranking #1 in noisy A2 (`7.1727`).
- **†Confound note on Per-Head:** `WaveMuon v2 + Per-Head` beats vanilla Muon by `-0.0449 nats` in clean A1 (Welch $t = 4.87$, `2.81×` combined sample SD), but vanilla Muon was not evaluated with `per_head=True`; thus this gain reflects the combined effect of per-head orthogonalization and v2 gating rather than gating alone. Under 25% label noise (A2) at $d_{\mathrm{head}}=64$, matrix-level v2 (`7.1727`) outperforms Per-Head (`7.1893`).

### 2. Scaled 3-Seed `Qwen2.5-1.5B-Instruct` GRPO & Real 64-Expert `OLMoE-1B-7B` GRPO (Experiment D, 22 Runs)

Base `Qwen2.5-1.5B-Instruct`: **62.50% Pass@1**, WikiText-2 NLL **2.4727**. Base `OLMoE-1B-7B-0125-Instruct`: **4.69% Pass@1**, NLL **2.4657**. Best value in each block is bolded honestly.

| Model | Optimizer | LR | Seeds | Peak Pass@1 ↑ | Final Pass@1 ↑ | KL₁₅ ↓ | Forgetting ΔNLL ↓ | 6-Layer Update RMS | Opt Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` | AdamW | `1.0e-5` | 3 | `71.61 ± 3.61%` | `71.35 ± 3.16%` | 0.0641 | `-0.0011 ± 0.0011` | `1.12e-6` | **43.3** |
| `Qwen2.5-1.5B` | Muon (RMS ctrl) | `1.5e-5` | 3 | `72.66 ± 2.71%` | `72.66 ± 2.71%` | **0.0237** | `+0.0010 ± 0.0008` | `5.53e-7` | 332.7 |
| `Qwen2.5-1.5B` | Muon (`NS5`) | `5.0e-5` | 3 | `69.27 ± 6.07%` | `53.39 ± 7.98%` | 0.1926 | `+0.0138 ± 0.0054` | `2.76e-6` | 332.8 |
| `Qwen2.5-1.5B` | Pion (`2605.19`) | `5.0e-5` | 3 | **`75.00 ± 4.35%`** | **`75.00 ± 4.35%`** | 0.0496 | `+0.0087 ± 0.0042` | `1.73e-7` | 459.5 |
| `Qwen2.5-1.5B` | **WaveMuon v2+PH** | `5.0e-5` | 3 | `73.70 ± 1.19%` | `72.66 ± 2.35%` | 0.0780 | **`-0.0023 ± 0.0024`** | `1.33e-6` | 614.5 |
| `Qwen2.5-1.5B` | WaveMuon v1 (`J=4`) | `5.0e-5` | 1 | `74.22%` | `74.22%` | 0.0690 | `-0.0010` | `8.70e-7` | 801.5 |
| `Qwen2.5-1.5B` | **WaveMuon v2** | `5.0e-5` | 1 | `70.31%` | `69.53%` | 0.0510 | `-0.0036` | `6.50e-7` | 448.0 |
| `Qwen2.5-1.5B` | Muon (collapse) | `1.5e-4` | 1 | `62.50%` | `0.00%` | 0.6624 | `+0.0736` | `1.38e-5` | **332.9** |
| `Qwen2.5-1.5B` | **WaveMuon v2+PH** | `1.5e-4` | 1 | `62.50%` | **`60.94%`** | **0.1685** | **`+0.0074`** | `2.42e-6` | 614.9 |
| `OLMoE-1B-7B` | Muon (`NS5`) | `5.0e-5` | 1 | **20.31%** | **20.31%** | 0.3730 | **`-0.0125`** | `1.44e-6` | **1,949.5** |
| `OLMoE-1B-7B` | **WaveMuon v2** | `5.0e-5` | 1 | 19.53% | 17.97% | **0.2084** | `-0.0072` | `5.00e-7` | 2,206.9 |
| `OLMoE-1B-7B` | **WaveMuon v2+AS** | `5.0e-5` | 1 | 19.53% | 19.53% | 0.3801 | `-0.0112` | `1.04e-6` | 2,141.8 (`1.10×`, 16.0% skip) |

- **Zero forgetting & LR-confound refutation (3 seeds):** On `Qwen2.5-1.5B`, `WaveMuon v2+PH (5e-5)` achieves **zero WikiText-2 forgetting (`ΔNLL = -0.0023 ± 0.0024`)** and the lowest cross-seed Pass@1 variance (`72.66 ± 2.35%`) while moving weights at **`7.7×` larger update RMS than Pion** (`+0.0087`) and **`2.4×` larger RMS than tiny-LR Muon `1.5e-5`** (`+0.0010`), and survives aggressive `1.5e-4` (`60.94%` vs `0.00%` for Muon).
- **Transparent speed-vs-accuracy trade-offs:** On 1.5B, matrix-level `WaveMuon v2` runs in `448 ms` (**`1.79×` faster than v1 `802 ms`**, slightly faster than Pion `460 ms`), though sketching `64/8960` wide MLP columns injects sketch variance that damps its gates (`69.53%` single-seed Pass@1); `v2+PH` recovers `72.66%` (3 seeds) at `614.5 ms` (`1.85×` Muon). On 6.9B 64-expert `OLMoE-1B-7B`, vanilla Muon leads narrowly on Pass@1 (`20.31%` vs `19.53%`, 1/128 problem), forgetting (`-0.0125`), and latency (`1,949.5 ms`), while `WaveMuon v2` cuts `KL₁₅` by **44.1%** (`0.2084`) and `v2+AS` skips **16.0%** of fused-3D expert NS compute (`2,141.8 ms`, `1.10×` Muon).
- **Full 8-optimizer pretraining (Experiment A) & 13-run `Qwen2.5-0.5B` RLVR (Experiment B)** results on Tesla T4—including the finding that learned RLVR gates exhibit spike-braking (`g_2 > g_1 > g_0`) rather than fixed high-pass filtering—are documented in [`paper/main.pdf`](paper/main.pdf) and [`results/`](results/).

---

## Repository Structure

```text
wavemuon/
├── pyproject.toml                       # PEP 621 installable package (`pip install -e .`)
├── LICENSE                              # MIT License
├── examples/
│   └── trl_grpo_wavemuon.py             # Drop-in Hugging Face TRL GRPOTrainer example
├── lean/
│   ├── lean-toolchain                   # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── WaveMuon.lean                    # 71 standalone Lean 4 theorems (57 subst. + 14 order; 0 sorry, #print axioms)
├── paper/
│   ├── main.tex                         # Full LaTeX manuscript (Theorems 1–7, Algs 1–2, Exps A–D)
│   ├── main.pdf                         # Compiled 22-page paper
│   ├── references.bib                   # Complete verified bibliography
│   └── fig1..fig6.pdf                   # Publication vector figures (Figs 1–6)
├── results/
│   ├── cpu_multistep_results.json       # Controlled river-valley, regime-shift, noisy MLP benchmarks
│   ├── exp_a_pretrain_results.json      # Tesla T4 30M GPT pretraining (8 optimizers)
│   ├── exp_b_rlvr_results.json          # Tesla T4 Qwen2.5-0.5B RLVR/GRPO (13 runs)
│   ├── exp_v2_pretrain_results.json     # A100-80GB v2 7B speed & 3-seed pretraining ablations
│   └── exp_v2_rlvr_results.json         # A100-80GB v2 3-seed Qwen2.5-1.5B + 64-expert OLMoE-1B-7B (22 runs)
└── src/
    ├── wavemuon.py                      # WaveMuon v2 (`WaveMuon.from_model`) + v1 & all baselines
    ├── verify_all.py                    # Deterministic 29-check theorem, bf16, sketch & detrend audit suite
    ├── bench_v2_speed.py                # Reproducible 7B-scale bf16 optimizer latency microbenchmark
    ├── exp_pretrain_gpt.py              # Experiment A: 8-optimizer 30M GPT pretraining
    ├── exp_rlvr_grpo.py                 # Experiment B: Qwen2.5-0.5B-Instruct GRPO/RLVR
    ├── exp_v2_pretrain_ablation.py      # Experiment C: A100 3-seed pretraining & MoE ablation
    ├── exp_v2_rlvr_scale.py             # Experiment D: 3-seed Qwen2.5-1.5B & OLMoE-1B-7B GRPO
    └── generate_*_figure.py             # Reproducible figure generation scripts (Figs 1–6)
```

---

## Quickstart & Reproduction

```bash
# 1. Install WaveMuon v2 locally
pip install -e .

# 2. Run all 29 deterministic mathematical, bf16, sketch, detrend, and Wiener checks
python src/verify_all.py

# 3. Verify all 71 standalone Lean 4 theorems (Lean 4.37.1, zero external libraries)
lean lean/WaveMuon.lean

# 4. Regenerate all 6 publication figures from saved results
python src/generate_theory_figures.py
python src/generate_cpu_benchmark_figure.py
python src/generate_exp_a_figure.py
python src/generate_exp_b_figure.py
python src/generate_v2_pretrain_figure.py
python src/generate_v2_rlvr_figure.py

# 5. Run WaveMuon v2 with Hugging Face TRL GRPOTrainer (requires CUDA GPU)
python examples/trl_grpo_wavemuon.py --model Qwen/Qwen2.5-1.5B-Instruct --lr 5e-5

# 6. Reproduce 7B bf16 latency and scaled A100-80GB v2 benchmarks
python src/bench_v2_speed.py
python src/exp_v2_pretrain_ablation.py
python src/exp_v2_rlvr_scale.py --steps 30
```
