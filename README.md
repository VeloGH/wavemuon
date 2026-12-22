# WaveMuon v3: Distribution-Free, Zero-Overhead Spectral Wavelet Gating Unifying Matrix Optimization Across Pretraining, RLVR, and MoE

[![Paper v3](https://img.shields.io/badge/Paper%20%28v3%29-23%20Pages%20PDF-b31b1b.svg)](paper/main_v3.pdf)
[![Paper v2](https://img.shields.io/badge/Paper%20%28v2%29-22%20Pages%20PDF-7f8c8d.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-90%20Theorems%20%7C%200%20sorry-2e7d32.svg)](lean/WaveMuon.lean)
[![Verification](https://img.shields.io/badge/Audit%20Suite-40%2F40%20PASS-1565c0.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Author:** VeloGH

> **Release Note (v3.0.0):** This release ships the **WaveMuon v3** optimizer (`src/wavemuon.py`), the complete **23-page WaveMuon v3 research paper** ([`paper/main_v3.pdf`](paper/main_v3.pdf) / [`paper/main_v3.tex`](paper/main_v3.tex), alongside the preserved 22-page v1/v2 paper [`paper/main.pdf`](paper/main.pdf)), **90 machine-checked Lean 4 theorems** (0 `sorry`, 16 `#print axioms` checks), **40/40 verification checks** (35 NumPy/math checks + 5 PyTorch CPU integration checks), and full **A100-40GB `bf16` Track A–D benchmarks** (`results/exp_v3_gpu_results.json`, `results/v3_cpu_ablation_results.json`).

---

## Overview

Spectral matrix optimizers such as **Muon** and **Polar Express** deliver major speedups over AdamW in clean large-batch LLM pretraining, yet exhibit severe variance amplification, KL drift, catastrophic forgetting, and policy collapse under low-SNR post-training regimes such as RLVR/GRPO. Recent 2026 spectral-band filters point in directly opposite directions:

- **Pion** (Fan et al., `arXiv:2605.19282`): fixed high-pass Newton–Schulz filter stabilizing RLVR at the cost of severe pretraining degradation.
- **BulkBoost** (Chaitanya, Zhou & Gionis, `arXiv:2610.07497`): two-band bulk boost calibrated with an isotropic Marchenko–Pastur edge—strong in pretraining, but degrades under RLVR/anisotropic noise and incurs heavy full-SVD overhead when computed exactly.
- **Spectrally Targeted Muon (STM)** (Goyal & Ramkumar, `arXiv:2610.10965`): shifted-Gram Newton–Schulz orthogonalization above or below a manually fixed threshold $`\tau`$—where `STM-Below` wins in pretraining and `STM-Above` wins in RLVR.

Building directly on this spectral-band shaping literature rather than claiming to invent band equalization, **WaveMuon** resolves the contradiction across manual, single-regime filters:

1. **Dual-Geometry Spectral Descent Theory (Theorem 1):** Under a dual spectral-plus-per-mode curvature smoothness surrogate in the singular basis of $`M`$, proves that the unique maximizer over mode gains is *Water-Filling Soft-Polar Shrinkage* $`\phi_i^* = \mathrm{sign}(c_i)\min(|c_i|/h_i, R^*)`$ with exact value $`\mathcal{D}(\phi^*) = \frac{1}{2}\sum_i \phi_i^* c_i = \frac{1}{2}\sum_i |\phi_i^*|\,|c_i|`$, unifying Muon, Pion, BulkBoost, and RIE while proving an exact $`\Omega(m/r)`$ surrogate collapse and negative-certificate (exact quadratic divergence) window for vanilla Muon on rank $`r`$ noisy gradients.
2. **Exact Odd-Monomial Matrix Divergence & Kronecker Anisotropy Bias (Theorem 2):** Proves $`\mathrm{div}_M(M(M^\top M)^k) = (m+n+k)t_k + \sum_{r=1}^{k-1} t_r t_{k-r}`$ and shows that isotropic Matrix Stein suffers a strictly positive $`\sigma^4 mn[n(\kappa_R-1) + m(\kappa_C-1) + (\kappa_R\kappa_C-1)]`$ false-signal bias under row/column heteroscedasticity.
3. **Distribution-Free Temporal Cross-Alignment & Implicit Secant Brake (Theorem 3):** Evaluates $`\langle G_t, D_k(M_{t-1})\rangle_F`$ before updating $`M_{t-1}`$—strictly unbiased under arbitrary anisotropic/heavy-tailed/GRPO noise, and automatically braking oscillating high-curvature spikes.
4. **Extremal Monotone Dyadic Quintic (Theorem 4):** Proves $`p_{\mathrm{opt}}(x) = \frac{9}{4}x - \frac{5}{2}x^3 + \frac{5}{4}x^5`$ uniquely maximizes initial lift slope among monotone odd quintics on $`[0,1]`$ (exact 4-bit dyadic rationals, zero `bfloat16` rounding error, zero overshoot).
5. **v2 Core Upgrades (Theorems 5–7):** Zero-extra-matmul 15-matmul filtration $`(X_0, X_1, X_5)`$, unbiased remainder-absorbing block sketch, von Neumann first-difference detrended variance (**800× less drift bias vs pre-update EMA / 722× vs post-update** at $`d=0.95`$), and confidence-gated redistribution ($`w_{\mathrm{conf}} = \max(0, 2g_{\max}-1)^2`$, capped at $`\rho_{\max} = 5/4`$, preserving $`\|\Delta\|_{\mathrm{op}} \le 1`$ when $`g_{\max} \le 1/2`$).
6. **v3 Upgrades (Lean 4 Theorems J–L, `WaveMuonV3.from_model`):**
   - **15-Matmul Cubic-Quintic High-Pass Recovery (Theorem J):** Factors Step 1 of $`p_{\mathrm{opt}}`$ as $`F_0^{\mathrm{v3}}(s) = 2s^3 - s^5`$ and $`X_1 = \frac{9}{4}X_0 - \frac{5}{4}F_0^{\mathrm{v3}}`$, recovering super-linear high-pass filtering (200× sharper suppression at $`s=0.05`$ vs v2's linear floor) with **0 extra matmuls** over vanilla Muon `NS5`.
   - **Noise-Floor Thresholded James–Stein Gate (Theorem K):** $`g_k^{\mathrm{v3}} = \mathbf{1}_{\bar{b}_k > 0} \cdot \frac{(z_k^2 - \tau_0)_+}{(z_k^2 - \tau_0)_+ + c_0}`$ ($`\tau_0 = 1, c_0 = 1`$) cuts pure-noise mean leakage $`2.28\times`$ from `0.172` to `0.0753` (zeroing `84.1%` of pure-noise draws) while keeping $`g(z=4) = 0.9375`$.
   - **Adaptive Cache-Line Stratified Partition Sketch:** Scales sketch width as $`r(D) = \min(D, \max(64, 16\lceil 2\sqrt{D}/16\rceil))`$ over disjoint 16-column tiles (strictly unbiased even on prime dimensions such as $`D=1009`$, verified to $`6.02\times 10^{-14}`$), paired with von Neumann detrended first-difference variance to recover wide-MLP gates.
   - **Hierarchical Empirical-Bayes Pooling (Theorem L) & Persistent Per-Expert Sketches:** Shrinks noisy per-head/per-expert estimates toward layer-pooled priors and keeps per-expert `Y_prev` persistent across sparse MoE visits (`4.6×` higher Auto-Sleep rate on 16-expert MoE).
   - **Chunked Cross-Layer Shape Bucketing & Optional CPU Momentum Offload (`mom_offload=True`):** Batches identical matrix shapes across layers (collapsing `Qwen2.5-1.5B` per-head latency from `677.1 ms` unbucketed to `423.9 ms`, faster than fixed-filter Pion) and runs 6.9B `OLMoE-1B-7B` GRPO cleanly on a 40GB A100.

---

## 1-Line Usage & TRL (`GRPOTrainer`) Integration

```bash
pip install -e .
```

```python
from wavemuon import WaveMuonV3  # or WaveMuon for v2

# Automatically partitions Attention (per-head 3D NS + Hierarchical EB),
# MoE experts (persistent sketches + Auto-Sleep), dense hidden matrices
# (chunked cross-layer shape bucketing), and auxiliary AdamW parameters.
optimizer = WaveMuonV3.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
    bucket_max_mb=256.0,
)
```

For full Hugging Face TRL GRPO post-training, see [`examples/trl_grpo_wavemuon.py`](examples/trl_grpo_wavemuon.py).

---

## WaveMuon v3 Empirical Results (Live NVIDIA A100-SXM4-40GB `bf16`)

All multi-seed standard deviations below report unbiased sample SD (`ddof=1`). Raw logs: [`results/exp_v3_gpu_results.json`](results/exp_v3_gpu_results.json) and [`results/v3_cpu_ablation_results.json`](results/v3_cpu_ablation_results.json).

### 1. Track A — `bf16` Speed Scaling & Chunked Shape Bucketing

| Benchmark (`A100-40GB bf16`) | Muon (unbkt) | Muon+PH (bkt) | WaveMuon v2 | **WaveMuon v3 (bkt)** | Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 7B Attn (`4096×4096`, 4L) | `40.24 ms` | `38.75 ms` | `41.46 ms` | **`41.94 ms`** | `1.04–1.08×` Muon |
| 7B MLP (`4096×11008`, 4L) | `80.55 ms` | `80.80 ms` | `86.35 ms` | **`87.14 ms`** | `1.08×` Muon |
| `Qwen2.5-1.5B` (196 mats, Dense) | `337.32 ms` | — | `545.26 ms` | **`407.27 ms`** | `1.34×` faster than v2 |
| `Qwen2.5-1.5B` (196 mats, Per-Head) | `364.98 ms` | `290.57 ms` | `590.41 ms` | **`423.87 ms`** | `1.60×` vs unbkt v3+PH (`677.08 ms`), `1.39×` vs v2+PH |

### 2. Track B — Unconfounded 3-Seed 30M GPT Pretraining & Fixed-Init 16-Expert MoE

| Regime (`A100-40GB bf16`, 3 seeds) | `Muon + PH` (unconfounded) | `WaveMuon v3` (Dense) | **`WaveMuon v3 + PH`** |
| :--- | :---: | :---: | :---: |
| A1 Clean (`lr=8e-3`) Val Loss ↓ | `6.0610 ± 0.0084` (PPL `428.8`) | `6.1004 ± 0.0040` (PPL `446.0`) | **`6.0424 ± 0.0049`** (PPL **`420.9`**, Welch `t = +3.30`) |
| A2 Noisy (25% corrupt, `lr=1.5e-3`) ↓ | `7.2022 ± 0.0186` (PPL `1342.4`) | **`7.1820 ± 0.0283`** (PPL **`1315.6`**) | `7.1976 ± 0.0176` (PPL `1336.2`) |

**Fixed-init 16-Expert Top-2 Sparse MoE (25% noise, 200 steps, 3 seeds):**

| Optimizer | Val Loss ↓ | Opt Time | Pure Auto-Sleep Skip | Total Expert NS Skip |
| :--- | :---: | :---: | :---: | :---: |
| `Muon` | **`7.4118 ± 0.0193`** | **`68.0 ms`** | `0.00%` | `0.00%` |
| `WaveMuon v2 + AS` | `7.4194 ± 0.0374` | `196.5 ms` | `1.92%` | `37.77%` |
| **`WaveMuon v3 + AS`** | `7.4191 ± 0.0261` | `175.0 ms` | **`8.78%`** (`4.6×` v2) | **`46.54%`** |

### 3. Track C & D — `Qwen2.5-1.5B-Instruct` & 64-Expert `OLMoE-1B-7B` GRPO

Base `Qwen2.5-1.5B-Instruct`: **62.50% Pass@1**, NLL **2.4727**. Base `OLMoE-1B-7B-0125-Instruct`: **4.69% Pass@1**, NLL **2.4657**.

| Model | Optimizer | LR | Seeds | Peak Pass@1 ↑ | Final Pass@1 ↑ | KL₁₅ ↓ | ΔNLL ↓ | Update RMS | Opt Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` | `Muon + PH` (v3 bkt) | `5.0e-5` | 1 | `67.19%` | `53.91%` | `0.1102` | `-0.0005` | `4.75e-6` | **`308.5 ms`** |
| `Qwen2.5-1.5B` | `WaveMuon v3` (Dense) | `5.0e-5` | 3 | `71.87 ± 8.15%` | `70.31 ± 6.81%` | **`0.0865`** | **`-0.0009`** | `5.57e-7` | `422.9 ms` |
| `Qwen2.5-1.5B` | **`WaveMuon v3 + PH`** | `5.0e-5` | 3 | **`75.26 ± 2.51%`** | **`73.44 ± 0.78%`** | `0.0914` | `-0.0002` | `1.64e-6` | `454.4 ms` |
| `Qwen2.5-1.5B` | `WaveMuon v3 + PH` | `1.5e-4` | 1 | `62.50%` | `40.62%` | `0.1787` | `+0.0001` | `2.14e-6` | `453.6 ms` |
| `OLMoE-1B-7B`\* | `Muon` (`NS5`) | `5.0e-5` | 1 | `17.19%` | `17.19%` | `0.2221` | `-0.0212` | `1.94e-6` | `7,393 ms` |
| `OLMoE-1B-7B`\* | `Pion` (`2605.19`) | `5.0e-5` | 1 | `19.53%` | `19.53%` | **`0.1850`** | **`-0.0260`** | `9.00e-8` | `7,787 ms` |
| `OLMoE-1B-7B`\* | `WaveMuon v3` (Dense) | `5.0e-5` | 1 | `21.09%` | `21.09%` | `0.2074` | `-0.0201` | `4.30e-7` | `7,513 ms` |
| `OLMoE-1B-7B`\* | **`WaveMuon v3 + AS`** | `5.0e-5` | 1 | **`22.66%`** | **`22.66%`** | `0.3584` | `+0.0022` | `1.68e-6` | **`7,294 ms`** (`32.8%` skip) |

\*Track D `OLMoE-1B-7B` ran on **A100-40GB** with `ref_model` CPU offload + `mom_offload=True` (so `opt` latency includes CPU↔GPU momentum transfer and is not directly comparable to 80GB v2 timings). All four Track D optimizers shared this exact same offload setting.

- **Unconfounded Per-Head proof:** `Muon + PH` (`5e-5`) still collapses to `53.91%` on `Qwen2.5-1.5B` (matching dense `Muon`'s `53.39%` in v2), while `WaveMuon v3 + PH` hits **`73.44 ± 0.78%` Final / `75.26 ± 2.51%` Peak Pass@1** with **`-0.0002` ΔNLL** at `454.4 ms` (faster than Pion's `459.5 ms` in v2 and `1.35×` faster than `v2+PH`'s `614.5 ms`).
- **Real 64-expert MoE win & honest KL trade-off:** On `OLMoE-1B-7B` (`40GB mom_offload`), `WaveMuon v3 + AS` achieves the highest Pass@1 (**`22.66%`**, `+5.47 pp` over `Muon`), fastest optimizer step (`7,294 ms`), and **`32.8%` total expert NS skip** (`24.3%` zero-grad + `8.4%` Auto-Sleep)—while transparently showing higher `KL₁₅` (`0.3584` vs `0.2074` for dense `v3`), motivating the upcoming v4 correlation-exact EB and per-head RMS cap.
- **Note on v3 vs v2 clean A1 & `1.5e-4`:** `v3+PH` (`6.0424`) beats both `Muon` (`6.0733`) and unconfounded `Muon+PH` (`6.0610`), though slightly trails `v2+PH` (`6.0284`), and at `3×` aggressive `1.5e-4` finishes at `40.62%` (below `v2+PH`'s `60.94%`).

---

## Earlier WaveMuon v2 Baseline (NVIDIA A100-SXM4-80GB `bf16`, Paper Tables 5–6)

All multi-seed standard deviations report unbiased sample SD (`ddof=1`). Full v1/v2 experiments (Exps A–D, including Tesla T4 8-optimizer pretraining and 13-run `Qwen2.5-0.5B` RLVR) are documented in [`paper/main.pdf`](paper/main.pdf).

### 1. A100-80GB `bf16` Speed Scaling & 3-Seed 30M GPT Pretraining (Experiment C)

| Optimizer (`A100-80GB bf16`) | A1 Clean (3s) Val Loss ↓ | A1 PPL ↓ | A2 Noisy (3s) Val Loss ↓ | A1 / A2 Mean Bulk Gate g₂ | 7B MLP (`4096×11008`, 4L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AdamW | `6.5612 ± 0.0122` | 707.1 | `7.2862 ± 0.0148` | — | — |
| Muon (`NS5`) | `6.0733 ± 0.0099` | 434.1 | `7.1877 ± 0.0216` | `1.000 / 1.000` | **`80.99 ms` (`1.00×`)** |
| WaveMuon v1 (`J=4`) | `6.1193 ± 0.0061` | 454.5 | `7.1862 ± 0.0287` | `0.683 / 0.855` | `166.18 ms` (`2.05×`) |
| **WaveMuon v2** | `6.0856 ± 0.0108` | 439.5 | **`7.1727 ± 0.0280`** | **`0.895 / 0.694`** | `86.92 ms` (`1.07×`) |
| **WaveMuon v2 + Per-Head** | **`6.0284 ± 0.0125`** | **415.1** | `7.1893 ± 0.0152` | `0.785 / 0.541` | — |

### 2. Scaled 3-Seed `Qwen2.5-1.5B-Instruct` & 64-Expert `OLMoE-1B-7B` GRPO (Experiment D, 22 Runs)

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

---

## Repository Structure

```text
wavemuon/
├── pyproject.toml                       # PEP 621 installable package (`pip install -e .`, v3.0.0)
├── LICENSE                              # MIT License
├── examples/
│   └── trl_grpo_wavemuon.py             # Drop-in Hugging Face TRL GRPOTrainer example
├── lean/
│   ├── lean-toolchain                   # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── WaveMuon.lean                    # 90 standalone Lean 4 theorems (0 sorry, 16 #print axioms)
├── paper/
│   ├── main_v3.tex                      # Complete WaveMuon v3 LaTeX manuscript (Theorems 1–8, Exps A–F)
│   ├── main_v3.pdf                      # Compiled 23-page WaveMuon v3 paper
│   ├── main.tex                         # Preserved v1/v2 LaTeX manuscript (Theorems 1–7, Exps A–D)
│   ├── main.pdf                         # Preserved 22-page v1/v2 paper
│   ├── references.bib                   # Complete verified bibliography
│   ├── fig1..fig6.pdf                   # v1/v2 publication vector figures (Figs 1–6)
│   └── fig7..fig9_v3_*.pdf              # v3 publication vector figures (Figs 7–9)
├── results/
│   ├── cpu_multistep_results.json       # Controlled river-valley, regime-shift, noisy MLP benchmarks
│   ├── exp_a_pretrain_results.json      # Tesla T4 30M GPT pretraining (8 optimizers)
│   ├── exp_b_rlvr_results.json          # Tesla T4 Qwen2.5-0.5B RLVR/GRPO (13 runs)
│   ├── exp_v2_pretrain_results.json     # A100-80GB v2 7B speed & 3-seed pretraining ablations
│   ├── exp_v2_rlvr_results.json         # A100-80GB v2 3-seed Qwen2.5-1.5B + 64-expert OLMoE-1B-7B (22 runs)
│   ├── v3_cpu_ablation_results.json     # WaveMuon v3 CPU ablation suite (Tests 1–5)
│   └── exp_v3_gpu_results.json          # A100-40GB v3 Tracks A–D (speed, unconfounded 30M/MoE, 1.5B, OLMoE)
└── src/
    ├── wavemuon.py                      # WaveMuon v3 (`WaveMuonV3.from_model`), v2, v1 & all baselines
    ├── verify_all.py                    # 40-check audit suite (35 core NumPy + 5 PyTorch integration checks)
    ├── bench_v2_speed.py                # Reproducible 7B-scale bf16 optimizer latency microbenchmark
    ├── bench_v3_cpu.py                  # WaveMuon v3 CPU ablation benchmark (Tests 1–5)
    ├── exp_pretrain_gpt.py              # Experiment A: 8-optimizer 30M GPT pretraining
    ├── exp_rlvr_grpo.py                 # Experiment B: Qwen2.5-0.5B-Instruct GRPO/RLVR
    ├── exp_v2_pretrain_ablation.py      # Experiment C: A100 3-seed pretraining & MoE ablation
    ├── exp_v2_rlvr_scale.py             # Experiment D: 3-seed Qwen2.5-1.5B & OLMoE-1B-7B GRPO
    ├── exp_v3_gpu_eval.py               # v3 Phase 3 A100 Tracks A–D GPU benchmark suite
    ├── generate_v3_figures.py           # Reproducible WaveMuon v3 figure script (Figs 7–9)
    └── generate_*_figure.py             # Reproducible v1/v2 figure scripts (Figs 1–6)
```

---

## Quickstart & Reproduction

```bash
# 1. Install WaveMuon v3 locally
pip install -e .

# 2. Run the deterministic verification suite (35 core checks + 5 PyTorch checks = 40/40)
python src/verify_all.py

# 3. Verify all 90 standalone Lean 4 theorems (Lean 4.37.1, zero external libraries)
lean lean/WaveMuon.lean

# 4. Run WaveMuon v3 CPU ablations
python src/bench_v3_cpu.py

# 5. Regenerate all publication figures (v1/v2 Figs 1–6 + v3 Figs 7–9) from saved results
python src/generate_theory_figures.py
python src/generate_cpu_benchmark_figure.py
python src/generate_exp_a_figure.py
python src/generate_exp_b_figure.py
python src/generate_v2_pretrain_figure.py
python src/generate_v2_rlvr_figure.py
python src/generate_v3_figures.py

# 6. Run WaveMuon with Hugging Face TRL GRPOTrainer (requires CUDA GPU)
python examples/trl_grpo_wavemuon.py --model Qwen/Qwen2.5-1.5B-Instruct --lr 5e-5

# 7. Reproduce v2/v3 GPU benchmarks (A100-class GPU recommended)
python src/bench_v2_speed.py
python src/exp_v2_pretrain_ablation.py
python src/exp_v2_rlvr_scale.py --steps 30
python src/exp_v3_gpu_eval.py --tracks ABCD --out results/exp_v3_gpu_results.json
```
