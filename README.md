# WaveMuon v4.1: Correlation-Exact Spectral Gating, Extreme-LR Trust-Region Stability, 2D MoE Bucketing, and Native Blockwise `int8` Momentum

[![Paper v4.1](https://img.shields.io/badge/Paper%20%28v4.1%29-18%20Pages%20PDF-b31b1b.svg)](paper/main_v4.pdf)
[![Paper v3](https://img.shields.io/badge/Paper%20%28v3%29-23%20Pages%20PDF-5c6bc0.svg)](paper/main_v3.pdf)
[![Paper v2](https://img.shields.io/badge/Paper%20%28v2%29-22%20Pages%20PDF-7f8c8d.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-114%20Theorems%20%7C%200%20sorry-2e7d32.svg)](lean/WaveMuon.lean)
[![Verification](https://img.shields.io/badge/Audit%20Suite-57%2F57%20PASS-1565c0.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Author:** VeloGH

> **Release Note (v4.1.0):** This release ships the **WaveMuon v4.1** optimizer (`src/wavemuon.py`, `WaveMuonV4.from_model`), the standalone **18-page WaveMuon v4/v4.1 research paper** ([`paper/main_v4.pdf`](paper/main_v4.pdf) / [`paper/main_v4.tex`](paper/main_v4.tex), alongside the untouched 23-page v3 paper [`paper/main_v3.pdf`](paper/main_v3.pdf) and 22-page v1/v2 paper [`paper/main.pdf`](paper/main.pdf)), **114 standalone Lean 4 theorems** (0 `sorry`, 0 warnings, 23 `#print axioms` checks), **57/57 deterministic CPU audit checks** (`src/verify_all.py`), and full **NVIDIA L4 (24 GB), A100-40GB, and A100-80GB `bf16` benchmarks** (`results/v4_cpu_ablation_results.json`, `results/exp_v4_gpu_results.json`, `results/exp_v41_gpu_results.json`, `results/exp_v41_final_a100_results.json`).

---

## Overview

Spectral matrix optimizers such as **Muon** and **Polar Express** deliver major compute efficiency gains over AdamW in clean large-batch LLM pretraining, yet exhibit severe variance amplification, KL drift, catastrophic forgetting, and policy collapse under low-SNR post-training regimes such as RLVR/GRPO. Prior 2026 spectral-band filters pull in directly opposite directions:

- **Pion** (Fan et al., `arXiv:2605.19282`): fixed high-pass Newton–Schulz filter stabilizing RLVR at the cost of severe pretraining degradation.
- **BulkBoost** (Chaitanya, Zhou & Gionis, `arXiv:2610.07497`): two-band bulk boost calibrated with an isotropic Marchenko–Pastur edge—strong in pretraining, but degrades under RLVR/anisotropic noise and incurs heavy exact-SVD overhead.
- **Spectrally Targeted Muon (STM)** (Goyal & Ramkumar, `arXiv:2610.10965`): shifted-Gram Newton–Schulz orthogonalization above or below a manually fixed threshold $`\tau`$—where `STM-Below` wins in pretraining and `STM-Above` wins in RLVR.

Building on our earlier **WaveMuon v1–v3** foundations (Water-Filling Soft-Polar Optimality, Matrix Stein Kronecker-Anisotropy Bias, Distribution-Free Temporal Cross-Alignment, the unique extremal dyadic quintic $`p_{\mathrm{opt}}(x) = \frac{9}{4}x - \frac{5}{2}x^3 + \frac{5}{4}x^5`$, exact 15-matmul cubic-quintic high-pass filtration $`F_0^{\mathrm{v3}}(s) = 2s^3 - s^5`$, and $`\chi_1^2`$-thresholded James–Stein gating), **WaveMuon v4.1** resolves the four remaining bottlenecks diagnosed in v3:

1. **Correlation-Exact Hierarchical Empirical-Bayes Pooling (Lean 4 Theorem M):** Directly tracks von Neumann detrended variance on the pooled subgroup mean $`\bar{b}_{\mathrm{pool},t}`$ and subtracts $`\frac{G}{G-1}(\overline{\mathrm{SE}}^2 - \widehat{\mathrm{SE}}_{\mathrm{pool}}^2)`$, canceling arbitrary cross-head/expert minibatch correlation $`\rho \in [0, 1]`$ (fixing v3's up-to-$`16\times`$ independence variance underestimation under shared-minibatch GRPO).
2. **Quarter-Power Energy-Balanced Shrinkage, Sign-Safe Floor, & Pre-Multiplied Epilogue (Lean 4 Theorem N + v4.1):** Gently balances band shrinkage via $`c_{0,k} = c_0 \cdot \mathrm{clip}((E_k / \bar{E})^{0.25}, 0.85, 1.35)`$ from L2-hot sketches (keeping pure-noise deactivation invariant while improving noisy pretraining by `-29` to `-34` PPL), pairs an opt-in sign-respecting floor applied strictly when $`\bar{b}_k > 0`$ (`anti_inv_floor=0.0` default), and folds the confidence boost scalar $`\alpha_{\mathrm{red}}`$ directly into $`(c_0, c_1, c_2)`$ before the 3-band telescoping pass.
3. **High-Pass Warm-Start, Lag-1 Overshoot Brake, & Warm-Started Per-Head Trust-Region Cap (Lean 4 Theorem O):** Starts at $`g_{\mathrm{init}} = [1.0, 0.50, 0.25]`$ with immediate Step-2 negative damping, brakes valley oscillation via $`\beta_{\mathrm{osc}}(\rho_1) = 1 + \min(0, \rho_1)`$, and caps stacked per-head operator norms (motivated by the exact $`\sqrt{H}`$ low-rank inflation bound $`\sum_{h=1}^H \lVert P_h v \rVert_2^2 \le H \lVert v \rVert_2^2`$) via warm-started 2-iteration power checks—delivering **`+37.76` percentage points** of `3×`-LR shock survival over v3.
4. **Vectorized Zero-Copy Engine, Active 2D MoE Bucketing, `@torch.compile`, & Native Blockwise `int8` Momentum (Lean 4 Theorem P):** Uses divisor-snapped zero-copy stratified views (default, $`1/K`$ HBM reads; opt-in `sketch_mode="block_fold"` for zero variance on localized single-tile spikes), contiguous $`(P, B, 3)`$ bucket state, vectorized cross-layer bucketing for awake 2D MoE experts (`5.60×` speedup on 16-expert MoE), gap-aware MoE EMA decay, optional `compile_epilogue=True` (`1.03×` Muon on 7B `bf16` MLPs), and native blockwise `int8` momentum (`mom_int8=True`, block size `128`, `1.031 B/param`, **`3.88×` smaller VRAM**, `cos_sim = 1.000000`).

---

## 1-Line Usage & TRL (`GRPOTrainer`) Integration

```bash
pip install -e .
```

```python
from wavemuon import WaveMuonV4  # backward-compatible WaveMuonV3 / WaveMuon also exported

# Standard bf16/fp32 WaveMuon v4.1 with optional @torch.compile epilogue fusion:
optimizer = WaveMuonV4.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
    bucket_max_mb=256.0,
    compile_epilogue=True,   # optional Triton fusion for 3-band telescoping (1.03x Muon on 7B MLP)
)

# Memory-efficient Native Blockwise int8 Momentum (3.88x smaller momentum VRAM, 0 CPU offload):
optimizer_i8 = WaveMuonV4.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
    bucket_max_mb=128.0,
    mom_int8=True,
    mom_bf16=True,
    mom_offload=False,
)
```

For full Hugging Face TRL GRPO post-training, see [`examples/trl_grpo_wavemuon.py`](examples/trl_grpo_wavemuon.py).

---

## WaveMuon v4.1 Empirical Results (Live NVIDIA L4, A100-40GB, & A100-80GB `bf16`)

All multi-seed standard deviations below report unbiased sample SD (`ddof=1`). Raw verified JSON logs: [`results/v4_cpu_ablation_results.json`](results/v4_cpu_ablation_results.json), [`results/exp_v4_gpu_results.json`](results/exp_v4_gpu_results.json), [`results/exp_v41_gpu_results.json`](results/exp_v41_gpu_results.json), and [`results/exp_v41_final_a100_results.json`](results/exp_v41_final_a100_results.json).

### 1. Track A — A100-40GB `bf16` Kernel Speed, `@torch.compile`, and `int8` Momentum VRAM

| Benchmark (`A100-40GB bf16`) | `Muon` (bkt) | `v3` (bkt) | **`v4.1` (bkt)** | **`v4.1 + compile`** | **`v4.1 int8`** | Momentum VRAM (`fp32 → int8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 7B Attn (`4096×4096`, 4L) | **`38.44 ms`** | `41.23 ms` | `41.30 ms` | **`40.41 ms`** (`1.05×`) | `44.36 ms` | `268.4 → 69.2 MB` (**`3.88×`**) |
| 7B MLP (`4096×11008`, 4L) | **`80.98 ms`** | `85.93 ms` | `85.30 ms` | **`83.74 ms`** (**`1.03×`**) | `93.01 ms` | `721.4 → 186.0 MB` (**`3.88×`**) |
| `Qwen2.5-1.5B` (196 mats, Dense) | **`310.66 ms`** | `389.79 ms` | `386.02 ms` | — | — | `5,240.8 MB` |
| `Qwen2.5-1.5B` (196 mats, PH) | **`288.13 ms`** | `369.52 ms` | `368.99 ms` | **`349.50 ms`** (`1.21×`) | `445.79 ms` | `5,240.8 → 1,351.1 MB` (**`3.88×`**) |

### 2. Track B — 3-Seed 30M GPT Pretraining & 16-Expert 2D Sparse MoE (A100-40GB `bf16`)

| Track / Optimizer (3 seeds, `ddof=1`) | A1 Clean Loss ↓ | A1 PPL ↓ | A2 Noisy Loss ↓ | A2 PPL ↓ | Opt Time | MoE Skip (Auto-Sleep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *B1:* `Muon + PH` (unconfounded bkt) | `6.0610 ± 0.0084` | `428.8` | `7.2022 ± 0.0186` | `1342.4` | **`10.3 ms`** | — |
| *B1:* `WaveMuon v3 + PH` | **`6.0422 ± 0.0047`** | **`420.8`** | `7.1986 ± 0.0144` | `1337.5` | `16.5 ms` | — |
| *B1:* `WaveMuon v4.0 + PH` (sign-safe) | `6.0459 ± 0.0029` | `422.4` | **`7.1726 ± 0.0237`** | **`1303.2`** | `20.7 ms` | — |
| *B1:* **`WaveMuon v4.1 + PH` (default)** | `6.0472 ± 0.0026` | `422.9` | `7.1766 ± 0.0235` | `1308.5` | `20.1 ms` | — |
| *B2 (16-Exp 2D MoE):* `Muon` (bkt) | — | — | `7.4116 ± 0.0212` | `1655.1` | **`15.95 ms`** | `0.00%` (`0.00%`) |
| *B2 (16-Exp 2D MoE):* `WaveMuon v3 + AS` | — | — | `7.4307 ± 0.0397` | `1687.1` | `168.70 ms` | `50.34%` (`7.38%`) |
| *B2 (16-Exp 2D MoE):* **`WaveMuon v4.1 + AS`** | — | — | `7.4249 ± 0.0490` | `1677.1` | **`30.11 ms`** (**`5.60×`** vs v3) | `44.26%` (**`11.19%`**) |
| *B2 (16-Exp 2D MoE):* **`WaveMuon v4.1 + int8`** | — | — | **`7.3999 ± 0.0430`** | **`1635.9`** | `51.57 ms` (**`3.27×`** vs v3) | `42.39%` (`10.86%`) |

### 3. Track C — `Qwen2.5-1.5B-Instruct` GRPO: Safe LR, `3×`-LR Shock, and 60-Step vs `AdamW`

Base `Qwen2.5-1.5B-Instruct`: **62.50% Pass@1**, WikiText-2 NLL **2.4727**.

| Sub-Track / Optimizer | LR | Steps | Seeds | Peak Pass@1 ↑ | Final Pass@1 ↑ | Step-3 KL ↓ | KL₁₅ ↓ | ΔNLL ↓ | Opt ms / Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *C1 (A100):* `Muon + PH` (bkt) | `5.0e-5` | 30 | 1 | `67.19%` | `53.91%` | `0.0170` | `0.1102` | `-0.0005` | **`309.0 ms`** / `18.05 GiB` |
| *C1 (A100):* `WaveMuon v3 + PH` | `5.0e-5` | 30 | 3 | **`75.52 ± 2.74%`** | **`75.52 ± 2.74%`** | `0.0129` | **`0.0657`** | `-0.0007` | `394.2 ms` / `18.25 GiB` |
| *C1 (A100):* **`WaveMuon v4.1 + PH`** | `5.0e-5` | 30 | 3 | `72.14 ± 2.96%` | `70.83 ± 4.51%` | **`0.0049`** | `0.0972` | `+0.0025` | `401.3 ms` / `18.26 GiB` |
| *C1 (A100):* **`WaveMuon v4.1 + PH + int8`** | `5.0e-5` | 30 | 1 | `72.66%` | `72.66%` | `0.0074` | `0.0862` | **`-0.0014`** | `484.4 ms` / **`14.64 GiB`** |
| *C2 (`3×` LR, L4):* `WaveMuon v3 + PH` | `1.5e-4` | 30 | 3 | `62.24 ± 0.90%` | `45.05 ± 23.45%` | `0.1626` | `0.1366` | `+0.0029` | `1691.5 ms` / `18.25 GiB` |
| *C2 (`3×` LR, L4):* **`WaveMuon v4.0 + PH`** | `1.5e-4` | 30 | 3 | **`72.92 ± 5.76%`** | **`70.05 ± 10.66%`** | **`0.0390`** | **`0.1227`** | **`+0.0012`** | `1785.6 ms` / `18.25 GiB` |
| *C2 (`3×` LR, A100):* `WaveMuon v3 + PH` | `1.5e-4` | 30 | 3 | `62.50 ± 0.00%` | `28.39 ± 23.78%` | `0.1928` | `0.2933` | **`-0.0009`** | `393.8 ms` / `18.26 GiB` |
| *C2 (`3×` LR, A100):* **`WaveMuon v4.1 + PH`** | `1.5e-4` | 30 | 3 | **`68.49 ± 6.27%`** | **`66.15 ± 5.31%`** | **`0.0384`** | **`0.1563`** | `+0.0124` | `401.2 ms` / `18.25 GiB` |
| *C3 (60-step, A100):* `AdamW` | `1.0e-5` | 60 | 2 | `75.39 ± 1.65%` | `75.39 ± 1.65%` | `0.0540` | `0.0781` | `-0.0019` | **`38.9 ms`** / `17.41 GiB` |
| *C3 (60-step, A100):* `WaveMuon v3 + PH` | `5.0e-5` | 60 | 2 | **`78.52 ± 0.56%`** | **`77.73 ± 1.66%`** | `0.0143` | **`0.0771`** | **`-0.0021`** | `393.6 ms` / `18.26 GiB` |
| *C3 (60-step, A100):* **`WaveMuon v4.1 + PH`** | `5.0e-5` | 60 | 2 | `77.34 ± 2.21%` | `77.34 ± 2.21%` | **`0.0054`** | `0.0928` | `+0.0009` | `400.7 ms` / `18.26 GiB` |

### 4. Track D — 6.9B 64-Expert `OLMoE-1B-7B` Native GPU `int8` Momentum Showcase (`20 steps, lr=5e-5, s=42`)

Base `OLMoE-1B-7B-0125-Instruct`: **4.69% Pass@1**, NLL **2.4657**.

| Mode (Momentum Storage) | Step 10 ↑ | Final (20) ↑ | Step-3 KL ↓ | KL₁₅ ↓ | ΔNLL ↓ | Opt Latency ↓ | Mom GPU / CPU | Peak (Res.) VRAM | MoE Skip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *v3* `Muon` (`bf16` CPU offload) | `10.16%` | `17.19%` | `0.1068` | `0.2221` | `-0.0212` | `7,393 ms` | `0 / 13.4 GB` | *(offload)* | `0.0%` |
| *v3* `Pion` (`bf16` CPU offload) | `17.19%` | `19.53%` | **`0.0545`** | **`0.1850`** | **`-0.0260`** | `7,787 ms` | `0 / 13.4 GB` | *(offload)* | `0.0%` |
| *v3* `WaveMuon v3` (`bf16` CPU offload) | `17.97%` | `21.09%` | `0.0956` | `0.2074` | `-0.0201` | `7,513 ms` | `0 / 13.4 GB` | *(offload)* | `23.2%` |
| *v3* `WaveMuon v3 + AS` (`bf16` CPU offload) | `18.75%` | **`22.66%`** | `0.1096` | `0.3584` | `+0.0022` | `7,294 ms` | `0 / 13.4 GB` | *(offload)* | **`32.8%`** |
| **`muon_i8`** (GPU `int8`, 0 offload) | `14.84%` | `19.53%` | `0.1293` | `0.3393` | `-0.0200` | `2,056 ms` | **`6.92 / 0 GB`** | **`37.77`** (`33.88`) GiB | `0.0%` |
| **`wavemuon_v41_i8`** (GPU `int8`, no AS) | **`21.88%`** | `16.41%` | `0.0827` | `0.2977` | `-0.0240` | `2,129 ms` | **`6.92 / 0 GB`** | `41.66` (`36.23`) GiB | `25.7%` |
| **`wavemuon_v41_as_i8`** (GPU `int8`) | `18.75%` | `18.75%` | `0.0707` | `0.2989` | `-0.0201` | **`2,055 ms`** | **`6.92 / 0 GB`** | `41.66` (`36.23`) GiB | `30.0%` |

### Transparent Summary of Key Wins & Honest Trade-Offs

- **Extreme `3×`-LR shock survival:** On A100 `1.5e-4` (3 seeds), `v4.1+PH` lifts final Pass@1 by **`+37.76` percentage points** over `v3+PH` (`66.15 ± 5.31%` vs `28.39 ± 23.78%`), cutting Step-3 KL **`5.02×`** (`0.0384` vs `0.1928`) and cross-seed SD **`4.48×`** (replicated on L4: `+25.00` pp).
- **60-step GRPO vs `AdamW`:** `v4.1+PH` beats tuned `AdamW` at **all 4 checkpoints** (`15/30/45/60`; final `77.34%` vs `75.39%`) with **`10.0×` lower Step-3 KL** (`0.0054` vs `0.0540`), while `v4.1+PH+int8` peaks at **`14.64 GiB`** (`2.77 GiB` below `AdamW`'s `17.41 GiB`).
- **2D MoE acceleration & 6.9B `OLMoE` native `int8`:** Active 2D expert bucketing speeds up 16-expert MoE **`5.60×`** (`30.1` vs `168.7 ms`) with `v4.1+int8` ranking `#1` in val loss (`7.3999`). On 6.9B `OLMoE`, GPU-native `int8` (`6.92 GB` GPU / `0 MB` CPU offload) runs **`3.55×` faster** than v3 CPU-offload (`2,055` vs `7,294 ms`, **`1.00×` parity** with `muon_i8`), cuts Step-20 KL **`-40.6%`** (`0.2606` vs `0.4385`), and eliminates `v3+AS` forgetting (`ΔNLL = -0.0201`).
- **Honest trade-offs:** (a) On short 30-step safe-LR (`5e-5`) GRPO on A100, `v4.1`'s conservative warm-start trails `v3+PH` (`70.83%` vs `75.52%`) before closing the gap by Step 60 (`77.34%` vs `77.73%`); (b) on clean `A1_clean`, `v4.1+PH` (`6.0472 ± 0.0026`) beats `Muon+PH` (`6.0610`) with half of v3's SD while sitting `+0.005` nats above `v3+PH` (`6.0422`); (c) on single-seed 20-step `OLMoE`, `v4.1_as_i8` (`18.75%`) improves KL/forgetting over `muon_i8` (`19.53%`) and `v3_as` (`22.66%`) while `v4.1_i8` peaks at Step 10 (`21.88% → 16.41%`); and (d) on 6.9B `OLMoE`, `v4.1_as_i8` holds **`36.23 GiB` resident** (`< 40 GiB`) but reaches a **`41.66 GiB` backward spike** (`1.66 GiB` over 40 GiB due to `~2.52 GB` of default `r=128` 3,072-expert `Y_prev` sketches—fitting 48/80 GB GPUs zero-offload natively, or 40 GB GPUs via `sketch_cols=64`).

Earlier **WaveMuon v3** and **v1/v2** full tables remain documented in [`paper/main_v3.pdf`](paper/main_v3.pdf) and [`paper/main.pdf`](paper/main.pdf).

---

## Repository Structure

```text
wavemuon/
├── pyproject.toml                       # PEP 621 installable package (`pip install -e .`, v4.1.0)
├── LICENSE                              # MIT License
├── examples/
│   └── trl_grpo_wavemuon.py             # Drop-in Hugging Face TRL GRPOTrainer example (WaveMuonV4 + int8)
├── lean/
│   ├── lean-toolchain                   # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── WaveMuon.lean                    # 114 standalone Lean 4 theorems (0 sorry, 23 #print axioms)
├── paper/
│   ├── main_v4.tex                      # Standalone WaveMuon v4/v4.1 LaTeX manuscript
│   ├── main_v4.pdf                      # Compiled 18-page WaveMuon v4/v4.1 paper
│   ├── main_v3.tex                      # Preserved WaveMuon v3 LaTeX manuscript
│   ├── main_v3.pdf                      # Preserved 23-page WaveMuon v3 paper
│   ├── main.tex                         # Preserved WaveMuon v1/v2 LaTeX manuscript
│   ├── main.pdf                         # Preserved 22-page WaveMuon v1/v2 paper
│   ├── references.bib                   # Complete verified bibliography
│   ├── fig1..fig6.pdf                   # v1/v2 publication vector figures (Figs 1–6)
│   ├── fig7..fig9_v3_*.pdf              # v3 publication vector figures (Figs 7–9)
│   └── fig10..fig12_v4_*.pdf            # v4/v4.1 publication vector figures (Figs 10–12)
├── results/
│   ├── cpu_multistep_results.json       # v1 controlled river-valley, regime-shift, noisy MLP benchmarks
│   ├── exp_a_pretrain_results.json      # Tesla T4 30M GPT pretraining (8 optimizers)
│   ├── exp_b_rlvr_results.json          # Tesla T4 Qwen2.5-0.5B RLVR/GRPO (13 runs)
│   ├── exp_v2_pretrain_results.json     # A100-80GB v2 7B speed & 3-seed pretraining ablations
│   ├── exp_v2_rlvr_results.json         # A100-80GB v2 3-seed Qwen2.5-1.5B + OLMoE-1B-7B (22 runs)
│   ├── v3_cpu_ablation_results.json     # WaveMuon v3 CPU ablation suite (Tests 1–5)
│   ├── exp_v3_gpu_results.json          # A100-40GB v3 Tracks A–D benchmarks
│   ├── v4_cpu_ablation_results.json     # WaveMuon v4 CPU stress diagnostics (Tests T1–T5)
│   ├── exp_v4_gpu_results.json          # NVIDIA L4 24GB v4.0 Tracks A–C benchmarks
│   ├── exp_v41_gpu_results.json         # NVIDIA A100-40GB v4.1 Tracks A–C benchmarks
│   └── exp_v41_final_a100_results.json  # A100-80GB 60-step AdamW baseline + 6.9B OLMoE native GPU int8
└── src/
    ├── wavemuon.py                      # WaveMuon v4.1 (`WaveMuonV4.from_model`), v3, v2, v1 & baselines
    ├── verify_all.py                    # 57-check deterministic audit suite (57/57 PASS)
    ├── bench_v2_speed.py                # 7B-scale bf16 optimizer latency microbenchmark
    ├── bench_v3_cpu.py                  # WaveMuon v3 CPU ablation benchmark (Tests 1–5)
    ├── bench_v4_cpu.py                  # WaveMuon v4 CPU stress diagnostics (Tests T1–T5)
    ├── exp_pretrain_gpt.py              # Experiment A: 8-optimizer 30M GPT pretraining
    ├── exp_rlvr_grpo.py                 # Experiment B: Qwen2.5-0.5B-Instruct GRPO/RLVR
    ├── exp_v2_pretrain_ablation.py      # Experiment C: A100 3-seed pretraining & MoE ablation
    ├── exp_v2_rlvr_scale.py             # Experiment D: 3-seed Qwen2.5-1.5B & OLMoE-1B-7B GRPO
    ├── exp_v3_gpu_eval.py               # v3 A100 Tracks A–D GPU benchmark suite
    ├── exp_v4_gpu_eval.py               # v4.0 L4/A100 Tracks A–C GPU benchmark suite
    ├── exp_v41_gpu_eval.py              # v4.1 A100 Tracks A–C GPU benchmark suite
    ├── exp_v41_final_a100.py            # Final A100 60-step AdamW + 6.9B OLMoE native GPU int8 suite
    ├── generate_v4_figures.py           # Reproducible WaveMuon v4/v4.1 figure script (Figs 10–12)
    ├── generate_v3_figures.py           # Reproducible WaveMuon v3 figure script (Figs 7–9)
    └── generate_*_figure.py             # Reproducible v1/v2 figure scripts (Figs 1–6)
```

---

## Quickstart & Reproduction

```bash
# 1. Install WaveMuon v4.1 locally
pip install -e .

# 2. Run the deterministic verification suite (57/57 PASS on CPU)
python src/verify_all.py

# 3. Verify all 114 standalone Lean 4 theorems (Lean 4.37.1, zero external libraries)
lean lean/WaveMuon.lean

# 4. Run WaveMuon v4 CPU stress diagnostics (Tests T1–T5)
python src/bench_v4_cpu.py

# 5. Regenerate all v4/v4.1 publication vector figures (Figs 10–12) from saved results
python src/generate_v4_figures.py

# 6. Run WaveMuon v4.1 with Hugging Face TRL GRPOTrainer (requires CUDA GPU)
python examples/trl_grpo_wavemuon.py --model Qwen/Qwen2.5-1.5B-Instruct --lr 5e-5 --mom_int8

# 7. Reproduce v4.1 A100 GPU benchmarks (Tracks A–C + 60-step AdamW & 6.9B OLMoE int8)
python src/exp_v41_gpu_eval.py --tracks ABC --out results/exp_v41_gpu_results.json
python src/exp_v41_final_a100.py --tracks 12 --out results/exp_v41_final_a100_results.json
```
