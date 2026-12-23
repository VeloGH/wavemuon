# WaveMuon v5: Tangent-Quintic Cascades, 4-Band Dyadic Filtration, Triton Symmetric-Gram Kernels, and Native Sub-40 GiB 6.9B MoE Optimization

[![Paper v5](https://img.shields.io/badge/Paper%20%28v5%29-17%20Pages%20PDF-b31b1b.svg)](paper/main_v5.pdf)
[![Paper v4.1](https://img.shields.io/badge/Paper%20%28v4.1%29-18%20Pages%20PDF-c62828.svg)](paper/main_v4.pdf)
[![Paper v3](https://img.shields.io/badge/Paper%20%28v3%29-23%20Pages%20PDF-5c6bc0.svg)](paper/main_v3.pdf)
[![Paper v2](https://img.shields.io/badge/Paper%20%28v2%29-22%20Pages%20PDF-7f8c8d.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-150%20Theorems%20%7C%200%20sorry-2e7d32.svg)](lean/WaveMuon.lean)
[![Verification](https://img.shields.io/badge/Audit%20Suite-69%2F69%20PASS-1565c0.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Author:** VeloGH

> **Release Note (v5.0.0):** This release ships the **WaveMuon v5** optimizer (`src/wavemuon.py`, `WaveMuonV5.from_model`) and lower-triangle Triton Symmetric-Gram (`SYRK`) kernel module (`src/triton_syrk.py`), the standalone **17-page WaveMuon v5 research paper** ([`paper/main_v5.pdf`](paper/main_v5.pdf) / [`paper/main_v5.tex`](paper/main_v5.tex), preserving the untouched v4.1 [`paper/main_v4.pdf`](paper/main_v4.pdf), v3 [`paper/main_v3.pdf`](paper/main_v3.pdf), and v1/v2 [`paper/main.pdf`](paper/main.pdf) papers), **150 standalone Lean 4 theorems** (146 public + 4 private across Families A–T, 0 `sorry`, 0 warnings, 36 `#print axioms` checks), **69/69 deterministic CPU audit checks** (`src/verify_all.py`), a 3-seed 4-regime CPU duel (`results/bench_v5_cpu_results.json`), and full **NVIDIA RTX PRO 6000 Blackwell (`bf16`) benchmarks** across Tracks 0–3 (`results/exp_v5_gpu_results.json`).

---

## Overview

Spectral matrix optimizers such as **Muon** and **Polar Express** accelerate clean large-batch LLM pretraining over AdamW, yet amplify noise singular directions into KL drift, catastrophic forgetting, and collapse during low-SNR post-training (RLVR/GRPO). Prior manual band filters pull in directly opposite directions:

- **Pion** (Fan et al., `arXiv:2605.19282`): fixed high-pass Newton–Schulz filter stabilizing RLVR at the cost of pretraining degradation.
- **BulkBoost** (Chaitanya, Zhou & Gionis, `arXiv:2610.07497`): isotropic Marchenko–Pastur bulk boost—strong in pretraining, but degrades under RLVR/anisotropic noise.
- **Spectrally Targeted Muon (STM)** (Goyal & Ramkumar, `arXiv:2610.10965`): shifted-Gram Newton–Schulz orthogonalization above or below a manual threshold $`\tau`$—where `STM-Below` wins in pretraining and `STM-Above` wins in RLVR.

Building on our earlier **WaveMuon v1–v4.1** foundations (Water-Filling Soft-Polar Optimality, Matrix Stein Kronecker-Anisotropy Bias, Distribution-Free Temporal Cross-Alignment, the extremal 4-bit dyadic quintic $`p_{\mathrm{opt}}(x) = \frac{9}{4}x - \frac{5}{2}x^3 + \frac{5}{4}x^5`$, exact 15-matmul cubic–quintic high-pass filtration $`F_0^{\mathrm{v3}}(s) = 2s^3 - s^5`$, $`\chi_1^2`$-thresholded James–Stein gating, Correlation-Exact Hierarchical EB, warm-started $`\sqrt{H}`$ per-head trust-region capping, and blockwise `int8` momentum), **WaveMuon v5** resolves the five remaining theoretical and systems bottlenecks:

1. **Zero-Overshoot Tangent-Quintic Cascades & 4-Band `dyadic_4band` Filtration (Lean 4 Theorem Q):** Pairs zero-overshoot tangent quintics $`q_\alpha`$ (e.g., $`q_{1/2}(x) = \frac{29}{9}x - \frac{52}{9}x^3 + \frac{32}{9}x^5`$) with cubic-convergent Halley stabilizers $`p_{\mathrm{NS}}(x) = \frac{15}{8}x - \frac{5}{4}x^3 + \frac{3}{8}x^5`$. `safe_3band` (default) raises origin slope from $`57.7\times`$ to **`96.6×`** while staying `bf16`-stable past $`s = 1.02`$; `dyadic_4band` proves the 25th-degree `OrderedField` macro-block bound $`x \le B_{1/2}(x) \le 1`$ and splits the spectrum into **4 exact non-negative bands** $`0 \le F_0^{\mathrm{v3}}(s) \le s \le Y_3(s) \le Y_5(s) \le 1`$ in the exact same **15 matmuls**, separating mid-rank adaptation ($`D_2`$) from deep Marchenko–Pastur bulk noise ($`D_3`$).
2. **2-Buffer Streaming Telescoping & Lower-Triangle Triton `SYRK` (Lean 4 Theorem R):** Streams arbitrary $`B_w`$-band telescoping accumulation using at most **2 live full-matrix buffers** (`-33%` workspace for 3-band, `-50%` vs naive 4-band). `src/triton_syrk.py` computes only the lower triangle of $`XX^\top`$ and $`A^2`$ (`1.545×` MLP and `1.403×` Attn over `cuBLAS`, auto-guarded to `cuBLAS` for $`m < 256`$), fused with vectorized Triton epilogues and `torch.baddbmm`—bringing full 28-layer `Qwen2.5-1.5B` latency to **`1.06×` Muon** (`221.7 ms`, faster than v4.1's `230.0 ms`) and **`1.005×` Muon parity** (`209.9 ms`) with `alternating_syrk`.
3. **Scale-Normalized Probing, Clean `pc=2` Seeding, Paired-Cadence Sketching, & Depth-4 MLP EB:** Normalizes cross-step probes by the strictly $`\mathcal{F}_{t-1}`$-measurable scale $`\min(\lVert \hat{M}_{t-1} \rVert_{\mathrm{F}}, \lVert G_{t-1} \rVert_{\mathrm{F}})`$ (`-6.94 PPL` controlled ablation win on `A1_clean`), seeds variance cleanly on the first true difference (`pc=2`), separates temporal noise from spatial tile variance via 2-step paired-cadence sketching, and extends Correlation-Exact EB to dense MLPs ($`B = 1`$) across depth-4 layer pools. Also formally verifies opt-in Bulk-Gated LM Kronecker Preconditioning (Theorem S, kept `False` default due to CPU Sparse-SFT regression) and Sign-Safe Water-Filling Envelopes (Theorem T).
4. **End-to-End Sub-40 GiB Compressed State & Production P0 Hardening:** Combines blockwise `int8` matrix momentum (`mom_int8=True`, `1.031 B/param`), per-band/unit `int8` persistent sketches with sleep eviction (`sketch_int8=True`, `0.50× bf16`, `cos = 0.999964`), and safe **`log2-uint8` auxiliary AdamW `exp_avg_sq`** (`aux_mom_int8=True`, `< 1.83%` max $`\sqrt{v}`$ error across 10 decades, zero $`\epsilon`$-underflow)—cutting 1.5B state to **`2.02 GiB`** (**`3.43×` smaller than Muon**, **`2.98×` smaller than AdamW**) and dropping 6.9B `OLMoE-1B-7B` peak VRAM from v4.1's `41.66 GiB` down to **`38.20–38.65 GiB`** (`< 40 GiB`, `0 MB` CPU offload). Includes `bfloat16`-safe `load_state_dict()` resumption (`0.00e+00` diff), smooth `aux_lr`, and vectorized small-MoE `sketch_int8` bucketing (`2.38e-7` parity, `3.50×` CPU speedup).

---

## 1-Line Usage (`WaveMuonV5.from_model`)

```bash
pip install -e .
```

```python
from wavemuon import WaveMuonV5  # WaveMuonV4, WaveMuonV3, WaveMuon remain exported

# 1. Default shock-safe 3-band WaveMuon v5 with Lower-Triangle Triton SYRK (1.06x Muon on 1.5B):
optimizer = WaveMuonV5.from_model(
    model,
    lr=5e-5,
    cascade_mode="safe_3band",     # default: 96.6x slope, bf16-safe past s=1.02, shock-resilient
    per_head=True,
    per_expert=True,
    use_triton_syrk=True,          # 1.545x MLP / 1.403x Attn SYRK over cuBLAS (auto m>=256 guard)
    bucket_max_mb=256.0,
)

# 2. 4-Band Dyadic Filtration + All-int8 Sub-40 GiB 6.9B MoE Showcase (0 MB CPU offload):
optimizer_moe = WaveMuonV5.from_model(
    model,
    lr=5e-5,
    cascade_mode="dyadic_4band",   # 4 bands in 15 matmuls: separates mid-rank vs deep MP bulk
    per_head=True,
    per_expert=True,
    use_triton_syrk=True,
    mom_int8=True,                 # 1.031 B/param blockwise int8 matrix momentum
    sketch_int8=True,              # 0.50x bf16 per-band/unit int8 sketches + sleep eviction
    aux_mom_int8=True,             # safe int8 exp_avg + log2-uint8 exp_avg_sq (3.70x smaller aux)
    mom_bf16=True,
    mom_offload=False,
)
```

For full Hugging Face TRL GRPO post-training, see [`examples/trl_grpo_wavemuon.py`](examples/trl_grpo_wavemuon.py).

---

## WaveMuon v5 Empirical Results (Blackwell G4 `bf16` & 4-Regime CPU Duel)

All multi-seed standard deviations report unbiased sample SD (`ddof=1`). Raw verified logs: [`results/bench_v5_cpu_results.json`](results/bench_v5_cpu_results.json) and [`results/exp_v5_gpu_results.json`](results/exp_v5_gpu_results.json). Saved A100 reference baselines in Tracks 2–3 come from [`results/exp_v41_gpu_results.json`](results/exp_v41_gpu_results.json) and [`results/exp_v41_final_a100_results.json`](results/exp_v41_final_a100_results.json) and are tagged explicitly by hardware.

### 1. Track 0 — Blackwell `bf16` Triton `SYRK`, 28-Layer `Qwen2.5-1.5B` Latency, & All-`int8` State

Kernel-level Triton `SYRK` vs `cuBLAS`: **MLP (`8×1536×8960`) `1.545×`** (`0.691` vs `1.067 ms`, `0.0` `bf16` A-diff); **Attn (`28×1536×1536`) `1.403×`** (`0.390` vs `0.548 ms`, `0.0` `bf16` A-diff); **Per-Head (`64×128×1536`)** auto-guarded to `cuBLAS` (`0.0` diff).

| 28-Layer `Qwen2.5-1.5B` Config (`Blackwell bf16`) | Step ms ↓ | vs Muon | Mom MB | Sketch MB | Aux MB | Total GPU State | vs Muon Mem |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AdamW` (fused) | **`14.80 ms`** | `0.07×` | `0.0` | `0.0` | `6,174.6` | `6,174.6 MB` (`6.03 GiB`) | `0.87×` |
| `Muon + PH` (bucketed) | `208.72 ms` | `1.00×` | `5,240.8` | `0.0` | `1,867.7` | `7,108.5 MB` (`6.94 GiB`) | `1.00×` |
| `WaveMuon v4.1 + PH` (`cuBLAS`) | `230.02 ms` | `1.10×` | `5,240.8` | `231.2` | `1,867.8` | `7,339.8 MB` (`7.17 GiB`) | `1.03×` |
| `v5_safe3_ph` (`cuBLAS`) | `236.35 ms` | `1.13×` | `5,240.8` | `231.2` | `1,867.8` | `7,339.8 MB` (`7.17 GiB`) | `1.03×` |
| **`v5_safe3_ph_syrk` (Triton `SYRK`)** | **`221.68 ms`** | **`1.06×`** | `5,240.8` | `231.2` | `1,867.8` | `7,339.8 MB` (`7.17 GiB`) | `1.03×` |
| **`v5_safe3_ph_syrk_alt`** | **`209.86 ms`** | **`1.005×`** | `5,240.8` | `231.2` | `1,867.8` | `7,339.8 MB` (`7.17 GiB`) | `1.03×` |
| `v5_dyadic4_ph` (`cuBLAS`) | `242.72 ms` | `1.16×` | `5,240.8` | `308.3` | `1,867.8` | `7,416.9 MB` (`7.24 GiB`) | `1.04×` |
| **`v5_dyadic4_ph_syrk` (4-band `SYRK`)** | **`227.83 ms`** | **`1.09×`** | `5,240.8` | `308.3` | `1,867.8` | `7,416.9 MB` (`7.24 GiB`) | `1.04×` |
| **`v5_safe3_ph_i8` (all-`int8` state)** | `301.36 ms` | `1.44×` | **`1,351.1`** | `231.2` | **`489.4`** | **`2,071.8 MB` (`2.02 GiB`)** | **`0.29×` (`3.43×`↓)** |

### 2. Track 1 — 3-Seed 30M GPT Pretraining (`A1_clean`, `A2_noisy`) & 16-Expert 2D MoE (Blackwell `bf16`)

| Track / Optimizer (Blackwell G4, 3 seeds, `ddof=1`) | A1 Clean Loss ↓ | A1 PPL ↓ | A2 Noisy Loss ↓ | A2 PPL ↓ | Opt ms | Mean Gates / MoE Skip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *1A:* `Muon` (dense bkt) | `6.3433 ± 0.0073` | `568.69` | `7.1670 ± 0.0210` | `1295.98` | `2.42` | `[1.0, 1.0, 1.0]` |
| *1A:* `Muon + PH` (bkt) | `6.3537 ± 0.0143` | `574.64` | `7.1812 ± 0.0224` | `1314.43` | **`2.27`** | `[1.0, 1.0, 1.0]` |
| *1A:* `v4.1_dense` | `6.3349 ± 0.0042` | `563.89` | `7.1548 ± 0.0286` | `1280.24` | `4.95` | A2: `[0.31, 0.57, 0.75]` |
| *1A:* `v4.1_ph` | `6.3028 ± 0.0029` | `546.10` | `7.1504 ± 0.0218` | `1274.65` | `5.78` | A2: `[0.32, 0.43, 0.57]` |
| *1A:* `v5_safe3_dense` | `6.3115 ± 0.0028` | `550.86` | `7.1434 ± 0.0255` | `1265.70` | `8.69` | A2: `[0.47, 0.57, 0.73]` |
| *1A:* `v5_safe3_ph_nosn` (`scale_norm=False`) | `6.3014 ± 0.0032` | `545.31` | `7.1380 ± 0.0232` | `1258.87` | `7.72` | A2: `[0.47, 0.44, 0.47]` |
| *1A:* **`v5_safe3_ph` (default)** | `6.2886 ± 0.0023` | `538.37` | **`7.1374 ± 0.0198`** | **`1258.20`** | `8.78` | A2: `[0.41, 0.42, 0.48]` |
| *1A:* **`v5_dyadic4_ph` (4-band)** | **`6.2850 ± 0.0016`** | **`536.46`** | `7.1380 ± 0.0194` | `1258.93` | `9.13` | A2: `[0.34, 0.37, 0.46, 0.23]` |
| *1B (16-Exp MoE):* `Muon` (bkt) | — | — | `7.4075 ± 0.0225` | `1648.2` | **`2.23`** | `0.00%` (`0.00%` sleep) |
| *1B (16-Exp MoE):* `v4.1_as` | — | — | `7.4126 ± 0.0500` | `1656.7` | `9.61` | `41.46%` (`10.38%` sleep) |
| *1B (16-Exp MoE):* `v5_safe3_as` | — | — | `7.4077 ± 0.0438` | `1648.7` | `34.28*` | `43.56%` (`13.45%` sleep) |
| *1B (16-Exp MoE):* **`v5_safe3_as_i8` (all-`int8`)** | — | — | **`7.4046 ± 0.0379`** | **`1643.5`** | `39.76*` | **`43.91%` (`13.98%` sleep)** |
| *1B (16-Exp MoE):* `v5_dyadic4_as` | — | — | `7.4226 ± 0.0468` | `1673.3` | `37.69*` | `42.44%` (`11.78%` sleep) |

*\*Track 1B `34–40 ms` timings preceded our vectorized small-MoE `sketch_int8` pack/unpack + per-expert `paired_sketch` fix (verified `3.50×` faster on CPU at `2.38e-7` unbucketed parity).*

### 3. Track 2 — `Qwen2.5-1.5B-Instruct` GRPO: 60-Step Safe LR & `3×`-LR Shock

Base `Qwen2.5-1.5B-Instruct`: **62.50% Pass@1**, WikiText-2 NLL **2.4723–2.4727**.

| Sub-Track / Optimizer | HW | LR | Steps | Seeds | Peak Pass@1 ↑ | Final Pass@1 ↑ | KL₃ ↓ | KL₁₅ ↓ | ΔNLL ↓ | Opt ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *2A:* `AdamW` (ref) | A100-80 | `1.0e-5` | 60 | 42/43 | `75.39%` | `75.39%` | `0.0540` | `0.0781` | `-0.0019` | `38.9` |
| *2A:* `v4.1 + PH` (ref) | A100-40 | `5.0e-5` | 60 | 42/43 | **`77.34%`** | **`77.34%`** | `0.0054` | `0.0928` | `+0.0009` | `400.7` |
| *2A:* **`v5_safe3_ph`** (avg; s42/s43: `72.7`/`78.9%`) | G4 | `5.0e-5` | 60 | 42/43 | `75.78%` | `75.78%` | **`0.0051`** | `0.1150` | `+0.0039` | `237.7` |
| *2A:* **`v5_dyadic4_ph`** | G4 | `5.0e-5` | 60 | 42 | `74.22%` | `74.22%` | `0.0073` | `0.0922` | **`-0.0052`** | `240.6` |
| *2A:* `v5_safe3_ph_anc` (`anchor_decay=1e-3`) | G4 | `5.0e-5` | 60 | 42 | `72.66%` | `72.66%` | `0.0051` | `0.1034` | `+0.0027` | `241.6` |
| *2B (`3×` LR):* `v3 + PH` (ref) | A100-40 | `1.5e-4` | 30 | 42 | `62.50%` | `1.56%` | `0.1470` | `0.4343` | `+0.0096` | `393.8` |
| *2B (`3×` LR):* `v4.1 + PH` (ref) | A100-40 | `1.5e-4` | 30 | 42 | `67.97%` | `67.97%` | **`0.0233`** | `0.1705` | **`-0.0022`** | `401.2` |
| *2B (`3×` LR):* **`v5_safe3_ph` (default)** | G4 | `1.5e-4` | 30 | 42 | **`70.31%`** | **`70.31%`** | `0.0332` | `0.2069` | `+0.0039` | **`234.6`** |
| *2B (`3×` LR):* `v5_dyadic4_ph` (4-band) | G4 | `1.5e-4` | 30 | 42 | **`70.31%`** | `56.25%` | `0.0340` | **`0.0655`** | `-0.0016` | `240.9` |

### 4. Track 3 — 6.9B 64-Expert `OLMoE-1B-7B` Native Sub-40 GiB GPU `int8` Showcase (`20 steps, lr=5e-5, s=42`)

Base `OLMoE-1B-7B-0125-Instruct`: **4.69% Pass@1**, NLL **2.4657**, **0 MB CPU momentum offload**.

| Mode (All On-GPU `int8`, `0 MB` CPU Offload) | HW | Step 10 ↑ | Final (20) ↑ | KL₃ ↓ | KL₁₅ ↓ | ΔNLL ↓ | Opt ms | State (Mom/Sk/Aux MB) | Peak (Res.) VRAM | MoE Skip (Sleep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `muon_i8` (ref) | A100-80 | `14.84%` | `19.53%` | `0.1293` | `0.3393` | `-0.0200` | `2,056` | `6921 / 0 / 1666` | **`37.77`** (`33.88`) GiB | `0.0%` |
| `v4.1_as_i8` (ref) | A100-80 | `18.75%` | `18.75%` | **`0.0707`** | `0.2989` | `-0.0201` | `2,055` | `6921 / 2517 / 1666` | `41.66` (`36.23`) GiB | `30.0%` (`3.8%`) |
| **`v5_as_i8` (`safe_3band`)** | G4 | **`21.88%`** | `18.75%` | `0.0762` | `0.3215` | `-0.0208` | **`1,514`** | `6921 / 1258 / 450` | **`38.20`** (`33.97`) GiB | **`31.2%` (`8.6%`)** |
| **`v5_dyadic4_as_i8` (4-band)** | G4 | `21.09%` | **`25.00%`** | `0.0884` | **`0.2417`** | **`-0.0253`** | `1,573` | `6921 / 1678 / 450` | **`38.65`** (`34.36`) GiB | `28.8%` (`5.5%`) |

### 5. Controlled 3-Seed 4-Regime CPU Duel (`results/bench_v5_cpu_results.json`)

| Optimizer (3 seeds, `ddof=1`) | R1 Outlier Loss ↓ | R2 Corr-RLVR Task ↓ | R2 Forget ↓ | R3 Sparse-SFT Task ↓ | R3 Forget ↓ | R4 Decay Loss (`min g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AdamW` | `0.00212` | `0.0674` | `139.15` | **`0.00174`** | `1467.5` | **`0.00387`** (`1.000`) |
| `Muon` | `0.11183` | `0.0643` | `76.48` | `0.00353` | `869.1` | `0.00976` (`1.000`) |
| `NorMuon` (unfloored) | `0.12845` | **`0.0282`** | `79.45` | `0.32873` | `997.5` | `0.05049` (`1.000`) |
| `WaveMuon v4.1` | **`0.00110`** | `0.5125` *(stall)* | **`11.88`** | `0.00306` | `760.9` | `0.00880` (`0.965`) |
| **`V5_safe3` (default)** | `0.00481` | `0.0559` | `43.67` | `0.00320` | `669.9` | `0.00853` (**`0.967`**) |
| **`V5_dyadic4` (4-band)** | `0.00596` | `0.2022` | `32.53` | `0.00292` | **`508.2`** | `0.00785` (`0.585`) |
| `V5_safe3 + KF_bg` *(opt-in)* | `0.00514` | `0.0561` | `43.57` | `0.03051` *(reg.)* | `1246.9` | `0.01041` (`0.943`) |

### Transparent Summary of Key Wins & Honest Trade-Offs

- **Sub-40 GiB 6.9B `OLMoE` record:** `v5_dyadic4_as_i8` breaks v4.1's `41.66 GiB` VRAM wall down to **`38.65 GiB`** (`34.36 GiB` resident, `0 MB` CPU offload; `v5_as_i8` `38.20 GiB`) and hits an all-time record **`25.00%` Pass@1** (`+20.31 pp` / `5.33×` base, `+5.47 pp` vs `muon_i8`, `+6.25 pp` vs `v4.1`) with **`-28.8%` lower `KL15`** (`0.2417`) and `ΔNLL = -0.0253`.
- **Triton `SYRK` & pretraining sweep:** Lower-triangle `SYRK` (`1.545×` MLP / `1.403×` Attn) puts full 28-layer 1.5B at **`1.06×` Muon** (`1.005×` `alt`), all-`int8` cuts 1.5B state **`3.43×` below Muon** (`2.02 GiB`), `v5_dyadic4_ph` wins clean `A1` (`536.5 PPL`, lowest SD), `v5_safe3_ph` wins noisy `A2` (`1258.2 PPL`, `-6.94 PPL` `scale_norm_probe` win), and all-`int8` `v5_safe3_as_i8` wins 16-expert 2D MoE (`7.4046`).
- **Honest trade-offs:** (a) Tracks 2–3 compare Blackwell G4 v5 runs against saved A100 baselines on identical prompt/seed schedules (explicitly tagged in every table); (b) `dyadic_4band` dips at Step 30 under the extreme `3×`-LR shock (`70.31% → 56.25%`) where default `safe_3band` ranks `#1` (`70.31%`), confirming `safe_3band` as the shock-safe default; (c) `kronecker_fisher` stays opt-in (`False`) due to its `9.5×` CPU Sparse-SFT task-loss regression, and `anchor_decay=1e-3` is negligible at `lr=5e-5` (`5e-8`/step); (d) Track 1B's recorded `34–40 ms` timings preceded our vectorized small-MoE `sketch_int8` fix (`3.50×` faster on CPU, `2.38e-7` parity); and (e) 6.9B `OLMoE` runs remain single-seed 20-step evaluations.

Earlier **WaveMuon v4.1**, **v3**, and **v1/v2** full tables remain documented in [`paper/main_v4.pdf`](paper/main_v4.pdf), [`paper/main_v3.pdf`](paper/main_v3.pdf), and [`paper/main.pdf`](paper/main.pdf).

---

## Repository Structure

```text
wavemuon/
├── pyproject.toml                       # PEP 621 installable package (`pip install -e .`, v5.0.0)
├── LICENSE                              # MIT License
├── examples/
│   └── trl_grpo_wavemuon.py             # Drop-in Hugging Face TRL GRPOTrainer example
├── lean/
│   ├── lean-toolchain                   # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── WaveMuon.lean                    # 150 standalone Lean 4 theorems (0 sorry, 36 #print axioms)
├── paper/
│   ├── main_v5.tex                      # Standalone WaveMuon v5 LaTeX manuscript
│   ├── main_v5.pdf                      # Compiled 17-page WaveMuon v5 paper
│   ├── main_v4.tex / main_v4.pdf        # Preserved 18-page WaveMuon v4/v4.1 paper
│   ├── main_v3.tex / main_v3.pdf        # Preserved 23-page WaveMuon v3 paper
│   ├── main.tex / main.pdf              # Preserved 22-page WaveMuon v1/v2 paper
│   ├── references.bib                   # Complete verified bibliography
│   ├── fig1..fig12*.pdf                 # Preserved v1–v4.1 vector figures (Figs 1–12)
│   └── fig13..fig15_v5_*.pdf            # WaveMuon v5 publication vector figures (Figs 13–15)
├── results/
│   ├── bench_v5_cpu_results.json        # WaveMuon v5 3-seed 4-regime CPU duel & ablations
│   ├── exp_v5_gpu_results.json          # Blackwell G4 Tracks 0–3 benchmarks (SYRK, GPT, MoE, 1.5B, OLMoE)
│   ├── exp_v41_final_a100_results.json  # A100-80GB 60-step AdamW + 6.9B OLMoE v4.1 int8 baselines
│   ├── exp_v41_gpu_results.json         # A100-40GB v4.1 Tracks A–C benchmarks
│   ├── exp_v4_gpu_results.json          # L4 24GB v4.0 Tracks A–C benchmarks
│   ├── v4_cpu_ablation_results.json     # v4 CPU stress diagnostics (T1–T5)
│   ├── exp_v3_gpu_results.json          # A100-40GB v3 Tracks A–D benchmarks
│   └── ...                              # Preserved v1–v3 CPU & GPU result logs
└── src/
    ├── wavemuon.py                      # WaveMuon v5 (`WaveMuonV5.from_model`), v4, v3, v2, v1 & baselines
    ├── triton_syrk.py                   # Lower-triangle batched Triton SYRK & fused streaming epilogues
    ├── verify_all.py                    # 69-check deterministic audit suite (69/69 PASS)
    ├── bench_v5_cpu.py                  # WaveMuon v5 3-seed 4-regime CPU duel
    ├── exp_v5_gpu_eval.py               # WaveMuon v5 Blackwell G4 Tracks 0–3 benchmark suite
    ├── generate_v5_figures.py           # Reproducible WaveMuon v5 vector figure script (Figs 13–15)
    ├── generate_v4_figures.py           # Preserved v4/v4.1 figure script (Figs 10–12)
    └── ...                              # Preserved v1–v4 benchmark & figure scripts
```

---

## Quickstart & Reproduction

```bash
# 1. Install WaveMuon v5 locally
pip install -e .

# 2. Run the deterministic verification suite (69/69 PASS on CPU)
python src/verify_all.py

# 3. Verify all 150 standalone Lean 4 theorems (Lean 4.37.1, zero external libraries)
lean lean/WaveMuon.lean

# 4. Run the WaveMuon v5 3-seed 4-regime CPU duel & feature ablations
python src/bench_v5_cpu.py

# 5. Regenerate all WaveMuon v5 publication vector figures (Figs 13–15) from saved results
python src/generate_v5_figures.py

# 6. Run WaveMuon v5 Blackwell GPU benchmarks (Tracks 0–3, requires CUDA GPU + Triton)
python src/exp_v5_gpu_eval.py --tracks 0123 --out results/exp_v5_gpu_results.json
```
