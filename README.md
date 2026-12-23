# WaveMuon v5.1.0: Cubic-Stabilized Nonic Cascades, Fused Triton X-Space & Quantized Kernels, Covariance-Shrunk Nested-Span Gating, and Same-Hardware A100 Validation

[![Paper v5.1](https://img.shields.io/badge/Paper%20%28v5.1%29-15%20Pages%20PDF-b31b1b.svg)](paper/main_v5_1.pdf)
[![Paper v5](https://img.shields.io/badge/Paper%20%28v5%29-17%20Pages%20PDF-a93226.svg)](paper/main_v5.pdf)
[![Paper v4.1](https://img.shields.io/badge/Paper%20%28v4.1%29-18%20Pages%20PDF-c62828.svg)](paper/main_v4.pdf)
[![Paper v3](https://img.shields.io/badge/Paper%20%28v3%29-23%20Pages%20PDF-5c6bc0.svg)](paper/main_v3.pdf)
[![Paper v2](https://img.shields.io/badge/Paper%20%28v2%29-22%20Pages%20PDF-7f8c8d.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-185%20Theorems%20%7C%200%20sorry-2e7d32.svg)](lean/WaveMuon.lean)
[![Verification](https://img.shields.io/badge/Audit%20Suite-79%2F79%20PASS-1565c0.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Author:** VeloGH

> **Release Note (v5.1.0):** This release ships **WaveMuon v5.1.0** (`src/wavemuon.py`, `WaveMuonV51.from_model`), six fused `bf16` X-Space `N3` Triton kernels (`src/triton_syrk.py`), three single-pass 128-block fused Triton `int8`/`log2-uint8` quantization kernels (`src/triton_quant.py`), the standalone **15-page WaveMuon v5.1.0 paper** ([`paper/main_v5_1.pdf`](paper/main_v5_1.pdf) / [`paper/main_v5_1.tex`](paper/main_v5_1.tex), leaving v5.0 [`paper/main_v5.pdf`](paper/main_v5.pdf), v4.1 [`paper/main_v4.pdf`](paper/main_v4.pdf), v3 [`paper/main_v3.pdf`](paper/main_v3.pdf), and v2 [`paper/main.pdf`](paper/main.pdf) 100% untouched), **185 standalone Lean 4 theorems** (174 public + 11 private across Families A–X, 0 `sorry`, 0 warnings, 60 `#print axioms` checks), **79/79 deterministic CPU audit checks** (`src/verify_all.py`), a 13-method 4-regime CPU ablation (`results/bench_v5_1_cpu_results.json`), and **unconfounded same-hardware NVIDIA A100-SXM4-80GB benchmarks** across Tracks 0–3 (`results/exp_v5_1_gpu_results.json`).

---

## Overview

Spectral matrix optimizers such as **Muon** and **Polar Express** accelerate clean large-batch LLM pretraining over AdamW, yet amplify noise singular directions into KL drift, catastrophic forgetting, and collapse during low-SNR post-training (RLVR/GRPO). Prior manual band filters force contradictory shapes per regime:

- **Pion** (Fan et al., `arXiv:2605.19282`): fixed high-pass filter stabilizing RLVR at pretraining cost.
- **BulkBoost** (Chaitanya, Zhou & Gionis, `arXiv:2610.07497`): isotropic Marchenko–Pastur bulk boost that helps pretraining but degrades under RLVR/anisotropic noise.
- **Spectrally Targeted Muon (STM)** (Goyal & Ramkumar, `arXiv:2610.10965`): shifted-Gram orthogonalization above/below a manual threshold $`\tau`$.

Building on **WaveMuon v1–v5.0** (Water-Filling Soft-Polar Optimality, Temporal Cross-Alignment, cubic–quintic high-pass filtration $`F_0^{\mathrm{v3}}(s) = 2s^3 - s^5`$, Correlation-Exact Hierarchical EB, warm-started $`\sqrt{H}`$ per-head trust-region capping, zero-overshoot tangent-quintic cascades, and `log2-uint8` Aux-AdamW), **WaveMuon v5.1.0** resolves the four remaining bottlenecks:

1. **3-Step Cubic-Stabilized Nonic Cascade (`N3`) & Unified Octave 4-Band Pyramid (Lean 4 Family U):** Replaces 5 quintic iterations with three degree-9 shifted-residual steps $`q_{1/3}^{(9)} \to q_{1/3}^{(9)} \to q_{1/2}^{(9)}`$ (`N3_D3_THIRD = -135/16`, `N3_D4_THIRD = 23571/2048`, `N3_D3_HALF = -35/27`, `N3_D4_HALF = 82/27`). Achieves **`88.48×`** origin slope, $`\min_{[0.02,1]} Y_3 = 0.9693`$, 27th-order cubic contraction ($`\lvert Y_3(1.05) - 1 \rvert = 1.45 \times 10^{-11}`$), and exact 4-band ordering $`0 \le F_0^{\mathrm{v3}}(s) \le s \le Y_2(s) \le Y_3(s) \le 1`$.
2. **Dual-Path `N3` Execution: Fused `bf16` X-Space vs. Distributed Gram-Space (Lean 4 Families V & X):** On single-GPU CUDA, `n3_filtration_v5_1` auto-routes to fused `bf16` X-Space `N3` (recomputing $`A_k = X_k X_k^\top`$ linearly in `bf16` avoids Gram-space $`24.5\times`$ condition-number squaring and `dual-fp16`'s $`7.5\times`$ slowdown), hitting **`1.535×–1.735×`** standalone speedup over `cuBLAS NS5` with $`\sigma_{\max} \le 1.0044`$. For distributed TP/FSDP2 (`dist_mode="tp_gram"`) and wide CPU matrices ($`n/m \ge 7/3`$), Gram-Space `N3` uses power-of-2 $`2^6`$ scale shifting and **1 packed lower-triangle `all_reduce`** (2-shard parity: `1.49e-7`).
3. **PSD $`4 \times 4`$-Covariance Hierarchical EB, Ledoit–Wolf Shrinkage, & Nested-Span Gating (Lean 4 Family W):** Tracks full $`4 \times 4`$ temporal probe covariance via rank-1 von Neumann outer products with diagonal-congruence Hierarchical EB and Ledoit–Wolf shrinkage ($`\lambda = \min(1, 4/\max(\mathrm{pc}, 1))`$), feeding a contiguous-positive Bonferroni nested-span gate (zero uphill steps, zero bulk piggybacking). Pairs with every-step signed block-folded sketches (`r <= 64` cap on MoE), exact finite-horizon EMA $`n_{\mathrm{eff}}`$, and immediate lag-1 overshoot braking.
4. **Single-Pass 128-Block Fused Triton Quantization Kernels (`src/triton_quant.py`):** Eliminates v5.0's eager-PyTorch `int8` overhead (`+34%` on A100) via `fused_int8_mom_nesterov`, zero-atomic CTA $`K`$-tiled `fused_int8_mom_probe_nesterov`, and `fused_aux_adamw_int8_log_u8`—delivering **`6.75×–17.39×`** kernel speedups (**`11.62×`** on 152k-vocab `Embed`), **`bf16`-scale `int8` momentum** (`1.016 B/param`, `1e-30` floor), and **`v51_ph_i8_fused`** beating vanilla `NS5` Muon on 7B (**`237.1 ms`** vs `268.1 ms`, **`1.13×` faster**, **`3.34×` smaller state**).

---

## 1-Line Usage (`WaveMuonV51.from_model`)

```bash
pip install -e .
```

```python
from wavemuon import WaveMuonV51  # WaveMuonV5, WaveMuonV4, WaveMuonV3, WaveMuon remain exported

# 1. Default fused bf16 X-Space N3 WaveMuon v5.1.0 (fp32 momentum, 1.535x-1.735x N3 kernels):
optimizer = WaveMuonV51.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
    use_triton_syrk=True,          # 6 fused N3 Triton epilogue/SYRK kernels
    bucket_max_mb=256.0,
)

# 2. Sub-40 GiB Fused Triton int8 Showcase (beats NS5 Muon on 7B, -34% to -42% state vs 8-bit AdamW):
optimizer_i8 = WaveMuonV51.from_model(
    model,
    lr=5e-5,
    per_head=True,
    per_expert=True,
    use_triton_syrk=True,
    use_triton_quant=True,         # 6.75x-17.39x fused Triton int8/log2-uint8 kernels
    mom_int8=True,                 # 1.016 B/param bf16-scale blockwise int8 momentum
    mom_scale_bf16=True,
    sketch_int8=True,              # 0.50x bf16 per-band/unit int8 sketches + sleep eviction
    aux_mom_int8=True,             # 11.62x faster fused int8 + log2-uint8 Aux-AdamW
    mom_bf16=True,
    mom_offload=False,
)
```

For full Hugging Face TRL GRPO post-training, see [`examples/trl_grpo_wavemuon.py`](examples/trl_grpo_wavemuon.py).

---

## Same-Hardware A100-SXM4-80GB Empirical Results (WaveMuon v5.1.0)

Every GPU table below (Tracks 0–3) was measured **side-by-side on the exact same NVIDIA A100-SXM4-80GB** (`85.1 GB` VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `bitsandbytes 0.51.0`, `bf16`, zero cross-hardware mixing). All multi-seed SDs report unbiased sample SD (`ddof=1`). Raw verified logs: [`results/exp_v5_1_gpu_results.json`](results/exp_v5_1_gpu_results.json) and [`results/bench_v5_1_cpu_results.json`](results/bench_v5_1_cpu_results.json).

### 1. Track 0 — Standalone Triton Kernels & Full 1.5B / 7B Step Latency & State VRAM

- **Fused `N3`-Triton vs `cuBLAS NS5`:** `1.5B MLP` (`8×1536×8960`) **`1.735×`** (`10.29` vs `17.85 ms`, $`\sigma_{\max}=1.0040`$), `7B MLP` (`4×4096×11008`) **`1.712×`** (`48.25` vs `82.63 ms`), `OLMoE Exp` (`16×1024×2048`) **`1.599×`** (`2.99` vs `4.79 ms`), `1.5B Attn` (`28×1536×1536`) **`1.535×`** (`10.15` vs `15.58 ms`), `1.5B PH` (`64×128×1536`) `0.575×` (`1.69` vs `0.97 ms`, launch-bound at $`m=128`$).
- **Fused Triton `int8`/`log2-uint8` vs PyTorch Eager:** `OLMoE` **`17.39×`** (`0.139` vs `2.415 ms`, $`z_{\mathrm{rel}}=0.0`$), `7B Attn` **`16.63×`**, `1.5B MLP contig` **`16.32×`**, `1.5B MLP pre-tr` **`6.75×`**, `152k Embed` Aux-AdamW **`11.62×`** (`4.44` vs `51.54 ms`, $`\mathrm{rel}=1.18\times 10^{-5}`$).

| Optimizer (`A100-SXM4-80GB, bf16`) | 1.5B (28L) ms ↓ | 1.5B State VRAM | 7B 4L (est. 32L) ms ↓ | 7B 4L State VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `adamw_fused` | **`13.83 ms`** | `6,174.6 MB` | **`6.37 ms`** (`51.0 ms`) | `2,835.4 MB` |
| `adamw_8bit` (`bitsandbytes`) | `78.12 ms` | `3,136.5 MB` | — | — |
| `muon_ph_bkt` (`NS5`) | `286.28 ms` | `7,108.5 MB` | `268.12 ms` (`2,145.0 ms`) | `2,835.4 MB` |
| **`muon_n3_ph_bkt` (`N3`)** | **`206.38 ms`** (`1.39×`) | `7,108.5 MB` | **`174.83 ms`** (`1,398.6 ms`, `1.53×`) | `2,835.4 MB` |
| `v5_safe3_ph_cu` (v5.0 `fp32`) | `324.18 ms` | `7,339.8 MB` | `285.58 ms` (`2,284.7 ms`) | `2,942.3 MB` |
| `v5_safe3_ph_i8` (v5.0 eager `i8`) | `434.63 ms` | **`2,071.8 MB`** | — | — |
| `v51_ph_triton` (v5.1 `fp32`) | `340.34 ms` | `7,371.0 MB` | `250.70 ms` (`2,005.6 ms`, `1.07×`) | `2,965.4 MB` |
| **`v51_ph_i8_fused` (v5.1 `i8`)** | **`299.94 ms`** (`1.45×` vs v5 `i8`) | **`2,082.6 MB`** (`-34%` vs 8b-AW) | **`237.05 ms`** (`1,896.4 ms`, **`1.13×`** vs `NS5`) | **`850.0 MB`** (`3.34×`↓) |

### 2. Track 1 — 3-Seed 30M GPT Pretraining (`A1_clean`, `A2_noisy`) & 16-Expert Sparse MoE

| Optimizer (`A100, 3 seeds, ddof=1`) | `A1_clean` Loss (PPL) ↓ | `A2_noisy` Loss (PPL) ↓ | 16-Exp MoE Loss ↓ | A1 Opt ms |
| :--- | :---: | :---: | :---: | :---: |
| `adamw` (best LR) | `6.56740 ± 0.00512` (`711.52`) | `7.27847 ± 0.02029` (`1448.76`) | `7.75071 ± 0.07473` | **`1.0`** |
| `adamw_8bit` | `6.77633 ± 0.06212` (`876.85`) | `7.46341 ± 0.07578` (`1743.09`) | — | `5.3` |
| `normuon` | `6.37147 ± 0.00942` (`584.92`) | `7.14674 ± 0.02425` (`1269.96`) | — | `28.2` |
| `muon_ph` / `muon_bkt` (`NS5`) | `6.35257 ± 0.01475` (`573.97`) | `7.18121 ± 0.02247` (`1314.50`) | `7.40519 ± 0.00956` | `7.2` |
| `muon_n3_ph` / `bkt` (`N3`) | `6.41219 ± 0.01624` (`609.23`) | `7.18916 ± 0.02126` (`1324.99`) | `7.41525 ± 0.03270` | `10.8` |
| `v5_safe3_ph` / `as` | `6.29007 ± 0.00078` (`539.19`) | **`7.13446 ± 0.02034`** (`1254.46`) | `7.40836 ± 0.04059` | `28.1` |
| `v5_dyadic4_ph` | `6.28614 ± 0.00218` (`537.08`) | `7.13740 ± 0.01880` (`1258.16`) | — | `29.5` |
| **`v51_ph` / `v51_as` (default)** | **`6.28575 ± 0.00160`** (**`536.87`**) | `7.13651 ± 0.02161` (`1257.04`) | **`7.39978 ± 0.02029`** | `36.3` |
| **`v51_ph_i8` / `v51_as_i8`** | `6.28844 ± 0.00463` (`538.31`) | `7.14257 ± 0.01973` (`1264.67`) | `7.42169 ± 0.05821` | `36.8` |

### 3. Track 2 — `Qwen2.5-1.5B-Instruct` 60-Step GRPO, $`3\times`$-LR Shock, & CoT SFT (`Base = 62.50%`)

| Sub-Track / Optimizer (`A100-80GB`) | LR | Steps / Seed | Peak | Final | $`\mathrm{KL}_3`$ | $`\mathrm{KL}_{15}`$ | $`\Delta\mathrm{NLL}`$ | Opt ms | Train / State MB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *GRPO:* **`v51_ph_i8`** | `5e-5` | 60 / 42 | **`78.91%`** | **`78.91%`** | `0.0080` | `0.0540` | **`-0.0005`** | `295.6` | **`10,978`** / **`2,083`** |
| *GRPO:* **`v51_ph`** | `5e-5` | 60 / 42 | **`78.91%`** | **`78.91%`** | `0.0087` | `0.0891` | `+0.0032` | `400.9*` | `16,021` / `7,371` |
| *GRPO:* `v51_ph` | `5e-5` | 60 / 43 | `75.00%` | `75.00%` | **`0.0042`** | `0.1077` | `+0.0200` | `329.6` | `16,021` / `7,371` |
| *GRPO:* `v5_safe3_ph` | `5e-5` | 60 / 42 | `78.12%` | `75.00%` | `0.0060` | `0.1249` | `+0.0086` | `326.2` | `15,991` / `7,340` |
| *GRPO:* `adamw_8bit` (`bnb`) | `1e-5` | 60 / 42 | `72.66%` | `72.66%` | `0.0233` | **`0.0495`** | `-0.0015` | `85.0` | `11,982` / `3,137` |
| *GRPO:* `adamw_fused` | `1e-5` | 60 / 42 | `71.09%` | `71.09%` | `0.0232` | `0.0774` | `-0.0020` | **`16.3`** | `14,880` / `6,175` |
| *GRPO:* `adamw_fused` | `3e-5` | 60 / 42 | `62.50%` | `7.81%` | `0.3296` | `0.3897` | `+0.0005` | **`16.3`** | `14,880` / `6,175` |
| *GRPO:* `normuon` | `5e-5` | 60 / 42 | `69.53%` | `69.53%` | `0.0080` | `0.1332` | `+0.0050` | `386.9` | `15,773` / `7,112` |
| *GRPO:* `muon_ph` (`NS5`) | `5e-5` | 60 / 42 | `67.19%` | `45.31%` | `0.0170` | `0.2212` | `+0.0036` | `281.0` | `15,770` / `7,109` |
| *GRPO:* `muon_n3_ph` (`N3`) | `5e-5` | 60 / 42 | `62.50%` | `38.28%` | `0.0159` | `0.1290` | `-0.0046` | `200.0` | `15,770` / `7,109` |
| *3×-LR:* **`v51_ph`** | `1.5e-4` | 30 / 42 | `62.50%` | **`55.47%`** | `0.0261` | **`0.1848`** | `+0.0050` | `330.9` | `16,021` / `7,371` |
| *3×-LR:* `v5_safe3_ph` | `1.5e-4` | 30 / 42 | `62.50%` | `36.72%` | **`0.0257`** | `0.3597` | **`-0.0108`** | `326.7` | `15,991` / `7,340` |
| *3×-LR:* `muon_n3_ph` (`N3`) | `1.5e-4` | 30 / 42 | `62.50%` | `1.56%` | `0.1736` | `0.6259` | `+0.1085` | `199.5` | `15,770` / `7,109` |
| *CoT SFT:* **`v51_ph`** *(best Pass@1)* | `5e-5` | 60 / 42 | `62.50%` | **`18.75%`** | — | — | `+0.0420` | `329.8` | — |
| *CoT SFT:* `v5_safe3_ph` / `muon_n3_ph` | `5e-5` | 60 / 42 | `62.50%` | `17.19%` | — | — | `+0.0303` / `+0.0235` | `326.6` / `199.3` | — |
| *CoT SFT:* `adamw_fused` | `2e-5` | 60 / 42 | `62.50%` | `14.06%` | — | — | **`+0.0054`** | `16.2` | — |

*\*Includes step-1 Triton JIT compilation; steady-state step time is $`\approx 330\ \mathrm{ms}`$.*

### 4. Track 3 — 6.9B 64-Expert `OLMoE-1B-7B` Native GPU `< 40 GiB` `int8` GRPO (`0 MB` CPU Offload, `Base = 4.69%`)

| Optimizer (`A100-80GB, T=20, s=42`) | LR | Peak / Final | $`\mathrm{KL}_3`$ / $`\mathrm{KL}_{15}`$ | $`\Delta\mathrm{NLL}`$ | Steady (Avg) ms | Train / Peak VRAM | State MB (M/S/A) | Skip (Sleep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v51_as_i8`** | `5e-5` | **`19.53%` / `19.53%`** | `0.0881` / **`0.2596`** | `-0.0170` | `1,757` (`2,049`) | **`33.45` / `38.01 GiB`** | **`8,121`** (`6816/856/450`) | **`31.5%`** (`4.4%`) |
| `v5_as_i8` | `5e-5` | `19.53%` / `15.62%` | **`0.0809`** / `0.3430` | **`-0.0178`** | `2,055` (`2,046`) | `33.92` / `38.15 GiB` | `8,629` (`6921/1258/450`) | `30.0%` (`2.4%`) |
| `adamw_8bit` (`bnb`) | `1e-5` | `19.53%` / `19.53%` | `0.4830` / `0.7077` | `-0.0061` | **`270`** (**`274`**) | `38.98` / `39.56 GiB` | `14,056` (`0/0/14056`) | — |

### 5. Controlled 13-Method 3-Seed CPU Ablation Highlights (`results/bench_v5_1_cpu_results.json`)

- `R1` Outlier: `V51_full` **`0.00328 ± 0.00309`** (`35×` below ungated `Muon_N3`'s `0.11564`).
- `R2` Corr-RLVR & `R2_3xLR`: `V51_full` cuts forgetting to **`39.65`** (`3.51×` below AdamW `139.15`) and **`122.58`** (**`10.2×`** below AdamW `1254.99`, `8.1×` below `Muon_N3` `997.67`).
- `R3` Sparse-SFT: `V51_full` achieves `625.38 ± 10.88` forgetting (`2.35×` below AdamW `1467.46`, lowest SD).
- `R4` Decaying SNR: `V51_full` preserves $`\min g = 0.963`$.

### Transparent Summary of Wins & Honest Trade-Offs

- **Wins:** Fused `bf16` X-Space `N3` hits **`1.535×–1.735×`** over `cuBLAS NS5`; fused Triton `int8`/`log2-uint8` hits **`6.75×–17.39×`** (`11.62×` on 152k `Embed`); **`v51_ph_i8_fused`** beats vanilla `NS5` Muon on 7B (**`237.1` vs `268.1 ms`**, `3.34×` smaller state) and uses **`34%` less state** than `bitsandbytes 8-bit AdamW` on 1.5B (**`42%` less on 6.9B `OLMoE`**); `#1` on `A1_clean` (`536.87 PPL`, `-0.1264` vs ungated `muon_n3_ph`) and 16-expert MoE (`7.3998`); **`78.91%`** Pass@1 on 1.5B GRPO (`+6.25 pp` & `-1.00 GB` VRAM vs `8-bit AdamW`, `+40.63 pp` vs ungated `muon_n3_ph`); **`+18.75 pp`** & `~2×` lower KL on `3×`-LR shock vs v5.0; and native `< 40 GiB` 6.9B `OLMoE` GRPO (`33.45 GiB` train / `38.01 GiB` peak, **`2.73×` lower KL** than `8-bit AdamW`).
- **Honest trade-offs:** (a) Small per-head matrices ($`m=128`$, 30M GPT `36.3` vs `7.2 ms`) remain launch-bound (`N3` wins at $`m \ge 1024`$); (b) raw per-step optimizer latency stays slower than `AdamW` (`13.8 ms`) / `8-bit AdamW` (`78.1 ms`), though rollouts dominate RLVR time and 7B beats `NS5` Muon; (c) `fp32` `v51_ph_triton` (`340.3 ms`) is slightly slower than v5.0 (`324.2 ms`) due to the 4th band (resolved by `v51_ph_i8_fused` at `299.9 ms`); (d) on 20-step `OLMoE`, `adamw_8bit` matches `19.53%` Pass@1 at faster step time (`274` vs `1,757 ms` steady) at the cost of `2.73×` higher KL and `+5.53 GiB` VRAM; (e) CoT SFT format shift lowers Pass@1 across all optimizers (`v51_ph` retains highest `18.75%` vs `14.06%` AdamW, with higher WikiText-2 $`\Delta\mathrm{NLL}=+0.0420`$); and (f) multi-GPU FSDP2/TP/EP is verified by Lean 4 and an exact 2-shard parity unit test (`1.49e-7`), with multi-node cluster runs left to future work.

Earlier **WaveMuon v5.0**, **v4.1**, **v3**, and **v1/v2** full tables remain preserved in [`paper/main_v5.pdf`](paper/main_v5.pdf), [`paper/main_v4.pdf`](paper/main_v4.pdf), [`paper/main_v3.pdf`](paper/main_v3.pdf), and [`paper/main.pdf`](paper/main.pdf).

---

## Repository Structure

```text
wavemuon/
├── pyproject.toml                       # PEP 621 installable package (`pip install -e .`, v5.1.0)
├── LICENSE                              # MIT License
├── examples/
│   └── trl_grpo_wavemuon.py             # Drop-in Hugging Face TRL GRPOTrainer example
├── lean/
│   ├── lean-toolchain                   # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── WaveMuon.lean                    # 185 standalone Lean 4 theorems (0 sorry, 60 #print axioms)
├── paper/
│   ├── main_v5_1.tex / main_v5_1.pdf    # Standalone 15-page WaveMuon v5.1.0 paper
│   ├── main_v5.tex / main_v5.pdf        # Preserved 17-page WaveMuon v5.0 paper
│   ├── main_v4.tex / main_v4.pdf        # Preserved 18-page WaveMuon v4/v4.1 paper
│   ├── main_v3.tex / main_v3.pdf        # Preserved 23-page WaveMuon v3 paper
│   ├── main.tex / main.pdf              # Preserved 22-page WaveMuon v1/v2 paper
│   ├── references.bib                   # Complete verified bibliography (23 entries)
│   ├── fig1..fig15*.pdf                 # Preserved v1–v5.0 vector figures (Figs 1–15)
│   └── fig16..fig18_v5_1_*.pdf          # WaveMuon v5.1.0 vector figures (Figs 16–18)
├── results/
│   ├── bench_v5_1_cpu_results.json      # v5.1.0 13-method 4-regime CPU ablation (3 seeds)
│   ├── exp_v5_1_gpu_results.json        # Same-hardware A100-80GB Tracks 0–3 verified logs
│   ├── bench_v5_cpu_results.json        # Preserved v5.0 CPU duel
│   ├── exp_v5_gpu_results.json          # Preserved v5.0 Blackwell G4 Tracks 0–3 logs
│   └── ...                              # Preserved v1–v4.1 CPU & GPU result logs
└── src/
    ├── wavemuon.py                      # WaveMuonV51, V5, V4, V3, V2, V1 & baselines
    ├── triton_syrk.py                   # Lower-triangle SYRK + 6 fused N3 Triton kernels
    ├── triton_quant.py                  # 3 single-pass 128-block fused int8/log2-uint8 Triton kernels
    ├── verify_all.py                    # 79-check deterministic audit suite (79/79 PASS)
    ├── bench_v5_1_cpu.py                # v5.1.0 13-method 4-regime CPU ablation
    ├── exp_v5_1_gpu_eval.py             # v5.1.0 resumable A100-80GB Tracks 0–3 benchmark suite
    ├── generate_v5_1_figures.py         # Reproducible v5.1.0 vector figure script (Figs 16–18)
    └── ...                              # Preserved v1–v5.0 benchmark & figure scripts
```

---

## Quickstart & Reproduction

```bash
# 1. Install WaveMuon v5.1.0 locally
pip install -e .

# 2. Run the deterministic verification suite (79/79 PASS on CPU)
python src/verify_all.py

# 3. Verify all 185 standalone Lean 4 theorems (Lean 4.37.1, zero external libraries)
lean lean/WaveMuon.lean

# 4. Run the WaveMuon v5.1.0 13-method 4-regime CPU ablation
python src/bench_v5_1_cpu.py

# 5. Regenerate all WaveMuon v5.1.0 vector figures (Figs 16–18) from saved results
python src/generate_v5_1_figures.py

# 6. Run WaveMuon v5.1.0 same-hardware GPU benchmarks (Tracks 0–3, requires CUDA GPU + Triton)
python src/exp_v5_1_gpu_eval.py --tracks 0123 --out results/exp_v5_1_gpu_results.json
```
