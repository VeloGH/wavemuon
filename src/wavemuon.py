"""
WaveMuon v5 (100% backward-compatible with v4.1, v4, v3, v2 & v1):
Distribution-Free Spectral Wavelet Gating & Zero-Overshoot Tangent-Quintic Cascades
Unifying Matrix Optimization Across Pretraining, SFT, RLVR/GRPO, Multi-Head Attention,
and Sparse MoE.

Key Mathematical & Systems Architecture (v5 + Lean 4 Theorems A–T):
  1. Zero-Overshoot Tangent-Quintic Cascades & 2-Buffer Streaming (v5, Lean Thm Q & R):
       - `safe_3band` (v5 default, 15 mm): [p_opt, q_{5/12}, p_NS, q_{1/2}, p_NS] —
         96.61x slope, 0.9740 min on [0.02,1], zero overshoot on [0,1], rock-solid bf16
         stability even at sigma_max=1.020.
       - `dyadic_4band` (15 mm, 4 non-collinear bands): [p_opt, q_{1/2}, p_NS (Y3),
         q_{1/2}, p_NS (Y5)] — exact 0 <= F0 <= s <= Y3 <= Y5 <= 1 separating mid-rank
         task modes (D2 = Y3 - s) from deep MP noise bulk (D3 = Y5 - Y3).
       - `cascade_3band` (opt-in 15 mm, guarded safety>=1.025 in bf16): 142.10x slope,
         0.9989 min on [0.02,1]; `fast_12mm` (12 mm, -20% FLOPs).
       - 2-buffer streaming accumulation with zero-lag sketch redistribution boost and
         optional lower-triangular Triton SYRK (`src/triton_syrk.py`).
  2. Strictly F_{t-1}-Measurable Scale-Stationary Probe + Retained Energy Balance,
     Clean pc==2 Variance Seeding, & Two-Component Paired-Cadence Sketching (v5):
       - Normalizes raw alignment by min(||M_eff_{t-1}||_F / bc, ||G_{t-1}||_F) to prevent
         converging-layer d^t -> 0 gate death while retaining bounded quarter-power
         energy_balance for band mode-count fairness.
       - Two-component paired-cadence variance tracks exact temporal variance on matched
         pairs while guarding against zero-mean spatial-tile cancellation.
  3. Correlation-Exact Hierarchical EB + Cross-Layer Depth-4 MLP Pooling (v4/v5, Thm L–M):
       - Extends Correlation-Exact EB to dense MLP layers (B=1) via contiguous depth-4
         layer neighborhoods, plus sign-safe monotone water-filling envelope (Thm T) and
         deadzone lag-1 overshoot brake.
  4. Bulk-Gated Mean-Floored LM Kronecker-Fisher (v5, Thm S), Pretrained Anchor Decay
     (GPU-safe / int8), Soft Row-Cautious Alignment, & Production Systems (v4/v5):
       - Smooth continuous aux_lr + 2D embedding weight decay, vectorized `_foreach` Aux
         AdamW + log2-uint8 `aux_mom_int8` (zero underflow), bfloat16-safe `load_state_dict()`,
         pre-transposed m<=n momentum, `sketch_int8` + sleep eviction, and `_foreach` parity
         in `_step_bucketed_muon`.
"""

from __future__ import annotations

import math
import random
import warnings
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

try:
    from .triton_syrk import (
        batched_syrk,
        batched_syrk_fp32,
        batched_syrk_poly_B,
        batched_symm_commuting,
        batched_dual_fp16_symm,
        batched_syrk_I_minus,
        batched_syrk_E2_U,
        batched_comm_n3_R,
        batched_n3_step0_prep,
        batched_scale_to_dtype,
        batched_weighted_sum2,
        batched_step1_acc_x,
        batched_add_weighted_inplace,
        batched_scale_inplace,
        TRITON_AVAILABLE,
    )
except Exception:
    try:
        from triton_syrk import (
            batched_syrk,
            batched_syrk_fp32,
            batched_syrk_poly_B,
            batched_symm_commuting,
            batched_dual_fp16_symm,
            batched_syrk_I_minus,
            batched_syrk_E2_U,
            batched_comm_n3_R,
            batched_n3_step0_prep,
            batched_scale_to_dtype,
            batched_weighted_sum2,
            batched_step1_acc_x,
            batched_add_weighted_inplace,
            batched_scale_inplace,
            TRITON_AVAILABLE,
        )
    except Exception:
        TRITON_AVAILABLE = False

        @torch.no_grad()
        def batched_syrk(X: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
            return torch.bmm(X, X.transpose(1, 2))

        @torch.no_grad()
        def batched_syrk_fp32(X: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
            return torch.bmm(X, X.transpose(1, 2)).float()

        @torch.no_grad()
        def batched_syrk_poly_B(
            A: torch.Tensor, b_coef: float, c_coef: float, use_triton: bool = True
        ) -> torch.Tensor:
            return torch.bmm(A, A).mul_(c_coef).add_(A, alpha=b_coef)

        @torch.no_grad()
        def batched_symm_commuting(
            A: torch.Tensor, B: torch.Tensor, out_dtype=None, use_triton: bool = True
        ) -> torch.Tensor:
            res = torch.bmm(A, B)
            return res if (out_dtype is None or res.dtype == out_dtype) else res.to(out_dtype)

        @torch.no_grad()
        def batched_dual_fp16_symm(
            A: torch.Tensor, B: torch.Tensor, use_triton: bool = True, simulate_dual_fp16_on_cpu: bool = False
        ) -> torch.Tensor:
            Af = A.float()
            Bf = B.float()
            if Af.is_cuda or simulate_dual_fp16_on_cpu:
                A_hi = Af.to(torch.float16)
                B_hi = Bf.to(torch.float16)
                A_lo = ((Af - A_hi.float()) * 1024.0).to(torch.float16)
                B_lo = ((Bf - B_hi.float()) * 1024.0).to(torch.float16)
                out = torch.bmm(A_hi.float(), B_hi.float())
                out.add_(torch.bmm(A_hi.float(), B_lo.float()), alpha=1.0 / 1024.0)
                out.add_(torch.bmm(A_lo.float(), B_hi.float()), alpha=1.0 / 1024.0)
                return out
            return torch.bmm(Af, Bf)

        @torch.no_grad()
        def batched_step1_acc_x(F0: torch.Tensor, X0: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor):
            B = F0.size(0)
            Acc = F0.mul(w0.to(F0.dtype).view(B, 1, 1)).addcmul_(X0, w1.to(F0.dtype).view(B, 1, 1))
            X = X0.mul(2.25).add_(F0, alpha=-1.25)
            return Acc, X

        @torch.no_grad()
        def batched_add_weighted_inplace(Acc: torch.Tensor, X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return Acc.addcmul_(X, w.to(Acc.dtype).view(Acc.size(0), 1, 1))

        @torch.no_grad()
        def batched_scale_inplace(A: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            return A.mul_(s.to(A.dtype).view(A.size(0), 1, 1))

        @torch.no_grad()
        def batched_syrk_I_minus(X: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
            E = torch.bmm(X, X.transpose(1, 2))
            E.neg_()
            E.diagonal(dim1=-2, dim2=-1).add_(1.0)
            return E

        @torch.no_grad()
        def batched_syrk_E2_U(E: torch.Tensor, d3: float, d4: float, use_triton: bool = True):
            E2 = torch.bmm(E, E)
            return E2, E.mul(d3).add_(E2, alpha=d4)

        @torch.no_grad()
        def batched_comm_n3_R(E2: torch.Tensor, U: torch.Tensor, E: torch.Tensor, use_triton: bool = True):
            R = torch.bmm(E2, U)
            R.add_(E, alpha=0.5).add_(E2, alpha=0.375)
            R.diagonal(dim1=-2, dim2=-1).add_(1.0)
            return R

        @torch.no_grad()
        def batched_n3_step0_prep(Af, A2f, inv2, inv4, d3: float, d4: float, compute_h0: bool = True):
            B = Af.size(0)
            A0 = Af * inv2.to(Af.dtype).view(B, 1, 1)
            H0 = A0.mul(2.0).sub_(A2f * inv4.to(Af.dtype).view(B, 1, 1))
            E0 = A0.neg()
            E0.diagonal(dim1=-2, dim2=-1).add_(1.0)
            E0_2 = H0.neg()
            E0_2.diagonal(dim1=-2, dim2=-1).add_(1.0)
            U0 = E0.mul(d3).add_(E0_2, alpha=d4)
            return E0, E0_2, U0, (H0 if compute_h0 else None)

        @torch.no_grad()
        def batched_scale_to_dtype(X: torch.Tensor, s: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
            return (X.float() * s.float().view(X.size(0), 1, 1)).to(out_dtype)

        @torch.no_grad()
        def batched_weighted_sum2(A: torch.Tensor, B_t: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor):
            B = A.size(0)
            return A.mul(w0.to(A.dtype).view(B, 1, 1)).addcmul_(B_t, w1.to(A.dtype).view(B, 1, 1))

try:
    from .triton_quant import (
        TRITON_QUANT_AVAILABLE,
        fused_int8_mom_nesterov,
        fused_int8_mom_probe_nesterov,
        fused_aux_adamw_int8_log_u8,
    )
except Exception:
    try:
        from triton_quant import (
            TRITON_QUANT_AVAILABLE,
            fused_int8_mom_nesterov,
            fused_int8_mom_probe_nesterov,
            fused_aux_adamw_int8_log_u8,
        )
    except Exception:
        TRITON_QUANT_AVAILABLE = False
        fused_int8_mom_nesterov = None
        fused_int8_mom_probe_nesterov = None
        fused_aux_adamw_int8_log_u8 = None


# =============================================================================
# Core SVD-Free Spectral Kernels (2D & Batched 3D, bf16 Tensor-Core Friendly)
# =============================================================================

def adaptive_sketch_width(dim: int) -> int:
    """
    Sublinear adaptive sketch width r(D) = min(D, max(64, 16 * ceil(2 * sqrt(D) / 16))).
    Never uses fewer than 64 columns (or exact full width D when D <= 64, zero sketch variance),
    while scaling up to r=128 at D=4096 (9.4% mem), r=192 at D=8960 (6.4%), r=224 at D=11008 (6.1%).
    """
    if dim <= 64:
        return dim
    r = 16 * int(math.ceil(2.0 * math.sqrt(float(dim)) / 16.0))
    return min(dim, max(64, r))


@torch.no_grad()
def extremal_monotone_3band_v3(
    M: torch.Tensor,
    ns_steps: int = 5,
    safety: float = 1.005,
    bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    WaveMuon v3 exact 15-matmul cubic-quintic high-pass 3-band filtration:
      F0 = 2 s^3 - s^5 = (2 A0 - A0^2) X0   (cubic-quintic high-pass spike band)
      F1 = X0 = s                           (mid-band D1 = X0 - F0 = s (1 - s^2)^2)
      F2 = X5 = p_opt^5(s)                  (bulk lift D2 = X5 - X0)
    Reuses Step 1's exact 3 matmuls via X1 = (9/4) X0 - (5/4) F0 = p_opt(X0)
    (exact 15 matmuls matching vanilla Muon NS5; Lean 4 Theorem J).
    Supports BOTH 2D tensors (m, n) AND batched 3D tensors (B, m, n).
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    assert X_in.ndim == 3, f"Expected 2D or 3D tensor, got shape {tuple(M.shape)}"

    transposed = X_in.size(1) > X_in.size(2)
    if transposed:
        X_in = X_in.transpose(1, 2)

    B = X_in.size(0)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32

    Xf = X_in.to(compute_dtype)
    frob = torch.linalg.vector_norm(Xf, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))
    Xf = Xf * inv_frob.to(compute_dtype).view(B, 1, 1)

    if B == 1:
        X2 = Xf.squeeze(0)
        Af2 = X2 @ X2.T
        A2f2 = Af2 @ Af2
        s8_val = torch.linalg.vector_norm(A2f2, dtype=torch.float32).pow(0.25).clamp_min(1e-12)
        inv_s8_1 = torch.where(nonzero[0], 1.0 / (safety * s8_val), torch.zeros_like(s8_val)).to(compute_dtype)
        inv2 = inv_s8_1 * inv_s8_1
        inv4 = inv2 * inv2

        X0_2 = X2.mul_(inv_s8_1)
        # H0 = 2 A0 - A0^2, F0 = H0 @ X0 = 2 s^3 - s^5, X1 = 2.25 X0 - 1.25 F0 = p_opt(X0)
        H0_2 = Af2.mul_(2.0 * inv2).add_(A2f2, alpha=-inv4)
        F0_2 = H0_2 @ X0_2
        X_cur = X0_2.mul(2.25).add_(F0_2, alpha=-1.25)

        for _ in range(ns_steps - 1):
            Ai = X_cur @ X_cur.T
            Bi = (Ai @ Ai).mul_(1.25).add_(Ai, alpha=-2.5)
            X_cur = (Bi @ X_cur).add_(X_cur, alpha=2.25)

        if transposed:
            F0_2, X0_2, X_cur = F0_2.T, X0_2.T, X_cur.T
        if is_2d:
            return F0_2, X0_2, X_cur
        return F0_2.unsqueeze(0), X0_2.unsqueeze(0), X_cur.unsqueeze(0)

    Af = torch.bmm(Xf, Xf.transpose(1, 2))
    A2f = torch.bmm(Af, Af)

    s8 = torch.linalg.vector_norm(A2f, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    inv_s8 = torch.where(nonzero, 1.0 / (safety * s8), torch.zeros_like(s8)).to(compute_dtype).view(B, 1, 1)
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = Xf.mul_(inv_s8)
    H0 = Af.mul_(2.0 * inv2).add_(A2f.mul_(-inv4))
    F0 = torch.bmm(H0, X0)
    X = X0.mul(2.25).add_(F0, alpha=-1.25)

    for _ in range(ns_steps - 1):
        Ai = torch.bmm(X, X.transpose(1, 2))
        Bi = torch.bmm(Ai, Ai).mul_(1.25).add_(Ai, alpha=-2.5)
        X = torch.bmm(Bi, X).add_(X, alpha=2.25)

    F1, F2 = X0, X
    if transposed:
        F0 = F0.transpose(1, 2)
        F1 = F1.transpose(1, 2)
        F2 = F2.transpose(1, 2)
    if is_2d:
        return F0.squeeze(0), F1.squeeze(0), F2.squeeze(0)
    return F0, F1, F2


# =============================================================================
# WaveMuon v5 Zero-Overshoot Tangent-Quintic Cascades & 2-Buffer Streaming
# =============================================================================

# Step 1 is ALWAYS p_opt = (2.25, -2.5, 1.25) refactored as F0 = 2s^3 - s^5, X1 = 2.25 X0 - 1.25 F0.
# Remaining steps (steps 2..5 or 2..4):
V5_SAFE_3BAND_REST: Tuple[Tuple[float, float, float], ...] = (
    (5477.0 / 1445.0, -328896.0 / 36125.0, 228096.0 / 36125.0),  # Step 2: q_{5/12}
    (1.875,           -1.25,               0.375),               # Step 3: p_NS (stabilizes s > 1 cubically!)
    (29.0 / 9.0,      -52.0 / 9.0,         32.0 / 9.0),          # Step 4: q_{1/2}
    (1.875,           -1.25,               0.375),               # Step 5: p_NS
)

V5_DYADIC_4BAND_REST: Tuple[Tuple[float, float, float], ...] = (
    (29.0 / 9.0, -52.0 / 9.0, 32.0 / 9.0),  # Step 2: q_{1/2}
    (1.875,      -1.25,       0.375),       # Step 3: p_NS -> emit Y3 (band index 2, 0 <= s <= Y3 <= 1)
    (29.0 / 9.0, -52.0 / 9.0, 32.0 / 9.0),  # Step 4: q_{1/2}
    (1.875,      -1.25,       0.375),       # Step 5: p_NS -> emit Y5 (band index 3, Y3 <= Y5 <= 1)
)

V5_CASCADE_3BAND_REST: Tuple[Tuple[float, float, float], ...] = (
    (5477.0 / 1445.0, -328896.0 / 36125.0, 228096.0 / 36125.0),  # Step 2: q_{5/12}
    (29.0 / 9.0,      -52.0 / 9.0,         32.0 / 9.0),          # Step 3: q_{1/2}
    (353.0 / 128.0,   -6475.0 / 1728.0,    6875.0 / 3456.0),     # Step 4: q_{3/5}
    (1.875,           -1.25,               0.375),               # Step 5: p_NS
)

V5_FAST_12MM_REST: Tuple[Tuple[float, float, float], ...] = (
    (29.0 / 9.0, -52.0 / 9.0, 32.0 / 9.0),  # Step 2: q_{1/2}
    (2.25,       -2.5,        1.25),        # Step 3: p_opt
    (1.875,      -1.25,       0.375),       # Step 4: p_NS
)


def _v5_cascade_spec(cascade_mode: str) -> Tuple[Tuple[Tuple[float, float, float], ...], Tuple[int, ...]]:
    """Returns `(rest_steps, emit_indices)` where indices refer to 0-based steps in `rest_steps`."""
    if cascade_mode == "safe_3band":
        return V5_SAFE_3BAND_REST, (3,)
    if cascade_mode == "dyadic_4band":
        return V5_DYADIC_4BAND_REST, (1, 3)
    if cascade_mode == "cascade_3band":
        return V5_CASCADE_3BAND_REST, (3,)
    if cascade_mode == "fast_12mm":
        return V5_FAST_12MM_REST, (2,)
    raise ValueError(f"Unknown cascade_mode: {cascade_mode}")


@torch.no_grad()
def streaming_wavelet_filtration_v5(
    M: torch.Tensor,
    weights: torch.Tensor,
    cascade_mode: str = "safe_3band",
    safety: float = 1.015,
    bf16: bool = True,
    sketch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_triton_syrk: bool = False,
    already_transposed: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    WaveMuon v5 2-Buffer Streaming Tangent-Quintic Wavelet Filtration (Lean 4 Thm Q & R):
      - `safe_3band` (default, 15 mm): [F0=2s^3-s^5, X0=s, X5] with p_NS interleaved after q_{5/12}
        (96.61x slope, 0.9740 min on [0.02,1], bf16-stable up to sigma_max=1.020).
      - `dyadic_4band` (15 mm, 4 bands): [F0, X0, Y3, Y5] strictly ordered 0 <= F0 <= s <= Y3 <= Y5 <= 1.
      - `cascade_3band` (opt-in 15 mm): 142.10x slope, 0.9989 min on [0.02,1]; enforces safety >= 1.025
        in bf16 to keep sigma_max(X0) strictly inside the contraction basin.
      - `fast_12mm` (12 mm): -20% matmuls.

    Takes `M` of shape `(m, n)` or `(B, m, n)` and telescoping weights `weights` of shape
    `(B, B_w)` (where `w_k = g_k - g_{k+1}` for `k < B_w - 1`, `w_{B_w-1} = g_{B_w-1}`).
    Frees `F0` and `X0` immediately after Step 1 so only `(Acc, X)` remain live during steps 2..5
    (-33% peak full-matrix workspace). Returns `(Acc, Y_stack, frob_norms)` where `Y_stack` has
    shape `(B_w, B, ms, ns)` if `sketch_fn` is provided (in the original non-transposed orientation
    of `M`), else `None`.
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    assert X_in.ndim == 3, f"Expected 2D or 3D tensor, got shape {tuple(M.shape)}"

    rest_steps, emit_steps = _v5_cascade_spec(cascade_mode)
    B_w = 2 + len(emit_steps)

    transposed = (not already_transposed) and (X_in.size(1) > X_in.size(2))
    if transposed:
        X_in = X_in.transpose(1, 2)

    B = X_in.size(0)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32

    eff_safety = max(float(safety), 1.025) if (cascade_mode == "cascade_3band" and bf16_ok) else float(safety)

    Xf = X_in.to(compute_dtype)
    if not Xf.is_contiguous():
        Xf = Xf.contiguous()
    frob = torch.linalg.vector_norm(Xf, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))
    if Xf.data_ptr() == X_in.data_ptr():
        Xf = Xf.clone()
    batched_scale_inplace(Xf, inv_frob)

    w_f = weights.to(device=Xf.device, dtype=torch.float32)
    if w_f.ndim == 1:
        w_f = w_f.unsqueeze(0).expand(B, B_w)
    assert w_f.shape == (B, B_w), f"Expected weights shape {(B, B_w)}, got {tuple(w_f.shape)}"

    # Step 1: exact 3-matmul refactoring F0 = (2 A0 - A0^2) X0, X1 = 2.25 X0 - 1.25 F0
    Af = batched_syrk(Xf, use_triton=use_triton_syrk)
    A2f = batched_syrk(Af, use_triton=use_triton_syrk)
    s8 = torch.linalg.vector_norm(A2f, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    inv_s8_1d = torch.where(nonzero, 1.0 / (eff_safety * s8), torch.zeros_like(s8))
    inv_s8 = inv_s8_1d.to(compute_dtype).view(B, 1, 1)
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = batched_scale_inplace(Xf, inv_s8_1d)
    H0 = Af.mul_(2.0 * inv2).add_(A2f.mul_(-inv4))
    del Af, A2f
    F0 = torch.bmm(H0, X0)
    del H0

    Y_list: Optional[List[torch.Tensor]] = [] if sketch_fn is not None else None
    if Y_list is not None:
        Y_list.append(sketch_fn(F0.transpose(1, 2) if transposed else F0))
        Y_list.append(sketch_fn(X0.transpose(1, 2) if transposed else X0))

    # Fused Step-1 epilogue: initialize SINGLE accumulator `Acc` and iterate `X`, then free `F0`, `X0`!
    Acc, X = batched_step1_acc_x(F0, X0, w_f[:, 0], w_f[:, 1])
    del F0, X0

    emit_cursor = 2
    emit_set = set(emit_steps)
    for step_idx, (a_k, b_k, c_k) in enumerate(rest_steps):
        Ai = batched_syrk(X, use_triton=use_triton_syrk)
        Bi = batched_syrk_poly_B(Ai, b_k, c_k, use_triton=use_triton_syrk)
        del Ai
        X = torch.baddbmm(X, Bi, X, beta=a_k, alpha=1.0)
        del Bi
        if step_idx in emit_set:
            if Y_list is not None:
                Y_list.append(sketch_fn(X.transpose(1, 2) if transposed else X))
            batched_add_weighted_inplace(Acc, X, w_f[:, emit_cursor])
            emit_cursor += 1

    del X
    if transposed:
        Acc = Acc.transpose(1, 2)
    Y_stack = torch.stack(Y_list, dim=0) if Y_list is not None else None
    if is_2d:
        return Acc.squeeze(0), Y_stack, frob
    return Acc, Y_stack, frob


@torch.no_grad()
def wavelet_filtration_v5_bands(
    M: torch.Tensor,
    cascade_mode: str = "safe_3band",
    safety: float = 1.015,
    bf16: bool = True,
    use_triton_syrk: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """
    Materialized multi-band reference implementation of WaveMuon v5 cascades returning
    all `B_w` ordered spectral levels `(F_0, F_1, ..., F_{B_w-1})` for exact verification
    against `streaming_wavelet_filtration_v5`.
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    rest_steps, emit_steps = _v5_cascade_spec(cascade_mode)
    transposed = X_in.size(1) > X_in.size(2)
    if transposed:
        X_in = X_in.transpose(1, 2)
    B = X_in.size(0)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    eff_safety = max(float(safety), 1.025) if (cascade_mode == "cascade_3band" and bf16_ok) else float(safety)

    Xf = X_in.to(compute_dtype)
    frob = torch.linalg.vector_norm(Xf, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))
    Xf = Xf * inv_frob.to(compute_dtype).view(B, 1, 1)

    Af = batched_syrk(Xf, use_triton=use_triton_syrk)
    A2f = batched_syrk(Af, use_triton=use_triton_syrk)
    s8 = torch.linalg.vector_norm(A2f, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    inv_s8 = torch.where(nonzero, 1.0 / (eff_safety * s8), torch.zeros_like(s8)).to(compute_dtype).view(B, 1, 1)
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = Xf.mul_(inv_s8)
    H0 = Af.mul_(2.0 * inv2).add_(A2f.mul_(-inv4))
    F0 = torch.bmm(H0, X0)
    X = X0.mul(2.25).add_(F0, alpha=-1.25)

    bands = [F0, X0]
    emit_set = set(emit_steps)
    for step_idx, (a_k, b_k, c_k) in enumerate(rest_steps):
        Ai = batched_syrk(X, use_triton=use_triton_syrk)
        Bi = batched_syrk_poly_B(Ai, b_k, c_k, use_triton=use_triton_syrk)
        X = torch.baddbmm(X, Bi, X, beta=a_k, alpha=1.0)
        if step_idx in emit_set:
            bands.append(X.clone() if step_idx != emit_steps[-1] else X)

    if transposed:
        bands = [b.transpose(1, 2) for b in bands]
    if is_2d:
        return tuple(b.squeeze(0) for b in bands)
    return tuple(bands)


# =============================================================================
# WaveMuon v5.1.0: 3-Step Cubic-Stabilized Binary-Dyadic Tangent Nonics (N3)
# & Exact Gram-Space Polynomial Accumulation (Lean 4 Families U, V, X)
# =============================================================================

# Shifted-residual form R(E) = 1 + 0.5 E + 0.375 E^2 + E^2 (d3 E + d4 E^2), E = I - A:
#   Step 0 & 1: q_{1/3}^{(9)} (exact binary dyadic 2^11 = 2048, slope 4.9468x)
#   Step 2    : q_{1/2}^{(9)} (cubic-stabilized finisher, slope 3.6157x)
#   3-step composition: 88.48x origin slope, 0.96931 min on [0.02, 1], 27th-order contact at s=1!
N3_D3_THIRD: float = -135.0 / 16.0
N3_D4_THIRD: float = 23571.0 / 2048.0
N3_D3_HALF: float = -35.0 / 27.0
N3_D4_HALF: float = 82.0 / 27.0


def _pack_lower_tri_batch(A: torch.Tensor) -> torch.Tensor:
    """Packs lower triangle (including diagonal) of `(B, m, m)` symmetric tensor into `(B, m*(m+1)//2)`."""
    m = A.size(1)
    idx = torch.tril_indices(m, m, offset=0, device=A.device)
    return A[:, idx[0], idx[1]].contiguous()


def _unpack_lower_tri_batch(packed: torch.Tensor, m: int) -> torch.Tensor:
    """Unpacks `(B, m*(m+1)//2)` lower-triangular payload back into full symmetric `(B, m, m)`."""
    B = packed.size(0)
    idx = torch.tril_indices(m, m, offset=0, device=packed.device)
    out = torch.empty((B, m, m), device=packed.device, dtype=packed.dtype)
    out[:, idx[0], idx[1]] = packed
    out[:, idx[1], idx[0]] = packed
    return out


@torch.no_grad()
def n3_gram_filtration_v5_1(
    M: torch.Tensor,
    weights: torch.Tensor,
    safety: float = 1.015,
    bf16: bool = True,
    sketch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_triton_syrk: bool = False,
    already_transposed: bool = False,
    dist_group=None,
    dist_mode: str = "none",
    step0_precision: str = "dual_fp16",
    simulate_fp16_on_cpu: bool = False,
    extra_gram_A: Optional[torch.Tensor] = None,
    extra_frob_sq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    WaveMuon v5.1.0 Exact Gram-Space N3 4-Band Filtration (Lean 4 Thms U, V, X):
      - Bands: [F0 = (I - E0^2)X0, X0 = s, Y1 = q_{1/3}(s), Y3 = q_{1/2}(q_{1/3}(Y1))]
        strictly ordered `0 <= F0 <= s <= Y1 <= Y3 <= 1` with 27th-order bf16 stability.
      - Uses 2^6 = 64 power-of-2 scale shift (`fp16_scale_shift_exact`) for 70B-405B subnormal
        immunity, max-normalized `A_raw` before `dual-fp16` squaring, selective Step-0 `dual-fp16`
        (21-bit mantissa) + single-`fp16` Steps 1-2 & final apply `P_acc @ X_0`.
      - Supports 1-`all_reduce` packed lower-triangle Gram synchronization (`dist_mode="tp_gram"`).
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    assert X_in.ndim == 3, f"Expected 2D or 3D tensor, got shape {tuple(M.shape)}"

    transposed = (not already_transposed) and (X_in.size(1) > X_in.size(2))
    if transposed:
        X_in = X_in.transpose(1, 2)

    B, m, n = X_in.shape
    dev = X_in.device
    use_lowp = (bf16 and M.is_cuda) or simulate_fp16_on_cpu
    out_dtype = (
        (torch.bfloat16 if (bf16 and M.is_cuda and torch.cuda.is_bf16_supported()) else torch.float16)
        if M.is_cuda
        else torch.float32
    )

    w_f = weights.to(device=dev, dtype=torch.float32)
    if w_f.ndim == 1:
        w_f = w_f.unsqueeze(0).expand(B, 4)
    assert w_f.shape == (B, 4), f"Expected weights shape {(B, 4)}, got {tuple(w_f.shape)}"

    # 1. Exact global Frobenius norm (supports column-sharded TP/FSDP2 reduction, ZERO fp32 full copy!)
    frob_local = torch.linalg.vector_norm(X_in, dim=(1, 2), dtype=torch.float32)
    frob_sq = frob_local * frob_local
    if extra_frob_sq is not None:
        frob_sq = frob_sq + extra_frob_sq.to(device=dev, dtype=torch.float32)
    elif dist_mode == "tp_gram" and dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(frob_sq, op=torch.distributed.ReduceOp.SUM, group=dist_group)
    frob = frob_sq.clamp_min(0.0).sqrt()
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))

    # Apply 2^6 = 64 power-of-2 shift for fp16 subnormal immunity (Lean 4 fp16_scale_shift_exact)
    if use_lowp:
        X_s = batched_scale_to_dtype(X_in.contiguous(), inv_frob * 64.0, torch.float16)
        if M.is_cuda:
            A_raw = batched_syrk_fp32(X_s, use_triton=use_triton_syrk).mul_(2.0 ** -12)
        else:
            X_sf = X_s.float()
            A_raw = torch.bmm(X_sf, X_sf.transpose(1, 2)).mul_(2.0 ** -12)
    else:
        X_f = X_in.float() * inv_frob.view(B, 1, 1)
        A_raw = batched_syrk_fp32(X_f, use_triton=use_triton_syrk)

    # Optional 1-all_reduce packed lower-triangle Gram sync across TP / column-FSDP2 shards
    if extra_gram_A is not None:
        A_raw = A_raw + extra_gram_A.to(device=dev, dtype=torch.float32)
    elif dist_mode == "tp_gram" and dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        packed = _pack_lower_tri_batch(A_raw)
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM, group=dist_group)
        A_raw = _unpack_lower_tri_batch(packed, m)

    # 2. Subnormal-safe max-normalization of A_raw before Step-0 dual-fp16 squaring (70B-405B guard!)
    a_max = A_raw.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
    A_sc = A_raw / a_max
    if use_lowp and step0_precision == "dual_fp16":
        A_sc2 = batched_dual_fp16_symm(
            A_sc, A_sc, use_triton=use_triton_syrk, simulate_dual_fp16_on_cpu=simulate_fp16_on_cpu
        )
    else:
        A_sc2 = batched_syrk_fp32(A_sc, use_triton=use_triton_syrk)

    # Schatten-8 norm: ||A_raw^2||_F^{1/4} = a_max^{1/2} * ||A_sc^2||_F^{1/4}
    s8_sc = torch.linalg.vector_norm(A_sc2, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    s8 = a_max.view(B).sqrt() * s8_sc
    inv_s8 = torch.where(nonzero, 1.0 / (float(safety) * s8.clamp_min(1e-30)), torch.zeros_like(s8))
    inv2 = (inv_s8 * inv_s8).view(B, 1, 1)
    inv4_sc = ((inv_s8 ** 4).view(B, 1, 1)) * (a_max * a_max)

    A0 = A_raw * inv2
    A0_2 = A_sc2 * inv4_sc
    del A_raw, A_sc, A_sc2

    I_m = torch.eye(m, device=dev, dtype=torch.float32).unsqueeze(0).expand(B, m, m)
    # Zero-extra-matmul H0 = 2 A0 - A0^2 = I - E0^2 and E0^2 = I - 2 A0 + A0^2 (Lean 4 n3_f0_from_shifted_E_exact)
    H0 = A0.mul(2.0).sub_(A0_2)
    E0 = I_m - A0
    E0_2 = I_m - H0
    del A0_2

    def _step0_mm(P_a: torch.Tensor, P_b: torch.Tensor) -> torch.Tensor:
        if use_lowp and step0_precision == "dual_fp16":
            return batched_dual_fp16_symm(
                P_a, P_b, use_triton=use_triton_syrk, simulate_dual_fp16_on_cpu=simulate_fp16_on_cpu
            )
        return batched_symm_commuting(P_a, P_b, out_dtype=torch.float32, use_triton=use_triton_syrk)

    def _step12_mm(P_a: torch.Tensor, P_b: torch.Tensor) -> torch.Tensor:
        if use_lowp:
            if M.is_cuda:
                return batched_symm_commuting(
                    P_a.to(torch.float16), P_b.to(torch.float16), out_dtype=torch.float32, use_triton=use_triton_syrk
                )
            return torch.bmm(P_a.to(torch.float16).float(), P_b.to(torch.float16).float())
        return batched_symm_commuting(P_a, P_b, out_dtype=torch.float32, use_triton=use_triton_syrk)

    # 3. Step 0 (q_{1/3}^{(9)} in dual-fp16 / fp32): P1 = R0, A1 = R0^2 @ A0
    U0 = E0.mul(N3_D3_THIRD).add_(E0_2, alpha=N3_D4_THIRD)
    R0 = I_m + E0.mul(0.5).add_(E0_2, alpha=0.375) + _step0_mm(E0_2, U0)
    del E0, E0_2, U0
    P1 = R0
    R0_2 = _step0_mm(R0, R0)
    A1 = _step0_mm(R0_2, A0)
    del R0_2, A0

    # 4. Step 1 (q_{1/3}^{(9)} in single-fp16): P2 = R1 @ P1, A2 = R1^2 @ A1
    E1 = I_m - A1
    E1_2 = _step12_mm(E1, E1)
    U1 = E1.mul(N3_D3_THIRD).add_(E1_2, alpha=N3_D4_THIRD)
    R1 = I_m + E1.mul(0.5).add_(E1_2, alpha=0.375) + _step12_mm(E1_2, U1)
    del E1, E1_2, U1
    R1_2 = _step12_mm(R1, R1)
    A2 = _step12_mm(R1_2, A1)
    del R1_2, A1
    P2 = _step12_mm(R1, P1)
    del R1, P1

    # 5. Step 2 (q_{1/2}^{(9)} finisher in single-fp16): P3 = R2 @ P2
    E2 = I_m - A2
    E2_2 = _step12_mm(E2, E2)
    U2 = E2.mul(N3_D3_HALF).add_(E2_2, alpha=N3_D4_HALF)
    R2 = I_m + E2.mul(0.5).add_(E2_2, alpha=0.375) + _step12_mm(E2_2, U2)
    del E2, E2_2, U2, A2
    P3 = _step12_mm(R2, P2)
    del R2

    # 6. Exact Gram-space 4-band telescoping operator accumulation [F0, X0, Y2, Y3]
    # (Lean 4 `gram_space_poly_accumulate_exact` + `n3_4band_y2_gated_bounds`)
    P_acc = (
        H0.mul(w_f[:, 0].view(B, 1, 1))
        + I_m.mul(w_f[:, 1].view(B, 1, 1))
        + P2.mul(w_f[:, 2].view(B, 1, 1))
        + P3.mul(w_f[:, 3].view(B, 1, 1))
    )

    # 7. Exact right-commuting 4-band sketches BEFORE freeing H0, P2, P3 (ZERO full-matrix copy, bf16/fp16 Tensor Core bmm!)
    Y_stack: Optional[torch.Tensor] = None
    if sketch_fn is not None:
        if use_lowp:
            sk_scale = (inv_s8 * (2.0 ** -6)).view(B, 1, 1)
            X_base = X_s
        else:
            sk_scale = inv_s8.view(B, 1, 1)
            X_base = X_f
        if transposed:
            # Original M had m_orig > n_orig; sketch_fn folds along axis 1 (m_orig -> r)
            Z0_orig = sketch_fn(X_base.transpose(1, 2))  # (B, r, m)
            sk_dtype = Z0_orig.dtype
            Z0_orig = (Z0_orig.float() * sk_scale).to(sk_dtype)
            mm_dt = sk_dtype if M.is_cuda else torch.float32
            Z0 = Z0_orig.transpose(1, 2).to(mm_dt).contiguous()  # (B, m, r)
            Y0 = torch.bmm(H0.to(mm_dt), Z0).transpose(1, 2).to(sk_dtype)
            Y1 = Z0_orig
            Y2 = torch.bmm(P2.to(mm_dt), Z0).transpose(1, 2).to(sk_dtype)
            Y3 = torch.bmm(P3.to(mm_dt), Z0).transpose(1, 2).to(sk_dtype)
        else:
            Z0_sk = sketch_fn(X_base)                    # (B, m, r)
            sk_dtype = Z0_sk.dtype
            Z0_sk = (Z0_sk.float() * sk_scale).to(sk_dtype)
            mm_dt = sk_dtype if M.is_cuda else torch.float32
            Z0 = Z0_sk.to(mm_dt)
            Y0 = torch.bmm(H0.to(mm_dt), Z0).to(sk_dtype)
            Y1 = Z0_sk
            Y2 = torch.bmm(P2.to(mm_dt), Z0).to(sk_dtype)
            Y3 = torch.bmm(P3.to(mm_dt), Z0).to(sk_dtype)
        Y_stack = torch.stack([Y0, Y1, Y2, Y3], dim=0)
        del Z0
    del H0, P2, P3

    # 8. ONE final m x n GEMM: Acc = (2^{-6} * inv_s8 * P_acc) @ X_s (Lean 4 fp16_scale_shift_exact)
    if use_lowp:
        P_scaled = P_acc.mul_((inv_s8 * (2.0 ** -6)).view(B, 1, 1)).to(torch.float16)
        if M.is_cuda:
            Acc = torch.bmm(P_scaled, X_s).to(out_dtype)
        else:
            Acc = torch.bmm(P_scaled.float(), X_s.float()).to(out_dtype)
    else:
        P_scaled = P_acc.mul_(inv_s8.view(B, 1, 1))
        Acc = torch.bmm(P_scaled, X_f).to(out_dtype)

    if transposed:
        Acc = Acc.transpose(1, 2)
    if is_2d:
        Acc = Acc.squeeze(0)
    return Acc, Y_stack, frob


@torch.no_grad()
def n3_xspace_filtration_v5_1(
    M: torch.Tensor,
    weights: torch.Tensor,
    safety: float = 1.015,
    bf16: bool = True,
    sketch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_triton_syrk: bool = False,
    already_transposed: bool = False,
    pure_polar: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    WaveMuon v5.1.0 Fused bf16 X-Space 2-Buffer Streaming N3 4-Band Filtration:
      - Zero I_m allocations, zero fp32 (B,m,m) intermediates, zero dual-fp16 overhead.
      - Uses fused Triton SYRK/commuting epilogues (`batched_n3_step0_prep`, `batched_comm_n3_R`,
        `batched_syrk_I_minus`, `batched_syrk_E2_U`) so every Gram step stays in bf16 with fp32
        Tensor-Core accumulation (`sv_max <= 1.006` even on 200:1 outlier & 1e-13 dynamic range!).
      - Beats cuBLAS NS5 across ALL Transformer shapes (1.5B Per-Head/MLP, 7B Attn/MLP, OLMoE).
      - When `pure_polar=True` (`muon_n3_kernel`), skips F0 and Acc allocation completely.
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    assert X_in.ndim == 3, f"Expected 2D or 3D tensor, got shape {tuple(M.shape)}"

    transposed = (not already_transposed) and (X_in.size(1) > X_in.size(2))
    if transposed:
        X_in = X_in.transpose(1, 2)

    B, _m, _n = X_in.shape
    dev = X_in.device
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32

    w_f = weights.to(device=dev, dtype=torch.float32)
    if w_f.ndim == 1:
        w_f = w_f.unsqueeze(0).expand(B, 4)
    assert w_f.shape == (B, 4), f"Expected weights shape {(B, 4)}, got {tuple(w_f.shape)}"

    Xf = X_in.to(compute_dtype)
    if not Xf.is_contiguous():
        Xf = Xf.contiguous()
    frob = torch.linalg.vector_norm(Xf, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))
    if Xf.data_ptr() == X_in.data_ptr():
        Xf = Xf.clone()
    batched_scale_inplace(Xf, inv_frob)

    # Step 0: Schatten-8 normalization + fused prep (E0, E0_2, U0, optional H0)
    Af = batched_syrk(Xf, use_triton=use_triton_syrk)
    A2f = batched_syrk(Af, use_triton=use_triton_syrk)
    s8 = torch.linalg.vector_norm(A2f, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    inv_s8 = torch.where(nonzero, 1.0 / (float(safety) * s8.clamp_min(1e-30)), torch.zeros_like(s8))
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = batched_scale_inplace(Xf, inv_s8)
    need_f0 = (not pure_polar) or (sketch_fn is not None)
    E0, E0_2, U0, H0 = batched_n3_step0_prep(
        Af, A2f, inv2, inv4, N3_D3_THIRD, N3_D4_THIRD, compute_h0=need_f0
    )
    del Af, A2f

    Y_list: Optional[List[torch.Tensor]] = None
    Acc: Optional[torch.Tensor] = None
    if need_f0:
        F0 = torch.bmm(H0, X0)
        del H0
        if sketch_fn is not None:
            Y_list = [
                sketch_fn(F0.transpose(1, 2) if transposed else F0),
                sketch_fn(X0.transpose(1, 2) if transposed else X0),
            ]
        Acc = batched_weighted_sum2(F0, X0, w_f[:, 0], w_f[:, 1])
        del F0

    R0 = batched_comm_n3_R(E0_2, U0, E0, use_triton=use_triton_syrk)
    del E0, E0_2, U0
    X = torch.bmm(R0, X0)
    del R0, X0

    # Steps 1 (q_{1/3} -> emits Y2, slope 24.5x) and 2 (q_{1/2} -> emits Y3, slope 88.5x)
    for step_idx, (d3_k, d4_k) in enumerate(((N3_D3_THIRD, N3_D4_THIRD), (N3_D3_HALF, N3_D4_HALF))):
        Ek = batched_syrk_I_minus(X, use_triton=use_triton_syrk)
        Ek_2, Uk = batched_syrk_E2_U(Ek, d3_k, d4_k, use_triton=use_triton_syrk)
        Rk = batched_comm_n3_R(Ek_2, Uk, Ek, use_triton=use_triton_syrk)
        del Ek, Ek_2, Uk
        X = torch.bmm(Rk, X)
        del Rk
        if step_idx == 0 and need_f0:
            batched_add_weighted_inplace(Acc, X, w_f[:, 2])
            if Y_list is not None:
                Y_list.append(sketch_fn(X.transpose(1, 2) if transposed else X))

    if need_f0:
        batched_add_weighted_inplace(Acc, X, w_f[:, 3])
        if Y_list is not None:
            Y_list.append(sketch_fn(X.transpose(1, 2) if transposed else X))
        del X
        out = Acc
    else:
        out = X

    Y_stack = torch.stack(Y_list, dim=0) if Y_list is not None else None
    if transposed:
        out = out.transpose(1, 2)
    if is_2d:
        out = out.squeeze(0)
    return out, Y_stack, frob


@torch.no_grad()
def n3_filtration_v5_1(
    M: torch.Tensor,
    weights: torch.Tensor,
    safety: float = 1.015,
    bf16: bool = True,
    sketch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_triton_syrk: bool = False,
    already_transposed: bool = False,
    dist_group=None,
    dist_mode: str = "none",
    step0_precision: str = "dual_fp16",
    force_path: Optional[str] = None,
    simulate_fp16_on_cpu: bool = False,
    pure_polar: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Automatic Router for WaveMuon v5.1.0 N3:
      - Distributed 1-`all_reduce` TP/FSDP2 (`dist_mode=="tp_gram"`) or explicit `force_path=="gram"`
        (or wide fp32 CPU matrices `3 * n_long >= 7 * m_short`) -> `n3_gram_filtration_v5_1`
      - Single-GPU CUDA (`force_path is None`) or `force_path=="xspace"`
        -> Fused bf16 `n3_xspace_filtration_v5_1` (faster than cuBLAS NS5 across all shapes,
        zero dual-fp16 overhead, `sv_max <= 1.006` on 200:1 & 1e-13 adversarial stress).
    """
    m_raw, n_raw = (M.size(0), M.size(1)) if M.ndim == 2 else (M.size(1), M.size(2))
    m_s, n_l = (m_raw, n_raw) if (already_transposed or m_raw <= n_raw) else (n_raw, m_raw)
    use_gram = (
        (force_path == "gram")
        or (
            force_path is None
            and ((dist_mode == "tp_gram") or ((not M.is_cuda) and (3 * n_l >= 7 * m_s)))
        )
    )
    if use_gram:
        return n3_gram_filtration_v5_1(
            M,
            weights,
            safety=safety,
            bf16=bf16,
            sketch_fn=sketch_fn,
            use_triton_syrk=use_triton_syrk,
            already_transposed=already_transposed,
            dist_group=dist_group,
            dist_mode=dist_mode,
            step0_precision=step0_precision,
            simulate_fp16_on_cpu=simulate_fp16_on_cpu,
        )
    return n3_xspace_filtration_v5_1(
        M,
        weights,
        safety=safety,
        bf16=bf16,
        sketch_fn=sketch_fn,
        use_triton_syrk=use_triton_syrk,
        already_transposed=already_transposed,
        pure_polar=pure_polar,
    )


@torch.no_grad()
def muon_n3_kernel(
    M: torch.Tensor,
    safety: float = 1.015,
    bf16: bool = True,
    use_triton_syrk: bool = False,
    already_transposed: bool = False,
) -> torch.Tensor:
    """Kernel-matched pure N3 polar factor (`weights = [0, 0, 0, 1]`) for apples-to-apples Muon+PH-N3 baselines."""
    B = 1 if M.ndim == 2 else M.size(0)
    w = torch.tensor([0.0, 0.0, 0.0, 1.0], device=M.device, dtype=torch.float32).unsqueeze(0).expand(B, 4)
    Acc, _, _ = n3_filtration_v5_1(
        M, w, safety=safety, bf16=bf16, sketch_fn=None,
        use_triton_syrk=use_triton_syrk, already_transposed=already_transposed,
        pure_polar=True,
    )
    return Acc


@torch.no_grad()
def extremal_monotone_3band_v2(
    M: torch.Tensor,
    ns_steps: int = 5,
    safety: float = 1.005,
    bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-extra-matmul monotone 3-band filtration [F0=X0=s, F1=X1=p_opt(s), F2=X5=p_opt^5(s)].
    Supports BOTH 2D tensors (m, n) AND batched 3D tensors (B, m, n) for Per-Head / MoE!
    Optimized for zero unnecessary fp32 full-matrix allocations on Ampere/Hopper/Blackwell bf16.
    """
    is_2d = (M.ndim == 2)
    X_in = M.unsqueeze(0) if is_2d else M
    assert X_in.ndim == 3, f"Expected 2D or 3D tensor, got shape {tuple(M.shape)}"

    transposed = X_in.size(1) > X_in.size(2)
    if transposed:
        X_in = X_in.transpose(1, 2)

    B = X_in.size(0)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32

    Xf = X_in.to(compute_dtype)
    frob = torch.linalg.vector_norm(Xf, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    inv_frob = torch.where(nonzero, 1.0 / frob.clamp_min(1e-12), torch.zeros_like(frob))
    Xf = Xf * inv_frob.to(compute_dtype).view(B, 1, 1)

    # Step 1 Gram powers: Af = Xf @ Xf^T, A2f = Af @ Af
    # Fast 2D GEMM path for B==1 (avoids cuBLAS bmm dispatch overhead on A100/H100)
    if B == 1:
        X2 = Xf.squeeze(0)
        Af2 = X2 @ X2.T
        A2f2 = Af2 @ Af2
        s8_val = torch.linalg.vector_norm(A2f2, dtype=torch.float32).pow(0.25).clamp_min(1e-12)
        inv_s8_1 = torch.where(nonzero[0], 1.0 / (safety * s8_val), torch.zeros_like(s8_val)).to(compute_dtype)
        inv2 = inv_s8_1 * inv_s8_1
        inv4 = inv2 * inv2

        X0_2 = X2.mul_(inv_s8_1)
        B0_2 = Af2.mul_(-2.5 * inv2).add_(A2f2.mul_(1.25 * inv4))
        X1_2 = (B0_2 @ X0_2).add_(X0_2, alpha=2.25)

        X_cur = X1_2
        for _ in range(ns_steps - 1):
            Ai = X_cur @ X_cur.T
            Bi = (Ai @ Ai).mul_(1.25).add_(Ai, alpha=-2.5)
            X_cur = (Bi @ X_cur).add_(X_cur, alpha=2.25)

        if transposed:
            X0_2, X1_2, X_cur = X0_2.T, X1_2.T, X_cur.T
        if is_2d:
            return X0_2, X1_2, X_cur
        return X0_2.unsqueeze(0), X1_2.unsqueeze(0), X_cur.unsqueeze(0)

    Af = torch.bmm(Xf, Xf.transpose(1, 2))
    A2f = torch.bmm(Af, Af)

    # Exact Schatten-8 upper bound per batch element (no fp32 matrix copy!)
    s8 = torch.linalg.vector_norm(A2f, dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    inv_s8 = torch.where(nonzero, 1.0 / (safety * s8), torch.zeros_like(s8)).to(compute_dtype).view(B, 1, 1)
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = Xf.mul_(inv_s8)
    B0 = Af.mul_(-2.5 * inv2).add_(A2f.mul_(1.25 * inv4))
    X1 = torch.bmm(B0, X0).add_(X0, alpha=2.25)

    X = X1
    for _ in range(ns_steps - 1):
        Ai = torch.bmm(X, X.transpose(1, 2))
        Bi = torch.bmm(Ai, Ai).mul_(1.25).add_(Ai, alpha=-2.5)
        X = torch.bmm(Bi, X).add_(X, alpha=2.25)

    F0, F1, F2 = X0, X1, X
    if transposed:
        F0 = F0.transpose(1, 2)
        F1 = F1.transpose(1, 2)
        F2 = F2.transpose(1, 2)
    if is_2d:
        return F0.squeeze(0), F1.squeeze(0), F2.squeeze(0)
    return F0, F1, F2


@torch.no_grad()
def extremal_monotone_3band_v1(
    M: torch.Tensor,
    ns_steps: int = 5,
    safety: float = 1.005,
    bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Original WaveMuon v1 filtration [F0=s^5, F1=s, F2=p_opt^5(s)] (kept for v1-vs-v2 comparison)."""
    assert M.ndim == 2
    transposed = M.size(0) > M.size(1)
    X_in = M.T if transposed else M

    frob = X_in.float().norm()
    if frob < 1e-12:
        z = torch.zeros_like(M)
        return z, z, z

    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    Xf = (X_in.float() / frob).to(compute_dtype)
    Af = Xf @ Xf.T
    A2f = Af @ Af

    s8 = A2f.float().norm().pow(0.25).clamp_min(1e-12)
    inv_s8 = (1.0 / (safety * s8)).item()
    inv2 = inv_s8 * inv_s8
    inv4 = inv2 * inv2

    X0 = (Xf * inv_s8).to(compute_dtype)
    A = (Af * inv2).to(compute_dtype)
    A2 = (A2f * inv4).to(compute_dtype)

    AX = A @ X0
    A2X = A2 @ X0

    X = 2.25 * X0 - 2.5 * AX + 1.25 * A2X
    for _ in range(ns_steps - 1):
        Ai = X @ X.T
        Bi = -2.5 * Ai + 1.25 * (Ai @ Ai)
        X = 2.25 * X + Bi @ X

    if transposed:
        return A2X.T, X0.T, X.T
    return A2X, X0, X


# Backward-compatible alias
extremal_monotone_3band = extremal_monotone_3band_v1


@torch.no_grad()
def muon_ns5_kernel(M: torch.Tensor, ns_steps: int = 5, bf16: bool = True) -> torch.Tensor:
    """Standard Muon 5-step quintic Newton-Schulz (Jordan, 2024). Supports 2D & 3D."""
    is_2d = (M.ndim == 2)
    X = M.unsqueeze(0) if is_2d else M
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)
    B = X.size(0)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    X = X.to(compute_dtype)
    frob = torch.linalg.vector_norm(X, dim=(1, 2), dtype=torch.float32).clamp_min(1e-7)
    X.mul_((1.0 / frob).to(compute_dtype).view(B, 1, 1))
    a, b, c = 3.4445, -4.7750, 2.0315
    if B == 1:
        X2 = X.squeeze(0)
        for _ in range(ns_steps):
            A = X2 @ X2.T
            Bm = (A @ A).mul_(c).add_(A, alpha=b)
            X2 = (Bm @ X2).add_(X2, alpha=a)
        if transposed:
            X2 = X2.T
        return X2 if is_2d else X2.unsqueeze(0)
    for _ in range(ns_steps):
        A = torch.bmm(X, X.transpose(1, 2))
        Bm = torch.bmm(A, A).mul_(c).add_(A, alpha=b)
        X = torch.bmm(Bm, X).add_(X, alpha=a)
    if transposed:
        X = X.transpose(1, 2)
    return X.squeeze(0) if is_2d else X


POLAR_EXPRESS_COEFFS = (
    (8.28721201814563,  -23.595886519098837, 17.300387312530933),
    (4.107059111542203,  -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949,  0.5518191394370137),
    (3.3184196573706015, -2.488488024314874,  0.51004894012372),
    (2.300652019954817,  -1.6689039845747493, 0.4188073119525673),
)


@torch.no_grad()
def polar_express_kernel(M: torch.Tensor, bf16: bool = True) -> torch.Tensor:
    """Polar Express 5-step minimax polar iteration (Amsel et al., 2025)."""
    transposed = M.size(0) > M.size(1)
    X = M.T if transposed else M
    frob = X.float().norm().clamp_min(1e-7)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    X = (X.float() / (1.01 * frob)).to(compute_dtype)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


@torch.no_grad()
def pion_highpass_kernel(M: torch.Tensor, bf16: bool = True) -> torch.Tensor:
    """Pion fixed high-pass two-stage Newton-Schulz (Fan et al., arXiv:2605.19282), 2D & batched 3D."""
    is_2d = (M.ndim == 2)
    M3 = M.unsqueeze(0) if is_2d else M
    transposed = M3.size(1) > M3.size(2)
    X_in = M3.transpose(1, 2) if transposed else M3
    frob = torch.linalg.vector_norm(X_in, dim=(1, 2), dtype=torch.float32)
    nonzero = frob > 1e-12
    if not nonzero.any():
        return torch.zeros_like(M)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    Xf = (X_in.float() / frob.clamp_min(1e-12).view(-1, 1, 1)).to(compute_dtype)
    Af = torch.bmm(Xf, Xf.transpose(1, 2))
    s8 = torch.linalg.vector_norm(torch.bmm(Af, Af), dim=(1, 2), dtype=torch.float32).pow(0.25).clamp_min(1e-12)
    X = (Xf.float() / (1.005 * s8.view(-1, 1, 1))).to(compute_dtype)

    A = torch.bmm(X, X.transpose(1, 2))
    X = 1.5 * X - 0.5 * torch.bmm(A, X)
    for _ in range(2):
        A = torch.bmm(X, X.transpose(1, 2))
        X = 2.5 * torch.bmm(A, X) - 1.5 * torch.bmm(torch.bmm(A, A), X)
    for _ in range(2):
        A = torch.bmm(X, X.transpose(1, 2))
        X = 1.5 * X - 0.5 * torch.bmm(A, X)
    if not nonzero.all():
        X = torch.where(nonzero.view(-1, 1, 1), X, torch.zeros_like(X))
    out = X.transpose(1, 2) if transposed else X
    return out.squeeze(0) if is_2d else out


@torch.no_grad()
def bulkboost_kernel(M: torch.Tensor, boost: float = 1.5) -> torch.Tensor:
    """BulkBoost two-band MP-edge spectral reweighting (Chaitanya et al., arXiv:2610.07497)."""
    U, s, Vt = torch.linalg.svd(M.float(), full_matrices=False)
    m, n = M.shape
    gamma = min(m, n) / max(m, n)
    med = torch.median(s)
    edge = (med / (math.sqrt(1.0 + gamma) * 0.95 + 1e-8)) * (1.0 + math.sqrt(gamma))
    w = torch.where(s < edge, torch.full_like(s, boost), torch.ones_like(s))
    w = w * (math.sqrt(s.numel()) / w.norm().clamp_min(1e-12))
    return ((U * w.unsqueeze(0)) @ Vt).to(M.dtype)


@torch.no_grad()
def stm_kernel(
    M: torch.Tensor,
    tau: float = 0.25,
    target: str = "below",
    ns_steps: int = 5,
    bf16: bool = True,
) -> torch.Tensor:
    """Spectrally Targeted Muon (Goyal & Ramkumar, arXiv:2610.10965)."""
    transposed = M.size(0) > M.size(1)
    X_in = M.T if transposed else M
    frob = X_in.float().norm().clamp_min(1e-7)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32

    Xf = (X_in.float() / frob).to(compute_dtype)
    Af = Xf @ Xf.T
    s8 = (Af @ Af).float().norm().pow(0.25).clamp_min(1e-12)
    X0 = (Xf / (1.005 * s8)).to(compute_dtype)
    A = X0 @ X0.T

    t2 = tau * tau
    scale = max(t2, 1.0 - t2, 1e-6)
    eye = torch.eye(A.size(0), device=A.device, dtype=compute_dtype)
    S = (A - t2 * eye) / scale
    for _ in range(4):
        S2 = S @ S
        S = 1.5 * S - 0.5 * (S @ S2)
    P_above = 0.5 * (eye + S)
    P_below = eye - P_above

    P_full = muon_ns5_kernel(X_in, ns_steps=ns_steps, bf16=bf16)
    if target == "below":
        out = P_below @ P_full + P_above @ X0
    else:
        out = P_above @ P_full + P_below @ X0
    return out.T if transposed else out


# =============================================================================
# Helper: View/Unview for Per-Head Attention & Fused 3D MoE Experts
# =============================================================================

def _split_to_batched(T: torch.Tensor, num_heads: int, split_dim: int) -> torch.Tensor:
    """Reshapes 2D matrix into (H, m_h, n_h) or keeps 3D tensor as (B, m, n)."""
    if T.ndim == 3:
        return T
    if num_heads <= 1:
        return T.unsqueeze(0)
    m, n = T.shape
    if split_dim == 0:
        return T.view(num_heads, m // num_heads, n)
    else:
        return T.view(m, num_heads, n // num_heads).transpose(0, 1).contiguous()


def _unsplit_from_batched(T3: torch.Tensor, orig_shape: Tuple[int, ...], num_heads: int, split_dim: int) -> torch.Tensor:
    """Inverse of _split_to_batched."""
    if len(orig_shape) == 3:
        return T3
    if num_heads <= 1:
        return T3.squeeze(0)
    if split_dim == 0:
        return T3.reshape(orig_shape)
    else:
        return T3.transpose(0, 1).contiguous().reshape(orig_shape)


# =============================================================================
# Unified Hybrid Matrix + Aux-AdamW Optimizer (WaveMuon v2 + All Baselines)
# =============================================================================

class HybridSpectralOptimizer(torch.optim.Optimizer):
    """
    Unified optimizer supporting:
      mode="wavemuon_v5_1" : WaveMuon v5.1.0 (3-Step Cubic-Stabilized Nonic Cascade N3 +
                             Exact Gram-Space Accumulation for n/m >= 7/3 + Automatic X-Space
                             Crossover for n/m < 7/3, Unified Octave 4-Band Pyramid [F0, X0, Y1, Y3],
                             Regularized 4x4-Covariance Sign-Safe Nested-Span Gate with Ledoit-Wolf
                             Shrinkage & PSD Congruence Hierarchical EB, Every-Step Block-Folded
                             Sketch, Overshoot Deadzone 0.15, bf16-Scale int8 Momentum (1.016 B/p),
                             and 1-all_reduce Packed Lower-Triangle TP-Gram Mode)
      mode="muon_n3"       : Kernel-matched pure N3 polar factor baseline (`weights=[0, 0, 0, 1]`)
      mode="wavemuon_v5"   : WaveMuon v5 (Zero-Overshoot Tangent-Quintic Cascades
                             `safe_3band` / `dyadic_4band` / `cascade_3band` / `fast_12mm`,
                             2-buffer streaming + zero-lag sketch redistribution boost,
                             F_{t-1}-normalized scale-stationary probe + bounded energy
                             balance, clean pc==2 variance init, two-component paired-cadence
                             sketching, Depth-4 MLP Correlation-Exact EB, sign-safe monotone
                             water-filling envelope, deadzone lag-1 overshoot brake,
                             pre-transposed m<=n momentum, sketch_int8, log2-uint8 aux_mom_int8,
                             optional bulk-gated LM Kronecker-Fisher, GPU-guarded anchor_decay,
                             cautious_rows, and Triton SYRK)
      mode="wavemuon_v4"   : WaveMuon v4.1 (15-matmul cubic-quintic high-pass, divisor-snapped
                             cache-line stratified sketch + opt-in Signed Block-Folded Sketch,
                             Correlation-Exact Hierarchical EB, quarter-power Energy-Balanced
                             Shrinkage + sign-safe anti-inversion floor, High-Pass Warm-Start,
                             Lag-1 Overshoot Brake, Per-Head Trust-Region Cap, Sketch-Based
                             Redistribution Norm, Active 2D Expert Bucketing, Gap-Aware MoE,
                             Blockwise int8 Momentum)
      mode="wavemuon_v3"   : WaveMuon v3 (15-matmul cubic-quintic high-pass F0=2s^3-s^5,
                             adaptive cache-line stratified sketch, detrended variance,
                             thresholded chi^2_1 James-Stein gate, Hierarchical EB pooling,
                             confidence redistribution, VRAM-bounded chunked shape bucketing)
      mode="wavemuon"      : WaveMuon v2 (15-matmul [X0, X1, X5] + contiguous block sketch
                             + detrended variance + confidence redistribution)
      mode="wavemuon_v1"   : WaveMuon v1 baseline (16-matmul [s^5, s, X5], J=4 full NS probe)
      mode="muon"          : Standard Muon (NS5, supports chunked shape bucketing + _foreach)
      mode="polar_express" : Polar Express (5-step minimax)
      mode="pion"          : Pion fixed high-pass NS (arXiv:2605.19282)
      mode="bulkboost"     : BulkBoost two-band MP reweighting (arXiv:2610.07497)
      mode="stm_below"     : Spectrally Targeted Muon below tau (arXiv:2610.10965)
      mode="stm_above"     : Spectrally Targeted Muon above tau (arXiv:2610.10965)
    """

    _FP32_STATE_KEYS = (
        "b_mean", "b_var", "b_var_cross", "b_prev", "b_cov", "g", "r_osc", "s_osc",
        "v_pool", "b_pool_prev", "cov_pool", "v_pool_depth", "b_pool_depth_prev",
        "cov_pool_depth", "vr", "vc", "m_norm_prev", "g_norm_prev",
    )
    _LONG_STATE_KEYS = (
        "probe_count", "var_count", "sleep_streak", "last_active_step_t",
        "pool_pc_t", "expert_class_idx",
    )
    _BOOL_STATE_KEYS = ("prev_computed",)

    def __init__(
        self,
        param_groups: List[dict],
        mode: str = "wavemuon",
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        rms_scale: str = "moonlight",
        # WaveMuon v2/v3/v4/v5 defaults (None resolves cleanly per mode for exact backward compatibility)
        sketch_cols: Optional[int] = None,        # v3/v4/v5 default: 0 (adaptive r(D)); v2 default: 64
        sketch_mode: Optional[str] = None,        # v3/v4/v5: "stratified"; v2: "block" (also "block_fold")
        detrend: bool = True,                     # von Neumann first-difference variance
        redist_max: float = 1.25,                 # exact dyadic 5/4 cap, active ONLY when g_max > 0.5
        ema_decay: float = 0.95,
        c0: float = 1.0,
        gate_tau: Optional[float] = None,         # v3/v4/v5 default: 1.0 (chi^2_1 noise-floor); v2 default: 0.0
        hierarchical_eb: Optional[bool] = None,   # v3/v4/v5 default: True; v2 default: False
        bucket_max_mb: Optional[float] = None,    # v3/v4/v5 default: 256.0 MB; v2/muon default: 0.0 (opt-in)
        # WaveMuon v4 / v4.1 estimator, stability & systems upgrades (all False/0.0 on v2/v3 by default)
        corr_exact_eb: Optional[bool] = None,     # v4/v5: True — direct pooled variance + exact correlated tau^2
        energy_balance: Optional[bool] = None,    # v4.1/v5: True — bounded c_{0,k} = c0 * clip((E_k/E_mean)^eb_power, lo, hi)
        eb_power: float = 0.25,                   # v4.1/v5 default: 0.25
        eb_bounds: Tuple[float, float] = (0.85, 1.35),  # v4.1/v5 default: (0.85, 1.35)
        anti_inv_floor: Optional[float] = None,   # v4.1 default: 0.0 (sign-safe opt-in > 0; applied strictly when bm > 0)
        overshoot_brake: Optional[bool] = None,   # v4/v5: True — lag-1 negative-autocorrelation brake
        hp_warm_start: Optional[bool] = None,     # v4/v5: True — conservative Step-1/2 warm-start + immediate neg damping
        ph_rms_cap: Optional[bool] = None,        # v4/v5: True — warm-started stacked per-head spectral trust-region cap
        sketch_redist_norm: Optional[bool] = None,# v4/v5: True — redistribution norm from L2-hot sketches
        bucket_2d_experts: Optional[bool] = None, # v4/v5: True — cross-layer shape bucketing for awake 2D MoE experts
        gap_aware_moe: Optional[bool] = None,     # v4/v5: True — down-weight stale-sketch MoE probes by visit gap
        compile_epilogue: bool = False,           # v4.1 opt-in @torch.compile fused 3-band telescoping kernel on CUDA
        # WaveMuon v5 upgrades (all safely off/legacy on v1-v4)
        cascade_mode: str = "safe_3band",         # v5: "safe_3band" (default), "dyadic_4band", "cascade_3band", "fast_12mm"
        ns_safety: Optional[float] = None,        # v5 default: 1.015 (v2-v4: 1.005)
        scale_norm_probe: Optional[bool] = None,  # v5: True — F_{t-1}-measurable min(m_norm_bc, g_norm_prev) normalization
        clean_var_init: Optional[bool] = None,    # v5: True — seed bv directly at pc==2 (no 0.25*b1^2 harmonic poisoning)
        paired_sketch: Optional[bool] = None,     # v5: True — 2-step paired-cadence cyclic sketching + two-component variance
        depth_eb_group: Optional[int] = None,     # v5: 4 — cross-layer depth-4 Correlation-Exact EB for dense MLPs (B==1)
        wf_envelope: Optional[float] = None,      # v5: 0.40 — coarse-to-fine sign-safe monotone water-filling envelope
        overshoot_deadzone: Optional[float] = None,  # v5: 0.15 — deadzone rho1 < -0.15 before braking (v4: 0.0)
        kronecker_fisher: bool = False,           # v5 opt-in: mean-floored LM Kronecker-Fisher dual geometry
        kronecker_beta2: float = 0.95,
        kronecker_lm: float = 1.0,
        kronecker_gate_by_bulk: bool = True,      # scales KF exponent by g_bulk so sparse SFT (g_bulk->0) keeps p=1.0!
        cautious_rows: bool = False,              # v5 opt-in: soft row-wise cautious alignment mask
        cautious_tau: float = 0.15,
        cautious_floor: float = 0.25,
        anchor_decay: float = 0.0,                # v5 opt-in: pretrained anchor pull lr * anchor_decay * (W_anchor - W)
        anchor_params: Optional[Dict[int, torch.Tensor]] = None,
        anchor_int8: bool = False,                # snapshot initial W to blockwise int8 on GPU if anchor_params is None
        anchor_every: int = 1,                    # stride for anchor pull (scales alpha by anchor_every)
        anchor_allow_offload: bool = False,       # guard against silent 13.8 GB/step CPU->GPU PCIe streaming
        sketch_int8: Optional[bool] = None,       # v5: True on is_expert groups (2x MoE sketch VRAM savings); opt-in on v4
        aux_mom_int8: Optional[bool] = None,      # v5: True when mom_int8=True (int8 exp_avg + log2-uint8 exp_avg_sq)
        aux_int8_min_numel: int = 1_000_000,      # threshold for 2D embedding/lm_head aux_mom_int8
        pre_transpose_mom: Optional[bool] = None, # v5/v5.1: True — store tall 2D (m > n) momentum pre-transposed as (n, m)
        use_triton_syrk: Optional[bool] = None,   # v5.1/muon_n3 default: True on CUDA; v5 opt-in: lower-tri Triton SYRK
        use_triton_quant: Optional[bool] = None,  # v5.1/muon_n3 default: True on CUDA; fused single-pass int8/log2-uint8 kernels
        fast_alt_steps: bool = False,             # v5 opt-in: alternate full cascade with fast_12mm on even steps
        # WaveMuon v5.1.0 upgrades (all safely off/legacy on v1-v5.0.0)
        nested_span: Optional[bool] = None,       # v5.1: True — 4x4-Cov sign-safe nested-span gate (Lean Family W)
        span_tau_step: float = 1.0,               # v5.1: Bonferroni tau_{k,j} = gate_tau + span_tau_step * (j - k)
        cov_shrink: Optional[bool] = None,        # v5.1: True — Ledoit-Wolf shrinkage lam = min(1, 4/max(pc, 1))
        mom_scale_bf16: Optional[bool] = None,    # v5.1: True — bf16 block scales (1.016 B/param, 1e-30 floor)
        dist_mode: str = "none",                  # v5.1: "none" or "tp_gram" (1-all_reduce packed lower-tri Gram)
        n3_step0_precision: str = "dual_fp16",    # v5.1: "dual_fp16" or "fp32" for Gram-N3 Step 0
        bf16: bool = True,
        mom_bf16: bool = False,                   # optional bf16 momentum buffer for 7B+ models
        mom_offload: bool = False,                # optional CPU-offloaded momentum buffer (bit-identical math)
        mom_int8: bool = False,                   # v4/v5/v5.1 native blockwise int8 momentum (~3.9x VRAM reduction, block=128)
        dist_group=None,                          # optional torch.distributed ProcessGroup for small fs/Gram all_reduce
        # MoE Per-Expert Auto-Sleep controls (only active on groups with is_expert=True)
        sleep_thresh: float = 0.03,
        sleep_patience: int = 3,
        sleep_probe_every: int = 4,
        # Legacy v1 & baseline params
        probe_every: int = 4,
        bulk_boost: float = 1.5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            use_matrix=True,
            num_heads=1,
            split_dim=0,
            pool_groups=1,
            is_expert=False,
        )
        super().__init__(param_groups, defaults)
        self.mode = mode
        self.rms_scale = rms_scale
        is_v5_1 = (mode == "wavemuon_v5_1")
        is_v5 = (mode == "wavemuon_v5")
        is_v5_plus = mode in ("wavemuon_v5", "wavemuon_v5_1")
        is_v4_plus = mode in ("wavemuon_v4", "wavemuon_v5", "wavemuon_v5_1")
        is_v3_plus = mode in ("wavemuon_v3", "wavemuon_v4", "wavemuon_v5", "wavemuon_v5_1")
        self.cascade_mode = str(cascade_mode)
        if is_v5:
            _v5_cascade_spec(self.cascade_mode)  # validate early
        self.num_bands = 4 if (is_v5_1 or (is_v5 and self.cascade_mode == "dyadic_4band")) else 3
        self.ns_safety = (1.015 if (is_v5_plus or mode == "muon_n3") else 1.005) if ns_safety is None else float(ns_safety)

        self.sketch_cols = (0 if is_v3_plus else 64) if sketch_cols is None else int(sketch_cols)
        default_sm = "block_fold" if is_v5_1 else ("stratified" if is_v3_plus else "block")
        self.sketch_mode = default_sm if sketch_mode is None else sketch_mode
        self.detrend = detrend
        self.redist_max = redist_max
        self.ema_decay = ema_decay
        self.c0 = c0
        self.gate_tau = (1.0 if is_v3_plus else 0.0) if gate_tau is None else float(gate_tau)
        self.hierarchical_eb = is_v3_plus if hierarchical_eb is None else bool(hierarchical_eb)
        self.bucket_max_mb = (256.0 if is_v3_plus else 0.0) if bucket_max_mb is None else float(bucket_max_mb)

        # v4 / v4.1 / v5 / v5.1 flags (strictly off by default on v2/v3 so legacy modes are bit-identical)
        self.corr_exact_eb = is_v4_plus if corr_exact_eb is None else bool(corr_exact_eb)
        self.energy_balance = (mode in ("wavemuon_v4", "wavemuon_v5")) if energy_balance is None else bool(energy_balance)
        self.eb_power = float(eb_power)
        self.eb_bounds = (float(eb_bounds[0]), float(eb_bounds[1]))
        self.anti_inv_floor = 0.0 if anti_inv_floor is None else float(anti_inv_floor)
        self.overshoot_brake = is_v4_plus if overshoot_brake is None else bool(overshoot_brake)
        self.hp_warm_start = is_v4_plus if hp_warm_start is None else bool(hp_warm_start)
        self.ph_rms_cap = is_v4_plus if ph_rms_cap is None else bool(ph_rms_cap)
        self.sketch_redist_norm = is_v4_plus if sketch_redist_norm is None else bool(sketch_redist_norm)
        self.bucket_2d_experts = is_v4_plus if bucket_2d_experts is None else bool(bucket_2d_experts)
        self.gap_aware_moe = is_v4_plus if gap_aware_moe is None else bool(gap_aware_moe)
        self.compile_epilogue = bool(compile_epilogue)
        self._compiled_epilogue = None

        # v5 / v5.1 flags (all safely off/legacy on v1-v4; v5.0.0 stays bit-identical)
        self.scale_norm_probe = is_v5_plus if scale_norm_probe is None else bool(scale_norm_probe)
        self.clean_var_init = is_v5_plus if clean_var_init is None else bool(clean_var_init)
        if paired_sketch is None:
            self.paired_sketch = (self.sketch_mode == "stratified") if is_v5_1 else is_v5
        else:
            self.paired_sketch = bool(paired_sketch)
        self.depth_eb_group = (4 if is_v5_plus else 1) if depth_eb_group is None else int(depth_eb_group)
        self.wf_envelope = (0.40 if is_v5 else 0.0) if wf_envelope is None else float(wf_envelope)
        self.overshoot_deadzone = 0.0 if overshoot_deadzone is None else float(overshoot_deadzone)
        self.nested_span = is_v5_1 if nested_span is None else bool(nested_span)
        self.span_tau_step = float(span_tau_step)
        self.cov_shrink = is_v5_1 if cov_shrink is None else bool(cov_shrink)
        self.mom_scale_bf16 = is_v5_1 if mom_scale_bf16 is None else bool(mom_scale_bf16)
        self.dist_mode = str(dist_mode)
        self.n3_step0_precision = str(n3_step0_precision)
        self.kronecker_fisher = bool(kronecker_fisher)
        self.kronecker_beta2 = float(kronecker_beta2)
        self.kronecker_lm = float(kronecker_lm)
        self.kronecker_gate_by_bulk = bool(kronecker_gate_by_bulk)
        self.cautious_rows = bool(cautious_rows)
        self.cautious_tau = float(cautious_tau)
        self.cautious_floor = float(cautious_floor)
        self.anchor_decay = float(anchor_decay)
        self._anchor_params: Dict[int, torch.Tensor] = dict(anchor_params) if anchor_params is not None else {}
        self.anchor_int8 = bool(anchor_int8)
        self.anchor_every = max(1, int(anchor_every))
        self.anchor_allow_offload = bool(anchor_allow_offload)
        self._anchor_offload_warned = False
        self.sketch_int8 = sketch_int8  # None -> True for is_expert in v5/v5.1, False otherwise
        self.aux_mom_int8 = (bool(mom_int8) if is_v5_plus else False) if aux_mom_int8 is None else bool(aux_mom_int8)
        self.aux_int8_min_numel = int(aux_int8_min_numel)
        self.pre_transpose_mom = is_v5_plus if pre_transpose_mom is None else bool(pre_transpose_mom)
        is_n3_mode = mode in ("wavemuon_v5_1", "muon_n3")
        self.use_triton_syrk = (is_n3_mode if use_triton_syrk is None else bool(use_triton_syrk)) and TRITON_AVAILABLE
        self.use_triton_quant = (is_n3_mode if use_triton_quant is None else bool(use_triton_quant)) and TRITON_QUANT_AVAILABLE
        self.fast_alt_steps = bool(fast_alt_steps)

        self.bf16 = bf16
        self.mom_bf16 = mom_bf16
        self.mom_offload = mom_offload
        self.mom_int8 = mom_int8
        self.dist_group = dist_group
        self.sleep_thresh = sleep_thresh
        self.sleep_patience = sleep_patience
        self.sleep_probe_every = sleep_probe_every
        self.probe_every = probe_every
        self.bulk_boost = bulk_boost
        self._global_step = 0

        # Precomputed disjoint cache-line stratified tables, zero-copy bucket state & warm PH power vectors
        self._strat_tables: Dict[Tuple[int, int, torch.device], Tuple[Optional[List[torch.Tensor]], int]] = {}
        self._strat_gather_tables: Dict[Tuple[int, int, torch.device], Optional[Tuple[torch.Tensor, Optional[torch.Tensor], int]]] = {}
        self._ph_u_cache: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
        self._ph_u_state: Dict[object, torch.Tensor] = {}
        self._bucket_states: Dict[Tuple, dict] = {}
        self._step2_pos_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}
        self._paired_sketch_cache: Dict[Tuple, Tuple[int, Tuple]] = {}
        self._span_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # MoE telemetry counters (3D GPU counters flushed lazily on get_gate_summary for Zero-Sync)
        self.moe_stats = {
            "total_expert_steps": 0,
            "zero_grad_skips": 0,
            "sleep_skips": 0,
        }
        self._moe_gpu_zero_skips: List[torch.Tensor] = []
        self._moe_gpu_sleep_skips: List[torch.Tensor] = []

    def load_state_dict(self, state_dict: dict):
        """
        Fix P0.3: PyTorch's Optimizer.load_state_dict() recursively casts float tensors
        inside `state[p]` to `p.dtype` (truncating float32 stats, moments, and int8/log-uint8
        scales down to bfloat16 BEFORE returning!). We capture the exact untruncated tensors
        from `state_dict["state"]` before `super().load_state_dict()`, then restore them
        bit-for-bit onto `p.device` without losing mantissa precision.
        """
        raw_state = state_dict.get("state", {})
        id_map = {
            old_id: p
            for old_g, new_g in zip(state_dict.get("param_groups", []), self.param_groups)
            for old_id, p in zip(old_g.get("params", []), new_g.get("params", []))
        }

        def _restore_obj(obj, dev: torch.device, keep_cpu: bool = False):
            if isinstance(obj, torch.Tensor):
                target_dev = torch.device("cpu") if (keep_cpu and obj.device.type == "cpu") else dev
                return obj.detach().to(device=target_dev, dtype=obj.dtype).clone()
            if isinstance(obj, dict):
                return {k: _restore_obj(v, dev, keep_cpu=keep_cpu) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_restore_obj(v, dev, keep_cpu=keep_cpu) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_restore_obj(v, dev, keep_cpu=keep_cpu) for v in obj)
            return obj

        super().load_state_dict(state_dict)

        for old_id, p in id_map.items():
            if old_id not in raw_state or p not in self.state:
                continue
            orig_st = raw_state[old_id]
            st = self.state[p]
            dev = p.device
            for k in self._FP32_STATE_KEYS:
                if k in orig_st and isinstance(orig_st[k], torch.Tensor):
                    st[k] = orig_st[k].detach().to(device=dev, dtype=torch.float32).clone()
            for k in self._LONG_STATE_KEYS:
                if k in orig_st and isinstance(orig_st[k], torch.Tensor):
                    st[k] = orig_st[k].detach().to(device=dev, dtype=torch.long).clone()
            for k in self._BOOL_STATE_KEYS:
                if k in orig_st and isinstance(orig_st[k], torch.Tensor):
                    st[k] = orig_st[k].detach().to(device=dev, dtype=torch.bool).clone()
            for dk in ("M", "exp_avg", "exp_avg_sq", "Y_prev", "anchor_q"):
                if dk in orig_st:
                    keep_cpu = (dk == "M" and self.mom_offload)
                    st[dk] = _restore_obj(orig_st[dk], dev, keep_cpu=keep_cpu)
        self._bucket_states.clear()
        self._ph_u_state.clear()

    def _scale_factor(self, m: int, n: int) -> float:
        if self.rms_scale == "moonlight":
            return 0.2 * math.sqrt(max(m, n))
        elif self.rms_scale == "aspect":
            return math.sqrt(max(1.0, m / n))
        return 1.0

    def _flush_moe_gpu_stats(self):
        if self._moe_gpu_zero_skips:
            self.moe_stats["zero_grad_skips"] += int(torch.stack(self._moe_gpu_zero_skips).sum().item())
            self._moe_gpu_zero_skips.clear()
        if self._moe_gpu_sleep_skips:
            self.moe_stats["sleep_skips"] += int(torch.stack(self._moe_gpu_sleep_skips).sum().item())
            self._moe_gpu_sleep_skips.clear()

    def get_gate_summary(self) -> Dict[str, object]:
        """Returns learned (g_spike, g_mid, g_bulk) summary across all matrices/heads + MoE stats."""
        self._flush_moe_gpu_stats()
        gs = []
        for group in self.param_groups:
            if not group.get("use_matrix", True):
                continue
            for p in group["params"]:
                st = self.state.get(p, {})
                if "g" in st:
                    g_val = st["g"]
                    if isinstance(g_val, torch.Tensor):
                        gs.append(g_val.float().cpu())
                    else:
                        gs.append(torch.tensor([g_val], dtype=torch.float32))
        if not gs:
            ones = [1.0] * self.num_bands
            out: Dict[str, object] = {"mean": ones, "min": list(ones), "max": list(ones)}
        else:
            t = torch.cat(gs, dim=0)  # (N_total_units, B_w)
            out = {
                "mean": t.mean(dim=0).tolist(),
                "min": t.min(dim=0).values.tolist(),
                "max": t.max(dim=0).values.tolist(),
                "num_units": int(t.size(0)),
            }
        tot = self.moe_stats["total_expert_steps"]
        if tot > 0:
            out["moe_zero_grad_skip_rate"] = self.moe_stats["zero_grad_skips"] / tot
            out["moe_sleep_skip_rate"] = self.moe_stats["sleep_skips"] / tot
            out["moe_total_skip_rate"] = (self.moe_stats["zero_grad_skips"] + self.moe_stats["sleep_skips"]) / tot
        return out

    @staticmethod
    def _choose_stratified_K(sketch_dim: int, r: int) -> Tuple[int, int, int]:
        """
        Chooses `(tile_w, n_tiles, K)` for disjoint cache-line stratified sketching.
        Snaps `K` to the closest exact divisor of `n_tiles` within `[0.75*K, 1.35*K]`
        whenever `sketch_dim % tile_w == 0`, enabling zero-copy strided `"view"` on
        standard Transformer widths (1536, 4096, 8960, 11008) with zero bias.
        """
        tile_w = 16 if sketch_dim >= 64 else 1
        n_tiles = (sketch_dim + tile_w - 1) // tile_w
        K = max(1, min(n_tiles, sketch_dim // r))
        if K <= 1:
            return tile_w, n_tiles, 1
        if (sketch_dim % tile_w == 0) and (n_tiles % K != 0):
            k_lo = max(2, int(math.floor(0.75 * K)))
            k_hi = min(n_tiles, int(math.ceil(1.35 * K)))
            best_k = K
            best_dist = 10**9
            for cand in range(k_lo, k_hi + 1):
                if n_tiles % cand == 0:
                    dist = abs(cand - K)
                    if dist < best_dist:
                        best_dist = dist
                        best_k = cand
            K = best_k
        return tile_w, n_tiles, K

    def _get_stratified_table(
        self,
        sketch_dim: int,
        r: int,
        device: torch.device,
    ) -> Tuple[Optional[List], int]:
        """
        Builds and caches an exact disjoint cache-line stratified partition of {0, ..., sketch_dim-1}
        into K residue classes of contiguous 16-element tiles spread uniformly across the full axis.
        Uses a fast zero-copy strided-view descriptor ("view", n_super, K, tile_w, b) whenever
        K * tile_w divides sketch_dim (all standard Transformer dims via divisor snapping), falling
        back to exact LongTensor index classes for arbitrary non-divisible/prime dimensions.
        """
        tkey = (sketch_dim, r, device)
        if tkey in self._strat_tables:
            return self._strat_tables[tkey]
        if r >= sketch_dim:
            res = (None, 1)
            self._strat_tables[tkey] = res
            return res
        tile_w, n_tiles, K = self._choose_stratified_K(sketch_dim, r)
        if K <= 1:
            res = (None, 1)
            self._strat_tables[tkey] = res
            return res
        if sketch_dim % (K * tile_w) == 0:
            n_super = sketch_dim // (K * tile_w)
            table = [("view", n_super, K, tile_w, b) for b in range(K)]
        else:
            table = []
            for b in range(K):
                cols: List[int] = []
                for t in range(b, n_tiles, K):
                    c0 = t * tile_w
                    c1 = min(c0 + tile_w, sketch_dim)
                    cols.extend(range(c0, c1))
                table.append(("idx", b, torch.tensor(cols, dtype=torch.long, device=device)))
        res = (table, K)
        self._strat_tables[tkey] = res
        return res

    @staticmethod
    def _strat_class_id(sketch_obj) -> int:
        if isinstance(sketch_obj, tuple):
            if sketch_obj[0] == "view":
                return int(sketch_obj[4])
            if sketch_obj[0] == "idx":
                return int(sketch_obj[1])
        return 0

    def _get_stratified_gather_table(
        self,
        sketch_dim: int,
        r: int,
        device: torch.device,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], int]]:
        """
        Builds a GPU-resident `(K, r_max)` column-index table (and optional mask for
        prime non-divisible `sketch_dim`) enabling Zero-Sync vectorized `torch.gather`
        probing across heterogeneous per-expert residue classes in 3D MoE (`1/K` HBM reads!).
        """
        tkey = (sketch_dim, r, device)
        if tkey in self._strat_gather_tables:
            return self._strat_gather_tables[tkey]
        if r >= sketch_dim:
            self._strat_gather_tables[tkey] = None
            return None
        tile_w, n_tiles, K = self._choose_stratified_K(sketch_dim, r)
        if K <= 1:
            self._strat_gather_tables[tkey] = None
            return None
        rows = []
        lengths = []
        for b in range(K):
            cols: List[int] = []
            for t in range(b, n_tiles, K):
                c0 = t * tile_w
                c1 = min(c0 + tile_w, sketch_dim)
                cols.extend(range(c0, c1))
            rows.append(cols)
            lengths.append(len(cols))
        r_max = max(lengths)
        uniform = all(ln == r_max for ln in lengths)
        if uniform:
            idx_tbl = torch.tensor(rows, dtype=torch.long, device=device)  # (K, r_max)
            res = (idx_tbl, None, K)
        else:
            pad_rows = [c + [0] * (r_max - len(c)) for c in rows]
            mask_rows = [[1.0] * len(c) + [0.0] * (r_max - len(c)) for c in rows]
            idx_tbl = torch.tensor(pad_rows, dtype=torch.long, device=device)
            mask_tbl = torch.tensor(mask_rows, dtype=torch.float32, device=device)
            res = (idx_tbl, mask_tbl, K)
        self._strat_gather_tables[tkey] = res
        return res

    @torch.no_grad()
    def _stratified_gather_apply(
        self,
        T3: torch.Tensor,
        sketch_axis: int,
        class_ids: torch.Tensor,
        idx_tbl: torch.Tensor,
        mask_tbl: Optional[torch.Tensor],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Zero-Sync vectorized stratified gather for batched 3D tensors where each unit `b`
        has its own residue class `class_ids[b] in {0..K-1}`. Reads only `1/K` of `T3`!
        """
        B_t, m_t, n_t = T3.shape
        cols = idx_tbl[class_ids]  # (B_t, r_max)
        r_max = cols.size(1)
        if sketch_axis == 2:
            idx_exp = cols.unsqueeze(1).expand(B_t, m_t, r_max)
            out = torch.gather(T3, 2, idx_exp).to(out_dtype)
            if mask_tbl is not None:
                out.mul_(mask_tbl[class_ids].to(out_dtype).unsqueeze(1))
            return out
        else:
            idx_exp = cols.unsqueeze(2).expand(B_t, r_max, n_t)
            out = torch.gather(T3, 1, idx_exp).to(out_dtype)
            if mask_tbl is not None:
                out.mul_(mask_tbl[class_ids].to(out_dtype).unsqueeze(2))
            return out

    def _use_sketch_int8(self, is_expert: bool) -> bool:
        if self.sketch_int8 is not None:
            return bool(self.sketch_int8)
        return (self.mode in ("wavemuon_v5", "wavemuon_v5_1")) and bool(is_expert)

    @staticmethod
    @torch.no_grad()
    def _pack_sketch_cache(Y: torch.Tensor, use_int8: bool):
        """
        Fix P0.5: Optional per-(band, unit) symmetric int8 sketch compression (2x VRAM cut
        for sparse MoE Y_prev caches). Returns raw tensor when `use_int8=False`.
        """
        if not use_int8:
            return Y
        # Y shape: (B_w, B, ms, ns)
        scale = Y.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min_(1e-12).div_(127.0)
        q = torch.round(Y.float() / scale).clamp_(-127.0, 127.0).to(torch.int8)
        return {"int8": True, "q": q, "scale": scale}

    @staticmethod
    @torch.no_grad()
    def _unpack_sketch_cache(Y_cached, out_dtype: torch.dtype) -> torch.Tensor:
        if isinstance(Y_cached, dict) and Y_cached.get("int8", False):
            return Y_cached["q"].to(out_dtype) * Y_cached["scale"].to(out_dtype)
        return Y_cached

    @staticmethod
    @torch.no_grad()
    def _unpack_sketch_batch(Y_list: list, out_dtype: torch.dtype) -> Optional[torch.Tensor]:
        """
        Vectorized batched unpack for a list of cached `Y_prev` entries (either raw tensors
        or `sketch_int8` dicts). Replaces `O(P)` per-expert eager pack/unpack kernels with
        a single `torch.cat` + `mul_`. Returns `None` if shapes differ across entries.
        """
        if not Y_list:
            return None
        first = Y_list[0]
        if isinstance(first, dict) and first.get("int8", False):
            shp0 = (first["q"].size(0), first["q"].size(2), first["q"].size(3))
            if not all(
                isinstance(y, dict) and y.get("int8", False)
                and (y["q"].size(0), y["q"].size(2), y["q"].size(3)) == shp0
                for y in Y_list[1:]
            ):
                return None
            q_cat = torch.cat([y["q"] for y in Y_list], dim=1)
            s_cat = torch.cat([y["scale"] for y in Y_list], dim=1)
            return q_cat.to(out_dtype).mul_(s_cat.to(out_dtype))
        if isinstance(first, torch.Tensor):
            shp0 = (first.size(0), first.size(2), first.size(3))
            if not all(
                isinstance(y, torch.Tensor) and (y.size(0), y.size(2), y.size(3)) == shp0
                for y in Y_list[1:]
            ):
                return None
            Y_cat = torch.cat(Y_list, dim=1)
            return Y_cat if Y_cat.dtype == out_dtype else Y_cat.to(out_dtype)
        return None

    def _make_sketch_index_or_matrix(
        self,
        sketch_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        cache: dict,
        is_expert: bool = False,
    ):
        """
        Shares one lightweight sketch per dimension per step across all layers.
        In WaveMuon v5 (`paired_sketch=True`), holds stratified/block_fold sketches constant
        across 2-step pairs `(1,2), (3,4), ...` using cyclic round-robin over stratified
        classes so consecutive even/odd probes measure the exact same column subset.
        In WaveMuon v5.1.0 (`block_fold`), caps MoE expert sketch width at `r <= 64` (2x VRAM cut).
        """
        r_cap = 64 if (self.mode == "wavemuon_v5_1" and is_expert and self.sketch_cols <= 0 and self.sketch_mode == "block_fold") else 0
        key = (self.sketch_mode, self.sketch_cols, r_cap, sketch_dim, device, dtype)
        if key in cache:
            return cache[key]
        if self.paired_sketch and self.sketch_mode in ("stratified", "block_fold") and self._global_step >= 1:
            pair_id = (self._global_step - 1) // 2
            cached_p = self._paired_sketch_cache.get(key)
            if cached_p is not None and cached_p[0] == pair_id:
                cache[key] = cached_p[1]
                return cached_p[1]
        r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
        if r_cap > 0:
            r_req = min(r_req, r_cap)
        r = min(r_req, sketch_dim)
        if self.sketch_mode == "block_fold":
            if r >= sketch_dim:
                cache[key] = (None, 1.0)
            else:
                K = (sketch_dim + r - 1) // r
                pad = K * r - sketch_dim
                signs_list = [1.0 if random.getrandbits(1) else -1.0 for _ in range(K)]
                signs = torch.tensor(signs_list, device=device, dtype=dtype)
                cache[key] = (("fold", K, r, pad, signs), 1.0)
        elif self.sketch_mode == "stratified":
            table, K = self._get_stratified_table(sketch_dim, r, device)
            if table is None:
                cache[key] = (None, 1.0)
            else:
                if self.paired_sketch and self._global_step >= 1:
                    pair_id = (self._global_step - 1) // 2
                    b_idx = pair_id % K
                else:
                    b_idx = random.randrange(K)
                cache[key] = (table[b_idx], float(K))
        elif self.sketch_mode == "block":
            # O(1)-view stratified disjoint contiguous block slice (ZERO CPU-GPU sync!)
            if r >= sketch_dim:
                cache[key] = (None, 1.0)
            else:
                n_blocks = max(1, sketch_dim // r)
                b_idx = random.randrange(n_blocks)
                start = b_idx * r
                end = sketch_dim if (b_idx == n_blocks - 1 and sketch_dim % r != 0) else (start + r)
                cache[key] = ((start, end), float(n_blocks))
        elif self.sketch_mode == "col":
            if r >= sketch_dim:
                idx = None
            else:
                idx = torch.randperm(sketch_dim, device=device)[:r]
            cache[key] = (idx, float(sketch_dim) / float(r))
        else:
            inv_sr = 1.0 / math.sqrt(float(r))
            S = torch.randint(0, 2, (sketch_dim, r), device=device, dtype=torch.int8)
            S = S.to(dtype).mul_(2.0).sub_(1.0).mul_(inv_sr)
            cache[key] = (S, 1.0)
        if self.paired_sketch and self.sketch_mode in ("stratified", "block_fold") and self._global_step >= 1:
            pair_id = (self._global_step - 1) // 2
            self._paired_sketch_cache[key] = (pair_id, cache[key])
        return cache[key]

    @torch.no_grad()
    def _block_fold_apply(
        self,
        T3: torch.Tensor,
        sketch_axis: int,
        signs: torch.Tensor,
        K: int,
        r: int,
        pad: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Signed Block-Folded Sketch projection (Lean 4 Theorem P):
          Y_sigma(T) = sum_{j=0}^{K-1} sigma_j * T_j.
        Supports both shared 1D signs (K,) and per-unit 2D signs (B, K) in ONE matmul!
        """
        B_t, m_t, n_t = T3.shape
        T_c = T3.to(out_dtype)
        s_c = signs.to(out_dtype)
        if sketch_axis == 2:
            if pad > 0:
                T_c = F_nn.pad(T_c, (0, pad))
            T_tiles = T_c.reshape(B_t, m_t, K, r)
            s_v = s_c.view(1, 1, 1, K) if s_c.ndim == 1 else s_c.view(B_t, 1, 1, K)
            return torch.matmul(s_v, T_tiles).squeeze(2)
        else:
            if pad > 0:
                T_c = F_nn.pad(T_c, (0, 0, 0, pad))
            T_tiles = T_c.reshape(B_t, K, r * n_t)
            s_v = s_c.view(1, 1, K) if s_c.ndim == 1 else s_c.view(B_t, 1, K)
            return torch.matmul(s_v, T_tiles).reshape(B_t, r, n_t)

    @torch.no_grad()
    def _sketch_project(self, T3: torch.Tensor, sketch_axis: int, sketch_obj, out_dtype: torch.dtype) -> torch.Tensor:
        """
        Projects batched 3D tensor T3 (B, m, n) along `sketch_axis` (1 or 2) into low-dim sketch.
        """
        if self.sketch_mode == "block_fold":
            if sketch_obj is None:
                return T3.to(out_dtype)
            _, K_f, r_f, pad_f, signs = sketch_obj
            return self._block_fold_apply(T3, sketch_axis, signs, K_f, r_f, pad_f, out_dtype)
        elif self.sketch_mode == "stratified":
            if sketch_obj is None:
                return T3.to(out_dtype)
            if isinstance(sketch_obj, tuple) and sketch_obj[0] == "view":
                _, n_super, K_s, tile_w, b_idx = sketch_obj
                B_t, m_t, n_t = T3.shape
                if sketch_axis == 2:
                    return T3.reshape(B_t, m_t, n_super, K_s, tile_w)[:, :, :, b_idx, :].reshape(B_t, m_t, n_super * tile_w).to(out_dtype)
                else:
                    return T3.reshape(B_t, n_super, K_s, tile_w, n_t)[:, :, b_idx, :, :].reshape(B_t, n_super * tile_w, n_t).to(out_dtype)
            if isinstance(sketch_obj, tuple) and sketch_obj[0] == "idx":
                return T3.index_select(sketch_axis, sketch_obj[2]).to(out_dtype)
            return T3.index_select(sketch_axis, sketch_obj).to(out_dtype)
        elif self.sketch_mode == "block":
            if sketch_obj is None:
                return T3.to(out_dtype)
            start, end = sketch_obj
            if sketch_axis == 2:
                return T3[:, :, start:end].to(out_dtype)
            else:
                return T3[:, start:end, :].to(out_dtype)
        elif self.sketch_mode == "col":
            idx = sketch_obj
            if idx is None:
                return T3.to(out_dtype)
            return T3.index_select(sketch_axis, idx).to(out_dtype)
        else:
            S = sketch_obj
            T_c = T3.to(S.dtype)
            if sketch_axis == 2:
                return torch.matmul(T_c, S).to(out_dtype)
            else:
                return torch.matmul(S.T, T_c).to(out_dtype)

    @torch.no_grad()
    def _band_energies_from_Y(self, Y_prev: torch.Tensor) -> torch.Tensor:
        """
        Computes scale-free sketched squared Frobenius energies E_k = ||D_{Y,k}||_F^2 (B, B_w)
        directly from L2-hot cached sketches Y_prev (B_w, B, ms, ns) with zero extra HBM reads.
        """
        Bw = Y_prev.size(0)
        Es = [(Y_prev[0] * Y_prev[0]).sum(dim=(1, 2), dtype=torch.float32)]
        for k in range(1, Bw):
            Dk = Y_prev[k] - Y_prev[k - 1]
            Es.append((Dk * Dk).sum(dim=(1, 2), dtype=torch.float32))
        band_E = torch.stack(Es, dim=1)
        if self.dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(band_E, op=torch.distributed.ReduceOp.SUM, group=self.dist_group)
        return band_E

    @torch.no_grad()
    def _maybe_all_reduce_fs(self, fs: torch.Tensor) -> torch.Tensor:
        if self.dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(fs, op=torch.distributed.ReduceOp.SUM, group=self.dist_group)
        return fs

    def _exact_ema_n_eff_scalar(self, pc: int, d_base: float) -> float:
        """
        Exact closed-form finite-horizon EMA effective sample size `n_eff(pc) = 1 / w_2(pc)`
        for `d_t = min(d_ema, 1 - 1/t)`:
          - `pc <= k0 = ceil(1 / (1 - d_ema))` -> exact `float(pc)`
          - `pc > k0` -> `1 / (d^{2(pc-k0)} / k0 + ((1-d)/(1+d)) * (1 - d^{2(pc-k0)}))`
        Eliminates the +13.5% asymptotic `n_eff` overstatement around `pc = 30..50` with
        zero extra state! Legacy v1-v5.0.0 modes retain `min(pc, (1+d)/(1-d))`.
        """
        one_m_d = max(1.0 - d_base, 1e-6)
        if self.mode != "wavemuon_v5_1":
            return min(float(pc), (1.0 + d_base) / one_m_d)
        d_cap = self.ema_decay
        k0 = max(1, int(math.ceil(1.0 / max(1.0 - d_cap, 1e-6))))
        if pc <= k0:
            return float(pc)
        r = d_cap ** (2 * (pc - k0))
        w2_inf = (1.0 - d_cap) / (1.0 + d_cap)
        w2 = r / float(k0) + w2_inf * (1.0 - r)
        return 1.0 / max(w2, 1e-12)

    def _exact_ema_n_eff_tensor(self, pc_t: torch.Tensor, d_base: torch.Tensor) -> torch.Tensor:
        """Vectorized tensor counterpart of `_exact_ema_n_eff_scalar`."""
        one_m_d = (1.0 - d_base).clamp_min(1e-6)
        if self.mode != "wavemuon_v5_1":
            return torch.minimum(pc_t.clamp_min(1.0), (1.0 + d_base) / one_m_d)
        d_cap = self.ema_decay
        k0 = float(max(1, int(math.ceil(1.0 / max(1.0 - d_cap, 1e-6)))))
        pc_f = pc_t.float().clamp_min(1.0)
        extra = (pc_f - k0).clamp_min(0.0)
        r = torch.pow(torch.full_like(extra, d_cap), 2.0 * extra)
        w2_inf = (1.0 - d_cap) / (1.0 + d_cap)
        w2 = r / k0 + w2_inf * (1.0 - r)
        return torch.where(pc_f <= k0, pc_f, 1.0 / w2.clamp_min(1e-12))

    @torch.no_grad()
    def _maybe_all_reduce_norm(self, norms: torch.Tensor) -> torch.Tensor:
        if (
            self.dist_mode == "tp_gram"
            and self.dist_group is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            sq = norms.square()
            torch.distributed.all_reduce(sq, op=torch.distributed.ReduceOp.SUM, group=self.dist_group)
            return sq.clamp_min(0.0).sqrt()
        return norms

    @staticmethod
    @torch.no_grad()
    def _clamp_cov_pool_psd(cov_pool_raw: torch.Tensor, target_diag: torch.Tensor) -> torch.Tensor:
        """
        Rescales symmetric PSD covariance `cov_pool_raw` `(..., Bw, Bw)` via exact diagonal
        congruence `D * cov_pool_raw * D` so its diagonal equals `target_diag` `(..., Bw)`
        identically while strictly preserving symmetry and positive semi-definiteness.
        """
        cov_sym = 0.5 * (cov_pool_raw + cov_pool_raw.transpose(-1, -2))
        diag_cur = cov_sym.diagonal(dim1=-2, dim2=-1)
        pos = diag_cur > 1e-24
        scale = torch.where(
            pos,
            (target_diag / diag_cur.clamp_min(1e-30)).clamp_min(0.0).sqrt(),
            torch.zeros_like(diag_cur),
        )
        out = cov_sym * (scale.unsqueeze(-1) * scale.unsqueeze(-2))
        fallback_diag = torch.where(pos, torch.zeros_like(target_diag), target_diag)
        return out + torch.diag_embed(fallback_diag)

    @staticmethod
    @torch.no_grad()
    def _add_cov_diag_floor(cov: torch.Tensor, floor: float = 1e-24) -> torch.Tensor:
        """Adds minimal non-negative diagonal bump to guarantee diag >= floor while staying PSD."""
        diag_cur = cov.diagonal(dim1=-2, dim2=-1)
        bump = (floor - diag_cur).clamp_min(0.0)
        return cov + torch.diag_embed(bump)

    def _get_nested_span_tensors(
        self, Bw: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Precomputes right-extending contiguous span indicator matrices for exact Lean 4
        `nestedSpanGate`:
          - `E`: `(S, Bw)` float32, row `s=(k, j)` has 1s on `k..j`
          - `start_mask`: `(S, Bw)` float32, row `s=(k, j)` has 1 ONLY at column `k`
          - `tau_s`: `(S,)` float32, `gate_tau + span_tau_step * (j - k)`
          - `span_lens`: `(S,)` float32, `float(j - k + 1)`
        """
        key = (Bw, device, self.gate_tau, self.span_tau_step)
        cached = self._span_cache.get(key)
        if cached is not None:
            return cached
        E_rows, S_rows, taus, lens = [], [], [], []
        for k in range(Bw):
            for j in range(k, Bw):
                row_e = [1.0 if (k <= i <= j) else 0.0 for i in range(Bw)]
                row_s = [1.0 if (i == k) else 0.0 for i in range(Bw)]
                E_rows.append(row_e)
                S_rows.append(row_s)
                taus.append(self.gate_tau + self.span_tau_step * float(j - k))
                lens.append(float(j - k + 1))
        res = (
            torch.tensor(E_rows, dtype=torch.float32, device=device),
            torch.tensor(S_rows, dtype=torch.float32, device=device),
            torch.tensor(taus, dtype=torch.float32, device=device),
            torch.tensor(lens, dtype=torch.float32, device=device),
        )
        self._span_cache[key] = res
        return res

    @torch.no_grad()
    def _compute_nested_span_gates(
        self,
        bm_eff: torch.Tensor,
        cov_eff: torch.Tensor,
        pc_val,
        brake: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        WaveMuon v5.1.0 Regularized 4x4-Covariance Sign-Safe Nested-Span Gate (Lean Family W):
          1. Ledoit-Wolf diagonal shrinkage (`cov_shrink=True`, Lean `cov_diag_shrink_psd_4`):
             `Sigma_reg = (1 - lam) * Sigma_eff + lam * diag(Sigma_eff)`, `lam = min(1, 4/max(pc, 1))`
          2. Exact right-extending contiguous-positive spans `[k..j]` (`k <= j < Bw`):
             `mu_{k..j} = sum_{i=k}^j bm_i`, `var_{k..j} = e_{k..j}^T Sigma_reg e_{k..j}`
             `g_{k..j} = (z^2_{k..j} - tau_{k,j})_+ / ((z^2_{k..j} - tau_{k,j})_+ + c0)`
             admissible iff `bm_i > 0` for EVERY `i in k..j` (zero uphill step, zero bulk piggybacking!).
          3. `g_k = max_{j >= k, admissible [k..j]} g_{k..j}`, then optional lag-1 overshoot brake.
        Supports both `(B, Bw)` and bucketed `(P, B, Bw)` shapes identically.
        """
        Bw = bm_eff.size(-1)
        dev = bm_eff.device
        cov_sym = 0.5 * (cov_eff + cov_eff.transpose(-1, -2))
        diag_v = cov_sym.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24)
        if self.cov_shrink:
            cov_diag = torch.diag_embed(diag_v)
            if isinstance(pc_val, torch.Tensor):
                lam = (4.0 / pc_val.float().clamp_min(1.0)).clamp_max(1.0)
            else:
                lam = min(1.0, 4.0 / max(float(pc_val), 1.0))
            cov_reg = cov_sym * (1.0 - lam) + cov_diag * lam
        else:
            cov_reg = self._add_cov_diag_floor(cov_sym, 1e-24)

        E, start_mask, tau_s, span_lens = self._get_nested_span_tensors(Bw, dev)
        Et = E.T  # (Bw, S)
        mu_span = torch.matmul(bm_eff, Et)                                      # (..., S)
        var_span = (torch.matmul(cov_reg, Et) * Et).sum(dim=-2).clamp_min(1e-24)  # (..., S)
        z2_s = (mu_span * mu_span) / var_span
        z2_pos = (z2_s - tau_s).clamp_min_(0.0)
        g_span = z2_pos / (z2_pos + self.c0)

        pos_f = (bm_eff > 0.0).to(torch.float32)
        valid = torch.matmul(pos_f, Et) >= (span_lens - 0.5)
        g_span = torch.where(valid, g_span, torch.zeros_like(g_span))

        g_new = (g_span.unsqueeze(-1) * start_mask).amax(dim=-2)  # (..., Bw)
        if brake is not None:
            g_new = g_new * brake
        return g_new

    @torch.no_grad()
    def _apply_hierarchical_eb_cov(
        self,
        bm: torch.Tensor,
        se2: torch.Tensor,
        cov_se: torch.Tensor,
        pool_groups: int = 1,
        warm_mask: Optional[torch.Tensor] = None,
        se2_pool_obs: Optional[torch.Tensor] = None,
        cov_pool_obs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        PSD Diagonal-Congruence Hierarchical EB in Bw x Bw Covariance Space (Lean `eb_cov_congruence_psd`):
        matches `_apply_hierarchical_eb` identically on `(bm_eff, se2_eff)` while propagating
        exact symmetric PSD pooled covariance `cov_eff`.
        """
        B, Bw = bm.shape
        if not self.hierarchical_eb or B < 2:
            return bm, se2, cov_se

        if warm_mask is None:
            pg = max(1, int(pool_groups))
            if B % pg != 0 or (B // pg) < 2:
                pg = 1
            G = B // pg
            if G < 2:
                return bm, se2, cov_se
            bm_g = bm.view(pg, G, Bw)
            se2_g = se2.view(pg, G, Bw)
            cov_g = cov_se.view(pg, G, Bw, Bw)
            mu_pool = bm_g.mean(dim=1, keepdim=True)
            se2_mean = se2_g.mean(dim=1, keepdim=True)
            if self.corr_exact_eb and se2_pool_obs is not None:
                se2_pool = torch.maximum(se2_mean / float(G), torch.minimum(se2_pool_obs, se2_mean))
                noise_between = (float(G) / float(G - 1)) * (se2_mean - se2_pool).clamp_min_(0.0)
                if cov_pool_obs is not None:
                    cov_pool_c = self._clamp_cov_pool_psd(cov_pool_obs, se2_pool)
                else:
                    cov_pool_c = self._clamp_cov_pool_psd(cov_g.mean(dim=1, keepdim=True), se2_pool)
            else:
                se2_pool = se2_mean / float(G)
                noise_between = se2_mean
                cov_pool_c = cov_g.mean(dim=1, keepdim=True) / float(G)
            v_between = bm_g.var(dim=1, unbiased=True, keepdim=True)
            tau2_sig = (v_between - noise_between).clamp_min_(0.0)
            theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
            one_m_t = 1.0 - theta
            bm_eff = theta * bm_g + one_m_t * mu_pool
            se2_eff = (theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool
            tt = theta.unsqueeze(-1) * theta.unsqueeze(-2)
            oo = one_m_t.unsqueeze(-1) * one_m_t.unsqueeze(-2)
            cov_eff = tt * cov_g + oo * cov_pool_c
            return bm_eff.view(B, Bw), se2_eff.view(B, Bw), cov_eff.view(B, Bw, Bw)

        # Zero-Sync sparse 3D MoE hierarchical pooling across warm experts (probe_count >= 2)
        wm_f = warm_mask.unsqueeze(1).to(torch.float32)  # (B, 1)
        n_warm_t = wm_f.sum()
        has_prior = n_warm_t >= 2.0
        n_safe = n_warm_t.clamp_min(1.0)
        nm1_safe = (n_warm_t - 1.0).clamp_min(1.0)
        mu_pool = (bm * wm_f).sum(dim=0, keepdim=True) / n_safe
        se2_mean = (se2 * wm_f).sum(dim=0, keepdim=True) / n_safe
        v_between = (((bm - mu_pool) ** 2) * wm_f).sum(dim=0, keepdim=True) / nm1_safe
        cov_mean = (cov_se * wm_f.unsqueeze(-1)).sum(dim=0, keepdim=True) / n_safe
        if self.corr_exact_eb and se2_pool_obs is not None:
            se2_pool = torch.maximum(se2_mean / n_safe, torch.minimum(se2_pool_obs, se2_mean))
            noise_between = (n_safe / nm1_safe) * (se2_mean - se2_pool).clamp_min_(0.0)
            if cov_pool_obs is not None:
                cov_pool_c = self._clamp_cov_pool_psd(cov_pool_obs, se2_pool)
            else:
                cov_pool_c = self._clamp_cov_pool_psd(cov_mean, se2_pool)
        else:
            se2_pool = se2_mean / n_safe
            noise_between = se2_mean
            cov_pool_c = cov_mean / n_safe
        tau2_sig = (v_between - noise_between).clamp_min_(0.0)
        theta = tau2_sig / (tau2_sig + se2).clamp_min(1e-24)
        one_m_t = 1.0 - theta
        bm_warm_eff = theta * bm + one_m_t * mu_pool
        se2_warm_eff = (theta * theta) * se2 + (one_m_t * one_m_t) * se2_pool
        tt = theta.unsqueeze(-1) * theta.unsqueeze(-2)
        oo = one_m_t.unsqueeze(-1) * one_m_t.unsqueeze(-2)
        cov_warm_eff = tt * cov_se + oo * cov_pool_c
        wm = warm_mask.unsqueeze(1)
        wm3 = wm.unsqueeze(-1)
        bm_eb = torch.where(wm, bm_warm_eff, mu_pool.expand_as(bm))
        se2_eb = torch.where(wm, se2_warm_eff, se2_pool.expand_as(se2))
        cov_eb = torch.where(wm3, cov_warm_eff, cov_pool_c.expand_as(cov_se))
        return (
            torch.where(has_prior, bm_eb, bm),
            torch.where(has_prior, se2_eb, se2),
            torch.where(has_prior, cov_eb, cov_se),
        )

    @torch.no_grad()
    def _apply_hierarchical_eb(
        self,
        bm: torch.Tensor,
        se2: torch.Tensor,
        pool_groups: int = 1,
        warm_mask: Optional[torch.Tensor] = None,
        se2_pool_obs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Unified Hierarchical Empirical-Bayes Unit Pooling (Lean 4 Theorems L & M):
          - For Per-Head Attention (`warm_mask is None`): pools within each subgroup
            (e.g., Q, K, V separated when `pool_groups=3`).
          - For Sparse MoE Experts (`warm_mask` = experts with probe_count >= 2):
            Zero-Sync tensor implementation shrinking warm experts toward the active
            layer-expert prior and warm-starting cold experts (`~warm_mask`).
          - In v4 (`corr_exact_eb=True`), uses directly observed pooled variance
            `se2_pool_obs` clamped to `[se2_mean / G, se2_mean]` and exact correlated
            noise subtraction `(G / (G - 1)) * (se2_mean - se2_pool)` (Theorem M).
        """
        B = bm.size(0)
        if not self.hierarchical_eb or B < 2:
            return bm, se2

        if warm_mask is None:
            pg = max(1, int(pool_groups))
            if B % pg != 0 or (B // pg) < 2:
                pg = 1
            G = B // pg
            if G < 2:
                return bm, se2
            Bw = bm.size(-1)
            bm_g = bm.view(pg, G, Bw)
            se2_g = se2.view(pg, G, Bw)
            mu_pool = bm_g.mean(dim=1, keepdim=True)
            se2_mean = se2_g.mean(dim=1, keepdim=True)
            if self.corr_exact_eb and se2_pool_obs is not None:
                se2_pool = torch.maximum(se2_mean / float(G), torch.minimum(se2_pool_obs, se2_mean))
                noise_between = (float(G) / float(G - 1)) * (se2_mean - se2_pool).clamp_min_(0.0)
            else:
                se2_pool = se2_mean / float(G)
                noise_between = se2_mean
            v_between = bm_g.var(dim=1, unbiased=True, keepdim=True)
            tau2_sig = (v_between - noise_between).clamp_min_(0.0)
            theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
            one_m_t = 1.0 - theta
            bm_eff = theta * bm_g + one_m_t * mu_pool
            se2_eff = (theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool
            return bm_eff.view(B, Bw), se2_eff.view(B, Bw)

        # Zero-Sync sparse MoE hierarchical pooling across warm experts (probe_count >= 2)
        wm_f = warm_mask.unsqueeze(1).to(torch.float32)  # (B, 1)
        n_warm_t = wm_f.sum()                            # 0D GPU scalar (zero sync!)
        has_prior = n_warm_t >= 2.0
        n_safe = n_warm_t.clamp_min(1.0)
        nm1_safe = (n_warm_t - 1.0).clamp_min(1.0)
        mu_pool = (bm * wm_f).sum(dim=0, keepdim=True) / n_safe          # (1, 3)
        se2_mean = (se2 * wm_f).sum(dim=0, keepdim=True) / n_safe        # (1, 3)
        v_between = (((bm - mu_pool) ** 2) * wm_f).sum(dim=0, keepdim=True) / nm1_safe  # (1, 3)
        if self.corr_exact_eb and se2_pool_obs is not None:
            se2_pool = torch.maximum(se2_mean / n_safe, torch.minimum(se2_pool_obs, se2_mean))
            noise_between = (n_safe / nm1_safe) * (se2_mean - se2_pool).clamp_min_(0.0)
        else:
            se2_pool = se2_mean / n_safe
            noise_between = se2_mean
        tau2_sig = (v_between - noise_between).clamp_min_(0.0)           # (1, 3)
        theta = tau2_sig / (tau2_sig + se2).clamp_min(1e-24)             # (B, 3)
        one_m_t = 1.0 - theta
        bm_warm_eff = theta * bm + one_m_t * mu_pool
        se2_warm_eff = (theta * theta) * se2 + (one_m_t * one_m_t) * se2_pool
        wm = warm_mask.unsqueeze(1)
        bm_eb = torch.where(wm, bm_warm_eff, mu_pool.expand_as(bm))
        se2_eb = torch.where(wm, se2_warm_eff, se2_pool.expand_as(se2))
        return torch.where(has_prior, bm_eb, bm), torch.where(has_prior, se2_eb, se2)

    @torch.no_grad()
    def _compute_gates_from_stats(
        self,
        bm_eff: torch.Tensor,
        se2_eff: torch.Tensor,
        band_E: Optional[torch.Tensor] = None,
        brake: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes positive-part James-Stein / Wiener spectral gates (Lean 4 Theorems F, K, N, O):
          - Quarter-Power Energy-Balanced Shrinkage (v4.1):
              c_{0,k} = c0 * clip((E_k / E_mean)^eb_power, eb_lo, eb_hi)
          - Positive-part chi^2_1 gate:
              g_k = 1_{bm_eff > 0} * (z^2 - gate_tau)_+ / ((z^2 - gate_tau)_+ + c_{0,k})
          - Sign-Respecting Anti-Inversion Spike Floor (v4.1):
              g_k <- max(g_k, anti_inv_floor * g_2) ONLY where bm_eff_k > 0 (never steps uphill!)
          - Lag-1 Overshoot Brake (v4):
              g_k <- g_k * (1 + min(0, rho_{1,k}))
        Supports both (B, 3) and bucketed (P, B, 3) shapes identically.
        """
        z2 = (bm_eff * bm_eff) / se2_eff.clamp_min(1e-24)
        if self.gate_tau > 0.0:
            z2 = (z2 - self.gate_tau).clamp_min_(0.0)
        if self.energy_balance and band_E is not None:
            E_mean = band_E.mean(dim=-1, keepdim=True).clamp_min_(1e-18)
            ratio = (band_E / E_mean).clamp_min_(1e-12)
            if self.eb_power == 0.25:
                scale_e = ratio.sqrt_().sqrt_()
            elif self.eb_power == 0.5:
                scale_e = ratio.sqrt_()
            else:
                scale_e = ratio.pow_(self.eb_power)
            c0_eff = self.c0 * scale_e.clamp_(self.eb_bounds[0], self.eb_bounds[1])
            g_new = z2 / (z2 + c0_eff)
        else:
            g_new = z2 / (z2 + self.c0)
        g_new.masked_fill_(bm_eff <= 0.0, 0.0)
        Bw = g_new.size(-1)
        if self.wf_envelope > 0.0:
            # WaveMuon v5 coarse-to-fine sign-safe monotone water-filling envelope (Lean Thm T):
            # prevents spike hollowing when bulk is open while strictly preserving bm<=0 => g=0
            # and bulk=0 => floor=0.
            for k in range(Bw - 2, -1, -1):
                fl = self.wf_envelope * g_new[..., k + 1]
                g_new[..., k] = torch.where(
                    bm_eff[..., k] > 0.0,
                    torch.maximum(g_new[..., k], fl),
                    torch.zeros_like(g_new[..., k]),
                )
        elif self.anti_inv_floor > 0.0:
            fl = self.anti_inv_floor * g_new[..., Bw - 1]
            for k in range(Bw - 1):
                g_new[..., k] = torch.where(
                    bm_eff[..., k] > 0.0,
                    torch.maximum(g_new[..., k], fl),
                    g_new[..., k],
                )
        if brake is not None:
            g_new.mul_(brake)
        return g_new

    def _get_step2_pos(self, device: torch.device) -> torch.Tensor:
        Bw = self.num_bands
        key = (device, Bw)
        t = self._step2_pos_cache.get(key)
        if t is None:
            if self.mode in ("wavemuon_v5", "wavemuon_v5_1"):
                vals = [1.0, 0.80, 0.60, 0.45] if Bw == 4 else [1.0, 0.70, 0.50]
            else:
                vals = [1.0, 0.65, 0.45]
            t = torch.tensor(vals, dtype=torch.float32, device=device)
            self._step2_pos_cache[key] = t
        return t

    @staticmethod
    def _depth_group_slices(P: int, G_d: int) -> List[Tuple[int, int]]:
        """Partitions `P >= 2` stacked layers into contiguous depth neighborhoods of size ~G_d (>=2)."""
        if G_d < 2 or P < 2:
            return []
        if P <= G_d:
            return [(0, P)]
        slices: List[Tuple[int, int]] = []
        s = 0
        while s < P:
            rem = P - s
            if rem <= G_d:
                slices.append((s, P))
                break
            if rem == G_d + 1:
                slices.append((s, P))
                break
            slices.append((s, s + G_d))
            s += G_d
        return slices

    @torch.no_grad()
    def _get_or_bind_bucket_state(
        self,
        chunk: List[Tuple[torch.Tensor, torch.Tensor]],
        states: List[dict],
        B: int,
        pool_groups: int,
    ) -> dict:
        """
        Zero-copy contiguous `(P, B, B_w)` bucket state cache for static dense/per-head chunks.
        Binds `states[i][field] = B_field[i]` as a zero-copy view so one vectorized GPU pass
        updates all `P` layers simultaneously while keeping `self.state[p]` 100% live and
        `state_dict()` compatible (rebuilds automatically if `data_ptr` changes).
        """
        bkey = tuple(id(p) for p, _ in chunk)
        rec = self._bucket_states.get(bkey)
        if rec is not None and rec["g_ptr0"] == states[0]["g"].data_ptr():
            return rec
        B_bm = torch.stack([s["b_mean"] for s in states], dim=0).contiguous()
        B_bv = torch.stack([s["b_var"] for s in states], dim=0).contiguous()
        B_bp = torch.stack([s["b_prev"] for s in states], dim=0).contiguous()
        B_g = torch.stack([s["g"] for s in states], dim=0).contiguous()
        rec = {
            "b_mean": B_bm,
            "b_var": B_bv,
            "b_prev": B_bp,
            "g": B_g,
            "Y_prev_cat": None,
        }
        has_bvc = self.paired_sketch and ("b_var_cross" in states[0])
        if has_bvc:
            B_bvc = torch.stack([s["b_var_cross"] for s in states], dim=0).contiguous()
            rec["b_var_cross"] = B_bvc
        has_osc = self.overshoot_brake and ("r_osc" in states[0])
        if has_osc:
            B_ro = torch.stack([s["r_osc"] for s in states], dim=0).contiguous()
            B_so = torch.stack([s["s_osc"] for s in states], dim=0).contiguous()
            rec["r_osc"] = B_ro
            rec["s_osc"] = B_so
        has_vp = self.corr_exact_eb and ("v_pool" in states[0])
        if has_vp:
            B_vp = torch.stack([s["v_pool"] for s in states], dim=0).contiguous()
            B_bpp = torch.stack([s["b_pool_prev"] for s in states], dim=0).contiguous()
            rec["v_pool"] = B_vp
            rec["b_pool_prev"] = B_bpp
        has_cov = self.nested_span and ("b_cov" in states[0])
        if has_cov:
            B_bcov = torch.stack([s["b_cov"] for s in states], dim=0).contiguous()
            rec["b_cov"] = B_bcov
        has_cp = has_cov and has_vp and ("cov_pool" in states[0])
        if has_cp:
            B_cp = torch.stack([s["cov_pool"] for s in states], dim=0).contiguous()
            rec["cov_pool"] = B_cp
        # WaveMuon v5/v5.1 Depth-4 MLP Correlation-Exact EB state (for B == 1 stacked layers)
        P = len(states)
        if self.hierarchical_eb and B == 1 and self.depth_eb_group >= 2 and P >= 2:
            dslices = self._depth_group_slices(P, self.depth_eb_group)
            rec["depth_slices"] = dslices
            if self.corr_exact_eb:
                dev = B_bm.device
                Bw = B_bm.size(-1)
                rec["v_pool_depth"] = torch.full((len(dslices), Bw), 1e-12, dtype=torch.float32, device=dev)
                rec["b_pool_depth_prev"] = torch.zeros((len(dslices), Bw), dtype=torch.float32, device=dev)
                if has_cov:
                    eye_d = torch.eye(Bw, dtype=torch.float32, device=dev)
                    rec["cov_pool_depth"] = eye_d.unsqueeze(0).expand(len(dslices), Bw, Bw).clone().mul_(1e-12)
        for i, s in enumerate(states):
            s["b_mean"] = B_bm[i]
            s["b_var"] = B_bv[i]
            s["b_prev"] = B_bp[i]
            s["g"] = B_g[i]
            if has_bvc:
                s["b_var_cross"] = rec["b_var_cross"][i]
            if has_osc:
                s["r_osc"] = rec["r_osc"][i]
                s["s_osc"] = rec["s_osc"][i]
            if has_vp:
                s["v_pool"] = rec["v_pool"][i]
                s["b_pool_prev"] = rec["b_pool_prev"][i]
            if has_cov:
                s["b_cov"] = rec["b_cov"][i]
            if has_cp:
                s["cov_pool"] = rec["cov_pool"][i]
        rec["g_ptr0"] = states[0]["g"].data_ptr()
        self._bucket_states[bkey] = rec
        return rec

    @torch.no_grad()
    def _update_v2_gates_bucketed(
        self,
        rec: dict,
        states: List[dict],
        b_cat: torch.Tensor,
        pool_groups: int = 1,
        band_E_cat: Optional[torch.Tensor] = None,
        matched_pair: bool = True,
    ) -> bool:
        """
        Vectorized `(P, B, B_w)` gate update across all `P` layers in a shape bucket in ONE
        pass (eliminating `~45 * P` per-layer eager CUDA launches). Supports WaveMuon v5
        clean `pc == 2` variance seeding, two-component paired-cadence variance, Depth-4
        MLP Correlation-Exact EB (`B == 1`), and deadzone lag-1 overshoot braking.
        """
        pc0 = states[0]["probe_count_int"]
        for s in states[1:]:
            if s["probe_count_int"] != pc0:
                return False
        pc = pc0 + 1
        for s in states:
            s["probe_count_int"] = pc

        P, B, Bw = rec["g"].shape
        b_t = b_cat.view(P, B, Bw)
        band_E = band_E_cat.view(P, B, Bw) if band_E_cat is not None else None
        bm = rec["b_mean"]
        bv = rec["b_var"]
        bp = rec["b_prev"]
        has_cov = self.nested_span and ("b_cov" in rec)

        if pc == 1:
            bm.copy_(b_t)
            if not self.clean_var_init:
                bv.copy_(b_t).mul_(b_t).mul_(0.25).clamp_min_(1e-18)
            else:
                bv.fill_(1e-18)
                if "b_var_cross" in rec:
                    rec["b_var_cross"].fill_(0.0)
            if has_cov:
                rec["b_cov"].zero_()
                rec["b_cov"].diagonal(dim1=-2, dim2=-1).copy_(bv)
            bp.copy_(b_t)
            if "v_pool" in rec:
                pg = rec["v_pool"].size(1)
                b_pool_t = b_t.view(P, pg, B // pg, Bw).mean(dim=2)
                rec["b_pool_prev"].copy_(b_pool_t)
                if not self.clean_var_init:
                    rec["v_pool"].copy_(b_pool_t).mul_(b_pool_t).mul_(0.25).clamp_min_(1e-18)
                else:
                    rec["v_pool"].fill_(1e-18)
                if has_cov and ("cov_pool" in rec):
                    rec["cov_pool"].zero_()
                    rec["cov_pool"].diagonal(dim1=-2, dim2=-1).copy_(rec["v_pool"])
            if "v_pool_depth" in rec:
                dslices = rec["depth_slices"]
                b_flat = b_t.squeeze(1)  # (P, Bw)
                for gi, (s0, s1) in enumerate(dslices):
                    bp_d = b_flat[s0:s1].mean(dim=0)
                    rec["b_pool_depth_prev"][gi].copy_(bp_d)
                    if not self.clean_var_init:
                        rec["v_pool_depth"][gi].copy_(bp_d).mul_(bp_d).mul_(0.25).clamp_min_(1e-18)
                    else:
                        rec["v_pool_depth"][gi].fill_(1e-18)
                    if has_cov and ("cov_pool_depth" in rec):
                        rec["cov_pool_depth"][gi].zero_()
                        rec["cov_pool_depth"][gi].diagonal(dim1=-2, dim2=-1).copy_(rec["v_pool_depth"][gi])
            if self.hp_warm_start:
                g_s2 = self._get_step2_pos(b_t.device).view(1, 1, Bw).expand(P, B, Bw)
                rec["g"].copy_(torch.where(b_t > 0.0, g_s2, torch.zeros_like(rec["g"])))
            return True

        d = min(self.ema_decay, 1.0 - 1.0 / pc)
        one_m_d = 1.0 - d
        bm.mul_(d).add_(b_t, alpha=one_m_d)

        if self.paired_sketch and ("b_var_cross" in rec):
            diff = b_t - bp
            var_obs = (0.5 * diff * diff) if self.detrend else ((b_t - bm) ** 2)
            cov_obs = ((0.5 if self.detrend else 1.0) * (diff.unsqueeze(-1) * diff.unsqueeze(-2))) if has_cov else None
            if matched_pair or (pc == 2):
                vc = states[0].get("var_count_int", 0) + 1
                for s in states:
                    s["var_count_int"] = vc
                if vc == 1 and self.clean_var_init:
                    bv.copy_(var_obs).clamp_min_(1e-18)
                    if has_cov:
                        rec["b_cov"].copy_(cov_obs)
                else:
                    d_v = min(self.ema_decay, 1.0 - 1.0 / max(vc, 2))
                    bv.mul_(d_v).add_(var_obs, alpha=1.0 - d_v)
                    if has_cov:
                        rec["b_cov"].mul_(d_v).add_(cov_obs, alpha=1.0 - d_v)
            else:
                cc = states[0].get("cross_count_int", 0) + 1
                for s in states:
                    s["cross_count_int"] = cc
                bvc = rec["b_var_cross"]
                if cc == 1:
                    bvc.copy_(var_obs)
                else:
                    d_c = min(self.ema_decay, 1.0 - 1.0 / max(cc, 2))
                    bvc.mul_(d_c).add_(var_obs, alpha=1.0 - d_c)
        else:
            if self.detrend:
                diff = b_t - bp
                if pc == 2 and self.clean_var_init:
                    bv.copy_(diff).mul_(diff).mul_(0.5).clamp_min_(1e-18)
                    if has_cov:
                        rec["b_cov"].copy_(diff.unsqueeze(-1) * diff.unsqueeze(-2)).mul_(0.5)
                else:
                    bv.mul_(d).addcmul_(diff, diff, value=0.5 * one_m_d)
                    if has_cov:
                        rec["b_cov"].mul_(d).add_(diff.unsqueeze(-1) * diff.unsqueeze(-2), alpha=0.5 * one_m_d)
            else:
                diff = b_t - bm
                if pc == 2 and self.clean_var_init:
                    bv.copy_(diff).mul_(diff).clamp_min_(1e-18)
                    if has_cov:
                        rec["b_cov"].copy_(diff.unsqueeze(-1) * diff.unsqueeze(-2))
                else:
                    bv.mul_(d).addcmul_(diff, diff, value=one_m_d)
                    if has_cov:
                        rec["b_cov"].mul_(d).add_(diff.unsqueeze(-1) * diff.unsqueeze(-2), alpha=one_m_d)

        brake = None
        if "r_osc" in rec:
            r_osc = rec["r_osc"]
            s_osc = rec["s_osc"]
            if (not self.paired_sketch) or matched_pair or (pc == 2):
                r_osc.mul_(d).addcmul_(b_t, bp, value=one_m_d)
                s_osc.mul_(d).add_(0.5 * (b_t * b_t + bp * bp), alpha=one_m_d)
            if self.overshoot_deadzone > 0.0:
                if pc >= 4:
                    rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
                    dz = self.overshoot_deadzone
                    brake = 1.0 + (rho1 + dz).clamp_max(0.0) / max(1.0 - dz, 1e-6)
            else:
                rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
                brake = 1.0 + rho1.clamp_max(0.0)

        bp.copy_(b_t)

        n_eff = self._exact_ema_n_eff_scalar(pc, d)
        se2 = bv.clamp_min(1e-24).div(n_eff)
        cov_se = self._add_cov_diag_floor(rec["b_cov"].div(n_eff), 1e-24 / n_eff) if has_cov else None
        if self.paired_sketch and ("b_var_cross" in rec) and states[0].get("cross_count_int", 0) >= 1:
            v_sp_mult = 1.5 if self.mode == "wavemuon_v5_1" else 1.0
            v_sp = (rec["b_var_cross"] - v_sp_mult * bv).clamp_min(0.0)
            se2 = se2 + v_sp.div(n_eff)
            if cov_se is not None:
                cov_se = cov_se + torch.diag_embed(v_sp.div(n_eff))

        bm_eff, se2_eff = bm, se2
        cov_eff = cov_se
        if self.hierarchical_eb and B >= 2:
            pg = max(1, int(pool_groups))
            if B % pg != 0 or (B // pg) < 2:
                pg = 1
            G = B // pg
            if G >= 2:
                bm_g = bm.view(P, pg, G, Bw)
                se2_g = se2.view(P, pg, G, Bw)
                cov_g = cov_se.view(P, pg, G, Bw, Bw) if cov_se is not None else None
                mu_pool = bm_g.mean(dim=2, keepdim=True)
                se2_mean = se2_g.mean(dim=2, keepdim=True)
                cov_pool_c = None
                if self.corr_exact_eb and "v_pool" in rec:
                    b_pool_t = b_t.view(P, pg, G, Bw).mean(dim=2)
                    diff_p = b_pool_t - rec["b_pool_prev"]
                    if (not self.paired_sketch) or matched_pair or (pc == 2):
                        if pc == 2 and self.clean_var_init:
                            rec["v_pool"].copy_(diff_p).mul_(diff_p).mul_(0.5).clamp_min_(1e-18)
                            if has_cov and ("cov_pool" in rec):
                                rec["cov_pool"].copy_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2)).mul_(0.5)
                        else:
                            rec["v_pool"].mul_(d).addcmul_(diff_p, diff_p, value=0.5 * one_m_d)
                            if has_cov and ("cov_pool" in rec):
                                rec["cov_pool"].mul_(d).add_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2), alpha=0.5 * one_m_d)
                    rec["b_pool_prev"].copy_(b_pool_t)
                    se2_pool_obs = rec["v_pool"].clamp_min(1e-24).div(n_eff).unsqueeze(2)
                    se2_pool = torch.maximum(se2_mean / float(G), torch.minimum(se2_pool_obs, se2_mean))
                    noise_between = (float(G) / float(G - 1)) * (se2_mean - se2_pool).clamp_min_(0.0)
                    if cov_g is not None:
                        if "cov_pool" in rec:
                            cov_pool_c = self._clamp_cov_pool_psd(rec["cov_pool"].div(n_eff).unsqueeze(2), se2_pool)
                        else:
                            cov_pool_c = self._clamp_cov_pool_psd(cov_g.mean(dim=2, keepdim=True), se2_pool)
                else:
                    se2_pool = se2_mean / float(G)
                    noise_between = se2_mean
                    if cov_g is not None:
                        cov_pool_c = cov_g.mean(dim=2, keepdim=True) / float(G)
                v_between = bm_g.var(dim=2, unbiased=True, keepdim=True)
                tau2_sig = (v_between - noise_between).clamp_min_(0.0)
                theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
                one_m_t = 1.0 - theta
                bm_eff = (theta * bm_g + one_m_t * mu_pool).view(P, B, Bw)
                se2_eff = ((theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool).view(P, B, Bw)
                if cov_g is not None:
                    tt = theta.unsqueeze(-1) * theta.unsqueeze(-2)
                    oo = one_m_t.unsqueeze(-1) * one_m_t.unsqueeze(-2)
                    cov_eff = (tt * cov_g + oo * cov_pool_c).view(P, B, Bw, Bw)
        elif self.hierarchical_eb and B == 1 and ("depth_slices" in rec):
            # WaveMuon v5/v5.1 Cross-Layer Depth-4 Correlation-Exact EB Pooling for Dense MLPs (B == 1)
            dslices = rec["depth_slices"]
            bm_out = bm.clone()
            se2_out = se2.clone()
            cov_out = cov_se.clone() if cov_se is not None else None
            b_flat = b_t.squeeze(1)
            for gi, (s0, s1) in enumerate(dslices):
                G = s1 - s0
                if G < 2:
                    continue
                bm_g = bm[s0:s1, 0, :]     # (G, Bw)
                se2_g = se2[s0:s1, 0, :]   # (G, Bw)
                cov_g = cov_se[s0:s1, 0, :, :] if cov_se is not None else None
                mu_pool = bm_g.mean(dim=0, keepdim=True)
                se2_mean = se2_g.mean(dim=0, keepdim=True)
                cov_pool_c = None
                if self.corr_exact_eb and "v_pool_depth" in rec:
                    bp_cur = b_flat[s0:s1].mean(dim=0)
                    diff_p = bp_cur - rec["b_pool_depth_prev"][gi]
                    if (not self.paired_sketch) or matched_pair or (pc == 2):
                        if pc == 2 and self.clean_var_init:
                            rec["v_pool_depth"][gi].copy_(diff_p).mul_(diff_p).mul_(0.5).clamp_min_(1e-18)
                            if has_cov and ("cov_pool_depth" in rec):
                                rec["cov_pool_depth"][gi].copy_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2)).mul_(0.5)
                        else:
                            rec["v_pool_depth"][gi].mul_(d).addcmul_(diff_p, diff_p, value=0.5 * one_m_d)
                            if has_cov and ("cov_pool_depth" in rec):
                                rec["cov_pool_depth"][gi].mul_(d).add_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2), alpha=0.5 * one_m_d)
                    rec["b_pool_depth_prev"][gi].copy_(bp_cur)
                    se2_pool_obs = rec["v_pool_depth"][gi].clamp_min(1e-24).div(n_eff).unsqueeze(0)
                    se2_pool = torch.maximum(se2_mean / float(G), torch.minimum(se2_pool_obs, se2_mean))
                    noise_between = (float(G) / float(G - 1)) * (se2_mean - se2_pool).clamp_min_(0.0)
                    if cov_g is not None:
                        if "cov_pool_depth" in rec:
                            cov_pool_c = self._clamp_cov_pool_psd(rec["cov_pool_depth"][gi].div(n_eff).unsqueeze(0), se2_pool)
                        else:
                            cov_pool_c = self._clamp_cov_pool_psd(cov_g.mean(dim=0, keepdim=True), se2_pool)
                else:
                    se2_pool = se2_mean / float(G)
                    noise_between = se2_mean
                    if cov_g is not None:
                        cov_pool_c = cov_g.mean(dim=0, keepdim=True) / float(G)
                v_between = bm_g.var(dim=0, unbiased=True, keepdim=True)
                tau2_sig = (v_between - noise_between).clamp_min_(0.0)
                theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
                one_m_t = 1.0 - theta
                bm_out[s0:s1, 0, :] = theta * bm_g + one_m_t * mu_pool
                se2_out[s0:s1, 0, :] = (theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool
                if cov_g is not None:
                    tt = theta.unsqueeze(-1) * theta.unsqueeze(-2)
                    oo = one_m_t.unsqueeze(-1) * one_m_t.unsqueeze(-2)
                    cov_out[s0:s1, 0, :, :] = tt * cov_g + oo * cov_pool_c
            bm_eff, se2_eff = bm_out, se2_out
            if cov_out is not None:
                cov_eff = cov_out

        if has_cov and cov_eff is not None:
            g_new = self._compute_nested_span_gates(bm_eff, cov_eff, pc_val=float(pc), brake=brake)
        else:
            g_new = self._compute_gates_from_stats(bm_eff, se2_eff, band_E=band_E, brake=brake)
        rec["g"].copy_(g_new)
        return True

    @torch.no_grad()
    def _update_v2_gates_2d_experts_bucketed(
        self,
        states: List[dict],
        b_cat: torch.Tensor,
        band_E_cat: Optional[torch.Tensor] = None,
        matched_pairs: Optional[List[bool]] = None,
    ):
        """
        Vectorized `(P, B_w)` gate update for awake 2D MoE experts (`B = 1`) with heterogeneous
        per-expert `probe_count_int`, visit `gap_steps`, and two-component `paired_sketch`
        matched/cross tracking. Matches `_update_v2_gates_dense` bit-for-bit while eliminating
        `~45 * P` per-expert CUDA launches on 16–64-expert 2D MoE models.
        """
        P = len(states)
        Bw = b_cat.size(-1)
        dev = b_cat.device
        pcs = []
        gaps = []
        for s in states:
            pc = s["probe_count_int"] + 1
            s["probe_count_int"] = pc
            pcs.append(pc)
            g_s = max(1, self._global_step - s["last_active_step"]) if (self.gap_aware_moe and s["last_active_step"] > 0) else 1
            gaps.append(g_s)

        bm = torch.cat([s["b_mean"] for s in states], dim=0)  # (P, Bw)
        bv = torch.cat([s["b_var"] for s in states], dim=0)
        bp = torch.cat([s["b_prev"] for s in states], dim=0)
        g_cur = torch.cat([s["g"] for s in states], dim=0)

        pc_t = torch.tensor(pcs, dtype=torch.float32, device=dev).unsqueeze(1)  # (P, 1)
        is_first = (pc_t < 1.5)  # (P, 1)
        is_second = (pc_t > 1.5) & (pc_t < 2.5)
        d_base = torch.minimum(
            torch.full_like(pc_t, self.ema_decay),
            1.0 - 1.0 / pc_t.clamp_min(2.0),
        )
        one_m_d_raw = 1.0 - d_base
        if self.gap_aware_moe:
            gap_t = torch.tensor(gaps, dtype=torch.float32, device=dev).unsqueeze(1)
            w_gap = 1.0 / (1.0 + 0.1 * (gap_t - 1.0).clamp_min(0.0))
            one_m_d = one_m_d_raw * w_gap
            d = 1.0 - one_m_d
        else:
            one_m_d = one_m_d_raw
            d = d_base

        bm_sub = d * bm + one_m_d * b_cat
        bm_new = torch.where(is_first, b_cat, bm_sub)

        if self.detrend:
            diff = b_cat - bp
            var_obs = 0.5 * (diff * diff)
        else:
            diff = b_cat - bm_new
            var_obs = diff * diff

        has_cov = self.nested_span and ("b_cov" in states[0])
        if has_cov:
            bcov = torch.cat([s["b_cov"] for s in states], dim=0)  # (P, Bw, Bw)
            cov_obs = (0.5 if self.detrend else 1.0) * (diff.unsqueeze(-1) * diff.unsqueeze(-2))

        has_paired = self.paired_sketch and ("b_var_cross" in states[0])
        mp_flags = matched_pairs if matched_pairs is not None else [True] * P

        if has_paired:
            bvc = torch.cat([s["b_var_cross"] for s in states], dim=0)
            dv_list = []
            dc_list = []
            use_paired_v = []
            use_paired_c = []
            vc_first_clean = []
            cc_first = []
            has_cross_se2 = []
            osc_upd_flags = []
            for i, s in enumerate(states):
                pc_i = pcs[i]
                gap_i = gaps[i]
                mp_i = bool(mp_flags[i])
                if pc_i == 1:
                    dv_list.append(0.0)
                    dc_list.append(0.0)
                    use_paired_v.append(False)
                    use_paired_c.append(False)
                    vc_first_clean.append(False)
                    cc_first.append(False)
                    has_cross_se2.append(False)
                    osc_upd_flags.append(False)
                elif gap_i <= 1:
                    if mp_i or (pc_i == 2):
                        vc = s.get("var_count_int", 0) + 1
                        s["var_count_int"] = vc
                        dv_list.append(min(self.ema_decay, 1.0 - 1.0 / max(vc, 2)))
                        dc_list.append(0.0)
                        use_paired_v.append(True)
                        use_paired_c.append(False)
                        vc_first_clean.append(vc == 1 and self.clean_var_init)
                        cc_first.append(False)
                        osc_upd_flags.append(True)
                    else:
                        cc = s.get("cross_count_int", 0) + 1
                        s["cross_count_int"] = cc
                        dv_list.append(0.0)
                        dc_list.append(min(self.ema_decay, 1.0 - 1.0 / max(cc, 2)))
                        use_paired_v.append(False)
                        use_paired_c.append(True)
                        vc_first_clean.append(False)
                        cc_first.append(cc == 1)
                        osc_upd_flags.append(False)
                    has_cross_se2.append(s.get("cross_count_int", 0) >= 1)
                else:
                    dv_list.append(0.0)
                    dc_list.append(0.0)
                    use_paired_v.append(False)
                    use_paired_c.append(False)
                    vc_first_clean.append(False)
                    cc_first.append(False)
                    has_cross_se2.append(False)
                    osc_upd_flags.append(True)

            dv_t = torch.tensor(dv_list, dtype=torch.float32, device=dev).unsqueeze(1)
            dc_t = torch.tensor(dc_list, dtype=torch.float32, device=dev).unsqueeze(1)
            upv_t = torch.tensor(use_paired_v, dtype=torch.bool, device=dev).unsqueeze(1)
            upc_t = torch.tensor(use_paired_c, dtype=torch.bool, device=dev).unsqueeze(1)
            vcf_t = torch.tensor(vc_first_clean, dtype=torch.bool, device=dev).unsqueeze(1)
            ccf_t = torch.tensor(cc_first, dtype=torch.bool, device=dev).unsqueeze(1)
            hcs_t = torch.tensor(has_cross_se2, dtype=torch.bool, device=dev).unsqueeze(1)
            osc_t = torch.tensor(osc_upd_flags, dtype=torch.bool, device=dev).unsqueeze(1)

            bv_std = d * bv + one_m_d * var_obs
            if self.clean_var_init:
                bv_std = torch.where(is_second, var_obs.clamp_min(1e-18), bv_std)
            bv_matched = torch.where(vcf_t, var_obs.clamp_min(1e-18), dv_t * bv + (1.0 - dv_t) * var_obs)
            bv_sub = torch.where(upv_t, bv_matched, torch.where(upc_t, bv, bv_std))

            if has_cov:
                d3 = d.unsqueeze(-1); omd3 = one_m_d.unsqueeze(-1)
                dv3 = dv_t.unsqueeze(-1); upv3 = upv_t.unsqueeze(-1); upc3 = upc_t.unsqueeze(-1); vcf3 = vcf_t.unsqueeze(-1)
                bcov_std = d3 * bcov + omd3 * cov_obs
                if self.clean_var_init:
                    bcov_std = torch.where(is_second.unsqueeze(-1), cov_obs, bcov_std)
                bcov_matched = torch.where(vcf3, cov_obs, dv3 * bcov + (1.0 - dv3) * cov_obs)
                bcov_sub = torch.where(upv3, bcov_matched, torch.where(upc3, bcov, bcov_std))

            bvc_upd = torch.where(ccf_t, var_obs, dc_t * bvc + (1.0 - dc_t) * var_obs)
            bvc_new = torch.where(is_first & self.clean_var_init, torch.zeros_like(bvc), torch.where(upc_t, bvc_upd, bvc))
        else:
            bv_sub = d * bv + one_m_d * var_obs
            if self.clean_var_init:
                bv_sub = torch.where(is_second, var_obs.clamp_min(1e-18), bv_sub)
            if has_cov:
                bcov_sub = d.unsqueeze(-1) * bcov + one_m_d.unsqueeze(-1) * cov_obs
                if self.clean_var_init:
                    bcov_sub = torch.where(is_second.unsqueeze(-1), cov_obs, bcov_sub)
            bvc_new = None
            hcs_t = None
            osc_t = ~is_first

        brake = None
        has_osc = self.overshoot_brake and ("r_osc" in states[0])
        if has_osc:
            r_osc = torch.cat([s["r_osc"] for s in states], dim=0)
            s_osc = torch.cat([s["s_osc"] for s in states], dim=0)
            r_sub = d * r_osc + one_m_d * (b_cat * bp)
            s_sub = d * s_osc + one_m_d * (0.5 * (b_cat * b_cat + bp * bp))
            r_new = torch.where(osc_t, r_sub, r_osc)
            s_new = torch.where(osc_t, s_sub, s_osc)
            rho1 = (r_new / s_new.clamp_min(1e-24)).clamp_(-1.0, 1.0)
            if self.overshoot_deadzone > 0.0:
                dz = self.overshoot_deadzone
                br_raw = 1.0 + (rho1 + dz).clamp_max(0.0) / max(1.0 - dz, 1e-6)
                brake = torch.where(pc_t >= 3.5, br_raw, torch.ones_like(br_raw))
            else:
                brake = 1.0 + rho1.clamp_max(0.0)

        if self.clean_var_init:
            bv_new = torch.where(is_first, torch.full_like(bv, 1e-18), bv_sub)
        else:
            bv_new = torch.where(is_first, (b_cat * b_cat * 0.25).clamp_min(1e-18), bv_sub)
        n_eff = self._exact_ema_n_eff_tensor(pc_t, d_base)
        se2 = bv_new.clamp_min(1e-24) / n_eff
        cov_se = None
        if has_cov:
            bcov_new = torch.where(is_first.unsqueeze(-1), torch.diag_embed(bv_new), bcov_sub)
            cov_se = self._add_cov_diag_floor(bcov_new / n_eff.unsqueeze(-1), 1e-24)
        if has_paired and bvc_new is not None:
            v_sp_mult = 1.5 if self.mode == "wavemuon_v5_1" else 1.0
            v_sp = (bvc_new - v_sp_mult * bv_new).clamp_min(0.0)
            se2 = torch.where(hcs_t, se2 + v_sp / n_eff, se2)
            if cov_se is not None:
                cov_se = torch.where(hcs_t.unsqueeze(-1), cov_se + torch.diag_embed(v_sp / n_eff), cov_se)

        if has_cov and cov_se is not None:
            g_sub = self._compute_nested_span_gates(bm_new, cov_se, pc_val=pc_t.unsqueeze(-1), brake=brake)
        else:
            g_sub = self._compute_gates_from_stats(bm_new, se2, band_E=band_E_cat, brake=brake)
        if self.hp_warm_start:
            g_s2 = self._get_step2_pos(dev).unsqueeze(0).expand(P, Bw)
            g_first = torch.where(b_cat > 0.0, g_s2, torch.zeros_like(g_cur))
        else:
            g_first = g_cur
        g_new = torch.where(is_first, g_first, g_sub)

        torch._foreach_copy_([s["b_mean"] for s in states], list(bm_new.split(1, dim=0)))
        torch._foreach_copy_([s["b_var"] for s in states], list(bv_new.split(1, dim=0)))
        torch._foreach_copy_([s["b_prev"] for s in states], list(b_cat.split(1, dim=0)))
        torch._foreach_copy_([s["g"] for s in states], list(g_new.split(1, dim=0)))
        if has_cov:
            torch._foreach_copy_([s["b_cov"] for s in states], list(bcov_new.split(1, dim=0)))
        if has_paired and bvc_new is not None:
            torch._foreach_copy_([s["b_var_cross"] for s in states], list(bvc_new.split(1, dim=0)))
        if has_osc:
            torch._foreach_copy_([s["r_osc"] for s in states], list(r_new.split(1, dim=0)))
            torch._foreach_copy_([s["s_osc"] for s in states], list(s_new.split(1, dim=0)))

    @torch.no_grad()
    def _update_v2_gates_dense(
        self,
        st: dict,
        b_t: torch.Tensor,
        pool_groups: int = 1,
        band_E: Optional[torch.Tensor] = None,
        gap_steps: int = 1,
        matched_pair: bool = True,
    ):
        """
        Ultra-low-overhead in-place gate update for always-active dense/per-head units and
        2D MoE experts. Supports Correlation-Exact EB, Bounded Energy-Balanced Shrinkage,
        Sign-Safe Envelope / Anti-Inversion Floor, High-Pass Warm-Start, Deadzone Lag-1
        Overshoot Brake, Clean pc==2 Seeding, Two-Component Paired Variance, and Gap Decay.
        `b_t` has shape (B, B_w) float32 on param device.
        """
        pc = st["probe_count_int"] + 1
        st["probe_count_int"] = pc
        bm = st["b_mean"]
        bv = st["b_var"]
        bp = st["b_prev"]
        B, Bw = b_t.shape
        has_cov = self.nested_span and ("b_cov" in st)

        if pc == 1:
            bm.copy_(b_t)
            if not self.clean_var_init:
                bv.copy_(b_t).mul_(b_t).mul_(0.25).clamp_min_(1e-18)
            else:
                bv.fill_(1e-18)
                if "b_var_cross" in st:
                    st["b_var_cross"].fill_(0.0)
            if has_cov:
                st["b_cov"].zero_()
                st["b_cov"].diagonal(dim1=-2, dim2=-1).copy_(bv)
            bp.copy_(b_t)
            if self.corr_exact_eb and "v_pool" in st:
                pg = st["v_pool"].size(0)
                b_pool_t = b_t.view(pg, B // pg, Bw).mean(dim=1)
                st["b_pool_prev"].copy_(b_pool_t)
                if not self.clean_var_init:
                    st["v_pool"].copy_(b_pool_t).mul_(b_pool_t).mul_(0.25).clamp_min_(1e-18)
                else:
                    st["v_pool"].fill_(1e-18)
                if has_cov and ("cov_pool" in st):
                    st["cov_pool"].zero_()
                    st["cov_pool"].diagonal(dim1=-2, dim2=-1).copy_(st["v_pool"])
            if self.hp_warm_start:
                g_step2_pos = self._get_step2_pos(b_t.device).unsqueeze(0).expand_as(st["g"])
                st["g"].copy_(torch.where(b_t > 0.0, g_step2_pos, torch.zeros_like(st["g"])))
            return

        d_base = min(self.ema_decay, 1.0 - 1.0 / pc)
        one_m_d_raw = 1.0 - d_base
        if self.gap_aware_moe and gap_steps > 1:
            w_gap = 1.0 / (1.0 + 0.1 * float(gap_steps - 1))
            one_m_d = one_m_d_raw * w_gap
            d = 1.0 - one_m_d
        else:
            one_m_d = one_m_d_raw
            d = d_base

        bm.mul_(d).add_(b_t, alpha=one_m_d)

        if self.paired_sketch and ("b_var_cross" in st) and gap_steps <= 1:
            diff = b_t - bp
            var_obs = (0.5 * diff * diff) if self.detrend else ((b_t - bm) ** 2)
            cov_obs = ((0.5 if self.detrend else 1.0) * (diff.unsqueeze(-1) * diff.unsqueeze(-2))) if has_cov else None
            if matched_pair or (pc == 2):
                vc = st.get("var_count_int", 0) + 1
                st["var_count_int"] = vc
                if vc == 1 and self.clean_var_init:
                    bv.copy_(var_obs).clamp_min_(1e-18)
                    if has_cov:
                        st["b_cov"].copy_(cov_obs)
                else:
                    d_v = min(self.ema_decay, 1.0 - 1.0 / max(vc, 2))
                    bv.mul_(d_v).add_(var_obs, alpha=1.0 - d_v)
                    if has_cov:
                        st["b_cov"].mul_(d_v).add_(cov_obs, alpha=1.0 - d_v)
            else:
                cc = st.get("cross_count_int", 0) + 1
                st["cross_count_int"] = cc
                bvc = st["b_var_cross"]
                if cc == 1:
                    bvc.copy_(var_obs)
                else:
                    d_c = min(self.ema_decay, 1.0 - 1.0 / max(cc, 2))
                    bvc.mul_(d_c).add_(var_obs, alpha=1.0 - d_c)
        else:
            if self.detrend:
                diff = b_t - bp
                if pc == 2 and self.clean_var_init:
                    bv.copy_(diff).mul_(diff).mul_(0.5).clamp_min_(1e-18)
                    if has_cov:
                        st["b_cov"].copy_(diff.unsqueeze(-1) * diff.unsqueeze(-2)).mul_(0.5)
                else:
                    bv.mul_(d).addcmul_(diff, diff, value=0.5 * one_m_d)
                    if has_cov:
                        st["b_cov"].mul_(d).add_(diff.unsqueeze(-1) * diff.unsqueeze(-2), alpha=0.5 * one_m_d)
            else:
                diff = b_t - bm
                if pc == 2 and self.clean_var_init:
                    bv.copy_(diff).mul_(diff).clamp_min_(1e-18)
                    if has_cov:
                        st["b_cov"].copy_(diff.unsqueeze(-1) * diff.unsqueeze(-2))
                else:
                    bv.mul_(d).addcmul_(diff, diff, value=one_m_d)
                    if has_cov:
                        st["b_cov"].mul_(d).add_(diff.unsqueeze(-1) * diff.unsqueeze(-2), alpha=one_m_d)

        brake = None
        if self.overshoot_brake and "r_osc" in st:
            r_osc = st["r_osc"]
            s_osc = st["s_osc"]
            if (not self.paired_sketch) or matched_pair or (pc == 2) or (gap_steps > 1):
                r_osc.mul_(d).addcmul_(b_t, bp, value=one_m_d)
                s_osc.mul_(d).add_(0.5 * (b_t * b_t + bp * bp), alpha=one_m_d)
            if self.overshoot_deadzone > 0.0:
                if pc >= 4:
                    rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
                    dz = self.overshoot_deadzone
                    brake = 1.0 + (rho1 + dz).clamp_max(0.0) / max(1.0 - dz, 1e-6)
            else:
                rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
                brake = 1.0 + rho1.clamp_max(0.0)

        bp.copy_(b_t)

        n_eff = self._exact_ema_n_eff_scalar(pc, d_base)
        se2 = bv.clamp_min(1e-24).div(n_eff)
        cov_se = self._add_cov_diag_floor(st["b_cov"].div(n_eff), 1e-24 / n_eff) if has_cov else None
        if self.paired_sketch and ("b_var_cross" in st) and st.get("cross_count_int", 0) >= 1 and gap_steps <= 1:
            v_sp_mult = 1.5 if self.mode == "wavemuon_v5_1" else 1.0
            v_sp = (st["b_var_cross"] - v_sp_mult * bv).clamp_min(0.0)
            se2 = se2 + v_sp.div(n_eff)
            if cov_se is not None:
                cov_se = cov_se + torch.diag_embed(v_sp.div(n_eff))

        se2_pool_obs = None
        cov_pool_obs = None
        if self.corr_exact_eb and "v_pool" in st:
            pg = st["v_pool"].size(0)
            b_pool_t = b_t.view(pg, B // pg, Bw).mean(dim=1)
            diff_p = b_pool_t - st["b_pool_prev"]
            if (not self.paired_sketch) or matched_pair or (pc == 2):
                if pc == 2 and self.clean_var_init:
                    st["v_pool"].copy_(diff_p).mul_(diff_p).mul_(0.5).clamp_min_(1e-18)
                    if has_cov and ("cov_pool" in st):
                        st["cov_pool"].copy_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2)).mul_(0.5)
                else:
                    st["v_pool"].mul_(d).addcmul_(diff_p, diff_p, value=0.5 * one_m_d)
                    if has_cov and ("cov_pool" in st):
                        st["cov_pool"].mul_(d).add_(diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2), alpha=0.5 * one_m_d)
            st["b_pool_prev"].copy_(b_pool_t)
            se2_pool_obs = st["v_pool"].clamp_min(1e-24).div(n_eff).unsqueeze(1)
            if has_cov and ("cov_pool" in st):
                cov_pool_obs = st["cov_pool"].div(n_eff).unsqueeze(1)

        if has_cov and cov_se is not None:
            bm_eff, _se2_eff, cov_eff = self._apply_hierarchical_eb_cov(
                bm, se2, cov_se, pool_groups=pool_groups, se2_pool_obs=se2_pool_obs, cov_pool_obs=cov_pool_obs
            )
            g_new = self._compute_nested_span_gates(bm_eff, cov_eff, pc_val=float(pc), brake=brake)
        else:
            bm_eff, se2_eff = self._apply_hierarchical_eb(
                bm, se2, pool_groups=pool_groups, se2_pool_obs=se2_pool_obs
            )
            g_new = self._compute_gates_from_stats(bm_eff, se2_eff, band_E=band_E, brake=brake)
        st["g"].copy_(g_new)

    @torch.no_grad()
    def _update_v2_gates_batched(
        self,
        st: dict,
        b_t: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        band_E: Optional[torch.Tensor] = None,
        gap_steps: Optional[torch.Tensor] = None,
    ):
        """
        Zero-Sync masked per-unit (B, 3) EMA mean, detrended first-difference variance,
        Correlation-Exact EB, Bounded Energy-Balanced Shrinkage, Anti-Inversion Floor,
        Lag-1 Overshoot Brake, and Gap-Aware decay for fused 3D sparse MoE experts.
        """
        if active_mask is None:
            self._update_v2_gates_dense(st, b_t, band_E=band_E)
            return

        pc = st["probe_count"]  # (B,) int64 tensor
        bm = st["b_mean"]       # (B, 3)
        bv = st["b_var"]        # (B, 3)
        bp = st["b_prev"]       # (B, 3)

        first_mask = active_mask & (pc == 0)
        second_mask = active_mask & (pc == 1)
        sub_mask = active_mask & (pc > 0)

        pc = torch.where(active_mask, pc + 1, pc)
        st["probe_count"] = pc

        fm = first_mask.unsqueeze(1)
        sec_m = second_mask.unsqueeze(1)
        sm = sub_mask.unsqueeze(1)

        d_base = torch.minimum(
            torch.full_like(pc, self.ema_decay, dtype=torch.float32),
            1.0 - 1.0 / pc.float().clamp_min(2.0),
        ).unsqueeze(1)
        one_m_d_raw = 1.0 - d_base
        if self.gap_aware_moe and gap_steps is not None:
            w_gap = 1.0 / (1.0 + 0.1 * (gap_steps.float() - 1.0).clamp_min(0.0)).unsqueeze(1)
            one_m_d = one_m_d_raw * w_gap
            d = 1.0 - one_m_d
        else:
            one_m_d = one_m_d_raw
            d = d_base

        if self.detrend:
            diff = b_t - bp
            var_obs = 0.5 * (diff * diff)
        else:
            diff = b_t - bm
            var_obs = diff * diff

        bm_sub = d * bm + one_m_d * b_t
        bv_sub = d * bv + one_m_d * var_obs
        if self.clean_var_init:
            bv_sub = torch.where(sec_m, var_obs.clamp_min(1e-18), bv_sub)

        brake = None
        if self.overshoot_brake and "r_osc" in st:
            r_osc = st["r_osc"]
            s_osc = st["s_osc"]
            r_sub = d * r_osc + one_m_d * (b_t * bp)
            s_sub = d * s_osc + one_m_d * (0.5 * (b_t * b_t + bp * bp))
            r_osc = torch.where(sm, r_sub, r_osc)
            s_osc = torch.where(sm, s_sub, s_osc)
            st["r_osc"] = r_osc
            st["s_osc"] = s_osc
            rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
            if self.overshoot_deadzone > 0.0:
                dz = self.overshoot_deadzone
                br_raw = 1.0 + (rho1 + dz).clamp_max(0.0) / max(1.0 - dz, 1e-6)
                brake = torch.where((pc >= 4).unsqueeze(1), br_raw, torch.ones_like(br_raw))
            else:
                brake = 1.0 + rho1.clamp_max(0.0)

        bm = torch.where(fm, b_t, torch.where(sm, bm_sub, bm))
        if self.clean_var_init:
            bv_first = torch.full_like(bv, 1e-18)
        else:
            bv_first = (b_t * b_t * 0.25).clamp_min(1e-18)
        bv = torch.where(fm, bv_first, torch.where(sm, bv_sub, bv))
        bp = torch.where(active_mask.unsqueeze(1), b_t, bp)

        n_eff = self._exact_ema_n_eff_tensor(pc.float().clamp_min(1.0).unsqueeze(1), d_base)
        se2 = bv.clamp_min(1e-24) / n_eff

        has_cov = self.nested_span and ("b_cov" in st)
        cov_se = None
        if has_cov:
            bcov = st["b_cov"]
            cov_obs = (0.5 if self.detrend else 1.0) * (diff.unsqueeze(-1) * diff.unsqueeze(-2))
            bcov_sub = d.unsqueeze(-1) * bcov + one_m_d.unsqueeze(-1) * cov_obs
            if self.clean_var_init:
                bcov_sub = torch.where(sec_m.unsqueeze(-1), cov_obs, bcov_sub)
            bcov = torch.where(fm.unsqueeze(-1), torch.diag_embed(bv_first), torch.where(sm.unsqueeze(-1), bcov_sub, bcov))
            st["b_cov"] = bcov
            cov_se = self._add_cov_diag_floor(bcov / n_eff.unsqueeze(-1), 1e-24)

        se2_pool_obs = None
        cov_pool_obs = None
        if self.corr_exact_eb and "v_pool" in st:
            act_f = active_mask.unsqueeze(1).to(torch.float32)
            n_pr = act_f.sum()
            has_pr = n_pr > 0.5
            b_pool_t = (b_t * act_f).sum(dim=0, keepdim=True) / n_pr.clamp_min(1.0)  # (1, Bw)
            ppc = st["pool_pc_t"]
            ppc_new = torch.where(has_pr, ppc + 1, ppc)
            st["pool_pc_t"] = ppc_new
            dp = torch.minimum(
                torch.tensor(self.ema_decay, dtype=torch.float32, device=b_t.device),
                1.0 - 1.0 / ppc_new.float().clamp_min(2.0),
            )
            diff_p = b_pool_t - st["b_pool_prev"]
            vp_first = (b_pool_t * b_pool_t * 0.25).clamp_min(1e-18)
            vp_sub = dp * st["v_pool"] + 0.5 * (1.0 - dp) * (diff_p * diff_p)
            st["v_pool"] = torch.where(has_pr, torch.where(ppc == 0, vp_first, vp_sub), st["v_pool"])
            st["b_pool_prev"] = torch.where(has_pr, b_pool_t, st["b_pool_prev"])
            n_eff_p = torch.minimum(ppc_new.float().clamp_min(1.0), (1.0 + dp) / (1.0 - dp).clamp_min(1e-6))
            se2_pool_obs = st["v_pool"].clamp_min(1e-24) / n_eff_p
            if has_cov and ("cov_pool" in st):
                cov_p_obs = 0.5 * (diff_p.unsqueeze(-1) * diff_p.unsqueeze(-2))
                cp_first = torch.diag_embed(vp_first)
                cp_sub = dp * st["cov_pool"] + (1.0 - dp) * cov_p_obs
                st["cov_pool"] = torch.where(has_pr, torch.where(ppc == 0, cp_first, cp_sub), st["cov_pool"])
                cov_pool_obs = st["cov_pool"] / n_eff_p

        warm_mask = pc >= 2
        if self.hp_warm_start:
            g_s2_pos = self._get_step2_pos(b_t.device).unsqueeze(0).expand_as(st["g"])
            g_first_fb = torch.where(b_t > 0.0, g_s2_pos, torch.zeros_like(st["g"]))
        else:
            g_first_fb = st["g"]
        pc_cov_val = pc.float().clamp_min(1.0).view(-1, 1, 1)
        if self.hierarchical_eb:
            has_prior_t = (warm_mask.sum() >= 2)
            if has_cov and cov_se is not None:
                bm_eff, _se2_eff, cov_eff = self._apply_hierarchical_eb_cov(
                    bm, se2, cov_se, pool_groups=1, warm_mask=warm_mask,
                    se2_pool_obs=se2_pool_obs, cov_pool_obs=cov_pool_obs,
                )
                g_new = self._compute_nested_span_gates(bm_eff, cov_eff, pc_val=pc_cov_val, brake=brake)
            else:
                bm_eff, se2_eff = self._apply_hierarchical_eb(
                    bm, se2, pool_groups=1, warm_mask=warm_mask, se2_pool_obs=se2_pool_obs
                )
                g_new = self._compute_gates_from_stats(bm_eff, se2_eff, band_E=band_E, brake=brake)
            g_first = torch.where(has_prior_t, g_new, g_first_fb)
            st["g"] = torch.where((sub_mask & warm_mask).unsqueeze(1), g_new, torch.where(fm, g_first, st["g"]))
        else:
            if has_cov and cov_se is not None:
                g_new = self._compute_nested_span_gates(bm, cov_se, pc_val=pc_cov_val, brake=brake)
            else:
                g_new = self._compute_gates_from_stats(bm, se2, band_E=band_E, brake=brake)
            st["g"] = torch.where((sub_mask & warm_mask).unsqueeze(1), g_new, torch.where(fm, g_first_fb, st["g"]))

        st["b_mean"] = bm
        st["b_var"] = bv
        st["b_prev"] = bp

    @torch.no_grad()
    def _filtration_3band(self, M_eff3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode in ("wavemuon_v3", "wavemuon_v4"):
            return extremal_monotone_3band_v3(M_eff3, ns_steps=5, bf16=self.bf16)
        return extremal_monotone_3band_v2(M_eff3, ns_steps=5, bf16=self.bf16)

    @torch.no_grad()
    def _alloc_mom(self, p: torch.Tensor, pre_transpose: bool = False):
        store_shape = (p.size(1), p.size(0)) if (pre_transpose and p.ndim == 2 and p.size(0) > p.size(1)) else tuple(p.shape)
        if self.mom_int8:
            block_size = 128
            orig_shape = store_shape
            numel = p.numel()
            rem = numel % block_size
            pad = (block_size - rem) if rem != 0 else 0
            n_blocks = (numel + pad) // block_size
            dev_store = torch.device("cpu") if (self.mom_offload and p.is_cuda) else p.device
            scale_dtype = torch.bfloat16 if self.mom_scale_bf16 else torch.float32
            return {
                "int8": True,
                "q": torch.zeros((n_blocks, block_size), dtype=torch.int8, device=dev_store),
                "scale": torch.zeros((n_blocks, 1), dtype=scale_dtype, device=dev_store),
                "meta": (orig_shape, numel, pad, block_size),
            }
        m_dtype = torch.bfloat16 if (self.mom_bf16 and p.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
        if self.mom_offload and p.is_cuda:
            return torch.zeros(store_shape, dtype=m_dtype, device="cpu")
        return torch.zeros(store_shape, dtype=m_dtype, device=p.device)

    @torch.no_grad()
    def _read_mom(self, st: dict, p: torch.Tensor, dev: torch.device) -> Tuple[torch.Tensor, bool]:
        """Reads momentum buffer into a live tensor on `dev`, returning `(M_full, needs_writeback)`."""
        M_store = st["M"]
        if isinstance(M_store, dict) and M_store.get("int8", False):
            orig_shape, numel, _pad, _bs = M_store["meta"]
            m_dtype = torch.bfloat16 if (self.mom_bf16 and p.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
            q_d = M_store["q"].to(dev, non_blocking=True) if M_store["q"].device != dev else M_store["q"]
            s_d = M_store["scale"].to(dev, non_blocking=True) if M_store["scale"].device != dev else M_store["scale"]
            M_full = (q_d.to(m_dtype) * s_d.to(m_dtype)).reshape(-1)[:numel].reshape(orig_shape)
            return M_full, True
        offloaded = (M_store.device != dev)
        return (M_store.to(dev) if offloaded else M_store), offloaded

    @torch.no_grad()
    def _write_mom(self, st: dict, M_full: torch.Tensor):
        """Writes updated momentum back to int8 or CPU-offloaded storage if required."""
        M_store = st["M"]
        if isinstance(M_store, dict) and M_store.get("int8", False):
            _orig_shape, _numel, pad, block_size = M_store["meta"]
            flat = M_full.reshape(-1)
            if pad > 0:
                flat = F_nn.pad(flat, (0, pad))
            blocks = flat.view(-1, block_size).float()
            min_sc = 1e-30 if self.mom_scale_bf16 else 1e-12
            scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min_(min_sc).div_(127.0)
            if M_store["scale"].dtype == torch.bfloat16:
                scale_s = scale.to(torch.bfloat16)
                scale_f = scale_s.float().clamp_min_(1e-35)
                q = torch.round(blocks / scale_f).clamp_(-127.0, 127.0).to(torch.int8)
                M_store["q"].copy_(q)
                M_store["scale"].copy_(scale_s)
            else:
                q = torch.round(blocks / scale).clamp_(-127.0, 127.0).to(torch.int8)
                M_store["q"].copy_(q)
                M_store["scale"].copy_(scale)
        elif M_store.device != M_full.device:
            M_store.copy_(M_full)

    @torch.no_grad()
    def _apply_telescoping_epilogue(
        self,
        F0: torch.Tensor,
        F1: torch.Tensor,
        F2: torch.Tensor,
        c0: torch.Tensor,
        c1: torch.Tensor,
        c2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes `c0 * F0 + c1 * F1 + c2 * F2`. Uses optional `@torch.compile` single-kernel
        Triton fusion on CUDA when `compile_epilogue=True` (reading F0, F1, F2 once), or
        zero-allocation in-place eager updates otherwise.
        """
        if self.compile_epilogue and F0.is_cuda:
            if self._compiled_epilogue is None:
                try:
                    def _ep(a, b, c, w0, w1, w2):
                        return a * w0 + b * w1 + c * w2
                    self._compiled_epilogue = torch.compile(_ep, dynamic=True)
                except Exception:
                    self._compiled_epilogue = False
            if self._compiled_epilogue:
                return self._compiled_epilogue(F0, F1, F2, c0, c1, c2)
        F0.mul_(c0).addcmul_(F1, c1).addcmul_(F2, c2)
        return F0

    @torch.no_grad()
    def _apply_ph_rms_cap(
        self,
        F0: torch.Tensor,
        P: int,
        B: int,
        orig_shape: Tuple[int, ...],
        num_heads: int,
        split_dim: int,
        pool_groups: int,
        u_key: Optional[object] = None,
    ):
        """
        WaveMuon v4/v4.1 Per-Head Trust-Region Spectral Cap (Lean 4 Theorem O):
        When stacking H independently orthogonalized attention heads on low-rank RLVR,
        coherent updates can inflate ||Delta||_op up to sqrt(H) (e.g., 3.5x-4.0x).
        Runs warm-started batched power iterations (3 cold on step 1, 2 warm-started
        thereafter) per subgroup (Q/K/V separated) and scales down ONLY when
        ||Delta_g||_op > max(redist_max, 1.25) (zero effect on full-rank pretraining).
        """
        if not self.ph_rms_cap or num_heads <= 1 or len(orig_shape) != 2:
            return
        pg = max(1, int(pool_groups))
        if B % pg != 0:
            pg = 1
        G = B // pg
        Q_tot = P * pg
        m, n = F0.size(1), F0.size(2)
        if split_dim == 0:
            D_g = F0.reshape(Q_tot, G * m, n)
        else:
            D_g = F0.view(Q_tot, G, m, n).transpose(1, 2).reshape(Q_tot, m, G * n)

        M_g, N_g = D_g.size(1), D_g.size(2)
        ukey = (N_g, D_g.device, D_g.dtype)
        u0 = self._ph_u_cache.get(ukey)
        if u0 is None:
            idx = torch.arange(N_g, device=D_g.device, dtype=torch.float32)
            vec = torch.cos(0.73 * idx + 0.19)
            vec = vec / vec.norm().clamp_min(1e-12)
            u0 = vec.to(D_g.dtype).view(1, N_g, 1)
            self._ph_u_cache[ukey] = u0

        u_prev = self._ph_u_state.get(u_key) if u_key is not None else None
        if u_prev is not None and u_prev.shape == (Q_tot, N_g, 1) and u_prev.device == D_g.device and u_prev.dtype == D_g.dtype:
            # Guard against dead zero vectors left by an all-zero gated step!
            u_norm = torch.linalg.vector_norm(u_prev, dim=1, keepdim=True, dtype=torch.float32)
            u = torch.where(u_norm > 0.5, u_prev, u0.expand(Q_tot, -1, -1))
            n_iters = 2
        else:
            u = u0.expand(Q_tot, -1, -1)
            n_iters = 3

        op_est = None
        for _ in range(n_iters):
            v = torch.bmm(D_g, u)
            vn = torch.linalg.vector_norm(v, dim=1, keepdim=True, dtype=torch.float32)
            v = v / vn.clamp_min(1e-12).to(D_g.dtype)
            u_raw = torch.bmm(D_g.transpose(1, 2), v)
            op_est = torch.linalg.vector_norm(u_raw, dim=1, keepdim=True, dtype=torch.float32)
            u = torch.where(op_est > 1e-12, u_raw / op_est.clamp_min(1e-12).to(D_g.dtype), u)

        if u_key is not None:
            self._ph_u_state[u_key] = u

        # Exact geometric baseline operator norm of G independent full-rank orthogonal heads:
        # 1.0 for square/wide Q/K/V/O/QKV, and sqrt(G * min(m, n) / min(M_g, N_g)) for tall stacked heads.
        geom_base = math.sqrt(max(1.0, float(G * min(m, n)) / float(max(min(M_g, N_g), 1))))
        op_cap = max(self.redist_max, 1.25) * geom_base
        cap_scale = (op_cap / op_est.clamp_min(1e-12)).clamp_max_(1.0)  # (Q_tot, 1, 1)
        cap_b = cap_scale.unsqueeze(1).expand(Q_tot, G, 1, 1).reshape(P * B, 1, 1)
        F0.mul_(cap_b.to(F0.dtype))

    @torch.no_grad()
    def _init_wavemuon_state(
        self,
        p: torch.Tensor,
        B: int,
        is_expert: bool,
        pool_groups: int = 1,
        num_heads: int = 1,
    ) -> dict:
        st = self.state[p]
        if len(st) == 0:
            dev = p.device
            Bw = self.num_bands
            is_v5_plus = self.mode in ("wavemuon_v5", "wavemuon_v5_1")
            pre_tr = (
                is_v5_plus
                and self.pre_transpose_mom
                and p.ndim == 2
                and num_heads <= 1
                and p.size(0) > p.size(1)
            )
            st["step"] = 0
            st["m_transposed"] = pre_tr
            st["M"] = self._alloc_mom(p, pre_transpose=pre_tr)
            st["probe_count_int"] = 0
            st["var_count_int"] = 0
            st["cross_count_int"] = 0
            if is_expert:
                st["sleep_streak_int"] = 0
                st["last_active_step"] = 0
                if B > 1:
                    st["probe_count"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["sleep_streak"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["prev_computed"] = torch.zeros(B, dtype=torch.bool, device=dev)
                    st["last_active_step_t"] = torch.zeros(B, dtype=torch.long, device=dev)
            st["b_mean"] = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
            st["b_var"] = torch.full((B, Bw), 1e-12, dtype=torch.float32, device=dev)
            if self.nested_span:
                eye_bw = torch.eye(Bw, dtype=torch.float32, device=dev)
                st["b_cov"] = eye_bw.unsqueeze(0).expand(B, Bw, Bw).clone().mul_(1e-12)
            if self.paired_sketch:
                st["b_var_cross"] = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
            st["b_prev"] = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
            if self.hp_warm_start:
                g0_vals = [1.0, 0.60, 0.35, 0.20] if Bw == 4 else [1.0, 0.50, 0.25]
                st["g"] = torch.tensor(g0_vals, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, Bw).clone()
            else:
                st["g"] = torch.ones(B, Bw, dtype=torch.float32, device=dev)
            if self.overshoot_brake:
                st["r_osc"] = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
                st["s_osc"] = torch.full((B, Bw), 1e-12, dtype=torch.float32, device=dev)
            if self.corr_exact_eb and self.hierarchical_eb and B >= 2:
                pg = max(1, int(pool_groups)) if ((not is_expert) and (B % max(1, int(pool_groups)) == 0) and (B // max(1, int(pool_groups)) >= 2)) else 1
                st["v_pool"] = torch.full((pg, Bw), 1e-12, dtype=torch.float32, device=dev)
                st["b_pool_prev"] = torch.zeros(pg, Bw, dtype=torch.float32, device=dev)
                if self.nested_span:
                    eye_bw = torch.eye(Bw, dtype=torch.float32, device=dev)
                    st["cov_pool"] = eye_bw.unsqueeze(0).expand(pg, Bw, Bw).clone().mul_(1e-12)
                if is_expert:
                    st["pool_pc_t"] = torch.zeros((), dtype=torch.long, device=dev)
            if self.scale_norm_probe:
                st["m_norm_prev"] = torch.ones(B, dtype=torch.float32, device=dev)
                st["g_norm_prev"] = torch.ones(B, dtype=torch.float32, device=dev)
            if self.kronecker_fisher and is_v5_plus:
                if pre_tr:
                    m_u, n_u = p.size(1), p.size(0)
                elif p.ndim == 3:
                    m_u, n_u = p.size(1), p.size(2)
                elif num_heads <= 1:
                    m_u, n_u = p.size(0), p.size(1)
                else:
                    # Shape resolved lazily in _ensure_kronecker_state on first call
                    m_u, n_u = 0, 0
                if m_u > 0 and n_u > 0:
                    st["vr"] = torch.zeros((B, m_u, 1), dtype=torch.float32, device=dev)
                    st["vc"] = torch.zeros((B, 1, n_u), dtype=torch.float32, device=dev)
            if self.anchor_decay > 0.0 and is_v5_plus and (id(p) not in self._anchor_params):
                # Snapshot initial parameter weights on step 1 for SFT/GRPO anchor decay
                if self.anchor_int8:
                    block_size = 128
                    numel = p.numel()
                    rem = numel % block_size
                    pad = (block_size - rem) if rem != 0 else 0
                    flat = p.detach().reshape(-1)
                    if pad > 0:
                        flat = F_nn.pad(flat, (0, pad))
                    blocks = flat.view(-1, block_size).float()
                    scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min_(1e-12).div_(127.0)
                    q = torch.round(blocks / scale).clamp_(-127.0, 127.0).to(torch.int8)
                    st["anchor_q"] = {"int8": True, "q": q, "scale": scale, "meta": (tuple(p.shape), numel, pad, block_size)}
                else:
                    self._anchor_params[id(p)] = p.detach().clone()
            st["sketch_obj"] = None
            st["sketch_scale"] = 1.0
            st["Y_prev"] = None  # (B_w, B, m_s, n_s) tensor or int8 dict
        return st

    # =========================================================================
    # WaveMuon v5 Helpers: LM Kronecker-Fisher, Cautious Rows, Anchor, Aux-AdamW
    # =========================================================================

    @staticmethod
    @torch.no_grad()
    def _compute_v5_telescoping_weights(g: torch.Tensor) -> torch.Tensor:
        """Converts band gates `g` of shape `(N, B_w)` into telescoping weights `w` `(N, B_w)`."""
        w = g.clone()
        w[:, :-1].sub_(g[:, 1:])
        return w

    @torch.no_grad()
    def _compute_v5_sketch_boost(
        self,
        Y_stack: torch.Tensor,
        g_cat: torch.Tensor,
        w_t: torch.Tensor,
        warm_mask_f: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """
        Zero-lag redistribution boost computed from the CURRENT step's L2-hot sketches
        `Y_stack` `(B_w, N, ms, ns)`. Eliminates 1-step `r_f_prev` lag spikes cleanly.
        """
        if self.redist_max <= 1.0:
            return None
        g_max = g_cat.max(dim=1).values  # (N,)
        w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
        if warm_mask_f is not None:
            w_conf = w_conf * warm_mask_f
        w_y = w_t.transpose(0, 1).to(Y_stack.dtype).unsqueeze(-1).unsqueeze(-1)  # (B_w, N, 1, 1)
        Y_d = (Y_stack * w_y).sum(dim=0)  # (N, ms, ns)
        norm_top = torch.linalg.vector_norm(Y_stack[-1], dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
        norm_d = torch.linalg.vector_norm(Y_d, dim=(1, 2), dtype=torch.float32)
        r_f = norm_d.div_(norm_top).clamp_(0.0, 1.0)
        return (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)

    @torch.no_grad()
    def _ensure_kronecker_state(self, st: dict, B: int, m: int, n: int, dev: torch.device):
        if "vr" not in st or st["vr"].shape != (B, m, 1) or st["vc"].shape != (B, 1, n):
            st["vr"] = torch.zeros((B, m, 1), dtype=torch.float32, device=dev)
            st["vc"] = torch.zeros((B, 1, n), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _kronecker_precond(
        self,
        vr: torch.Tensor,
        vc: torch.Tensor,
        step_n: int,
        g_bulk: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mean-Floored Levenberg-Marquardt Quarter-Power Kronecker Preconditioners (Lean Thm S):
          p_r = max(1, (1 - lam) + lam * v_r_hat / v_r_bar)^{-0.25 * alpha_g}  in (0, 1]
        When `kronecker_gate_by_bulk=True`, scales exponent by `g_bulk in [0, 1]` so sparse SFT
        and noisy RLVR (where `g_bulk -> 0`) automatically receive `p_r = p_c = 1.0` without
        suppressing active task rows.
        """
        if step_n <= 0:
            return torch.ones_like(vr), torch.ones_like(vc)
        bc2 = max(1.0 - (self.kronecker_beta2 ** step_n), 1e-12)
        vr_hat = vr / bc2
        vc_hat = vc / bc2
        vr_bar = vr_hat.mean(dim=1, keepdim=True).clamp_min(1e-18)
        vc_bar = vc_hat.mean(dim=2, keepdim=True).clamp_min(1e-18)
        lam = self.kronecker_lm
        dr = ((1.0 - lam) + lam * (vr_hat / vr_bar)).clamp_min(1.0)
        dc = ((1.0 - lam) + lam * (vc_hat / vc_bar)).clamp_min(1.0)
        if self.kronecker_gate_by_bulk and g_bulk is not None:
            exp = (-0.25 * g_bulk.clamp(0.0, 1.0)).view(-1, 1, 1)
            pr = dr.pow(exp)
            pc = dc.pow(exp)
        else:
            pr = dr.pow(-0.25)
            pc = dc.pow(-0.25)
        return pr, pc

    @torch.no_grad()
    def _apply_cautious_rows(self, D3: torch.Tensor, G3: torch.Tensor) -> torch.Tensor:
        """
        Soft Row-Wise Cautious Alignment Mask:
          cos_i = <D_{i,:}, G_{i,:}> / (||D_{i,:}||_2 ||G_{i,:}||_2 + 1e-12)
          beta_i = clamp(1.0 + min(0, cos_i + tau), cautious_floor, 1.0)
        Aligned or orthogonal rows (cos_i >= -tau) receive exact 1.0 (zero attenuation).
        """
        Df = D3.float()
        Gf = G3.float()
        dot = (Df * Gf).sum(dim=2, keepdim=True)
        nd = Df.norm(dim=2, keepdim=True)
        ng = Gf.norm(dim=2, keepdim=True)
        cos = dot / (nd * ng + 1e-12)
        mask = (1.0 + (cos + self.cautious_tau).clamp_max(0.0)).clamp_(self.cautious_floor, 1.0)
        return D3.mul_(mask.to(D3.dtype))

    @torch.no_grad()
    def _read_anchor_tensor(self, p: torch.Tensor, st: dict) -> Optional[torch.Tensor]:
        if id(p) in self._anchor_params:
            anc = self._anchor_params[id(p)]
            if anc.device != p.device:
                if not self.anchor_allow_offload:
                    if not self._anchor_offload_warned:
                        warnings.warn(
                            "WaveMuonV5: anchor_model parameter is on a different device (e.g. CPU offload). "
                            "Skipping cross-device anchor pull to prevent PCIe bottleneck; set "
                            "`anchor_int8=True` (GPU snapshot) or `anchor_allow_offload=True` to override.",
                            RuntimeWarning,
                        )
                        self._anchor_offload_warned = True
                    return None
                return anc.to(device=p.device, dtype=p.dtype, non_blocking=True)
            return anc.to(dtype=p.dtype) if anc.dtype != p.dtype else anc
        aq = st.get("anchor_q")
        if isinstance(aq, dict) and aq.get("int8", False):
            orig_shape, numel, _pad, _bs = aq["meta"]
            return (aq["q"].to(p.dtype) * aq["scale"].to(p.dtype)).reshape(-1)[:numel].reshape(orig_shape)
        return None

    @torch.no_grad()
    def _apply_wd_or_anchor(self, p: torch.Tensor, st: dict, lr: float, wd: float):
        if self.anchor_decay > 0.0:
            if (self._global_step % self.anchor_every) == 0:
                anc = self._read_anchor_tensor(p, st)
                if anc is not None:
                    alpha_a = min(1.0, lr * self.anchor_decay * float(self.anchor_every))
                    p.lerp_(anc, alpha_a)
                    return
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)

    @staticmethod
    @torch.no_grad()
    def _pack_int8_block(T: torch.Tensor, block_size: int = 128) -> dict:
        orig_shape = tuple(T.shape)
        numel = T.numel()
        rem = numel % block_size
        pad = (block_size - rem) if rem != 0 else 0
        flat = T.reshape(-1)
        if pad > 0:
            flat = F_nn.pad(flat, (0, pad))
        blocks = flat.view(-1, block_size).float()
        scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min_(1e-12).div_(127.0)
        q = torch.round(blocks / scale).clamp_(-127.0, 127.0).to(torch.int8)
        return {"int8": True, "q": q, "scale": scale, "meta": (orig_shape, numel, pad, block_size)}

    @staticmethod
    @torch.no_grad()
    def _unpack_int8_block(d_st: dict, dev: torch.device) -> torch.Tensor:
        orig_shape, numel, _pad, _bs = d_st["meta"]
        q = d_st["q"].to(dev, non_blocking=True) if d_st["q"].device != dev else d_st["q"]
        s = d_st["scale"].to(dev, non_blocking=True) if d_st["scale"].device != dev else d_st["scale"]
        return (q.float() * s).reshape(-1)[:numel].reshape(orig_shape)

    @staticmethod
    @torch.no_grad()
    def _pack_log_uint8_block(V: torch.Tensor, block_size: int = 128) -> dict:
        """
        Fix P0.2 safe log2-domain uint8 quantization for non-negative AdamW `exp_avg_sq`:
          - q = 0 encodes exact zero (v == 0).
          - q in {1..255} encodes log2(v) linearly across per-block [lo, hi], covering 40+
            orders of magnitude with < 2.5% sqrt(v) relative error and ZERO eps underflow!
        """
        orig_shape = tuple(V.shape)
        numel = V.numel()
        rem = numel % block_size
        pad = (block_size - rem) if rem != 0 else 0
        flat = V.reshape(-1).float()
        if pad > 0:
            flat = F_nn.pad(flat, (0, pad))
        blocks = flat.view(-1, block_size)
        pos = blocks > 0.0
        lv = torch.where(pos, torch.log2(blocks.clamp_min(1e-38)), torch.zeros_like(blocks))
        # Per-block min/max strictly over positive entries
        lv_for_min = torch.where(pos, lv, torch.full_like(lv, 1e9))
        lv_for_max = torch.where(pos, lv, torch.full_like(lv, -1e9))
        lo = lv_for_min.amin(dim=1, keepdim=True)
        hi = lv_for_max.amax(dim=1, keepdim=True)
        any_pos = pos.any(dim=1, keepdim=True)
        lo = torch.where(any_pos, lo, torch.zeros_like(lo))
        hi = torch.where(any_pos, hi, torch.zeros_like(hi))
        scale = (hi - lo).clamp_min_(1e-6).div_(254.0)
        q_pos = torch.round((lv - lo) / scale).clamp_(0.0, 254.0) + 1.0
        q = torch.where(pos, q_pos, torch.zeros_like(q_pos)).to(torch.uint8)
        return {"log_uint8": True, "q": q, "lo": lo, "scale": scale, "meta": (orig_shape, numel, pad, block_size)}

    @staticmethod
    @torch.no_grad()
    def _unpack_log_uint8_block(v_st: dict, dev: torch.device) -> torch.Tensor:
        orig_shape, numel, _pad, _bs = v_st["meta"]
        q = v_st["q"].to(dev, non_blocking=True) if v_st["q"].device != dev else v_st["q"]
        lo = v_st["lo"].to(dev, non_blocking=True) if v_st["lo"].device != dev else v_st["lo"]
        sc = v_st["scale"].to(dev, non_blocking=True) if v_st["scale"].device != dev else v_st["scale"]
        pos = q > 0
        lv = lo + (q.float() - 1.0) * sc
        v = torch.where(pos, torch.exp2(lv), torch.zeros_like(lv))
        return v.reshape(-1)[:numel].reshape(orig_shape)

    @torch.no_grad()
    def _step_aux_adamw_group(self, group: dict):
        """
        Fix P0.2: Vectorized `_foreach` multi-tensor decoupled AdamW for auxiliary parameters
        (norms, biases, routers, embeddings, lm_head), plus optional safe compressed moments
        (`aux_mom_int8=True`: symmetric blockwise int8 `exp_avg` + log2-uint8 `exp_avg_sq`
        for large 2D embedding/lm_head matrices >= `aux_int8_min_numel`).
        """
        lr = group["lr"]
        wd = group["weight_decay"]
        beta1, beta2 = group["adam_betas"]
        eps = group["adam_eps"]

        # Partition active params into (1) int8/log-uint8 large 2D aux and (2) vectorized fp32 buckets
        fp32_buckets: Dict[Tuple[torch.device, torch.dtype, int], Tuple[List, List, List, List]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            st = self.state[p]
            use_q = self.aux_mom_int8 and p.ndim >= 2 and p.numel() >= self.aux_int8_min_numel
            if len(st) == 0:
                st["step"] = 0
                if use_q:
                    st["exp_avg"] = self._pack_int8_block(torch.zeros_like(p, dtype=torch.float32))
                    st["exp_avg_sq"] = self._pack_log_uint8_block(torch.zeros_like(p, dtype=torch.float32))
                else:
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            st["step"] += 1
            step_n = st["step"]
            if isinstance(st["exp_avg"], dict):
                has_anc = (self.mode in ("wavemuon_v5", "wavemuon_v5_1") and self.anchor_decay > 0.0)
                if has_anc:
                    self._apply_wd_or_anchor(p, st, lr, wd)
                ran_triton = False
                if self.use_triton_quant and fused_aux_adamw_int8_log_u8 is not None:
                    ran_triton = fused_aux_adamw_int8_log_u8(
                        p, g, st["exp_avg"], st["exp_avg_sq"],
                        beta1=beta1, beta2=beta2, lr=lr, wd=(0.0 if has_anc else wd),
                        eps=eps, step_n=step_n, use_triton=True,
                    )
                if not ran_triton:
                    if (not has_anc) and wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    m_buf = self._unpack_int8_block(st["exp_avg"], p.device)
                    v_buf = self._unpack_log_uint8_block(st["exp_avg_sq"], p.device)
                    gf = g.float()
                    m_buf.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    v_buf.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    st["exp_avg"] = self._pack_int8_block(m_buf)
                    st["exp_avg_sq"] = self._pack_log_uint8_block(v_buf)
                    bc1 = 1.0 - beta1 ** step_n
                    bc2 = 1.0 - beta2 ** step_n
                    step_size = lr / bc1
                    denom = (v_buf.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.add_((m_buf / denom).to(p.dtype), alpha=-step_size)
            else:
                bkey = (p.device, p.dtype, step_n)
                if bkey not in fp32_buckets:
                    fp32_buckets[bkey] = ([], [], [], [])
                pl, gl, ml, vl = fp32_buckets[bkey]
                pl.append(p)
                gl.append(g)
                ml.append(st["exp_avg"])
                vl.append(st["exp_avg_sq"])

        for (dev, p_dtype, step_n), (pl, gl, ml, vl) in fp32_buckets.items():
            if self.mode in ("wavemuon_v5", "wavemuon_v5_1") and self.anchor_decay > 0.0:
                for p in pl:
                    self._apply_wd_or_anchor(p, self.state[p], lr, wd)
            elif wd != 0.0:
                torch._foreach_mul_(pl, 1.0 - lr * wd)
            gf_list = gl if p_dtype == torch.float32 else [g.float() for g in gl]
            torch._foreach_mul_(ml, beta1)
            torch._foreach_add_(ml, gf_list, alpha=1.0 - beta1)
            torch._foreach_mul_(vl, beta2)
            torch._foreach_addcmul_(vl, gf_list, gf_list, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** step_n
            bc2 = 1.0 - beta2 ** step_n
            step_size = lr / bc1
            denom = torch._foreach_sqrt(vl)
            torch._foreach_div_(denom, math.sqrt(bc2))
            torch._foreach_add_(denom, eps)
            upd = torch._foreach_div(ml, denom)
            if p_dtype != torch.float32:
                upd = [u.to(p_dtype) for u in upd]
            torch._foreach_add_(pl, upd, alpha=-step_size)

    def _effective_v5_cascade_mode(self) -> str:
        if self.fast_alt_steps and self.num_bands == 3 and (self._global_step % 2 == 0):
            return "fast_12mm"
        return self.cascade_mode

    @torch.no_grad()
    def _step_wavemuon_v5(
        self,
        p: torch.Tensor,
        G_t: torch.Tensor,
        lr: float,
        wd: float,
        beta: float,
        nesterov: bool,
        num_heads: int,
        split_dim: int,
        is_expert: bool,
        sketch_cache: dict,
        pool_groups: int = 1,
        step_already_incremented: bool = False,
    ):
        """
        WaveMuon v5 per-parameter engine:
          - 2-Buffer Streaming Tangent-Quintic Cascades (`safe_3band` / `dyadic_4band` /
            `cascade_3band` / `fast_12mm`) with zero-lag sketch boost and optional Triton SYRK
          - Canonical pre-transposed `m <= n` momentum for tall 2D matrices (`num_heads == 1`)
          - Strictly F_{t-1}-measurable scale-normalized probe + bounded energy_balance
          - Clean pc==2 variance seeding + two-component paired-cadence sketching
          - Optional bulk-gated LM Kronecker-Fisher, GPU-guarded anchor_decay, cautious_rows,
            and `sketch_int8` + sleep eviction for sparse MoE.
        """
        orig_shape = tuple(p.shape)
        st = self._init_wavemuon_state(
            p,
            B=(p.size(0) if p.ndim == 3 else max(1, int(num_heads))),
            is_expert=is_expert,
            pool_groups=pool_groups,
            num_heads=num_heads,
        )
        if not step_already_incremented:
            st["step"] += 1

        pre_tr = bool(st.get("m_transposed", False))
        G_work = G_t.T if pre_tr else G_t
        G3 = G_work.unsqueeze(0) if pre_tr else _split_to_batched(G_work, num_heads, split_dim)
        B, m, n = G3.shape
        dev = p.device
        Bw = self.num_bands
        use_sk_i8 = self._use_sketch_int8(is_expert)

        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m

        # 1. MoE Per-Expert Zero-Grad Fast-Skip & Auto-Sleep Check (+ Y_prev eviction on sleep)
        nonzero_g = None
        if is_expert:
            if not step_already_incremented:
                self.moe_stats["total_expert_steps"] += B
            if B == 1:
                if not step_already_incremented:
                    wake_window = (
                        (st["step"] % self.sleep_probe_every) == 0
                        or ((st["step"] - 1) % self.sleep_probe_every) == 0
                    )
                    if st["sleep_streak_int"] >= self.sleep_patience and not wake_window:
                        self.moe_stats["sleep_skips"] += 1
                        if use_sk_i8:
                            st["Y_prev"] = None
                        return
            else:
                g_norms_raw = torch.linalg.vector_norm(G3, dim=(1, 2), dtype=torch.float32)
                nonzero_g = g_norms_raw > 1e-12
                self._moe_gpu_zero_skips.append((~nonzero_g).sum())

        # Optional Kronecker-Fisher: form F_{t-1}-measurable preconditioned probe gradient
        if self.kronecker_fisher:
            self._ensure_kronecker_state(st, B, m, n, dev)
            pr_prev, pc_prev = self._kronecker_precond(
                st["vr"], st["vc"], st["step"] - 1, g_bulk=st["g"][:, -1]
            )
            G3_probe = (G3.float() * pr_prev * pc_prev).to(G3.dtype)
        else:
            G3_probe = G3

        # 2. Zero-NS-Overhead Sketched Cross-Alignment Probe BEFORE updating M!
        bf16_ok = self.bf16 and p.is_cuda and torch.cuda.is_bf16_supported()
        sketch_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if p.is_cuda else torch.float32)
        m_eff_dtype = torch.bfloat16 if bf16_ok else torch.float32

        # Single-pass fused Triton int8 momentum + Nesterov + block_fold probe (zero atomics!)
        M_eff3_fused = None
        Z_fused_probe = None
        if (
            self.mom_int8
            and self.use_triton_quant
            and (not self.mom_offload)
            and (not self.kronecker_fisher)
            and (not (is_expert and B > 1))
            and st["Y_prev"] is not None
            and self.sketch_mode == "block_fold"
            and sketch_axis == 2
            and st["sketch_obj"] is not None
            and fused_int8_mom_probe_nesterov is not None
        ):
            _, _K_f, r_f, _pad_f, sig_prev = st["sketch_obj"]
            M_eff3_fused, Z_fused_probe = fused_int8_mom_probe_nesterov(
                st["M"], G3, sig_prev, r_f,
                beta=beta, nesterov=nesterov,
                out_dtype=m_eff_dtype, sketch_dtype=sketch_dtype,
                mom_scale_bf16=self.mom_scale_bf16, use_triton=True,
            )

        if st["Y_prev"] is not None:
            Y_prev_full = self._unpack_sketch_cache(st["Y_prev"], sketch_dtype)
            if is_expert and B > 1 and self.sketch_mode == "stratified":
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
                band_E = torch.ones(B, Bw, dtype=torch.float32, device=dev) if self.energy_balance else None
                probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1)
                if probe_idx.numel() > 0:
                    if "expert_class_idx" in st:
                        r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                        gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                        idx_tbl, mask_tbl, K_s = gtbl
                        Z_p = self._stratified_gather_apply(
                            G3_probe[probe_idx], sketch_axis, st["expert_class_idx"][probe_idx], idx_tbl, mask_tbl, sketch_dtype
                        )
                        s_sc = float(K_s)
                    else:
                        Z_p = G3_probe[probe_idx].to(sketch_dtype)
                        s_sc = 1.0
                    Y_p = Y_prev_full[:, probe_idx]
                    fs_p = (Y_p * Z_p.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(s_sc)
                    fs_p = self._maybe_all_reduce_fs(fs_p)
                    bt_p = fs_p.transpose(0, 1).clone()
                    bt_p[:, 1:].sub_(fs_p[:-1].transpose(0, 1))
                    if self.scale_norm_probe:
                        s_den = torch.minimum(st["m_norm_prev"][probe_idx], st["g_norm_prev"][probe_idx]).clamp_min(1e-12).unsqueeze(1)
                        bt_p.div_(s_den)
                    b_t[probe_idx] = bt_p
                    if band_E is not None:
                        band_E[probe_idx] = self._band_energies_from_Y(Y_p)
                gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                g_max_b = st["g"].max(dim=1).values
                is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                st["sleep_streak"] = torch.where(
                    probe_mask,
                    torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                    st["sleep_streak"],
                )
            elif is_expert and B > 1 and self.sketch_mode == "block_fold":
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, Bw, dtype=torch.float32, device=dev)
                band_E = torch.ones(B, Bw, dtype=torch.float32, device=dev) if self.energy_balance else None
                probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1)
                if probe_idx.numel() > 0:
                    if "expert_signs" in st:
                        K_f, r_f, pad_f = st["expert_fold_meta"]
                        Z_p = self._block_fold_apply(
                            G3_probe[probe_idx], sketch_axis, st["expert_signs"][probe_idx], K_f, r_f, pad_f, sketch_dtype
                        )
                    else:
                        Z_p = G3_probe[probe_idx].to(sketch_dtype)
                    Y_p = Y_prev_full[:, probe_idx]
                    fs_p = (Y_p * Z_p.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32)
                    fs_p = self._maybe_all_reduce_fs(fs_p)
                    bt_p = fs_p.transpose(0, 1).clone()
                    bt_p[:, 1:].sub_(fs_p[:-1].transpose(0, 1))
                    if self.scale_norm_probe:
                        s_den = torch.minimum(st["m_norm_prev"][probe_idx], st["g_norm_prev"][probe_idx]).clamp_min(1e-12).unsqueeze(1)
                        bt_p.div_(s_den)
                    b_t[probe_idx] = bt_p
                    if band_E is not None:
                        band_E[probe_idx] = self._band_energies_from_Y(Y_p)
                gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                g_max_b = st["g"].max(dim=1).values
                is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                st["sleep_streak"] = torch.where(
                    probe_mask,
                    torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                    st["sleep_streak"],
                )
            else:
                Z = Z_fused_probe if Z_fused_probe is not None else self._sketch_project(G3_probe, sketch_axis, st["sketch_obj"], sketch_dtype)
                fs = (Y_prev_full * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])
                fs = self._maybe_all_reduce_fs(fs)
                b_t = fs.transpose(0, 1).clone()  # (B, Bw)
                b_t[:, 1:].sub_(fs[:-1].transpose(0, 1))
                if self.scale_norm_probe:
                    s_den = torch.minimum(st["m_norm_prev"], st["g_norm_prev"]).clamp_min(1e-12).unsqueeze(1)
                    b_t.div_(s_den)
                band_E = self._band_energies_from_Y(Y_prev_full) if self.energy_balance else None
                cur_pair_id = st.get("Y_prev_pair_id", -1)
                prev_pair_id = st.get("prev_probe_pair_id", -2)
                matched_pair = (not self.paired_sketch) or (st["sketch_obj"] is None) or (cur_pair_id == prev_pair_id)
                st["prev_probe_pair_id"] = cur_pair_id
                if is_expert and B > 1:
                    probe_mask = nonzero_g & st["prev_computed"]
                    gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                    self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                    g_max_b = st["g"].max(dim=1).values
                    is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                    st["sleep_streak"] = torch.where(
                        probe_mask,
                        torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                        st["sleep_streak"],
                    )
                else:
                    gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                    self._update_v2_gates_dense(
                        st, b_t, pool_groups=pool_groups, band_E=band_E, gap_steps=gap_s, matched_pair=matched_pair
                    )
                    if is_expert and st["probe_count_int"] >= 3:
                        if float(st["g"].max().item()) < self.sleep_thresh:
                            st["sleep_streak_int"] += 1
                        else:
                            st["sleep_streak_int"] = 0

        # Update Kronecker second moments AFTER probe (preserves exact F_{t-1} zero-bias!)
        pr_cur = pc_cur = None
        if self.kronecker_fisher:
            G3f2 = G3.float().square()
            b2 = self.kronecker_beta2
            st["vr"].mul_(b2).add_(G3f2.mean(dim=2, keepdim=True), alpha=1.0 - b2)
            st["vc"].mul_(b2).add_(G3f2.mean(dim=1, keepdim=True), alpha=1.0 - b2)
            pr_cur, pc_cur = self._kronecker_precond(
                st["vr"], st["vc"], st["step"], g_bulk=st["g"][:, -1]
            )
            G3_eff = (G3.float() * pr_cur * pc_cur).to(G3.dtype)
            G_mom_in = G3_eff.squeeze(0) if pre_tr else _unsplit_from_batched(G3_eff, orig_shape, num_heads, split_dim)
        else:
            G3_eff = G3
            G_mom_in = G_work

        # 3. Momentum EMA + Nesterov Lookahead (supports fused Triton int8, pre_transpose, fp32, bf16, offload!)
        if M_eff3_fused is not None:
            M_eff3 = M_eff3_fused
        elif (
            self.mom_int8
            and self.use_triton_quant
            and (not self.mom_offload)
            and (not (is_expert and B > 1))
            and fused_int8_mom_nesterov is not None
        ):
            M_eff_full = fused_int8_mom_nesterov(
                st["M"], G_mom_in, beta=beta, nesterov=nesterov,
                out_dtype=m_eff_dtype, mom_scale_bf16=self.mom_scale_bf16, use_triton=True,
            )
            M_eff3 = M_eff_full.unsqueeze(0) if pre_tr else _split_to_batched(M_eff_full, num_heads, split_dim)
        else:
            M_full, needs_wb = self._read_mom(st, p, dev)
            if is_expert and B > 1:
                M3 = _split_to_batched(M_full, num_heads, split_dim)
                act = nonzero_g.view(B, 1, 1)
                M3_upd = M3.mul(beta).add_(G3_eff, alpha=1.0 - beta)
                M3_new = torch.where(act, M3_upd, M3)
                del M3_upd
                M_full.copy_(_unsplit_from_batched(M3_new, orig_shape, num_heads, split_dim))
                if needs_wb:
                    self._write_mom(st, M_full)
                    del M_full
                M_eff3 = (M3_new.mul(beta).add_(G3_eff, alpha=1.0 - beta)) if nesterov else M3_new
                del M3_new
            else:
                M_full.mul_(beta).add_(G_mom_in, alpha=1.0 - beta)
                if needs_wb:
                    self._write_mom(st, M_full)
                M_eff_full = M_full.mul(beta).add_(G_mom_in, alpha=1.0 - beta) if nesterov else M_full
                if needs_wb and nesterov:
                    del M_full
                M_eff3 = M_eff_full.unsqueeze(0) if pre_tr else _split_to_batched(M_eff_full, num_heads, split_dim)
                if needs_wb and nesterov:
                    del M_eff_full

        # Check Auto-Sleep for fused 3D MoE experts (B > 1)
        active_idx = None
        if is_expert and B > 1:
            wake_window = (
                (st["step"] % self.sleep_probe_every) == 0
                or ((st["step"] - 1) % self.sleep_probe_every) == 0
            )
            sleeping = nonzero_g & (st["sleep_streak"] >= self.sleep_patience) & (not wake_window)
            compute_mask = nonzero_g & (~sleeping)
            self._moe_gpu_sleep_skips.append(sleeping.sum())
            active_idx = compute_mask.nonzero(as_tuple=False).squeeze(-1)
            n_comp = active_idx.numel()
            if n_comp == 0:
                return
            if n_comp == B:
                active_idx = None

        # 4. 2-Buffer Streaming Tangent-Quintic / N3 Gram-Space Filtration + Zero-Lag Sketch Boost!
        s_obj, s_scale = self._make_sketch_index_or_matrix(sketch_dim, dev, sketch_dtype, sketch_cache, is_expert=is_expert)
        sketch_fn = lambda T: self._sketch_project(T, sketch_axis, s_obj, sketch_dtype)
        eff_cmode = self._effective_v5_cascade_mode()
        pair_id_now = (self._global_step - 1) // 2

        if active_idx is not None:
            M_sub = M_eff3[active_idx]
            del M_eff3
            g_a = st["g"][active_idx]
            w_a = self._compute_v5_telescoping_weights(g_a)
            if self.mode == "wavemuon_v5_1":
                Acc_a, Y_a, frob_a = n3_filtration_v5_1(
                    M_sub, w_a, safety=self.ns_safety, bf16=self.bf16,
                    sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                    already_transposed=False, dist_group=self.dist_group,
                    dist_mode=self.dist_mode, step0_precision=self.n3_step0_precision,
                )
            else:
                Acc_a, Y_a, frob_a = streaming_wavelet_filtration_v5(
                    M_sub, w_a, cascade_mode=eff_cmode, safety=self.ns_safety,
                    bf16=self.bf16, sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                    already_transposed=False,
                )
            del M_sub

            # Update F_{t-1} scale norms for active experts
            if self.scale_norm_probe:
                bc_m = max(1.0 - (beta ** st["step"]), 1e-6)
                bc_eff = (bc_m * beta + (1.0 - beta)) if nesterov else bc_m
                st["m_norm_prev"][active_idx] = (frob_a / bc_eff).clamp_min(1e-12)
                gn_a = self._maybe_all_reduce_norm(torch.linalg.vector_norm(G3_eff[active_idx], dim=(1, 2), dtype=torch.float32))
                st["g_norm_prev"][active_idx] = torch.where(gn_a > 1e-12, gn_a, st["g_norm_prev"][active_idx])

            # Cache sketches for active experts (supports sketch_int8 cleanly)
            ms_a, ns_a = Y_a.size(2), Y_a.size(3)
            Y_prev_unp = self._unpack_sketch_cache(st["Y_prev"], sketch_dtype) if st["Y_prev"] is not None else None
            if self.sketch_mode == "stratified":
                r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                if gtbl is not None:
                    r_max = gtbl[0].size(1)
                    ms_buf = m if sketch_axis == 2 else r_max
                    ns_buf = r_max if sketch_axis == 2 else n
                    if Y_prev_unp is None:
                        Y_prev_unp = torch.zeros((Bw, B, ms_buf, ns_buf), device=dev, dtype=sketch_dtype)
                    if "expert_class_idx" not in st:
                        st["expert_class_idx"] = torch.zeros(B, dtype=torch.long, device=dev)
                    if ms_a < ms_buf or ns_a < ns_buf:
                        Y_prev_unp[:, active_idx].zero_()
                    Y_prev_unp[:, active_idx, :ms_a, :ns_a] = Y_a
                    st["expert_class_idx"][active_idx] = self._strat_class_id(s_obj)
                else:
                    if Y_prev_unp is None:
                        Y_prev_unp = torch.zeros((Bw, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                    Y_prev_unp[:, active_idx] = Y_a
            elif self.sketch_mode == "block_fold":
                if Y_prev_unp is None:
                    Y_prev_unp = torch.zeros((Bw, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                Y_prev_unp[:, active_idx] = Y_a
                if s_obj is not None:
                    _, K_f, r_f, pad_f, signs = s_obj
                    if "expert_signs" not in st:
                        st["expert_signs"] = torch.ones((B, K_f), device=dev, dtype=sketch_dtype)
                        st["expert_fold_meta"] = (K_f, r_f, pad_f)
                    st["expert_signs"][active_idx] = signs
            else:
                if Y_prev_unp is None:
                    Y_prev_unp = torch.zeros((Bw, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                Y_prev_unp[:, active_idx] = Y_a
                st["sketch_obj"] = s_obj
                st["sketch_scale"] = s_scale
            st["Y_prev"] = self._pack_sketch_cache(Y_prev_unp, use_sk_i8)
            st["prev_computed"] = st["prev_computed"] | compute_mask
            st["last_active_step_t"][active_idx] = self._global_step

            warm_f = (st["probe_count"][active_idx] >= 2).to(torch.float32) if self.hp_warm_start else None
            boost = self._compute_v5_sketch_boost(Y_a, g_a, w_a, warm_mask_f=warm_f)
            if boost is not None:
                Acc_a.mul_(boost.to(Acc_a.dtype).view(-1, 1, 1))
            if self.kronecker_fisher and pr_cur is not None:
                norm_spec = torch.linalg.vector_norm(Acc_a, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
                D_raw = Acc_a.float() * pr_cur[active_idx] * pc_cur[active_idx]
                norm_raw = torch.linalg.vector_norm(D_raw, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
                Acc_a = (D_raw * (norm_spec / norm_raw).view(-1, 1, 1)).to(Acc_a.dtype)
            if self.cautious_rows:
                Acc_a = self._apply_cautious_rows(Acc_a, G3[active_idx])
            scale = self._scale_factor(m, n)
            p_act = p[active_idx]
            if wd != 0.0:
                p_act = p_act.mul(1.0 - lr * wd)
            p[active_idx] = p_act.add(Acc_a.to(p.dtype), alpha=-lr * scale)
            return

        g = st["g"]  # (B, Bw)
        w_t = self._compute_v5_telescoping_weights(g)
        if self.mode == "wavemuon_v5_1":
            Acc, Y_stack, frob_m = n3_filtration_v5_1(
                M_eff3, w_t, safety=self.ns_safety, bf16=self.bf16,
                sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                already_transposed=pre_tr, dist_group=self.dist_group,
                dist_mode=self.dist_mode, step0_precision=self.n3_step0_precision,
            )
        else:
            Acc, Y_stack, frob_m = streaming_wavelet_filtration_v5(
                M_eff3, w_t, cascade_mode=eff_cmode, safety=self.ns_safety,
                bf16=self.bf16, sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                already_transposed=pre_tr,
            )
        del M_eff3

        # Update F_{t-1} scale norms for NEXT step's probe
        if self.scale_norm_probe:
            bc_m = max(1.0 - (beta ** st["step"]), 1e-6)
            bc_eff = (bc_m * beta + (1.0 - beta)) if nesterov else bc_m
            st["m_norm_prev"].copy_((frob_m / bc_eff).clamp_min(1e-12))
            gn = self._maybe_all_reduce_norm(torch.linalg.vector_norm(G3_eff, dim=(1, 2), dtype=torch.float32))
            st["g_norm_prev"].copy_(torch.where(gn > 1e-12, gn, st["g_norm_prev"]))

        # Zero-lag sketch boost BEFORE packing/saving Y_stack
        warm_f = None
        if self.hp_warm_start:
            if is_expert and B > 1:
                warm_f = (st["probe_count"] >= 2).to(torch.float32)
            elif st["probe_count_int"] < 2:
                warm_f = torch.zeros(B, dtype=torch.float32, device=dev)
        boost = self._compute_v5_sketch_boost(Y_stack, g, w_t, warm_mask_f=warm_f)

        # Save lightweight (or int8-compressed) sketch for NEXT step
        st["sketch_obj"] = s_obj
        st["sketch_scale"] = s_scale
        st["Y_prev_pair_id"] = pair_id_now
        Y_to_store = Y_stack
        if is_expert:
            st["last_active_step"] = self._global_step
            if B > 1:
                st["prev_computed"].fill_(True)
                if "last_active_step_t" in st:
                    st["last_active_step_t"].fill_(self._global_step)
                if self.sketch_mode == "stratified":
                    r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                    gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                    if gtbl is not None:
                        r_max = gtbl[0].size(1)
                        ms_buf = m if sketch_axis == 2 else r_max
                        ns_buf = r_max if sketch_axis == 2 else n
                        if Y_stack.size(2) < ms_buf or Y_stack.size(3) < ns_buf:
                            Y_buf = torch.zeros((Bw, B, ms_buf, ns_buf), device=dev, dtype=sketch_dtype)
                            Y_buf[:, :, :Y_stack.size(2), :Y_stack.size(3)] = Y_stack
                            Y_to_store = Y_buf
                        st["expert_class_idx"] = torch.full((B,), self._strat_class_id(s_obj), dtype=torch.long, device=dev)
                elif self.sketch_mode == "block_fold" and s_obj is not None:
                    _, K_f, r_f, pad_f, signs = s_obj
                    st["expert_signs"] = signs.unsqueeze(0).expand(B, K_f).clone()
                    st["expert_fold_meta"] = (K_f, r_f, pad_f)
        st["Y_prev"] = self._pack_sketch_cache(Y_to_store, use_sk_i8)

        if boost is not None:
            Acc.mul_(boost.to(Acc.dtype).view(B, 1, 1))

        # Optional post-NS Kronecker scaling + exact Frobenius norm restoration
        if self.kronecker_fisher and pr_cur is not None:
            norm_spec = torch.linalg.vector_norm(Acc, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            D_raw = Acc.float() * pr_cur * pc_cur
            norm_raw = torch.linalg.vector_norm(D_raw, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            Acc = (D_raw * (norm_spec / norm_raw).view(B, 1, 1)).to(Acc.dtype)

        if self.ph_rms_cap and num_heads > 1:
            self._apply_ph_rms_cap(Acc, 1, B, orig_shape, num_heads, split_dim, pool_groups, u_key=id(p))

        if self.cautious_rows:
            Acc = self._apply_cautious_rows(Acc, G3)

        delta = Acc.squeeze(0).T if pre_tr else _unsplit_from_batched(Acc, orig_shape, num_heads, split_dim)
        self._apply_wd_or_anchor(p, st, lr, wd)
        scale = self._scale_factor(m, n)
        p.add_(delta.to(p.dtype), alpha=-lr * scale)

    @torch.no_grad()
    def _step_bucketed_wavemuon_v5(
        self,
        chunk: List[Tuple[torch.Tensor, torch.Tensor]],
        lr: float,
        wd: float,
        beta: float,
        nesterov: bool,
        num_heads: int,
        split_dim: int,
        pool_groups: int,
        sketch_cache: dict,
        is_expert_2d: bool = False,
        step_already_incremented: bool = False,
    ):
        """
        WaveMuon v5 VRAM-bounded cross-layer chunked shape bucketing engine:
          - Zero-copy `(P, B, B_w)` bucket states + Depth-4 MLP Correlation-Exact EB (`B == 1`)
          - 2-Buffer Streaming Tangent-Quintic Cascades (-33% temp workspace -> 1.5x larger chunks!)
          - Zero-lag sketch boost, canonical pre-transposed tall-matrix momentum, `_foreach` updates,
            `sketch_int8` + sleep eviction, and optional LM Kronecker / cautious_rows / anchor_decay.
        """
        P = len(chunk)
        p0, G0 = chunk[0]
        orig_shape = tuple(p0.shape)
        Bw = self.num_bands
        dev = p0.device
        use_sk_i8 = self._use_sketch_int8(is_expert_2d)

        states = []
        for idx, (p, _G_t) in enumerate(chunk):
            B_init = p.size(0) if p.ndim == 3 else max(1, int(num_heads))
            st = self._init_wavemuon_state(
                p, B=B_init, is_expert=is_expert_2d, pool_groups=pool_groups, num_heads=num_heads
            )
            if not step_already_incremented:
                st["step"] += 1
            states.append(st)

        pre_tr = bool(states[0].get("m_transposed", False))
        G3_list = []
        for _p, G_t in chunk:
            Gw = G_t.T if pre_tr else G_t
            G3_list.append(Gw.unsqueeze(0) if pre_tr else _split_to_batched(Gw, num_heads, split_dim))

        B, m, n = G3_list[0].shape
        PB = P * B
        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m
        bf16_ok = self.bf16 and p0.is_cuda and torch.cuda.is_bf16_supported()
        sketch_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if p0.is_cuda else torch.float32)

        b_rec = None if is_expert_2d else self._get_or_bind_bucket_state(chunk, states, B, pool_groups)

        # Optional Kronecker-Fisher F_{t-1} probe preconditioning
        if self.kronecker_fisher:
            G3_probe_list = []
            for st, G3_i in zip(states, G3_list):
                self._ensure_kronecker_state(st, B, m, n, dev)
                pr_p, pc_p = self._kronecker_precond(st["vr"], st["vc"], st["step"] - 1, g_bulk=st["g"][:, -1])
                G3_probe_list.append((G3_i.float() * pr_p * pc_p).to(G3_i.dtype))
        else:
            G3_probe_list = G3_list

        # 1. Batched cross-step sketched probe BEFORE updating M
        all_have_prev = all(st["Y_prev"] is not None for st in states)
        same_prev_sketch = all_have_prev and all(
            (st["sketch_obj"] is states[0]["sketch_obj"]) and (st["sketch_scale"] == states[0]["sketch_scale"])
            for st in states[1:]
        )
        all_prev_fold = (
            all_have_prev
            and (not same_prev_sketch)
            and self.sketch_mode == "block_fold"
            and all(st["sketch_obj"] is not None for st in states)
        )
        all_prev_strat = (
            all_have_prev
            and (not same_prev_sketch)
            and self.sketch_mode == "stratified"
            and all(st["sketch_obj"] is not None for st in states)
        )

        def _scale_norm_b_cat(b_cat_in: torch.Tensor) -> torch.Tensor:
            if not self.scale_norm_probe:
                return b_cat_in
            m_n = torch.cat([st["m_norm_prev"] for st in states], dim=0)
            g_n = torch.cat([st["g_norm_prev"] for st in states], dim=0)
            s_den = torch.minimum(m_n, g_n).clamp_min(1e-12).unsqueeze(1)
            return b_cat_in.div(s_den)

        def _collect_matched_pairs() -> List[bool]:
            mp_list = []
            for st in states:
                cur_pid = st.get("Y_prev_pair_id", -1)
                prev_pid = st.get("prev_probe_pair_id", -2)
                mp_i = (not self.paired_sketch) or (st["sketch_obj"] is None) or (cur_pid == prev_pid)
                st["prev_probe_pair_id"] = cur_pid
                mp_list.append(mp_i)
            return mp_list

        def _dispatch_bucket_gate_update(b_cat_in: torch.Tensor, band_E_in: Optional[torch.Tensor], matched_list: List[bool]):
            b_norm = _scale_norm_b_cat(b_cat_in)
            if b_rec is not None:
                if self._update_v2_gates_bucketed(
                    b_rec, states, b_norm, pool_groups=pool_groups, band_E_cat=band_E_in, matched_pair=matched_list[0]
                ):
                    return
            elif is_expert_2d and B == 1:
                self._update_v2_gates_2d_experts_bucketed(
                    states, b_norm, band_E_cat=band_E_in, matched_pairs=matched_list
                )
                return
            for i, st in enumerate(states):
                gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert_2d and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                bE_i = band_E_in[i * B:(i + 1) * B] if band_E_in is not None else None
                self._update_v2_gates_dense(
                    st, b_norm[i * B:(i + 1) * B], pool_groups=pool_groups, band_E=bE_i, gap_steps=gap_s, matched_pair=matched_list[i]
                )

        # Optional single-pass fused Triton int8 momentum + Nesterov + block_fold probe across bucket
        m_eff_dtype = torch.bfloat16 if bf16_ok else torch.float32
        M_eff_fused_cat = None
        Z_fused_cat = None
        if (
            self.mom_int8
            and self.use_triton_quant
            and (not self.mom_offload)
            and (not self.kronecker_fisher)
            and self.sketch_mode == "block_fold"
            and sketch_axis == 2
            and (same_prev_sketch or all_prev_fold)
            and states[0]["sketch_obj"] is not None
            and fused_int8_mom_probe_nesterov is not None
        ):
            _, _K_f0, r_f0, _pad_f0, _ = states[0]["sketch_obj"]
            me_list, z_list = [], []
            all_fused = True
            for g_i, st_i in zip(G3_list, states):
                me_i, z_i = fused_int8_mom_probe_nesterov(
                    st_i["M"], g_i, st_i["sketch_obj"][4], r_f0,
                    beta=beta, nesterov=nesterov,
                    out_dtype=m_eff_dtype, sketch_dtype=sketch_dtype,
                    mom_scale_bf16=self.mom_scale_bf16, use_triton=True,
                )
                if me_i is None or z_i is None:
                    all_fused = False
                    break
                me_list.append(me_i)
                z_list.append(z_i)
            if all_fused and len(me_list) == P:
                M_eff_fused_cat = torch.cat(me_list, dim=0)
                Z_fused_cat = torch.cat(z_list, dim=0)
            del me_list, z_list

        if same_prev_sketch:
            # Project each tensor BEFORE cat -> avoids copying 100% of gradients just to extract 3% sketch!
            s_prev_obj = states[0]["sketch_obj"]
            Z_cat = Z_fused_cat if Z_fused_cat is not None else torch.cat(
                [self._sketch_project(g_i, sketch_axis, s_prev_obj, sketch_dtype) for g_i in G3_probe_list],
                dim=0,
            )
            if b_rec is not None and b_rec["Y_prev_cat"] is not None and (not isinstance(b_rec["Y_prev_cat"], dict)) and b_rec["Y_prev_cat"].size(1) == PB:
                Y_cat = b_rec["Y_prev_cat"]
            elif b_rec is not None and isinstance(b_rec["Y_prev_cat"], dict):
                Y_cat = self._unpack_sketch_cache(b_rec["Y_prev_cat"], sketch_dtype)
            else:
                Y_cat = self._unpack_sketch_batch([st["Y_prev"] for st in states], sketch_dtype)
                if Y_cat is None:
                    Y_cat = torch.cat([self._unpack_sketch_cache(st["Y_prev"], sketch_dtype) for st in states], dim=1)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(states[0]["sketch_scale"])
            fs_cat = self._maybe_all_reduce_fs(fs_cat)
            b_cat = fs_cat.transpose(0, 1).clone()
            b_cat[:, 1:].sub_(fs_cat[:-1].transpose(0, 1))
            band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
            _dispatch_bucket_gate_update(b_cat, band_E_cat, _collect_matched_pairs())
        elif all_prev_strat:
            Y_cat = self._unpack_sketch_batch([st["Y_prev"] for st in states], sketch_dtype)
            if Y_cat is not None:
                r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                idx_tbl, mask_tbl, K_s = gtbl
                G_cat_p = torch.cat(G3_probe_list, dim=0)
                cids = torch.tensor([self._strat_class_id(st["sketch_obj"]) for st in states for _ in range(B)], dtype=torch.long, device=dev)
                Z_cat = self._stratified_gather_apply(G_cat_p, sketch_axis, cids, idx_tbl, mask_tbl, sketch_dtype)
                fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(float(K_s))
                fs_cat = self._maybe_all_reduce_fs(fs_cat)
                b_cat = fs_cat.transpose(0, 1).clone()
                b_cat[:, 1:].sub_(fs_cat[:-1].transpose(0, 1))
                band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
                _dispatch_bucket_gate_update(b_cat, band_E_cat, _collect_matched_pairs())
            else:
                all_prev_strat = False
        elif all_prev_fold:
            if Z_fused_cat is not None:
                Z_cat = Z_fused_cat
            else:
                _, K_f, r_f, pad_f, _ = states[0]["sketch_obj"]
                G_cat_p = torch.cat(G3_probe_list, dim=0)
                signs_cat = torch.cat([st["sketch_obj"][4].unsqueeze(0).expand(B, K_f) for st in states], dim=0)
                Z_cat = self._block_fold_apply(G_cat_p, sketch_axis, signs_cat, K_f, r_f, pad_f, sketch_dtype)
            Y_cat = self._unpack_sketch_batch([st["Y_prev"] for st in states], sketch_dtype)
            if Y_cat is None:
                Y_cat = torch.cat([self._unpack_sketch_cache(st["Y_prev"], sketch_dtype) for st in states], dim=1)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32)
            fs_cat = self._maybe_all_reduce_fs(fs_cat)
            b_cat = fs_cat.transpose(0, 1).clone()
            b_cat[:, 1:].sub_(fs_cat[:-1].transpose(0, 1))
            band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
            _dispatch_bucket_gate_update(b_cat, band_E_cat, _collect_matched_pairs())

        if (not same_prev_sketch) and (not all_prev_strat) and (not all_prev_fold):
            for i, st in enumerate(states):
                if st["Y_prev"] is not None:
                    Z = self._sketch_project(G3_probe_list[i], sketch_axis, st["sketch_obj"], sketch_dtype)
                    Y_prev = self._unpack_sketch_cache(st["Y_prev"], sketch_dtype)
                    fs = (Y_prev * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])
                    fs = self._maybe_all_reduce_fs(fs)
                    b_t = fs.transpose(0, 1).clone()
                    b_t[:, 1:].sub_(fs[:-1].transpose(0, 1))
                    if self.scale_norm_probe:
                        s_den = torch.minimum(st["m_norm_prev"], st["g_norm_prev"]).clamp_min(1e-12).unsqueeze(1)
                        b_t.div_(s_den)
                    bE_i = self._band_energies_from_Y(Y_prev) if self.energy_balance else None
                    cur_pid = st.get("Y_prev_pair_id", -1)
                    prev_pid = st.get("prev_probe_pair_id", -2)
                    mp_i = (not self.paired_sketch) or (st["sketch_obj"] is None) or (cur_pid == prev_pid)
                    st["prev_probe_pair_id"] = cur_pid
                    gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert_2d and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                    self._update_v2_gates_dense(
                        st, b_t, pool_groups=pool_groups, band_E=bE_i, gap_steps=gap_s, matched_pair=mp_i
                    )

        if is_expert_2d:
            g_max_list = torch.cat([st["g"].max(dim=1).values for st in states], dim=0).cpu().tolist()
            for i, st in enumerate(states):
                if st["Y_prev"] is not None and st["probe_count_int"] >= 3:
                    if g_max_list[i] < self.sleep_thresh:
                        st["sleep_streak_int"] += 1
                    else:
                        st["sleep_streak_int"] = 0

        # Optional Kronecker-Fisher update AFTER probe
        pr_list = pc_list = None
        if self.kronecker_fisher:
            pr_list, pc_list = [], []
            G_mom_list = []
            G3_eff_list = []
            b2 = self.kronecker_beta2
            for st, G3_i in zip(states, G3_list):
                G3f2 = G3_i.float().square()
                st["vr"].mul_(b2).add_(G3f2.mean(dim=2, keepdim=True), alpha=1.0 - b2)
                st["vc"].mul_(b2).add_(G3f2.mean(dim=1, keepdim=True), alpha=1.0 - b2)
                pr_c, pc_c = self._kronecker_precond(st["vr"], st["vc"], st["step"], g_bulk=st["g"][:, -1])
                pr_list.append(pr_c)
                pc_list.append(pc_c)
                G3_e = (G3_i.float() * pr_c * pc_c).to(G3_i.dtype)
                G3_eff_list.append(G3_e)
                G_mom_list.append(G3_e.squeeze(0) if pre_tr else _unsplit_from_batched(G3_e, orig_shape, num_heads, split_dim))
        else:
            G3_eff_list = G3_list
            G_mom_list = [G_t.T if pre_tr else G_t for _, G_t in chunk]

        # 2. Update momentum buffers & stack M_eff into ONE (P*B, m, n) 3D tensor
        if M_eff_fused_cat is not None:
            M_eff_cat = M_eff_fused_cat
        elif (not self.mom_int8) and (not self.mom_offload) and states[0]["M"].dtype == G_mom_list[0].dtype:
            M_list = [st["M"] for st in states]
            torch._foreach_mul_(M_list, beta)
            torch._foreach_add_(M_list, G_mom_list, alpha=1.0 - beta)
            if nesterov:
                M_eff_raw = torch._foreach_mul(M_list, beta)
                torch._foreach_add_(M_eff_raw, G_mom_list, alpha=1.0 - beta)
            else:
                M_eff_raw = M_list
            M_eff_cat = torch.cat(
                [me.unsqueeze(0) if pre_tr else _split_to_batched(me, num_heads, split_dim) for me in M_eff_raw],
                dim=0,
            )
            del M_eff_raw
        elif self.mom_int8 and self.use_triton_quant and (not self.mom_offload) and fused_int8_mom_nesterov is not None:
            M_eff_list = []
            for G_m, st in zip(G_mom_list, states):
                M_eff_full = fused_int8_mom_nesterov(
                    st["M"], G_m, beta=beta, nesterov=nesterov,
                    out_dtype=m_eff_dtype, mom_scale_bf16=self.mom_scale_bf16, use_triton=True,
                )
                M_eff_list.append(M_eff_full.unsqueeze(0) if pre_tr else _split_to_batched(M_eff_full, num_heads, split_dim))
            M_eff_cat = torch.cat(M_eff_list, dim=0)
            del M_eff_list
        else:
            M_eff_list = []
            for (p, _), G_m, st in zip(chunk, G_mom_list, states):
                M_full, needs_wb = self._read_mom(st, p, dev)
                M_full.mul_(beta).add_(G_m, alpha=1.0 - beta)
                if needs_wb:
                    self._write_mom(st, M_full)
                M_eff_full = M_full.mul(beta).add_(G_m, alpha=1.0 - beta) if nesterov else M_full
                M_eff_list.append(M_eff_full.unsqueeze(0) if pre_tr else _split_to_batched(M_eff_full, num_heads, split_dim))
                if needs_wb and nesterov:
                    del M_full
            M_eff_cat = torch.cat(M_eff_list, dim=0)
            del M_eff_list

        # 3. ONE 2-Buffer Streaming Tangent-Quintic / N3 Filtration across all P layers!
        g_cat = b_rec["g"].view(PB, Bw) if b_rec is not None else torch.cat([st["g"] for st in states], dim=0)
        w_cat = self._compute_v5_telescoping_weights(g_cat)
        s_obj, s_scale = self._make_sketch_index_or_matrix(sketch_dim, dev, sketch_dtype, sketch_cache, is_expert=is_expert_2d)
        sketch_fn = lambda T: self._sketch_project(T, sketch_axis, s_obj, sketch_dtype)
        eff_cmode = self._effective_v5_cascade_mode()
        pair_id_now = (self._global_step - 1) // 2

        if self.mode == "wavemuon_v5_1":
            Acc_cat, Y_all, frob_cat = n3_filtration_v5_1(
                M_eff_cat, w_cat, safety=self.ns_safety, bf16=self.bf16,
                sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                already_transposed=pre_tr, dist_group=self.dist_group,
                dist_mode=self.dist_mode, step0_precision=self.n3_step0_precision,
            )
        else:
            Acc_cat, Y_all, frob_cat = streaming_wavelet_filtration_v5(
                M_eff_cat, w_cat, cascade_mode=eff_cmode, safety=self.ns_safety,
                bf16=self.bf16, sketch_fn=sketch_fn, use_triton_syrk=self.use_triton_syrk,
                already_transposed=pre_tr,
            )
        del M_eff_cat

        # Update F_{t-1} scale norms for NEXT step (vectorized, ZERO full-matrix torch.cat!)
        if self.scale_norm_probe:
            if B == 1:
                gn_cat = torch.stack(torch._foreach_norm([g.squeeze(0) for g in G3_eff_list])).float()
            else:
                gn_cat = torch.cat(
                    [torch.linalg.vector_norm(g, dim=(1, 2), dtype=torch.float32) for g in G3_eff_list],
                    dim=0,
                )
            gn_cat = self._maybe_all_reduce_norm(gn_cat)
            st0_step = states[0]["step"]
            if all(st["step"] == st0_step for st in states[1:]):
                bc_m = max(1.0 - (beta ** st0_step), 1e-6)
                bc_eff = (bc_m * beta + (1.0 - beta)) if nesterov else bc_m
                m_new_cat = (frob_cat / bc_eff).clamp_min(1e-12)
            else:
                bc_vals = []
                for st in states:
                    bc_m = max(1.0 - (beta ** st["step"]), 1e-6)
                    bc_eff = (bc_m * beta + (1.0 - beta)) if nesterov else bc_m
                    bc_vals.extend([bc_eff] * B)
                bc_t = torch.tensor(bc_vals, dtype=torch.float32, device=dev)
                m_new_cat = (frob_cat / bc_t).clamp_min(1e-12)
            g_old_cat = torch.cat([st["g_norm_prev"] for st in states], dim=0)
            g_new_cat = torch.where(gn_cat > 1e-12, gn_cat, g_old_cat)
            torch._foreach_copy_([st["m_norm_prev"] for st in states], list(m_new_cat.split(B, dim=0)))
            torch._foreach_copy_([st["g_norm_prev"] for st in states], list(g_new_cat.split(B, dim=0)))

        # 4. Zero-lag sketch boost BEFORE packing Y_all
        warm_f = None
        if self.hp_warm_start:
            all_warm = all(st["probe_count_int"] >= 2 for st in states)
            if not all_warm:
                if all(st["probe_count_int"] < 2 for st in states):
                    warm_f = torch.zeros(PB, dtype=torch.float32, device=dev)
                else:
                    warm_f = torch.tensor(
                        [1.0 if st["probe_count_int"] >= 2 else 0.0 for st in states for _ in range(B)],
                        dtype=torch.float32,
                        device=dev,
                    )
        boost = self._compute_v5_sketch_boost(Y_all, g_cat, w_cat, warm_mask_f=warm_f)

        # Save lightweight (or int8) sketch cache per layer in ONE batched pack call!
        Y_packed = self._pack_sketch_cache(Y_all, use_sk_i8)
        if b_rec is not None:
            b_rec["Y_prev_cat"] = Y_packed
            for i, st in enumerate(states):
                st["sketch_obj"] = s_obj
                st["sketch_scale"] = s_scale
                st["Y_prev_pair_id"] = pair_id_now
                if isinstance(Y_packed, dict):
                    st["Y_prev"] = {
                        "int8": True,
                        "q": Y_packed["q"][:, i * B:(i + 1) * B],
                        "scale": Y_packed["scale"][:, i * B:(i + 1) * B],
                    }
                else:
                    st["Y_prev"] = Y_packed[:, i * B:(i + 1) * B]
        else:
            # For large slabs (>2 MB, e.g. 6.9B OLMoE), clone per-expert slices so sleeping
            # expert eviction frees memory immediately; for small MoEs, zero-copy views
            # eliminate O(P) eager kernel launches completely.
            if isinstance(Y_packed, dict):
                q_splits = Y_packed["q"].split(B, dim=1)
                s_splits = Y_packed["scale"].split(B, dim=1)
                clone_slab = bool(is_expert_2d and Y_packed["q"].numel() > 2_000_000)
                for i, st in enumerate(states):
                    st["sketch_obj"] = s_obj
                    st["sketch_scale"] = s_scale
                    st["Y_prev_pair_id"] = pair_id_now
                    st["Y_prev"] = {
                        "int8": True,
                        "q": q_splits[i].clone() if clone_slab else q_splits[i],
                        "scale": s_splits[i].clone() if clone_slab else s_splits[i],
                    }
                    if is_expert_2d:
                        st["last_active_step"] = self._global_step
            else:
                y_splits = Y_packed.split(B, dim=1)
                clone_slab = bool(is_expert_2d and (Y_packed.numel() * Y_packed.element_size()) > 2_000_000)
                for i, st in enumerate(states):
                    st["sketch_obj"] = s_obj
                    st["sketch_scale"] = s_scale
                    st["Y_prev_pair_id"] = pair_id_now
                    st["Y_prev"] = y_splits[i].clone() if clone_slab else y_splits[i]
                    if is_expert_2d:
                        st["last_active_step"] = self._global_step

        if boost is not None:
            batched_scale_inplace(Acc_cat, boost)

        # Optional post-NS Kronecker scaling + exact Frobenius norm restoration
        if self.kronecker_fisher and pr_list is not None:
            pr_cat = torch.cat(pr_list, dim=0)
            pc_cat = torch.cat(pc_list, dim=0)
            norm_spec = torch.linalg.vector_norm(Acc_cat, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            D_raw = Acc_cat.float() * pr_cat * pc_cat
            norm_raw = torch.linalg.vector_norm(D_raw, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            Acc_cat = (D_raw * (norm_spec / norm_raw).view(PB, 1, 1)).to(Acc_cat.dtype)

        if self.ph_rms_cap and num_heads > 1:
            u_key = tuple(id(p) for p, _ in chunk)
            self._apply_ph_rms_cap(Acc_cat, P, B, orig_shape, num_heads, split_dim, pool_groups, u_key=u_key)

        if self.cautious_rows:
            G_raw_cat = torch.cat(G3_list, dim=0)
            Acc_cat = self._apply_cautious_rows(Acc_cat, G_raw_cat)
            del G_raw_cat

        scale = self._scale_factor(m, n)
        p_list = [p for p, _ in chunk]
        Acc_out = Acc_cat.to(p_list[0].dtype) if Acc_cat.dtype != p_list[0].dtype else Acc_cat
        if pre_tr:
            d_list = [Acc_out[i].T for i in range(P)]
        else:
            d_list = [_unsplit_from_batched(Acc_out[i * B:(i + 1) * B], orig_shape, num_heads, split_dim) for i in range(P)]

        if self.anchor_decay > 0.0:
            for p, st in zip(p_list, states):
                self._apply_wd_or_anchor(p, st, lr, wd)
        elif wd != 0.0:
            torch._foreach_mul_(p_list, 1.0 - lr * wd)
        torch._foreach_add_(p_list, d_list, alpha=-lr * scale)

    @torch.no_grad()
    def _step_wavemuon_v2(
        self,
        p: torch.Tensor,
        G_t: torch.Tensor,
        lr: float,
        wd: float,
        beta: float,
        nesterov: bool,
        num_heads: int,
        split_dim: int,
        is_expert: bool,
        sketch_cache: dict,
        pool_groups: int = 1,
        step_already_incremented: bool = False,
    ):
        orig_shape = tuple(p.shape)
        G3 = _split_to_batched(G_t, num_heads, split_dim)  # (B, m, n)
        B, m, n = G3.shape
        dev = p.device

        # Canonical sketch along the LARGER dimension so sketch VRAM <= 3 * min(m,n) * r
        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m

        st = self._init_wavemuon_state(p, B, is_expert, pool_groups=pool_groups)
        if not step_already_incremented:
            st["step"] += 1

        # ---------------------------------------------------------------------
        # 1. MoE Per-Expert Zero-Grad Fast-Skip & Auto-Sleep Check
        # ---------------------------------------------------------------------
        nonzero_g = None
        if is_expert:
            if not step_already_incremented:
                self.moe_stats["total_expert_steps"] += B
            if B == 1:
                if not step_already_incremented:
                    wake_window = (
                        (st["step"] % self.sleep_probe_every) == 0
                        or ((st["step"] - 1) % self.sleep_probe_every) == 0
                    )
                    if st["sleep_streak_int"] >= self.sleep_patience and not wake_window:
                        self.moe_stats["sleep_skips"] += 1
                        return
            else:
                g_norms = torch.linalg.vector_norm(G3, dim=(1, 2), dtype=torch.float32)  # (B,)
                nonzero_g = g_norms > 1e-12
                if self.mode == "wavemuon_v4":
                    self._moe_gpu_zero_skips.append((~nonzero_g).sum())
                else:
                    n_zero = int((~nonzero_g).sum().item())
                    if n_zero > 0:
                        self.moe_stats["zero_grad_skips"] += n_zero
                        if n_zero == B:
                            return

        # ---------------------------------------------------------------------
        # 2. Zero-NS-Overhead Sketched Cross-Alignment Probe BEFORE updating M!
        # ---------------------------------------------------------------------
        bf16_ok = self.bf16 and p.is_cuda and torch.cuda.is_bf16_supported()
        sketch_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if p.is_cuda else torch.float32)

        if st["Y_prev"] is not None:
            if is_expert and B > 1 and self.mode == "wavemuon_v4" and self.sketch_mode == "stratified":
                # WaveMuon v4 Zero-Sync vectorized 3D MoE stratified gather (1/K HBM reads, ZERO .tolist()/dicts!)
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, 3, dtype=torch.float32, device=dev)
                band_E = torch.ones(B, 3, dtype=torch.float32, device=dev) if self.energy_balance else None
                probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1)
                if probe_idx.numel() > 0:
                    if "expert_class_idx" in st:
                        r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                        gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                        idx_tbl, mask_tbl, K_s = gtbl
                        Z_p = self._stratified_gather_apply(
                            G3[probe_idx], sketch_axis, st["expert_class_idx"][probe_idx], idx_tbl, mask_tbl, sketch_dtype
                        )
                        s_sc = float(K_s)
                    else:
                        Z_p = G3[probe_idx].to(sketch_dtype)
                        s_sc = 1.0
                    Y_p = st["Y_prev"][:, probe_idx]
                    fs_p = (Y_p * Z_p.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(s_sc)
                    fs_p = self._maybe_all_reduce_fs(fs_p)
                    bt_p = fs_p.transpose(0, 1).clone()
                    bt_p[:, 1:].sub_(fs_p[:2].transpose(0, 1))
                    b_t[probe_idx] = bt_p
                    if band_E is not None:
                        band_E[probe_idx] = self._band_energies_from_Y(Y_p)
                gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                g_max_b = st["g"].max(dim=1).values
                is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                st["sleep_streak"] = torch.where(
                    probe_mask,
                    torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                    st["sleep_streak"],
                )
            elif is_expert and B > 1 and self.mode == "wavemuon_v4" and self.sketch_mode == "block_fold":
                # WaveMuon v4 Zero-Sync vectorized 3D MoE probing (ZERO .tolist() / dicts!)
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, 3, dtype=torch.float32, device=dev)
                band_E = torch.ones(B, 3, dtype=torch.float32, device=dev) if self.energy_balance else None
                probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1)
                if probe_idx.numel() > 0:
                    if "expert_signs" in st:
                        K_f, r_f, pad_f = st["expert_fold_meta"]
                        Z_p = self._block_fold_apply(
                            G3[probe_idx], sketch_axis, st["expert_signs"][probe_idx], K_f, r_f, pad_f, sketch_dtype
                        )
                    else:
                        Z_p = G3[probe_idx].to(sketch_dtype)
                    Y_p = st["Y_prev"][:, probe_idx]
                    fs_p = (Y_p * Z_p.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32)
                    fs_p = self._maybe_all_reduce_fs(fs_p)
                    bt_p = fs_p.transpose(0, 1).clone()
                    bt_p[:, 1:].sub_(fs_p[:2].transpose(0, 1))
                    b_t[probe_idx] = bt_p
                    if band_E is not None:
                        band_E[probe_idx] = self._band_energies_from_Y(Y_p)
                gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                g_max_b = st["g"].max(dim=1).values
                is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                st["sleep_streak"] = torch.where(
                    probe_mask,
                    torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                    st["sleep_streak"],
                )
            elif is_expert and B > 1 and self.mode in ("wavemuon_v3", "wavemuon_v4") and "expert_sketches" in st:
                # Persistent per-expert probing (v3 stratified / fallback)
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, 3, dtype=torch.float32, device=dev)
                band_E = torch.ones(B, 3, dtype=torch.float32, device=dev) if self.energy_balance else None
                if probe_mask.any():
                    probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                    groups_by_sk: Dict[int, Tuple[object, float, int, int, List[int]]] = {}
                    for ei in probe_idx:
                        s_o, s_sc, ms_e, ns_e = st["expert_sketches"][ei]
                        skey = id(s_o)
                        if skey not in groups_by_sk:
                            groups_by_sk[skey] = (s_o, s_sc, ms_e, ns_e, [ei])
                        else:
                            groups_by_sk[skey][4].append(ei)
                    Y_prev = st["Y_prev"]
                    for s_o, s_sc, ms_e, ns_e, e_list in groups_by_sk.values():
                        idx_t = torch.tensor(e_list, dtype=torch.long, device=dev)
                        Z_g = self._sketch_project(G3[idx_t], sketch_axis, s_o, sketch_dtype)
                        Y_g = Y_prev[:, idx_t, :ms_e, :ns_e]
                        fs_g = (Y_g * Z_g.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(s_sc)
                        fs_g = self._maybe_all_reduce_fs(fs_g)
                        bt_g = fs_g.transpose(0, 1).clone()
                        bt_g[:, 1:].sub_(fs_g[:2].transpose(0, 1))
                        b_t[idx_t] = bt_g
                        if band_E is not None:
                            band_E[idx_t] = self._band_energies_from_Y(Y_g)
                gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                g_max_b = st["g"].max(dim=1).values
                is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 3)
                st["sleep_streak"] = torch.where(
                    probe_mask,
                    torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                    st["sleep_streak"],
                )
            else:
                Z = self._sketch_project(G3, sketch_axis, st["sketch_obj"], sketch_dtype)  # (B, ms, ns)
                Y_prev = st["Y_prev"]  # (3, B, ms, ns)
                fs = (Y_prev * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])
                fs = self._maybe_all_reduce_fs(fs)
                b_t = fs.transpose(0, 1).clone()  # (B, 3)
                b_t[:, 1:].sub_(fs[:2].transpose(0, 1))
                band_E = self._band_energies_from_Y(Y_prev) if self.energy_balance else None
                if is_expert and B > 1:
                    probe_mask = nonzero_g & st["prev_computed"]
                    gap_t = (self._global_step - st["last_active_step_t"]).clamp_min(1) if self.gap_aware_moe else None
                    self._update_v2_gates_batched(st, b_t, active_mask=probe_mask, band_E=band_E, gap_steps=gap_t)
                    g_max_b = st["g"].max(dim=1).values
                    is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= (3 if self.mode == "wavemuon_v4" else 5))
                    st["sleep_streak"] = torch.where(
                        probe_mask,
                        torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                        st["sleep_streak"],
                    )
                else:
                    gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                    self._update_v2_gates_dense(st, b_t, pool_groups=pool_groups, band_E=band_E, gap_steps=gap_s)
                    if is_expert:
                        min_pc_sleep = 3 if self.mode == "wavemuon_v4" else 5
                        check_sleep = (st["probe_count_int"] >= min_pc_sleep) and (True if self.mode == "wavemuon_v4" else (st["step"] % 2 == 0))
                        if check_sleep:
                            if float(st["g"].max().item()) < self.sleep_thresh:
                                st["sleep_streak_int"] += 1
                            else:
                                st["sleep_streak_int"] = 0

        # ---------------------------------------------------------------------
        # 3. Momentum EMA + Nesterov Lookahead (supports fp32, bf16, offload, int8!)
        # ---------------------------------------------------------------------
        M_full, needs_wb = self._read_mom(st, p, dev)
        if is_expert and B > 1:
            M3 = _split_to_batched(M_full, num_heads, split_dim)
            act = nonzero_g.view(B, 1, 1)
            M3_upd = M3.mul(beta).add_(G3, alpha=1.0 - beta)
            M3_new = torch.where(act, M3_upd, M3)
            del M3_upd
            M_full.copy_(_unsplit_from_batched(M3_new, orig_shape, num_heads, split_dim))
            if needs_wb:
                self._write_mom(st, M_full)
                del M_full
            M_eff3 = (M3_new.mul(beta).add_(G3, alpha=1.0 - beta)) if nesterov else M3_new
            del M3_new
        else:
            M_full.mul_(beta).add_(G_t, alpha=1.0 - beta)
            if needs_wb:
                self._write_mom(st, M_full)
            M_eff_full = M_full.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M_full
            if needs_wb and nesterov:
                del M_full
            M_eff3 = _split_to_batched(M_eff_full, num_heads, split_dim)
            if needs_wb and nesterov:
                del M_eff_full

        # Check Auto-Sleep for fused 3D MoE experts (B > 1).
        active_idx = None
        if is_expert and B > 1:
            wake_window = (
                (st["step"] % self.sleep_probe_every) == 0
                or ((st["step"] - 1) % self.sleep_probe_every) == 0
            )
            sleeping = nonzero_g & (st["sleep_streak"] >= self.sleep_patience) & (not wake_window)
            compute_mask = nonzero_g & (~sleeping)
            if self.mode == "wavemuon_v4":
                self._moe_gpu_sleep_skips.append(sleeping.sum())
                active_idx = compute_mask.nonzero(as_tuple=False).squeeze(-1)
                n_comp = active_idx.numel()
                if n_comp == 0:
                    return
                if n_comp == B:
                    active_idx = None
            else:
                n_sleep = int(sleeping.sum().item())
                if n_sleep > 0:
                    self.moe_stats["sleep_skips"] += n_sleep
                    if n_sleep == B:
                        if self.mode != "wavemuon_v3":
                            st["prev_computed"].fill_(False)
                        return
                n_comp = int(compute_mask.sum().item())
                if n_comp == 0:
                    if self.mode != "wavemuon_v3":
                        st["prev_computed"].fill_(False)
                    return
                if n_comp < B:
                    active_idx = compute_mask.nonzero(as_tuple=False).squeeze(-1)

        # ---------------------------------------------------------------------
        # 4. Zero-Extra-Matmul 3-Band Monotone Filtration
        # ---------------------------------------------------------------------
        s_obj, s_scale = self._make_sketch_index_or_matrix(sketch_dim, dev, sketch_dtype, sketch_cache)

        if active_idx is not None:
            # Fused 3D MoE sparse sub-batch path: run NS ONLY on active_idx experts!
            M_sub = M_eff3[active_idx]
            del M_eff3
            F0_a, F1_a, F2_a = self._filtration_3band(M_sub)
            del M_sub
            Y0_a = self._sketch_project(F0_a, sketch_axis, s_obj, sketch_dtype)
            Y1_a = self._sketch_project(F1_a, sketch_axis, s_obj, sketch_dtype)
            Y2_a = self._sketch_project(F2_a, sketch_axis, s_obj, sketch_dtype)
            ms_a, ns_a = Y0_a.size(1), Y0_a.size(2)
            if self.mode == "wavemuon_v4" and self.sketch_mode == "stratified":
                r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                if gtbl is not None:
                    r_max = gtbl[0].size(1)
                    ms_buf = m if sketch_axis == 2 else r_max
                    ns_buf = r_max if sketch_axis == 2 else n
                    if st["Y_prev"] is None:
                        st["Y_prev"] = torch.zeros((3, B, ms_buf, ns_buf), device=dev, dtype=sketch_dtype)
                    if "expert_class_idx" not in st:
                        st["expert_class_idx"] = torch.zeros(B, dtype=torch.long, device=dev)
                    if ms_a < ms_buf or ns_a < ns_buf:
                        st["Y_prev"][:, active_idx].zero_()
                    st["Y_prev"][0, active_idx, :ms_a, :ns_a] = Y0_a
                    st["Y_prev"][1, active_idx, :ms_a, :ns_a] = Y1_a
                    st["Y_prev"][2, active_idx, :ms_a, :ns_a] = Y2_a
                    st["expert_class_idx"][active_idx] = self._strat_class_id(s_obj)
                else:
                    if st["Y_prev"] is None:
                        st["Y_prev"] = torch.zeros((3, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                    st["Y_prev"][0, active_idx] = Y0_a
                    st["Y_prev"][1, active_idx] = Y1_a
                    st["Y_prev"][2, active_idx] = Y2_a
                st["prev_computed"] = st["prev_computed"] | compute_mask
                st["last_active_step_t"][active_idx] = self._global_step
            elif self.mode == "wavemuon_v4" and self.sketch_mode == "block_fold":
                if st["Y_prev"] is None:
                    st["Y_prev"] = torch.zeros((3, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                st["Y_prev"][0, active_idx] = Y0_a
                st["Y_prev"][1, active_idx] = Y1_a
                st["Y_prev"][2, active_idx] = Y2_a
                if s_obj is not None:
                    _, K_f, r_f, pad_f, signs = s_obj
                    if "expert_signs" not in st:
                        st["expert_signs"] = torch.ones((B, K_f), device=dev, dtype=sketch_dtype)
                        st["expert_fold_meta"] = (K_f, r_f, pad_f)
                    st["expert_signs"][active_idx] = signs
                st["prev_computed"] = st["prev_computed"] | compute_mask
                st["last_active_step_t"][active_idx] = self._global_step
            elif self.mode in ("wavemuon_v3", "wavemuon_v4"):
                ms_max = m if sketch_axis == 2 else min(m, ms_a + 16)
                ns_max = n if sketch_axis == 1 else min(n, ns_a + 16)
                if st["Y_prev"] is None or st["Y_prev"].size(2) < ms_a or st["Y_prev"].size(3) < ns_a:
                    old_Y = st["Y_prev"]
                    new_ms = max(ms_max, ms_a, old_Y.size(2) if old_Y is not None else 0)
                    new_ns = max(ns_max, ns_a, old_Y.size(3) if old_Y is not None else 0)
                    Y_buf = torch.zeros((3, B, new_ms, new_ns), device=dev, dtype=sketch_dtype)
                    if old_Y is not None:
                        Y_buf[:, :, :old_Y.size(2), :old_Y.size(3)] = old_Y
                    st["Y_prev"] = Y_buf
                if "expert_sketches" not in st:
                    st["expert_sketches"] = [None] * B
                st["Y_prev"][0, active_idx, :ms_a, :ns_a] = Y0_a
                st["Y_prev"][1, active_idx, :ms_a, :ns_a] = Y1_a
                st["Y_prev"][2, active_idx, :ms_a, :ns_a] = Y2_a
                sk_rec = (s_obj, s_scale, ms_a, ns_a)
                for ei in active_idx.tolist():
                    st["expert_sketches"][ei] = sk_rec
                st["prev_computed"] = st["prev_computed"] | compute_mask
                if "last_active_step_t" in st:
                    st["last_active_step_t"][active_idx] = self._global_step
            else:
                Y_full = torch.zeros((3, B, ms_a, ns_a), device=dev, dtype=sketch_dtype)
                Y_full[0, active_idx] = Y0_a
                Y_full[1, active_idx] = Y1_a
                Y_full[2, active_idx] = Y2_a
                st["sketch_obj"] = s_obj
                st["sketch_scale"] = s_scale
                st["Y_prev"] = Y_full
                st["prev_computed"] = compute_mask

            g_a = st["g"][active_idx]  # (Ba, 3)
            Ba = g_a.size(0)
            c0_f = g_a[:, 0] - g_a[:, 1]
            c1_f = g_a[:, 1] - g_a[:, 2]
            c2_f = g_a[:, 2]
            if self.redist_max > 1.0 and self.sketch_redist_norm:
                # v4.1 Pre-Multiplied Redistribution Epilogue (Lean 4 premul_boost_telescoping_exact):
                # compute boost from L2-hot sketches BEFORE touching full F0/F1/F2!
                g_max = g_a.max(dim=1).values
                w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
                if self.hp_warm_start:
                    w_conf = w_conf * (st["probe_count"][active_idx] >= 2).to(torch.float32)
                c0y = c0_f.view(Ba, 1, 1).to(Y0_a.dtype)
                c1y = c1_f.view(Ba, 1, 1).to(Y0_a.dtype)
                c2y = c2_f.view(Ba, 1, 1).to(Y0_a.dtype)
                Y_d = Y0_a.mul(c0y).addcmul_(Y1_a, c1y).addcmul_(Y2_a, c2y)
                norm_f2 = torch.linalg.vector_norm(Y2_a, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
                norm_d = torch.linalg.vector_norm(Y_d, dim=(1, 2), dtype=torch.float32)
                r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
                boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
                c0 = (c0_f * boost).view(Ba, 1, 1).to(F0_a.dtype)
                c1 = (c1_f * boost).view(Ba, 1, 1).to(F0_a.dtype)
                c2 = (c2_f * boost).view(Ba, 1, 1).to(F0_a.dtype)
                F0_a = self._apply_telescoping_epilogue(F0_a, F1_a, F2_a, c0, c1, c2)
            else:
                norm_f2 = None
                if self.redist_max > 1.0:
                    norm_f2 = torch.linalg.vector_norm(F2_a, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
                c0 = c0_f.view(Ba, 1, 1).to(F0_a.dtype)
                c1 = c1_f.view(Ba, 1, 1).to(F0_a.dtype)
                c2 = c2_f.view(Ba, 1, 1).to(F0_a.dtype)
                F0_a = self._apply_telescoping_epilogue(F0_a, F1_a, F2_a, c0, c1, c2)
                if self.redist_max > 1.0:
                    g_max = g_a.max(dim=1).values
                    w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
                    if self.hp_warm_start:
                        w_conf = w_conf * (st["probe_count"][active_idx] >= 2).to(torch.float32)
                    norm_d = torch.linalg.vector_norm(F0_a, dim=(1, 2), dtype=torch.float32)
                    r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
                    boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
                    F0_a.mul_(boost.to(F0_a.dtype).view(Ba, 1, 1))
            scale = self._scale_factor(m, n)
            p_act = p[active_idx]
            if wd != 0.0:
                p_act = p_act.mul(1.0 - lr * wd)
            p[active_idx] = p_act.add(F0_a.to(p.dtype), alpha=-lr * scale)
            return

        F0, F1, F2 = self._filtration_3band(M_eff3)

        # Save lightweight sketch of (F0, F1, F2) for NEXT step's zero-NS probe!
        Y0 = self._sketch_project(F0, sketch_axis, s_obj, sketch_dtype)
        Y1 = self._sketch_project(F1, sketch_axis, s_obj, sketch_dtype)
        Y2 = self._sketch_project(F2, sketch_axis, s_obj, sketch_dtype)
        st["sketch_obj"] = s_obj
        st["sketch_scale"] = s_scale
        st["Y_prev"] = torch.stack((Y0, Y1, Y2), dim=0)
        if is_expert:
            st["last_active_step"] = self._global_step
            if B > 1:
                st["prev_computed"].fill_(True)
                if "last_active_step_t" in st:
                    st["last_active_step_t"].fill_(self._global_step)
                if self.mode == "wavemuon_v4" and self.sketch_mode == "stratified":
                    r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
                    gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
                    if gtbl is not None:
                        r_max = gtbl[0].size(1)
                        ms_buf = m if sketch_axis == 2 else r_max
                        ns_buf = r_max if sketch_axis == 2 else n
                        if Y0.size(1) < ms_buf or Y0.size(2) < ns_buf:
                            Y_buf = torch.zeros((3, B, ms_buf, ns_buf), device=dev, dtype=sketch_dtype)
                            Y_buf[0, :, :Y0.size(1), :Y0.size(2)] = Y0
                            Y_buf[1, :, :Y1.size(1), :Y1.size(2)] = Y1
                            Y_buf[2, :, :Y2.size(1), :Y2.size(2)] = Y2
                            st["Y_prev"] = Y_buf
                        st["expert_class_idx"] = torch.full((B,), self._strat_class_id(s_obj), dtype=torch.long, device=dev)
                elif self.mode == "wavemuon_v4" and self.sketch_mode == "block_fold":
                    if s_obj is not None:
                        _, K_f, r_f, pad_f, signs = s_obj
                        st["expert_signs"] = signs.unsqueeze(0).expand(B, K_f).clone()
                        st["expert_fold_meta"] = (K_f, r_f, pad_f)
                elif self.mode in ("wavemuon_v3", "wavemuon_v4"):
                    st["expert_sketches"] = [(s_obj, s_scale, Y0.size(1), Y0.size(2))] * B

        # ---------------------------------------------------------------------
        # 5. In-Place Telescoping Gated Reconstruction (Pre-Multiplied Boost!)
        # ---------------------------------------------------------------------
        g = st["g"]  # (B, 3)
        c0_f = g[:, 0] - g[:, 1]
        c1_f = g[:, 1] - g[:, 2]
        c2_f = g[:, 2]
        if self.redist_max > 1.0 and self.sketch_redist_norm:
            g_max = g.max(dim=1).values  # (B,)
            w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
            if self.hp_warm_start:
                if is_expert and B > 1:
                    w_conf = w_conf * (st["probe_count"] >= 2).to(torch.float32)
                elif st["probe_count_int"] < 2:
                    w_conf.zero_()
            c0y = c0_f.view(B, 1, 1).to(Y0.dtype)
            c1y = c1_f.view(B, 1, 1).to(Y0.dtype)
            c2y = c2_f.view(B, 1, 1).to(Y0.dtype)
            Y_d = Y0.mul(c0y).addcmul_(Y1, c1y).addcmul_(Y2, c2y)
            norm_f2 = torch.linalg.vector_norm(Y2, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            norm_d = torch.linalg.vector_norm(Y_d, dim=(1, 2), dtype=torch.float32)
            r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
            boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
            c0 = (c0_f * boost).view(B, 1, 1).to(F0.dtype)
            c1 = (c1_f * boost).view(B, 1, 1).to(F0.dtype)
            c2 = (c2_f * boost).view(B, 1, 1).to(F0.dtype)
            F0 = self._apply_telescoping_epilogue(F0, F1, F2, c0, c1, c2)
        else:
            norm_f2 = None
            if self.redist_max > 1.0:
                norm_f2 = torch.linalg.vector_norm(F2, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            c0 = c0_f.view(B, 1, 1).to(F0.dtype)
            c1 = c1_f.view(B, 1, 1).to(F0.dtype)
            c2 = c2_f.view(B, 1, 1).to(F0.dtype)
            F0 = self._apply_telescoping_epilogue(F0, F1, F2, c0, c1, c2)
            if self.redist_max > 1.0:
                g_max = g.max(dim=1).values  # (B,)
                w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
                if self.hp_warm_start:
                    if is_expert and B > 1:
                        w_conf = w_conf * (st["probe_count"] >= 2).to(torch.float32)
                    elif st["probe_count_int"] < 2:
                        w_conf.zero_()
                norm_d = torch.linalg.vector_norm(F0, dim=(1, 2), dtype=torch.float32)
                r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
                boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
                F0.mul_(boost.to(F0.dtype).view(B, 1, 1))

        if self.ph_rms_cap and num_heads > 1:
            self._apply_ph_rms_cap(F0, 1, B, orig_shape, num_heads, split_dim, pool_groups, u_key=id(p))

        delta = _unsplit_from_batched(F0, orig_shape, num_heads, split_dim)

        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        scale = self._scale_factor(m, n)
        p.add_(delta.to(p.dtype), alpha=-lr * scale)

    @torch.no_grad()
    def _step_bucketed_wavemuon(
        self,
        chunk: List[Tuple[torch.Tensor, torch.Tensor]],
        lr: float,
        wd: float,
        beta: float,
        nesterov: bool,
        num_heads: int,
        split_dim: int,
        pool_groups: int,
        sketch_cache: dict,
        is_expert_2d: bool = False,
        step_already_incremented: bool = False,
    ):
        """
        VRAM-bounded cross-layer chunked shape bucketing for dense, per-head, and (in v4)
        awake 2D MoE expert WaveMuon parameters. Stacks P identically shaped parameters into
        ONE batched 3D Newton-Schulz + sketch + telescoping pass while keeping per-layer
        state & Hierarchical EB strictly layer-local. Produces mathematically identical
        updates to unbucketed per-layer execution.
        """
        P = len(chunk)
        p0, G0 = chunk[0]
        orig_shape = tuple(p0.shape)
        G0_3 = _split_to_batched(G0, num_heads, split_dim)
        B, m, n = G0_3.shape
        dev = p0.device
        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m
        bf16_ok = self.bf16 and p0.is_cuda and torch.cuda.is_bf16_supported()
        sketch_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if p0.is_cuda else torch.float32)

        states = []
        G3_list = [G0_3]
        for idx, (p, G_t) in enumerate(chunk):
            st = self._init_wavemuon_state(p, B, is_expert=is_expert_2d, pool_groups=pool_groups)
            if not step_already_incremented:
                st["step"] += 1
            states.append(st)
            if idx > 0:
                G3_list.append(_split_to_batched(G_t, num_heads, split_dim))

        # Bind zero-copy contiguous (P, B, 3) bucket state for static dense/per-head chunks
        b_rec = None if is_expert_2d else self._get_or_bind_bucket_state(chunk, states, B, pool_groups)

        # 1. Batched cross-step sketched probe BEFORE updating M
        all_have_prev = all(st["Y_prev"] is not None for st in states)
        same_prev_sketch = all_have_prev and all(
            (st["sketch_obj"] is states[0]["sketch_obj"]) and (st["sketch_scale"] == states[0]["sketch_scale"])
            for st in states[1:]
        )
        all_prev_fold = (
            all_have_prev
            and (not same_prev_sketch)
            and self.sketch_mode == "block_fold"
            and all(st["sketch_obj"] is not None for st in states)
        )
        all_prev_strat = (
            all_have_prev
            and (not same_prev_sketch)
            and self.sketch_mode == "stratified"
            and all(st["sketch_obj"] is not None for st in states)
        )

        def _dispatch_bucket_gate_update(b_cat_in: torch.Tensor, band_E_in: Optional[torch.Tensor]):
            if b_rec is not None:
                if self._update_v2_gates_bucketed(b_rec, states, b_cat_in, pool_groups=pool_groups, band_E_cat=band_E_in):
                    return
            elif is_expert_2d and B == 1:
                self._update_v2_gates_2d_experts_bucketed(states, b_cat_in, band_E_cat=band_E_in)
                return
            for i, st in enumerate(states):
                gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert_2d and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                bE_i = band_E_in[i * B:(i + 1) * B] if band_E_in is not None else None
                self._update_v2_gates_dense(st, b_cat_in[i * B:(i + 1) * B], pool_groups=pool_groups, band_E=bE_i, gap_steps=gap_s)

        if same_prev_sketch:
            G_cat = torch.cat(G3_list, dim=0)  # (P*B, m, n)
            Z_cat = self._sketch_project(G_cat, sketch_axis, states[0]["sketch_obj"], sketch_dtype)
            if b_rec is not None and b_rec["Y_prev_cat"] is not None and b_rec["Y_prev_cat"].size(1) == P * B:
                Y_cat = b_rec["Y_prev_cat"]
            else:
                Y_cat = torch.cat([st["Y_prev"] for st in states], dim=1)  # (3, P*B, ms, ns)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(states[0]["sketch_scale"])
            fs_cat = self._maybe_all_reduce_fs(fs_cat)
            b_cat = fs_cat.transpose(0, 1).clone()  # (P*B, 3)
            b_cat[:, 1:].sub_(fs_cat[:2].transpose(0, 1))
            band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
            _dispatch_bucket_gate_update(b_cat, band_E_cat)
        elif all_prev_strat and all(st["Y_prev"].shape == states[0]["Y_prev"].shape for st in states[1:]):
            # Awake 2D experts from different past steps share uniform stratified shape -> ONE vectorized gather!
            r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
            gtbl = self._get_stratified_gather_table(sketch_dim, min(r_req, sketch_dim), dev)
            idx_tbl, mask_tbl, K_s = gtbl
            G_cat = torch.cat(G3_list, dim=0)
            cids = torch.tensor([self._strat_class_id(st["sketch_obj"]) for st in states for _ in range(B)], dtype=torch.long, device=dev)
            Z_cat = self._stratified_gather_apply(G_cat, sketch_axis, cids, idx_tbl, mask_tbl, sketch_dtype)
            Y_cat = torch.cat([st["Y_prev"] for st in states], dim=1)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(float(K_s))
            fs_cat = self._maybe_all_reduce_fs(fs_cat)
            b_cat = fs_cat.transpose(0, 1).clone()
            b_cat[:, 1:].sub_(fs_cat[:2].transpose(0, 1))
            band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
            _dispatch_bucket_gate_update(b_cat, band_E_cat)
        elif all_prev_fold:
            # Awake 2D experts from different past steps share identical (K, r, pad) -> ONE vectorized matmul!
            _, K_f, r_f, pad_f, _ = states[0]["sketch_obj"]
            G_cat = torch.cat(G3_list, dim=0)
            signs_cat = torch.cat([st["sketch_obj"][4].unsqueeze(0).expand(B, K_f) for st in states], dim=0)
            Z_cat = self._block_fold_apply(G_cat, sketch_axis, signs_cat, K_f, r_f, pad_f, sketch_dtype)
            Y_cat = torch.cat([st["Y_prev"] for st in states], dim=1)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32)
            fs_cat = self._maybe_all_reduce_fs(fs_cat)
            b_cat = fs_cat.transpose(0, 1).clone()
            b_cat[:, 1:].sub_(fs_cat[:2].transpose(0, 1))
            band_E_cat = self._band_energies_from_Y(Y_cat) if self.energy_balance else None
            _dispatch_bucket_gate_update(b_cat, band_E_cat)
        else:
            for i, st in enumerate(states):
                if st["Y_prev"] is not None:
                    Z = self._sketch_project(G3_list[i], sketch_axis, st["sketch_obj"], sketch_dtype)
                    Y_prev = st["Y_prev"]
                    fs = (Y_prev * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])
                    fs = self._maybe_all_reduce_fs(fs)
                    b_t = fs.transpose(0, 1).clone()
                    b_t[:, 1:].sub_(fs[:2].transpose(0, 1))
                    bE_i = self._band_energies_from_Y(Y_prev) if self.energy_balance else None
                    gap_s = max(1, self._global_step - st["last_active_step"]) if (is_expert_2d and self.gap_aware_moe and st["last_active_step"] > 0) else 1
                    self._update_v2_gates_dense(st, b_t, pool_groups=pool_groups, band_E=bE_i, gap_steps=gap_s)

        if is_expert_2d:
            # Batched 2D expert sleep-streak update (single tiny sync at chunk end)
            g_max_list = torch.cat([st["g"].max(dim=1).values for st in states], dim=0).cpu().tolist()
            min_pc_sleep = 3 if self.mode == "wavemuon_v4" else 5
            for i, st in enumerate(states):
                if st["Y_prev"] is not None and st["probe_count_int"] >= min_pc_sleep and (True if self.mode == "wavemuon_v4" else (st["step"] % 2 == 0)):
                    if g_max_list[i] < self.sleep_thresh:
                        st["sleep_streak_int"] += 1
                    else:
                        st["sleep_streak_int"] = 0

        # 2. Update momentum buffers & stack M_eff into ONE (P*B, m, n) 3D tensor
        # Fast fused multi-tensor `_foreach` path when momentum is live GPU tensor matching grad dtype
        if (not self.mom_int8) and (not self.mom_offload) and states[0]["M"].dtype == chunk[0][1].dtype:
            M_list = [st["M"] for st in states]
            G_list = [G_t for _, G_t in chunk]
            torch._foreach_mul_(M_list, beta)
            torch._foreach_add_(M_list, G_list, alpha=1.0 - beta)
            if nesterov:
                M_eff_raw = torch._foreach_mul(M_list, beta)
                torch._foreach_add_(M_eff_raw, G_list, alpha=1.0 - beta)
            else:
                M_eff_raw = M_list
            M_eff_cat = torch.cat([_split_to_batched(me, num_heads, split_dim) for me in M_eff_raw], dim=0)
            del M_eff_raw
        else:
            M_eff_list = []
            for (p, G_t), st in zip(chunk, states):
                M_full, needs_wb = self._read_mom(st, p, dev)
                M_full.mul_(beta).add_(G_t, alpha=1.0 - beta)
                if needs_wb:
                    self._write_mom(st, M_full)
                M_eff_full = M_full.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M_full
                M_eff_list.append(_split_to_batched(M_eff_full, num_heads, split_dim))
                if needs_wb and nesterov:
                    del M_full
            M_eff_cat = torch.cat(M_eff_list, dim=0)  # (P*B, m, n)
            del M_eff_list

        # 3. ONE batched 3D 15-matmul filtration pass across all P layers!
        F0, F1, F2 = self._filtration_3band(M_eff_cat)
        del M_eff_cat

        # 4. ONE batched sketch projection & zero-copy cache split per layer
        s_obj, s_scale = self._make_sketch_index_or_matrix(sketch_dim, dev, sketch_dtype, sketch_cache)
        Y0_cat = self._sketch_project(F0, sketch_axis, s_obj, sketch_dtype)
        Y1_cat = self._sketch_project(F1, sketch_axis, s_obj, sketch_dtype)
        Y2_cat = self._sketch_project(F2, sketch_axis, s_obj, sketch_dtype)
        Y_all = torch.stack((Y0_cat, Y1_cat, Y2_cat), dim=0)  # (3, P*B, ms, ns)
        if b_rec is not None:
            b_rec["Y_prev_cat"] = Y_all
            for i, st in enumerate(states):
                st["sketch_obj"] = s_obj
                st["sketch_scale"] = s_scale
                st["Y_prev"] = Y_all[:, i * B:(i + 1) * B]
        else:
            for i, st in enumerate(states):
                st["sketch_obj"] = s_obj
                st["sketch_scale"] = s_scale
                st["Y_prev"] = Y_all[:, i * B:(i + 1) * B].contiguous()
                if is_expert_2d:
                    st["last_active_step"] = self._global_step

        # 5. ONE batched telescoping + pre-multiplied redistribution + warm-started Per-Head cap pass!
        g_cat = b_rec["g"].view(P * B, 3) if b_rec is not None else torch.cat([st["g"] for st in states], dim=0)
        PB = P * B
        c0_f = g_cat[:, 0] - g_cat[:, 1]
        c1_f = g_cat[:, 1] - g_cat[:, 2]
        c2_f = g_cat[:, 2]
        if self.redist_max > 1.0 and self.sketch_redist_norm:
            g_max = g_cat.max(dim=1).values
            w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
            if self.hp_warm_start:
                all_warm = all(st["probe_count_int"] >= 2 for st in states)
                if not all_warm:
                    if all(st["probe_count_int"] < 2 for st in states):
                        w_conf.zero_()
                    else:
                        can_r = torch.tensor(
                            [1.0 if st["probe_count_int"] >= 2 else 0.0 for st in states for _ in range(B)],
                            dtype=torch.float32,
                            device=dev,
                        )
                        w_conf = w_conf * can_r
            c0y = c0_f.view(PB, 1, 1).to(Y0_cat.dtype)
            c1y = c1_f.view(PB, 1, 1).to(Y0_cat.dtype)
            c2y = c2_f.view(PB, 1, 1).to(Y0_cat.dtype)
            Y_d = Y0_cat.mul(c0y).addcmul_(Y1_cat, c1y).addcmul_(Y2_cat, c2y)
            norm_f2 = torch.linalg.vector_norm(Y2_cat, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            norm_d = torch.linalg.vector_norm(Y_d, dim=(1, 2), dtype=torch.float32)
            r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
            boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
            c0 = (c0_f * boost).view(PB, 1, 1).to(F0.dtype)
            c1 = (c1_f * boost).view(PB, 1, 1).to(F0.dtype)
            c2 = (c2_f * boost).view(PB, 1, 1).to(F0.dtype)
            F0 = self._apply_telescoping_epilogue(F0, F1, F2, c0, c1, c2)
        else:
            norm_f2 = None
            if self.redist_max > 1.0:
                norm_f2 = torch.linalg.vector_norm(F2, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12)
            c0 = c0_f.view(PB, 1, 1).to(F0.dtype)
            c1 = c1_f.view(PB, 1, 1).to(F0.dtype)
            c2 = c2_f.view(PB, 1, 1).to(F0.dtype)
            F0 = self._apply_telescoping_epilogue(F0, F1, F2, c0, c1, c2)
            if self.redist_max > 1.0:
                g_max = g_cat.max(dim=1).values
                w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
                if self.hp_warm_start and not all(st["probe_count_int"] >= 2 for st in states):
                    if all(st["probe_count_int"] < 2 for st in states):
                        w_conf.zero_()
                    else:
                        can_r = torch.tensor(
                            [1.0 if st["probe_count_int"] >= 2 else 0.0 for st in states for _ in range(B)],
                            dtype=torch.float32,
                            device=dev,
                        )
                        w_conf = w_conf * can_r
                norm_d = torch.linalg.vector_norm(F0, dim=(1, 2), dtype=torch.float32)
                r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
                boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
                F0.mul_(boost.to(F0.dtype).view(PB, 1, 1))

        if self.ph_rms_cap and num_heads > 1:
            u_key = tuple(id(p) for p, _ in chunk)
            self._apply_ph_rms_cap(F0, P, B, orig_shape, num_heads, split_dim, pool_groups, u_key=u_key)

        scale = self._scale_factor(m, n)
        p_list = [p for p, _ in chunk]
        if F0.dtype != p_list[0].dtype:
            F0_out = F0.to(p_list[0].dtype)
        else:
            F0_out = F0
        d_list = [_unsplit_from_batched(F0_out[i * B:(i + 1) * B], orig_shape, num_heads, split_dim) for i in range(P)]
        if wd != 0.0:
            torch._foreach_mul_(p_list, 1.0 - lr * wd)
        torch._foreach_add_(p_list, d_list, alpha=-lr * scale)

    @torch.no_grad()
    def _step_bucketed_muon(
        self,
        chunk: List[Tuple[torch.Tensor, torch.Tensor]],
        lr: float,
        wd: float,
        beta: float,
        nesterov: bool,
        num_heads: int,
        split_dim: int,
    ):
        """
        Apples-to-apples VRAM-bounded cross-layer chunked shape bucketing for vanilla Muon NS5
        (supports `num_heads`, `mom_bf16`, `mom_offload`, and `mom_int8`).
        """
        p0, G0 = chunk[0]
        orig_shape = tuple(p0.shape)
        P = len(chunk)
        B, m, n = _split_to_batched(G0, num_heads, split_dim).shape
        states = []
        for p, _ in chunk:
            st = self.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["M"] = self._alloc_mom(p)
            st["step"] += 1
            states.append(st)

        # Fix P0.4: Apples-to-apples `_foreach` parity with `_step_bucketed_wavemuon`
        if (not self.mom_int8) and (not self.mom_offload) and states[0]["M"].dtype == chunk[0][1].dtype:
            M_list = [st["M"] for st in states]
            G_list = [G_t for _, G_t in chunk]
            torch._foreach_mul_(M_list, beta)
            torch._foreach_add_(M_list, G_list, alpha=1.0 - beta)
            if nesterov:
                M_eff_raw = torch._foreach_mul(M_list, beta)
                torch._foreach_add_(M_eff_raw, G_list, alpha=1.0 - beta)
            else:
                M_eff_raw = M_list
            M_cat = torch.cat([_split_to_batched(me, num_heads, split_dim) for me in M_eff_raw], dim=0)
            del M_eff_raw
        elif self.mom_int8 and self.use_triton_quant and (not self.mom_offload) and fused_int8_mom_nesterov is not None:
            m_eff_dt = torch.bfloat16 if (self.bf16 and p0.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
            M_eff_list = []
            for (_p, G_t), st in zip(chunk, states):
                M_eff = fused_int8_mom_nesterov(
                    st["M"], G_t, beta=beta, nesterov=nesterov,
                    out_dtype=m_eff_dt, mom_scale_bf16=self.mom_scale_bf16, use_triton=True,
                )
                M_eff_list.append(_split_to_batched(M_eff, num_heads, split_dim))
            M_cat = torch.cat(M_eff_list, dim=0)
            del M_eff_list
        else:
            M_eff_list = []
            for (p, G_t), st in zip(chunk, states):
                M, needs_wb = self._read_mom(st, p, p.device)
                M.mul_(beta).add_(G_t, alpha=1.0 - beta)
                if needs_wb:
                    self._write_mom(st, M)
                M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M
                M_eff_list.append(_split_to_batched(M_eff, num_heads, split_dim))
                if needs_wb and nesterov:
                    del M
            M_cat = torch.cat(M_eff_list, dim=0)
            del M_eff_list

        if self.mode == "muon_n3":
            D_cat = muon_n3_kernel(M_cat, safety=self.ns_safety, bf16=self.bf16, use_triton_syrk=self.use_triton_syrk)
        else:
            D_cat = muon_ns5_kernel(M_cat, bf16=self.bf16)
        scale = self._scale_factor(m, n)
        p_list = [p for p, _ in chunk]
        D_out = D_cat.to(p_list[0].dtype) if D_cat.dtype != p_list[0].dtype else D_cat
        d_list = [_unsplit_from_batched(D_out[i * B:(i + 1) * B], orig_shape, num_heads, split_dim) for i in range(P)]
        if wd != 0.0:
            torch._foreach_mul_(p_list, 1.0 - lr * wd)
        torch._foreach_add_(p_list, d_list, alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1
        sketch_cache: dict = {}
        is_wavemuon_v5 = self.mode in ("wavemuon_v5", "wavemuon_v5_1")
        is_wavemuon_fast = self.mode in ("wavemuon", "wavemuon_v3", "wavemuon_v4", "wavemuon_v5", "wavemuon_v5_1")
        use_bucketing = (self.bucket_max_mb > 0.0) and (self.mode in ("wavemuon_v5_1", "wavemuon_v5", "wavemuon_v4", "wavemuon_v3", "wavemuon", "muon", "muon_n3"))

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            use_matrix = group.get("use_matrix", True)

            if not use_matrix:
                self._step_aux_adamw_group(group)
                continue

            beta = group["momentum"]
            nesterov = group["nesterov"]
            num_heads = group.get("num_heads", 1)
            split_dim = group.get("split_dim", 0)
            pool_groups = group.get("pool_groups", 1)
            is_expert = group.get("is_expert", False)

            # WaveMuon v4/v5 Active 2D Expert Cross-Layer Bucketing (+ 3D fused passthrough)
            if use_bucketing and is_expert and self.bucket_2d_experts and is_wavemuon_fast:
                shape_buckets_exp: Dict[Tuple, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        n_u = p.size(0) if p.ndim == 3 else 1
                        self.moe_stats["total_expert_steps"] += n_u
                        self.moe_stats["zero_grad_skips"] += n_u
                        continue
                    G_t = p.grad
                    if G_t.ndim == 3:
                        if is_wavemuon_v5:
                            self._step_wavemuon_v5(
                                p, G_t, lr, wd, beta, nesterov,
                                num_heads, split_dim, True, sketch_cache,
                                pool_groups=pool_groups,
                            )
                        else:
                            self._step_wavemuon_v2(
                                p, G_t, lr, wd, beta, nesterov,
                                num_heads, split_dim, True, sketch_cache,
                                pool_groups=pool_groups,
                            )
                        continue
                    if G_t.ndim != 2:
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(G_t, alpha=-lr)
                        continue
                    st = self._init_wavemuon_state(p, 1, is_expert=True, pool_groups=1, num_heads=1)
                    st["step"] += 1
                    self.moe_stats["total_expert_steps"] += 1
                    wake_window = (
                        (st["step"] % self.sleep_probe_every) == 0
                        or ((st["step"] - 1) % self.sleep_probe_every) == 0
                    )
                    if st["sleep_streak_int"] >= self.sleep_patience and not wake_window:
                        self.moe_stats["sleep_skips"] += 1
                        if is_wavemuon_v5 and self._use_sketch_int8(True):
                            st["Y_prev"] = None
                        continue
                    bkey = (p.device, p.dtype, tuple(p.shape))
                    shape_buckets_exp.setdefault(bkey, []).append((p, G_t))

                for (dev, _dt, orig_shape), items in shape_buckets_exp.items():
                    m_u, n_u = orig_shape[0], orig_shape[1]
                    bf16_ok = self.bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported()
                    elem_bytes = 2 if bf16_ok else 4
                    n_temp_exp = 3 if is_wavemuon_v5 else 4
                    bytes_per_p = max(1, n_temp_exp * m_u * n_u * elem_bytes)
                    max_chunk = max(1, int((self.bucket_max_mb * 1e6) // bytes_per_p))
                    for start in range(0, len(items), max_chunk):
                        chunk = items[start:start + max_chunk]
                        if len(chunk) >= 2:
                            if is_wavemuon_v5:
                                self._step_bucketed_wavemuon_v5(
                                    chunk, lr, wd, beta, nesterov,
                                    1, 0, 1, sketch_cache,
                                    is_expert_2d=True,
                                    step_already_incremented=True,
                                )
                            else:
                                self._step_bucketed_wavemuon(
                                    chunk, lr, wd, beta, nesterov,
                                    1, 0, 1, sketch_cache,
                                    is_expert_2d=True,
                                    step_already_incremented=True,
                                )
                        else:
                            p, G_t = chunk[0]
                            if is_wavemuon_v5:
                                self._step_wavemuon_v5(
                                    p, G_t, lr, wd, beta, nesterov,
                                    1, 0, True, sketch_cache,
                                    pool_groups=1,
                                    step_already_incremented=True,
                                )
                            else:
                                self._step_wavemuon_v2(
                                    p, G_t, lr, wd, beta, nesterov,
                                    1, 0, True, sketch_cache,
                                    pool_groups=1,
                                    step_already_incremented=True,
                                )
                continue

            # VRAM-bounded cross-layer chunked shape bucketing path for dense/per-head groups
            if use_bucketing and (not is_expert):
                shape_buckets: Dict[Tuple, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    G_t = p.grad
                    if G_t.ndim not in (2, 3):
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(G_t, alpha=-lr)
                        continue
                    bkey = (p.device, p.dtype, tuple(p.shape))
                    shape_buckets.setdefault(bkey, []).append((p, G_t))

                for (dev, _dt, orig_shape), items in shape_buckets.items():
                    if len(orig_shape) == 3:
                        B_u, m_u, n_u = orig_shape
                    elif num_heads <= 1:
                        B_u, m_u, n_u = 1, orig_shape[0], orig_shape[1]
                    elif split_dim == 0:
                        B_u, m_u, n_u = num_heads, orig_shape[0] // num_heads, orig_shape[1]
                    else:
                        B_u, m_u, n_u = num_heads, orig_shape[0], orig_shape[1] // num_heads

                    bf16_ok = self.bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported()
                    elem_bytes = 2 if bf16_ok else 4
                    n_temp = 2 if self.mode in ("wavemuon_v5_1", "muon_n3") else (3 if is_wavemuon_v5 else (4 if is_wavemuon_fast else 2))
                    bytes_per_p = max(1, n_temp * B_u * m_u * n_u * elem_bytes)
                    max_chunk = max(1, int((self.bucket_max_mb * 1e6) // bytes_per_p))

                    for start in range(0, len(items), max_chunk):
                        chunk = items[start:start + max_chunk]
                        if len(chunk) >= 2:
                            if is_wavemuon_v5:
                                self._step_bucketed_wavemuon_v5(
                                    chunk, lr, wd, beta, nesterov,
                                    num_heads, split_dim, pool_groups, sketch_cache,
                                )
                            elif is_wavemuon_fast:
                                self._step_bucketed_wavemuon(
                                    chunk, lr, wd, beta, nesterov,
                                    num_heads, split_dim, pool_groups, sketch_cache,
                                )
                            else:
                                self._step_bucketed_muon(
                                    chunk, lr, wd, beta, nesterov, num_heads, split_dim,
                                )
                        else:
                            p, G_t = chunk[0]
                            if is_wavemuon_v5:
                                self._step_wavemuon_v5(
                                    p, G_t, lr, wd, beta, nesterov,
                                    num_heads, split_dim, is_expert, sketch_cache,
                                    pool_groups=pool_groups,
                                )
                            elif is_wavemuon_fast:
                                self._step_wavemuon_v2(
                                    p, G_t, lr, wd, beta, nesterov,
                                    num_heads, split_dim, is_expert, sketch_cache,
                                    pool_groups=pool_groups,
                                )
                            else:
                                self._step_bucketed_muon(
                                    chunk, lr, wd, beta, nesterov, num_heads, split_dim,
                                )
                continue

            for p in group["params"]:
                if p.grad is None:
                    if is_wavemuon_fast and is_expert:
                        n_u = p.size(0) if p.ndim == 3 else 1
                        self.moe_stats["total_expert_steps"] += n_u
                        self.moe_stats["zero_grad_skips"] += n_u
                    continue
                G_t = p.grad
                if G_t.ndim not in (2, 3):
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(G_t, alpha=-lr)
                    continue

                if is_wavemuon_v5:
                    self._step_wavemuon_v5(
                        p, G_t, lr, wd, beta, nesterov,
                        num_heads, split_dim, is_expert, sketch_cache,
                        pool_groups=pool_groups,
                    )
                    continue
                if is_wavemuon_fast:
                    self._step_wavemuon_v2(
                        p, G_t, lr, wd, beta, nesterov,
                        num_heads, split_dim, is_expert, sketch_cache,
                        pool_groups=pool_groups,
                    )
                    continue

                # --- Legacy v1 & Baselines (2D / 3D matrices) ---
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["M"] = self._alloc_mom(p)
                    if self.mode == "wavemuon_v1":
                        st["probe_count"] = 0
                        st["b_mean"] = [0.0, 0.0, 0.0]
                        st["b_var"] = [1e-12, 1e-12, 1e-12]
                        st["g"] = [1.0, 1.0, 1.0]

                st["step"] += 1
                M, needs_wb = self._read_mom(st, p, p.device)

                if self.mode == "wavemuon_v1":
                    step_n = st["step"]
                    pc = st["probe_count"]
                    if step_n >= 2 and (step_n % self.probe_every == 0 or pc < 10):
                        F0, F1, F2 = extremal_monotone_3band_v1(M, bf16=self.bf16)
                        Gf = G_t.float()
                        f0 = torch.sum(Gf * F0.float()).item()
                        f1 = torch.sum(Gf * F1.float()).item()
                        f2 = torch.sum(Gf * F2.float()).item()
                        b_t = (f0, f1 - f0, f2 - f1)

                        pc += 1
                        st["probe_count"] = pc
                        bm = st["b_mean"]
                        bv = st["b_var"]
                        if pc == 1:
                            for k in range(3):
                                bm[k] = b_t[k]
                                bv[k] = max(b_t[k] * b_t[k] * 0.25, 1e-18)
                        else:
                            d = min(self.ema_decay, 1.0 - 1.0 / pc)
                            for k in range(3):
                                diff = b_t[k] - bm[k]
                                bm[k] = d * bm[k] + (1.0 - d) * b_t[k]
                                bv[k] = d * bv[k] + (1.0 - d) * (diff * diff)
                        if pc >= 2:
                            d_eff = min(self.ema_decay, 1.0 - 1.0 / pc)
                            n_eff = min(float(pc), (1.0 + d_eff) / max(1.0 - d_eff, 1e-6))
                            gates = []
                            for k in range(3):
                                if bm[k] <= 0.0:
                                    gates.append(0.0)
                                else:
                                    se2 = max(bv[k], 1e-24) / n_eff
                                    z2 = (bm[k] * bm[k]) / se2
                                    gates.append(z2 / (z2 + self.c0))
                            st["g"] = gates

                M.mul_(beta).add_(G_t, alpha=1.0 - beta)
                if needs_wb:
                    self._write_mom(st, M)
                M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M
                if needs_wb and nesterov:
                    del M

                if self.mode == "wavemuon_v1":
                    F0, F1, F2 = extremal_monotone_3band_v1(M_eff, bf16=self.bf16)
                    g0, g1, g2 = st["g"]
                    delta = (g0 - g1) * F0 + (g1 - g2) * F1 + g2 * F2
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "muon_n3":
                    if num_heads > 1 and p.ndim == 2:
                        orig_shape = tuple(p.shape)
                        M_eff3 = _split_to_batched(M_eff, num_heads, split_dim)
                        D3 = muon_n3_kernel(M_eff3, safety=self.ns_safety, bf16=self.bf16, use_triton_syrk=self.use_triton_syrk)
                        delta = _unsplit_from_batched(D3, orig_shape, num_heads, split_dim)
                        scale = self._scale_factor(M_eff3.size(1), M_eff3.size(2))
                    else:
                        delta = muon_n3_kernel(M_eff, safety=self.ns_safety, bf16=self.bf16, use_triton_syrk=self.use_triton_syrk)
                        scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "muon":
                    if num_heads > 1 and p.ndim == 2:
                        orig_shape = tuple(p.shape)
                        M_eff3 = _split_to_batched(M_eff, num_heads, split_dim)
                        D3 = muon_ns5_kernel(M_eff3, bf16=self.bf16)
                        delta = _unsplit_from_batched(D3, orig_shape, num_heads, split_dim)
                        scale = self._scale_factor(M_eff3.size(1), M_eff3.size(2))
                    else:
                        delta = muon_ns5_kernel(M_eff, bf16=self.bf16)
                        scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "polar_express":
                    delta = polar_express_kernel(M_eff, bf16=self.bf16)
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "pion":
                    delta = pion_highpass_kernel(M_eff, bf16=self.bf16)
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "bulkboost":
                    delta = bulkboost_kernel(M_eff, boost=self.bulk_boost)
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "stm_below":
                    delta = stm_kernel(M_eff, tau=0.25, target="below", bf16=self.bf16)
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                elif self.mode == "stm_above":
                    delta = stm_kernel(M_eff, tau=0.25, target="above", bf16=self.bf16)
                    scale = self._scale_factor(p.size(-2), p.size(-1))
                else:
                    raise ValueError(f"Unknown mode: {self.mode}")

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(delta.to(p.dtype), alpha=-lr * scale)

        return loss


# =============================================================================
# Public 1-Line Drop-In Optimizer Classes: WaveMuon (v2), WaveMuonV3 & WaveMuonV4
# =============================================================================

class WaveMuon(HybridSpectralOptimizer):
    """
    Drop-in WaveMuon optimizer (v2 default for backward compatibility; use `WaveMuonV4`
    for the latest v4 architecture or `WaveMuonV3` for v3).

    Example (Pretraining, SFT, or TRL GRPOTrainer):
        optimizer = WaveMuonV4.from_model(model, lr=5e-5, per_head=True, per_expert=True)
    """

    DEFAULT_MODE = "wavemuon"

    def __init__(self, param_groups: List[dict], **kwargs):
        kwargs.setdefault("mode", self.DEFAULT_MODE)
        super().__init__(param_groups, **kwargs)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        lr: float = 1e-4,
        aux_lr: Optional[float] = None,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        per_head: bool = True,
        per_expert: bool = True,
        num_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        rms_scale: str = "moonlight",
        sketch_cols: Optional[int] = None,
        sketch_mode: Optional[str] = None,
        detrend: bool = True,
        redist_max: float = 1.25,
        ema_decay: float = 0.95,
        c0: float = 1.0,
        gate_tau: Optional[float] = None,
        hierarchical_eb: Optional[bool] = None,
        bucket_max_mb: Optional[float] = None,
        corr_exact_eb: Optional[bool] = None,
        energy_balance: Optional[bool] = None,
        eb_power: float = 0.25,
        eb_bounds: Tuple[float, float] = (0.85, 1.35),
        anti_inv_floor: Optional[float] = None,
        overshoot_brake: Optional[bool] = None,
        hp_warm_start: Optional[bool] = None,
        ph_rms_cap: Optional[bool] = None,
        sketch_redist_norm: Optional[bool] = None,
        bucket_2d_experts: Optional[bool] = None,
        gap_aware_moe: Optional[bool] = None,
        compile_epilogue: bool = False,
        cascade_mode: str = "safe_3band",
        ns_safety: Optional[float] = None,
        scale_norm_probe: Optional[bool] = None,
        clean_var_init: Optional[bool] = None,
        paired_sketch: Optional[bool] = None,
        depth_eb_group: Optional[int] = None,
        wf_envelope: Optional[float] = None,
        overshoot_deadzone: Optional[float] = None,
        kronecker_fisher: bool = False,
        kronecker_beta2: float = 0.95,
        kronecker_lm: float = 1.0,
        kronecker_gate_by_bulk: bool = True,
        cautious_rows: bool = False,
        cautious_tau: float = 0.15,
        cautious_floor: float = 0.25,
        anchor_decay: float = 0.0,
        anchor_model: Optional[nn.Module] = None,
        anchor_int8: bool = False,
        anchor_every: int = 1,
        anchor_allow_offload: bool = False,
        sketch_int8: Optional[bool] = None,
        aux_mom_int8: Optional[bool] = None,
        aux_int8_min_numel: int = 1_000_000,
        pre_transpose_mom: Optional[bool] = None,
        use_triton_syrk: Optional[bool] = None,
        use_triton_quant: Optional[bool] = None,
        fast_alt_steps: bool = False,
        nested_span: Optional[bool] = None,
        span_tau_step: float = 1.0,
        cov_shrink: Optional[bool] = None,
        mom_scale_bf16: Optional[bool] = None,
        dist_mode: str = "none",
        n3_step0_precision: str = "dual_fp16",
        sleep_thresh: float = 0.03,
        sleep_patience: int = 3,
        sleep_probe_every: int = 4,
        bf16: bool = True,
        mom_bf16: bool = False,
        mom_offload: bool = False,
        mom_int8: bool = False,
        dist_group=None,
        mode: Optional[str] = None,
        probe_every: int = 4,
        bulk_boost: float = 1.5,
        verbose: bool = False,
    ) -> "WaveMuon":
        """
        One-line factory that automatically partitions a Transformer / MoE model into:
          - Per-head Attention projection groups (Q/K/V/O/QKV, with Q/K/V separated
            `pool_groups=3` for Hierarchical EB pooling) when `per_head=True`
          - Per-expert MoE groups with zero-grad fast-skip & Auto-Sleep when `per_expert=True`
          - Dense 2D hidden matrix group (MLP / linear layers)
          - Auxiliary decoupled AdamW groups:
              * 2D embeddings / lm_head (with decoupled weight_decay)
              * 1D norms, biases, MoE routers, shared_expert_gate (zero weight_decay)
        """
        eff_mode = cls.DEFAULT_MODE if mode is None else mode
        cfg = getattr(model, "config", None)
        if num_heads is None and cfg is not None:
            num_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", None))
        if num_kv_heads is None and cfg is not None:
            num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
        if num_kv_heads is None:
            num_kv_heads = num_heads

        # Fix P0.1: smooth continuous aux_lr (eliminates the 12.25x cliff at lr = 5e-4)
        if aux_lr is None:
            aux_lr = min(lr * 0.25, 1e-3)

        aux_keywords = ("embed", "wte", "wpe", "lm_head", "norm", "ln_", "router", "shared_expert_gate")
        no_decay_aux_keywords = ("norm", "ln_", "router", "shared_expert_gate")
        expert_keywords = ("experts.", "block_sparse_moe.experts", "moe.experts", "mlp.experts")

        # Map optional anchor_model parameters by name -> id(p)
        anchor_map: Optional[Dict[int, torch.Tensor]] = None
        if anchor_model is not None and anchor_decay > 0.0:
            ref_by_name = {n: rp.detach() for n, rp in anchor_model.named_parameters()}
            anchor_map = {}
            for name, p in model.named_parameters():
                if name in ref_by_name and tuple(ref_by_name[name].shape) == tuple(p.shape):
                    anchor_map[id(p)] = ref_by_name[name]

        # Bucket params cleanly by (use_matrix, aux_decay, num_heads, split_dim, pool_groups, is_expert)
        buckets: Dict[Tuple[bool, bool, int, int, int, bool], List[torch.nn.Parameter]] = {}
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()

            # 1D tensors, embeddings, lm_head, norms, and MoE routers -> AdamW
            is_router = (
                lname.endswith(".mlp.gate.weight")
                or ".router." in lname
                or (".gate.weight" in lname and "experts" not in lname and "gate_proj" not in lname)
            )
            if p.ndim not in (2, 3) or any(k in lname for k in aux_keywords) or is_router:
                # Fix P0.1: apply weight_decay to 2D embeddings / lm_head, 0.0 to 1D/norms/biases/routers
                aux_decay = (
                    p.ndim >= 2
                    and (not is_router)
                    and (not any(k in lname for k in no_decay_aux_keywords))
                )
                buckets.setdefault((False, aux_decay, 1, 0, 1, False), []).append(p)
                continue

            # MoE expert parameters (2D per-expert Linear or 3D fused experts tensor)
            if per_expert and (p.ndim == 3 or any(k in lname for k in expert_keywords)):
                buckets.setdefault((True, True, 1, 0, 1, True), []).append(p)
                continue

            # Attention per-head parameters (Q / K / V / O / fused QKV)
            if per_head and p.ndim == 2 and num_heads is not None and num_heads > 1:
                m, n = p.shape
                if (lname.endswith("q_proj.weight") or ".q_proj." in lname) and (m % num_heads == 0) and (m // num_heads >= 16):
                    buckets.setdefault((True, True, int(num_heads), 0, 1, False), []).append(p)
                    continue
                if (lname.endswith("k_proj.weight") or lname.endswith("v_proj.weight")) and num_kv_heads is not None and num_kv_heads > 1 and (m % num_kv_heads == 0) and (m // num_kv_heads >= 16):
                    buckets.setdefault((True, True, int(num_kv_heads), 0, 1, False), []).append(p)
                    continue
                if (lname.endswith("o_proj.weight") or ".o_proj." in lname) and (n % num_heads == 0) and (n // num_heads >= 16):
                    buckets.setdefault((True, True, int(num_heads), 1, 1, False), []).append(p)
                    continue
                if ".attn.qkv." in lname or ".c_attn." in lname:
                    if (m == 3 * n) and (m % (3 * num_heads) == 0) and (m // (3 * num_heads) >= 16):
                        buckets.setdefault((True, True, int(3 * num_heads), 0, 3, False), []).append(p)
                        continue
                    if (n == 3 * m) and (n % (3 * num_heads) == 0) and (n // (3 * num_heads) >= 16):
                        buckets.setdefault((True, True, int(3 * num_heads), 1, 3, False), []).append(p)
                        continue
                if (".attn.proj." in lname or ".c_proj." in lname) and ("attn" in lname):
                    sdim_proj = 0 if ".c_proj." in lname else 1
                    dim_len = m if sdim_proj == 0 else n
                    if (dim_len % num_heads == 0) and (dim_len // num_heads >= 16):
                        buckets.setdefault((True, True, int(num_heads), sdim_proj, 1, False), []).append(p)
                        continue

            # Standard dense 2D hidden matrix
            buckets.setdefault((True, True, 1, 0, 1, False), []).append(p)

        param_groups = []
        for (use_matrix, aux_decay, nh, sdim, pgrp, is_exp), params in buckets.items():
            if not params:
                continue
            param_groups.append({
                "params": params,
                "use_matrix": use_matrix,
                "lr": lr if use_matrix else aux_lr,
                "weight_decay": weight_decay if (use_matrix or aux_decay) else 0.0,
                "num_heads": nh,
                "split_dim": sdim,
                "pool_groups": pgrp,
                "is_expert": is_exp,
            })

        if verbose:
            summary = [
                (g["use_matrix"], g["weight_decay"], g["num_heads"], g["split_dim"], g["pool_groups"], g["is_expert"], len(g["params"]))
                for g in param_groups
            ]
            print(f"[{cls.__name__}.from_model] groups (matrix, wd, heads, sdim, pgrp, expert, count): {summary}")

        return cls(
            param_groups,
            mode=eff_mode,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            rms_scale=rms_scale,
            sketch_cols=sketch_cols,
            sketch_mode=sketch_mode,
            detrend=detrend,
            redist_max=redist_max,
            ema_decay=ema_decay,
            c0=c0,
            gate_tau=gate_tau,
            hierarchical_eb=hierarchical_eb,
            bucket_max_mb=bucket_max_mb,
            corr_exact_eb=corr_exact_eb,
            energy_balance=energy_balance,
            eb_power=eb_power,
            eb_bounds=eb_bounds,
            anti_inv_floor=anti_inv_floor,
            overshoot_brake=overshoot_brake,
            hp_warm_start=hp_warm_start,
            ph_rms_cap=ph_rms_cap,
            sketch_redist_norm=sketch_redist_norm,
            bucket_2d_experts=bucket_2d_experts,
            gap_aware_moe=gap_aware_moe,
            compile_epilogue=compile_epilogue,
            cascade_mode=cascade_mode,
            ns_safety=ns_safety,
            scale_norm_probe=scale_norm_probe,
            clean_var_init=clean_var_init,
            paired_sketch=paired_sketch,
            depth_eb_group=depth_eb_group,
            wf_envelope=wf_envelope,
            overshoot_deadzone=overshoot_deadzone,
            kronecker_fisher=kronecker_fisher,
            kronecker_beta2=kronecker_beta2,
            kronecker_lm=kronecker_lm,
            kronecker_gate_by_bulk=kronecker_gate_by_bulk,
            cautious_rows=cautious_rows,
            cautious_tau=cautious_tau,
            cautious_floor=cautious_floor,
            anchor_decay=anchor_decay,
            anchor_params=anchor_map,
            anchor_int8=anchor_int8,
            anchor_every=anchor_every,
            anchor_allow_offload=anchor_allow_offload,
            sketch_int8=sketch_int8,
            aux_mom_int8=aux_mom_int8,
            aux_int8_min_numel=aux_int8_min_numel,
            pre_transpose_mom=pre_transpose_mom,
            use_triton_syrk=use_triton_syrk,
            use_triton_quant=use_triton_quant,
            fast_alt_steps=fast_alt_steps,
            nested_span=nested_span,
            span_tau_step=span_tau_step,
            cov_shrink=cov_shrink,
            mom_scale_bf16=mom_scale_bf16,
            dist_mode=dist_mode,
            n3_step0_precision=n3_step0_precision,
            sleep_thresh=sleep_thresh,
            sleep_patience=sleep_patience,
            sleep_probe_every=sleep_probe_every,
            probe_every=probe_every,
            bulk_boost=bulk_boost,
            bf16=bf16,
            mom_bf16=mom_bf16,
            mom_offload=mom_offload,
            mom_int8=mom_int8,
            dist_group=dist_group,
        )


class WaveMuonV3(WaveMuon):
    """
    Drop-in WaveMuon v3 optimizer:
      - Exact 15-matmul cubic-quintic high-pass filtration (F0 = 2s^3 - s^5, D1 = s(1-s^2)^2)
      - Adaptive cache-line stratified partition sketch (unbiased, low spatial variance)
      - Thresholded chi^2_1 positive-part James-Stein gate (tau_0 = 1.0)
      - Unified Hierarchical Empirical-Bayes pooling (Q/K/V separated + cold MoE prior)
      - VRAM-bounded cross-layer chunked shape bucketing (bucket_max_mb = 256 MB)
    """

    DEFAULT_MODE = "wavemuon_v3"


class WaveMuonV4(WaveMuon):
    """
    Drop-in WaveMuon v4.1 optimizer:
      - Exact 15-matmul cubic-quintic high-pass filtration (Lean 4 Thm J)
      - Divisor-Snapped Cache-Line Stratified Sketch (default, 1/K HBM reads) + opt-in
        Signed Block-Folded Sketch (Lean 4 Thm P, exact 0 localized spike variance)
      - Correlation-Exact Hierarchical Empirical-Bayes pooling (Lean 4 Thm M)
      - Quarter-Power Energy-Balanced Shrinkage + opt-in Sign-Safe Anti-Inversion Floor (Thm N)
      - High-Pass Warm-Start + Lag-1 Overshoot Brake + Per-Head Trust-Region Cap (Thm O)
      - Sketch-Based Redistribution Norm, Zero-Sync 3D MoE, Active 2D Expert Cross-Layer
        Bucketing, Gap-Aware MoE Decay, and optional Native Blockwise int8 Momentum (`mom_int8=True`)
    """

    DEFAULT_MODE = "wavemuon_v4"


class WaveMuonV5(WaveMuon):
    """
    Drop-in WaveMuon v5 optimizer:
      - Zero-Overshoot Tangent-Quintic Cascades (`safe_3band` default / `dyadic_4band` 4-band /
        `cascade_3band` / `fast_12mm`, Lean 4 Thm Q & R) with 2-buffer streaming & zero-lag boost
      - Strictly F_{t-1}-measurable scale-stationary probe + retained bounded energy_balance
      - Clean pc==2 variance seeding + two-component paired-cadence cyclic sketching
      - Cross-layer Depth-4 MLP Correlation-Exact EB + sign-safe water-filling envelope (Thm T)
        + deadzone lag-1 overshoot brake
      - Smooth continuous aux_lr + 2D embedding weight decay, vectorized `_foreach` Aux AdamW +
        log2-uint8 `aux_mom_int8`, bfloat16-safe `load_state_dict()`, pre-transposed m<=n
        momentum, `sketch_int8` + sleep eviction, plus opt-in bulk-gated LM Kronecker-Fisher
        (Thm S), GPU-guarded `anchor_decay`, `cautious_rows`, and Triton `SYRK`.
    """

    DEFAULT_MODE = "wavemuon_v5"


class WaveMuonV51(WaveMuonV5):
    """
    Drop-in WaveMuon v5.1.0 optimizer (Pillar 1 + Pillar 2):
      - 3-Step Cubic-Stabilized Nonic Cascade (`N3`, Lean 4 Family U) + Exact Gram-Space
        Accumulation for `n/m >= 7/3` & Automatic X-Space Crossover for `n/m < 7/3` (Family V)
      - Unified Octave 4-Band Pyramid `[F0 = (I - E0^2)X0, X0, Y1, Y3]`
      - Regularized 4x4-Covariance Sign-Safe Nested-Span Gate with Ledoit-Wolf shrinkage
        (`lam = min(1, 4/max(pc, 1))`) & PSD Diagonal-Congruence Hierarchical EB (Family W)
      - Every-Step Signed Block-Folded Sketch (`vc = pc`, zero spatial-cancellation bias,
        MoE `r <= 64` cap) + exact finite-horizon EMA `n_eff` + immediate lag-1 overshoot brake
        (with opt-in `overshoot_deadzone`)
      - `bf16`-scale blockwise `int8` momentum (`1.016 B/param`, `1e-30` floor) & 1-`all_reduce`
        packed lower-triangle TP-Gram synchronization (`dist_mode="tp_gram"`, Family X).
    """

    DEFAULT_MODE = "wavemuon_v5_1"
