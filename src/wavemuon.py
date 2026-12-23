"""
WaveMuon v4 (backward-compatible with v3, v2 & v1):
Distribution-Free, Sub-Muon-Overhead Spectral Wavelet Gating Unifying Matrix Optimization
Across Pretraining, RLVR, Multi-Head Attention, and Sparse MoE.

Key Mathematical & Systems Architecture (v4.1 + Lean 4 Theorems A–P):
  1. 15-Matmul Cubic-Quintic High-Pass Filtration (v3/v4, Lean Thm J):
       F0_v3(s) = 2 s^3 - s^5,  F1 = X0 = s,  F2 = X5 = p_opt^5(s)
       matching vanilla Muon NS5's exact 15 matrix multiplications.
  2. Divisor-Snapped Cache-Line Stratified Sketch (default, 1/K HBM reads, zero-copy
     strided views on standard Transformer widths 1536/4096/8960/11008) + opt-in
     Signed Block-Folded Sketch (Lean Thm P, exact 0 variance on single-tile spikes),
     with Zero-Sync 3D MoE gather and Sketch-Based Redistribution Norm.
  3. Correlation-Exact Hierarchical Empirical-Bayes Pooling (v4, Lean Thm L & M):
       Directly tracks von Neumann detrended variance on the pooled mean b_pool_t and
       subtracts (G/(G-1))*(SE_mean^2 - SE_pool^2) for exact heterogeneity under arbitrary
       cross-head/expert minibatch correlation (fixing v3's SE^2/G independence bias).
  4. Quarter-Power Energy-Balanced Shrinkage + Sign-Respecting Anti-Inversion Floor
     (v4.1, Lean Thm K & N):
       Scales c_{0,k} = c0 * clip((E_k / E_mean)^0.25, 0.85, 1.35) from L2-hot sketches
       (preserving tight pure-noise spike rejection & late-horizon bulk while tilting
       noisy regimes toward high-pass), plus sign-safe floor applied strictly when bm > 0.
  5. High-Pass Warm-Start + Lag-1 Overshoot Brake + Warm-Started Per-Head Trust-Region Cap
     (v4.1, Lean Thm O):
       Starts at g_init = [1.0, 0.50, 0.25] with immediate Step-2 negative damping, brakes
       valley oscillation via 1 + min(0, rho_1), and caps stacked per-head ||Delta||_op <= cap.
  6. Vectorized Zero-Copy Bucket Gate Updates, Pre-Multiplied Redistribution Epilogue,
     Native `_foreach` Multi-Tensor Updates, Active 2D Expert Cross-Layer Bucketing,
     Gap-Aware MoE Decay, Blockwise int8 Momentum (`mom_int8=True`), and Optional
     `@torch.compile` Epilogue (`compile_epilogue=True`) & Distributed Probe Hook.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F_nn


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
      mode="wavemuon_v4"   : WaveMuon v4 (15-matmul cubic-quintic high-pass, Signed
                             Block-Folded Sketch, Correlation-Exact Hierarchical EB,
                             Bounded Energy-Balanced Shrinkage + Anti-Inversion Floor,
                             High-Pass Warm-Start, Lag-1 Overshoot Brake, Per-Head
                             Trust-Region RMS Cap, Sketch-Based Redistribution Norm,
                             Active 2D Expert Bucketing, Gap-Aware MoE, Blockwise int8 Mom)
      mode="wavemuon_v3"   : WaveMuon v3 (15-matmul cubic-quintic high-pass F0=2s^3-s^5,
                             adaptive cache-line stratified sketch, detrended variance,
                             thresholded chi^2_1 James-Stein gate, Hierarchical EB pooling,
                             confidence redistribution, VRAM-bounded chunked shape bucketing)
      mode="wavemuon"      : WaveMuon v2 (15-matmul [X0, X1, X5] + contiguous block sketch
                             + detrended variance + confidence redistribution)
      mode="wavemuon_v1"   : WaveMuon v1 baseline (16-matmul [s^5, s, X5], J=4 full NS probe)
      mode="muon"          : Standard Muon (NS5, supports chunked shape bucketing)
      mode="polar_express" : Polar Express (5-step minimax)
      mode="pion"          : Pion fixed high-pass NS (arXiv:2605.19282)
      mode="bulkboost"     : BulkBoost two-band MP reweighting (arXiv:2610.07497)
      mode="stm_below"     : Spectrally Targeted Muon below tau (arXiv:2610.10965)
      mode="stm_above"     : Spectrally Targeted Muon above tau (arXiv:2610.10965)
    """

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
        # WaveMuon v2/v3/v4 defaults (None resolves cleanly per mode for exact backward compatibility)
        sketch_cols: Optional[int] = None,        # v3/v4 default: 0 (adaptive r(D)); v2 default: 64
        sketch_mode: Optional[str] = None,        # v4: "block_fold"; v3: "stratified"; v2: "block"
        detrend: bool = True,                     # von Neumann first-difference variance
        redist_max: float = 1.25,                 # exact dyadic 5/4 cap, active ONLY when g_max > 0.5
        ema_decay: float = 0.95,
        c0: float = 1.0,
        gate_tau: Optional[float] = None,         # v3/v4 default: 1.0 (chi^2_1 noise-floor); v2 default: 0.0
        hierarchical_eb: Optional[bool] = None,   # v3/v4 default: True; v2 default: False
        bucket_max_mb: Optional[float] = None,    # v3/v4 default: 256.0 MB; v2/muon default: 0.0 (opt-in)
        # WaveMuon v4 / v4.1 estimator, stability & systems upgrades (all False/0.0 on v2/v3 by default)
        corr_exact_eb: Optional[bool] = None,     # v4: True — direct pooled variance + exact correlated tau^2
        energy_balance: Optional[bool] = None,    # v4.1: True — gentle c_{0,k} = c0 * clip((E_k/E_mean)^0.25, 0.85, 1.35)
        eb_power: float = 0.25,                   # v4.1 default: 0.25 (v4.0 was 0.5)
        eb_bounds: Tuple[float, float] = (0.85, 1.35),  # v4.1 default: (0.85, 1.35) (v4.0 was (0.35, 3.0))
        anti_inv_floor: Optional[float] = None,   # v4.1 default: 0.0 (sign-safe opt-in > 0; applied strictly when bm > 0)
        overshoot_brake: Optional[bool] = None,   # v4: True — lag-1 negative-autocorrelation brake 1 + min(0, rho_1)
        hp_warm_start: Optional[bool] = None,     # v4: True — g_init=[1.0, 0.50, 0.25] + immediate Step-2 neg damping
        ph_rms_cap: Optional[bool] = None,        # v4: True — warm-started stacked per-head spectral trust-region cap
        sketch_redist_norm: Optional[bool] = None,# v4: True — pre-multiplied redistribution norm from L2-hot sketches
        bucket_2d_experts: Optional[bool] = None, # v4: True — cross-layer shape bucketing for awake 2D MoE experts
        gap_aware_moe: Optional[bool] = None,     # v4: True — down-weight stale-sketch MoE probes by visit gap
        compile_epilogue: bool = False,           # v4.1 opt-in @torch.compile fused 3-band telescoping kernel on CUDA
        bf16: bool = True,
        mom_bf16: bool = False,                   # optional bf16 momentum buffer for 7B+ models
        mom_offload: bool = False,                # optional CPU-offloaded momentum buffer (bit-identical math)
        mom_int8: bool = False,                   # v4 native blockwise int8 momentum (~3.9x VRAM reduction, block=128)
        dist_group=None,                          # optional torch.distributed ProcessGroup for 12-byte fs all_reduce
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
        is_v4 = (mode == "wavemuon_v4")
        is_v3_plus = mode in ("wavemuon_v3", "wavemuon_v4")
        self.sketch_cols = (0 if is_v3_plus else 64) if sketch_cols is None else int(sketch_cols)
        default_sm = "stratified" if is_v3_plus else "block"
        self.sketch_mode = default_sm if sketch_mode is None else sketch_mode
        self.detrend = detrend
        self.redist_max = redist_max
        self.ema_decay = ema_decay
        self.c0 = c0
        self.gate_tau = (1.0 if is_v3_plus else 0.0) if gate_tau is None else float(gate_tau)
        self.hierarchical_eb = is_v3_plus if hierarchical_eb is None else bool(hierarchical_eb)
        self.bucket_max_mb = (256.0 if is_v3_plus else 0.0) if bucket_max_mb is None else float(bucket_max_mb)

        # v4 / v4.1 flags (strictly off by default on v2/v3 so legacy modes are bit-identical)
        self.corr_exact_eb = is_v4 if corr_exact_eb is None else bool(corr_exact_eb)
        self.energy_balance = is_v4 if energy_balance is None else bool(energy_balance)
        self.eb_power = float(eb_power)
        self.eb_bounds = (float(eb_bounds[0]), float(eb_bounds[1]))
        self.anti_inv_floor = 0.0 if anti_inv_floor is None else float(anti_inv_floor)
        self.overshoot_brake = is_v4 if overshoot_brake is None else bool(overshoot_brake)
        self.hp_warm_start = is_v4 if hp_warm_start is None else bool(hp_warm_start)
        self.ph_rms_cap = is_v4 if ph_rms_cap is None else bool(ph_rms_cap)
        self.sketch_redist_norm = is_v4 if sketch_redist_norm is None else bool(sketch_redist_norm)
        self.bucket_2d_experts = is_v4 if bucket_2d_experts is None else bool(bucket_2d_experts)
        self.gap_aware_moe = is_v4 if gap_aware_moe is None else bool(gap_aware_moe)
        self.compile_epilogue = bool(compile_epilogue)
        self._compiled_epilogue = None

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
        self._step2_pos_cache: Dict[torch.device, torch.Tensor] = {}

        # MoE telemetry counters (3D GPU counters flushed lazily on get_gate_summary for Zero-Sync)
        self.moe_stats = {
            "total_expert_steps": 0,
            "zero_grad_skips": 0,
            "sleep_skips": 0,
        }
        self._moe_gpu_zero_skips: List[torch.Tensor] = []
        self._moe_gpu_sleep_skips: List[torch.Tensor] = []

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
            out: Dict[str, object] = {"mean": [1.0, 1.0, 1.0], "min": [1.0, 1.0, 1.0], "max": [1.0, 1.0, 1.0]}
        else:
            t = torch.cat(gs, dim=0)  # (N_total_units, 3)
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

    def _make_sketch_index_or_matrix(
        self,
        sketch_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        cache: dict,
    ):
        """Shares one lightweight random sketch per dimension per step across all layers."""
        key = (self.sketch_mode, self.sketch_cols, sketch_dim, device, dtype)
        if key in cache:
            return cache[key]
        r_req = adaptive_sketch_width(sketch_dim) if self.sketch_cols <= 0 else self.sketch_cols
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
        Computes scale-free sketched squared Frobenius energies E_k = ||D_{Y,k}||_F^2 (B, 3)
        directly from L2-hot cached sketches Y_prev (3, B, ms, ns) with zero extra HBM reads.
        """
        Y0, Y1, Y2 = Y_prev[0], Y_prev[1], Y_prev[2]
        E0 = (Y0 * Y0).sum(dim=(1, 2), dtype=torch.float32)
        D1 = Y1 - Y0
        E1 = (D1 * D1).sum(dim=(1, 2), dtype=torch.float32)
        D2 = Y2 - Y1
        E2 = (D2 * D2).sum(dim=(1, 2), dtype=torch.float32)
        band_E = torch.stack((E0, E1, E2), dim=1)
        if self.dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(band_E, op=torch.distributed.ReduceOp.SUM, group=self.dist_group)
        return band_E

    @torch.no_grad()
    def _maybe_all_reduce_fs(self, fs: torch.Tensor) -> torch.Tensor:
        if self.dist_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(fs, op=torch.distributed.ReduceOp.SUM, group=self.dist_group)
        return fs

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
            bm_g = bm.view(pg, G, 3)
            se2_g = se2.view(pg, G, 3)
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
            return bm_eff.view(B, 3), se2_eff.view(B, 3)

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
        if self.anti_inv_floor > 0.0:
            fl = self.anti_inv_floor * g_new[..., 2]
            g_new[..., 0] = torch.where(bm_eff[..., 0] > 0.0, torch.maximum(g_new[..., 0], fl), g_new[..., 0])
            g_new[..., 1] = torch.where(bm_eff[..., 1] > 0.0, torch.maximum(g_new[..., 1], fl), g_new[..., 1])
        if brake is not None:
            g_new.mul_(brake)
        return g_new

    def _get_step2_pos(self, device: torch.device) -> torch.Tensor:
        t = self._step2_pos_cache.get(device)
        if t is None:
            t = torch.tensor([1.0, 0.65, 0.45], dtype=torch.float32, device=device)
            self._step2_pos_cache[device] = t
        return t

    @torch.no_grad()
    def _get_or_bind_bucket_state(
        self,
        chunk: List[Tuple[torch.Tensor, torch.Tensor]],
        states: List[dict],
        B: int,
        pool_groups: int,
    ) -> dict:
        """
        Zero-copy contiguous `(P, B, 3)` bucket state cache for static dense/per-head chunks.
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
        for i, s in enumerate(states):
            s["b_mean"] = B_bm[i]
            s["b_var"] = B_bv[i]
            s["b_prev"] = B_bp[i]
            s["g"] = B_g[i]
            if has_osc:
                s["r_osc"] = rec["r_osc"][i]
                s["s_osc"] = rec["s_osc"][i]
            if has_vp:
                s["v_pool"] = rec["v_pool"][i]
                s["b_pool_prev"] = rec["b_pool_prev"][i]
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
    ) -> bool:
        """
        Vectorized `(P, B, 3)` gate update across all `P` layers in a shape bucket in ONE
        pass (eliminating `~45 * P` per-layer eager CUDA launches). Mathematically identical
        to calling `_update_v2_gates_dense` per layer. Returns False to fall back only if
        layers have heterogeneous `probe_count_int`.
        """
        pc0 = states[0]["probe_count_int"]
        for s in states[1:]:
            if s["probe_count_int"] != pc0:
                return False
        pc = pc0 + 1
        for s in states:
            s["probe_count_int"] = pc

        P, B, _ = rec["g"].shape
        b_t = b_cat.view(P, B, 3)
        band_E = band_E_cat.view(P, B, 3) if band_E_cat is not None else None
        bm = rec["b_mean"]
        bv = rec["b_var"]
        bp = rec["b_prev"]

        if pc == 1:
            bm.copy_(b_t)
            bv.copy_(b_t).mul_(b_t).mul_(0.25).clamp_min_(1e-18)
            bp.copy_(b_t)
            if "v_pool" in rec:
                pg = rec["v_pool"].size(1)
                b_pool_t = b_t.view(P, pg, B // pg, 3).mean(dim=2)
                rec["b_pool_prev"].copy_(b_pool_t)
                rec["v_pool"].copy_(b_pool_t).mul_(b_pool_t).mul_(0.25).clamp_min_(1e-18)
            if self.hp_warm_start:
                g_s2 = self._get_step2_pos(b_t.device).view(1, 1, 3).expand(P, B, 3)
                rec["g"].copy_(torch.where(b_t > 0.0, g_s2, torch.zeros_like(rec["g"])))
            return True

        d = min(self.ema_decay, 1.0 - 1.0 / pc)
        one_m_d = 1.0 - d
        if self.detrend:
            diff = b_t - bp
            bv.mul_(d).addcmul_(diff, diff, value=0.5 * one_m_d)
        else:
            diff = b_t - bm
            bv.mul_(d).addcmul_(diff, diff, value=one_m_d)
        bm.mul_(d).add_(b_t, alpha=one_m_d)

        brake = None
        if "r_osc" in rec:
            r_osc = rec["r_osc"]
            s_osc = rec["s_osc"]
            r_osc.mul_(d).addcmul_(b_t, bp, value=one_m_d)
            s_osc.mul_(d).add_(0.5 * (b_t * b_t + bp * bp), alpha=one_m_d)
            rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
            brake = 1.0 + rho1.clamp_max(0.0)

        bp.copy_(b_t)

        n_eff = min(float(pc), (1.0 + d) / max(one_m_d, 1e-6))
        se2 = bv.clamp_min(1e-24).div(n_eff)

        bm_eff, se2_eff = bm, se2
        if self.hierarchical_eb and B >= 2:
            pg = max(1, int(pool_groups))
            if B % pg != 0 or (B // pg) < 2:
                pg = 1
            G = B // pg
            if G >= 2:
                bm_g = bm.view(P, pg, G, 3)
                se2_g = se2.view(P, pg, G, 3)
                mu_pool = bm_g.mean(dim=2, keepdim=True)
                se2_mean = se2_g.mean(dim=2, keepdim=True)
                if self.corr_exact_eb and "v_pool" in rec:
                    b_pool_t = b_t.view(P, pg, G, 3).mean(dim=2)
                    diff_p = b_pool_t - rec["b_pool_prev"]
                    rec["v_pool"].mul_(d).addcmul_(diff_p, diff_p, value=0.5 * one_m_d)
                    rec["b_pool_prev"].copy_(b_pool_t)
                    se2_pool_obs = rec["v_pool"].clamp_min(1e-24).div(n_eff).unsqueeze(2)
                    se2_pool = torch.maximum(se2_mean / float(G), torch.minimum(se2_pool_obs, se2_mean))
                    noise_between = (float(G) / float(G - 1)) * (se2_mean - se2_pool).clamp_min_(0.0)
                else:
                    se2_pool = se2_mean / float(G)
                    noise_between = se2_mean
                v_between = bm_g.var(dim=2, unbiased=True, keepdim=True)
                tau2_sig = (v_between - noise_between).clamp_min_(0.0)
                theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
                one_m_t = 1.0 - theta
                bm_eff = (theta * bm_g + one_m_t * mu_pool).view(P, B, 3)
                se2_eff = ((theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool).view(P, B, 3)

        g_new = self._compute_gates_from_stats(bm_eff, se2_eff, band_E=band_E, brake=brake)
        rec["g"].copy_(g_new)
        return True

    @torch.no_grad()
    def _update_v2_gates_2d_experts_bucketed(
        self,
        states: List[dict],
        b_cat: torch.Tensor,
        band_E_cat: Optional[torch.Tensor] = None,
    ):
        """
        Vectorized `(P, 3)` gate update for awake 2D MoE experts (`B = 1`) with heterogeneous
        per-expert `probe_count_int` and visit `gap_steps`. Eliminates `~45 * P` per-expert
        CUDA launches on 16–64-expert 2D MoE models.
        """
        P = len(states)
        dev = b_cat.device
        pcs = []
        gaps = []
        for s in states:
            pc = s["probe_count_int"] + 1
            s["probe_count_int"] = pc
            pcs.append(pc)
            g_s = max(1, self._global_step - s["last_active_step"]) if (self.gap_aware_moe and s["last_active_step"] > 0) else 1
            gaps.append(g_s)

        bm = torch.cat([s["b_mean"] for s in states], dim=0)  # (P, 3)
        bv = torch.cat([s["b_var"] for s in states], dim=0)
        bp = torch.cat([s["b_prev"] for s in states], dim=0)
        g_cur = torch.cat([s["g"] for s in states], dim=0)

        pc_t = torch.tensor(pcs, dtype=torch.float32, device=dev).unsqueeze(1)  # (P, 1)
        is_first = (pc_t < 1.5)  # (P, 1)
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

        if self.detrend:
            diff = b_cat - bp
            bv_sub = d * bv + (0.5 * one_m_d) * (diff * diff)
        else:
            diff = b_cat - bm
            bv_sub = d * bv + one_m_d * (diff * diff)
        bm_sub = d * bm + one_m_d * b_cat

        brake = None
        has_osc = self.overshoot_brake and ("r_osc" in states[0])
        if has_osc:
            r_osc = torch.cat([s["r_osc"] for s in states], dim=0)
            s_osc = torch.cat([s["s_osc"] for s in states], dim=0)
            r_sub = d * r_osc + one_m_d * (b_cat * bp)
            s_sub = d * s_osc + one_m_d * (0.5 * (b_cat * b_cat + bp * bp))
            r_new = torch.where(is_first, r_osc, r_sub)
            s_new = torch.where(is_first, s_osc, s_sub)
            rho1 = (r_new / s_new.clamp_min(1e-24)).clamp_(-1.0, 1.0)
            brake = 1.0 + rho1.clamp_max(0.0)

        bm_new = torch.where(is_first, b_cat, bm_sub)
        bv_new = torch.where(is_first, (b_cat * b_cat * 0.25).clamp_min(1e-18), bv_sub)
        n_eff = torch.minimum(pc_t, (1.0 + d_base) / one_m_d_raw.clamp_min(1e-6))
        se2 = bv_new.clamp_min(1e-24) / n_eff

        g_sub = self._compute_gates_from_stats(bm_new, se2, band_E=band_E_cat, brake=brake)
        if self.hp_warm_start:
            g_s2 = self._get_step2_pos(dev).unsqueeze(0).expand(P, 3)
            g_first = torch.where(b_cat > 0.0, g_s2, torch.zeros_like(g_cur))
        else:
            g_first = g_cur
        g_new = torch.where(is_first, g_first, g_sub)

        torch._foreach_copy_([s["b_mean"] for s in states], list(bm_new.split(1, dim=0)))
        torch._foreach_copy_([s["b_var"] for s in states], list(bv_new.split(1, dim=0)))
        torch._foreach_copy_([s["b_prev"] for s in states], list(b_cat.split(1, dim=0)))
        torch._foreach_copy_([s["g"] for s in states], list(g_new.split(1, dim=0)))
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
    ):
        """
        Ultra-low-overhead in-place gate update for always-active dense/per-head units and
        2D MoE experts. Supports Correlation-Exact EB, Bounded Energy-Balanced Shrinkage,
        Anti-Inversion Spike Floor, High-Pass Warm-Start, Lag-1 Overshoot Brake, and Gap Decay.
        `b_t` has shape (B, 3) float32 on param device.
        """
        pc = st["probe_count_int"] + 1
        st["probe_count_int"] = pc
        bm = st["b_mean"]
        bv = st["b_var"]
        bp = st["b_prev"]
        B = b_t.size(0)

        if pc == 1:
            bm.copy_(b_t)
            bv.copy_(b_t).mul_(b_t).mul_(0.25).clamp_min_(1e-18)
            bp.copy_(b_t)
            if self.corr_exact_eb and "v_pool" in st:
                pg = st["v_pool"].size(0)
                b_pool_t = b_t.view(pg, B // pg, 3).mean(dim=1)
                st["b_pool_prev"].copy_(b_pool_t)
                st["v_pool"].copy_(b_pool_t).mul_(b_pool_t).mul_(0.25).clamp_min_(1e-18)
            if self.hp_warm_start:
                # Immediately zero negative-alignment bands on Step 2; smoothly open confirmed positive bands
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

        if self.detrend:
            diff = b_t - bp
            bv.mul_(d).addcmul_(diff, diff, value=0.5 * one_m_d)
        else:
            diff = b_t - bm
            bv.mul_(d).addcmul_(diff, diff, value=one_m_d)
        bm.mul_(d).add_(b_t, alpha=one_m_d)

        brake = None
        if self.overshoot_brake and "r_osc" in st:
            r_osc = st["r_osc"]
            s_osc = st["s_osc"]
            r_osc.mul_(d).addcmul_(b_t, bp, value=one_m_d)
            s_osc.mul_(d).add_(0.5 * (b_t * b_t + bp * bp), alpha=one_m_d)
            rho1 = (r_osc / s_osc.clamp_min(1e-24)).clamp_(-1.0, 1.0)
            brake = 1.0 + rho1.clamp_max(0.0)

        bp.copy_(b_t)

        n_eff = min(float(pc), (1.0 + d_base) / max(one_m_d_raw, 1e-6))
        se2 = bv.clamp_min(1e-24).div(n_eff)

        se2_pool_obs = None
        if self.corr_exact_eb and "v_pool" in st:
            pg = st["v_pool"].size(0)
            b_pool_t = b_t.view(pg, B // pg, 3).mean(dim=1)
            diff_p = b_pool_t - st["b_pool_prev"]
            st["v_pool"].mul_(d).addcmul_(diff_p, diff_p, value=0.5 * one_m_d)
            st["b_pool_prev"].copy_(b_pool_t)
            se2_pool_obs = st["v_pool"].clamp_min(1e-24).div(n_eff).unsqueeze(1)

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
        sub_mask = active_mask & (pc > 0)

        pc = torch.where(active_mask, pc + 1, pc)
        st["probe_count"] = pc

        fm = first_mask.unsqueeze(1)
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
            brake = 1.0 + rho1.clamp_max(0.0)

        bm = torch.where(fm, b_t, torch.where(sm, bm_sub, bm))
        bv = torch.where(fm, (b_t * b_t * 0.25).clamp_min(1e-18), torch.where(sm, bv_sub, bv))
        bp = torch.where(active_mask.unsqueeze(1), b_t, bp)

        n_eff = torch.minimum(pc.float().clamp_min(1.0).unsqueeze(1), (1.0 + d_base) / one_m_d_raw.clamp_min(1e-6))
        se2 = bv.clamp_min(1e-24) / n_eff

        se2_pool_obs = None
        if self.corr_exact_eb and "v_pool" in st:
            act_f = active_mask.unsqueeze(1).to(torch.float32)
            n_pr = act_f.sum()
            has_pr = n_pr > 0.5
            b_pool_t = (b_t * act_f).sum(dim=0, keepdim=True) / n_pr.clamp_min(1.0)  # (1, 3)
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

        warm_mask = pc >= 2
        if self.hp_warm_start:
            g_s2_pos = self._get_step2_pos(b_t.device).unsqueeze(0).expand_as(st["g"])
            g_first_fb = torch.where(b_t > 0.0, g_s2_pos, torch.zeros_like(st["g"]))
        else:
            g_first_fb = st["g"]
        if self.hierarchical_eb:
            has_prior_t = (warm_mask.sum() >= 2)
            bm_eff, se2_eff = self._apply_hierarchical_eb(
                bm, se2, pool_groups=1, warm_mask=warm_mask, se2_pool_obs=se2_pool_obs
            )
            g_new = self._compute_gates_from_stats(bm_eff, se2_eff, band_E=band_E, brake=brake)
            g_first = torch.where(has_prior_t, g_new, g_first_fb)
            st["g"] = torch.where((sub_mask & warm_mask).unsqueeze(1), g_new, torch.where(fm, g_first, st["g"]))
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
    def _alloc_mom(self, p: torch.Tensor):
        if self.mom_int8:
            block_size = 128
            orig_shape = tuple(p.shape)
            numel = p.numel()
            rem = numel % block_size
            pad = (block_size - rem) if rem != 0 else 0
            n_blocks = (numel + pad) // block_size
            dev_store = torch.device("cpu") if (self.mom_offload and p.is_cuda) else p.device
            return {
                "int8": True,
                "q": torch.zeros((n_blocks, block_size), dtype=torch.int8, device=dev_store),
                "scale": torch.zeros((n_blocks, 1), dtype=torch.float32, device=dev_store),
                "meta": (orig_shape, numel, pad, block_size),
            }
        m_dtype = torch.bfloat16 if (self.mom_bf16 and p.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
        if self.mom_offload and p.is_cuda:
            return torch.zeros(p.shape, dtype=m_dtype, device="cpu")
        return torch.zeros_like(p, dtype=m_dtype)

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
            scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min_(1e-12).div_(127.0)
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

        N_g = D_g.size(2)
        u_prev = self._ph_u_state.get(u_key) if u_key is not None else None
        if u_prev is not None and u_prev.shape == (Q_tot, N_g, 1) and u_prev.device == D_g.device and u_prev.dtype == D_g.dtype:
            u = u_prev
            n_iters = 2
        else:
            ukey = (N_g, D_g.device, D_g.dtype)
            u0 = self._ph_u_cache.get(ukey)
            if u0 is None:
                idx = torch.arange(N_g, device=D_g.device, dtype=torch.float32)
                vec = torch.cos(0.73 * idx + 0.19)
                vec = vec / vec.norm().clamp_min(1e-12)
                u0 = vec.to(D_g.dtype).view(1, N_g, 1)
                self._ph_u_cache[ukey] = u0
            u = u0.expand(Q_tot, -1, -1)
            n_iters = 3

        op_est = None
        for _ in range(n_iters):
            v = torch.bmm(D_g, u)
            vn = torch.linalg.vector_norm(v, dim=1, keepdim=True, dtype=torch.float32)
            v = v / vn.clamp_min(1e-12).to(D_g.dtype)
            u_raw = torch.bmm(D_g.transpose(1, 2), v)
            op_est = torch.linalg.vector_norm(u_raw, dim=1, keepdim=True, dtype=torch.float32)
            u = u_raw / op_est.clamp_min(1e-12).to(D_g.dtype)

        if u_key is not None:
            self._ph_u_state[u_key] = u

        op_cap = max(self.redist_max, 1.25)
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
    ) -> dict:
        st = self.state[p]
        if len(st) == 0:
            dev = p.device
            st["step"] = 0
            st["M"] = self._alloc_mom(p)
            st["probe_count_int"] = 0
            if is_expert:
                st["sleep_streak_int"] = 0
                st["last_active_step"] = 0
                if B > 1:
                    st["probe_count"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["sleep_streak"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["prev_computed"] = torch.zeros(B, dtype=torch.bool, device=dev)
                    st["last_active_step_t"] = torch.zeros(B, dtype=torch.long, device=dev)
            st["b_mean"] = torch.zeros(B, 3, dtype=torch.float32, device=dev)
            st["b_var"] = torch.full((B, 3), 1e-12, dtype=torch.float32, device=dev)
            st["b_prev"] = torch.zeros(B, 3, dtype=torch.float32, device=dev)
            if self.hp_warm_start:
                st["g"] = torch.tensor([1.0, 0.50, 0.25], dtype=torch.float32, device=dev).unsqueeze(0).expand(B, 3).clone()
            else:
                st["g"] = torch.ones(B, 3, dtype=torch.float32, device=dev)
            if self.overshoot_brake:
                st["r_osc"] = torch.zeros(B, 3, dtype=torch.float32, device=dev)
                st["s_osc"] = torch.full((B, 3), 1e-12, dtype=torch.float32, device=dev)
            if self.corr_exact_eb and self.hierarchical_eb and B >= 2:
                pg = max(1, int(pool_groups)) if ((not is_expert) and (B % max(1, int(pool_groups)) == 0) and (B // max(1, int(pool_groups)) >= 2)) else 1
                st["v_pool"] = torch.full((pg, 3), 1e-12, dtype=torch.float32, device=dev)
                st["b_pool_prev"] = torch.zeros(pg, 3, dtype=torch.float32, device=dev)
                if is_expert:
                    st["pool_pc_t"] = torch.zeros((), dtype=torch.long, device=dev)
            st["sketch_obj"] = None
            st["sketch_scale"] = 1.0
            st["Y_prev"] = None  # (3, B, m_s, n_s) in bf16/fp16
        return st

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
        B, m, n = _split_to_batched(G0, num_heads, split_dim).shape
        M_eff_list = []
        for p, G_t in chunk:
            st = self.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["M"] = self._alloc_mom(p)
            st["step"] += 1
            M, needs_wb = self._read_mom(st, p, p.device)
            M.mul_(beta).add_(G_t, alpha=1.0 - beta)
            if needs_wb:
                self._write_mom(st, M)
            M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M
            M_eff_list.append(_split_to_batched(M_eff, num_heads, split_dim))
            if needs_wb and nesterov:
                del M

        M_cat = torch.cat(M_eff_list, dim=0)  # (P*B, m, n)
        del M_eff_list
        D_cat = muon_ns5_kernel(M_cat, bf16=self.bf16)
        scale = self._scale_factor(m, n)
        for i, (p, _) in enumerate(chunk):
            delta = _unsplit_from_batched(D_cat[i * B:(i + 1) * B], orig_shape, num_heads, split_dim)
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(delta.to(p.dtype), alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1
        sketch_cache: dict = {}
        is_wavemuon_fast = self.mode in ("wavemuon", "wavemuon_v3", "wavemuon_v4")
        use_bucketing = (self.bucket_max_mb > 0.0) and (self.mode in ("wavemuon_v4", "wavemuon_v3", "wavemuon", "muon"))

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            use_matrix = group.get("use_matrix", True)

            if not use_matrix:
                beta1, beta2 = group["adam_betas"]
                eps = group["adam_eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    m_buf = st["exp_avg"]
                    v_buf = st["exp_avg_sq"]
                    gf = g.float()
                    m_buf.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    v_buf.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** st["step"]
                    bc2 = 1.0 - beta2 ** st["step"]
                    step_size = lr / bc1
                    denom = (v_buf.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.add_((m_buf / denom).to(p.dtype), alpha=-step_size)
                continue

            beta = group["momentum"]
            nesterov = group["nesterov"]
            num_heads = group.get("num_heads", 1)
            split_dim = group.get("split_dim", 0)
            pool_groups = group.get("pool_groups", 1)
            is_expert = group.get("is_expert", False)

            # WaveMuon v4 Active 2D Expert Cross-Layer Bucketing (+ 3D fused passthrough)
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
                    st = self._init_wavemuon_state(p, 1, is_expert=True, pool_groups=1)
                    st["step"] += 1
                    self.moe_stats["total_expert_steps"] += 1
                    wake_window = (
                        (st["step"] % self.sleep_probe_every) == 0
                        or ((st["step"] - 1) % self.sleep_probe_every) == 0
                    )
                    if st["sleep_streak_int"] >= self.sleep_patience and not wake_window:
                        self.moe_stats["sleep_skips"] += 1
                        continue
                    bkey = (p.device, p.dtype, tuple(p.shape))
                    shape_buckets_exp.setdefault(bkey, []).append((p, G_t))

                for (dev, _dt, orig_shape), items in shape_buckets_exp.items():
                    m_u, n_u = orig_shape[0], orig_shape[1]
                    bf16_ok = self.bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported()
                    elem_bytes = 2 if bf16_ok else 4
                    bytes_per_p = max(1, 4 * m_u * n_u * elem_bytes)
                    max_chunk = max(1, int((self.bucket_max_mb * 1e6) // bytes_per_p))
                    for start in range(0, len(items), max_chunk):
                        chunk = items[start:start + max_chunk]
                        if len(chunk) >= 2:
                            self._step_bucketed_wavemuon(
                                chunk, lr, wd, beta, nesterov,
                                1, 0, 1, sketch_cache,
                                is_expert_2d=True,
                                step_already_incremented=True,
                            )
                        else:
                            p, G_t = chunk[0]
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
                    n_temp = 4 if is_wavemuon_fast else 2
                    bytes_per_p = max(1, n_temp * B_u * m_u * n_u * elem_bytes)
                    max_chunk = max(1, int((self.bucket_max_mb * 1e6) // bytes_per_p))

                    for start in range(0, len(items), max_chunk):
                        chunk = items[start:start + max_chunk]
                        if len(chunk) >= 2:
                            if is_wavemuon_fast:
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
                            if is_wavemuon_fast:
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
          - Auxiliary decoupled AdamW group (embeddings, lm_head, norms, biases, MoE routers)
        """
        eff_mode = cls.DEFAULT_MODE if mode is None else mode
        cfg = getattr(model, "config", None)
        if num_heads is None and cfg is not None:
            num_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", None))
        if num_kv_heads is None and cfg is not None:
            num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
        if num_kv_heads is None:
            num_kv_heads = num_heads

        if aux_lr is None:
            aux_lr = min(lr * 0.25, 1e-3) if lr >= 5e-4 else min(lr * 0.25, 1e-5)

        aux_keywords = ("embed", "wte", "wpe", "lm_head", "norm", "ln_", "router", "shared_expert_gate")
        expert_keywords = ("experts.", "block_sparse_moe.experts", "moe.experts", "mlp.experts")

        # Bucket params cleanly by (use_matrix, num_heads, split_dim, pool_groups, is_expert)
        buckets: Dict[Tuple[bool, int, int, int, bool], List[torch.nn.Parameter]] = {}
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()

            # 1D tensors, embeddings, lm_head, norms, and MoE routers -> AdamW
            is_router = (lname.endswith(".mlp.gate.weight") or ".router." in lname or ".gate.weight" in lname and "experts" not in lname and "gate_proj" not in lname)
            if p.ndim not in (2, 3) or any(k in lname for k in aux_keywords) or is_router:
                buckets.setdefault((False, 1, 0, 1, False), []).append(p)
                continue

            # MoE expert parameters (2D per-expert Linear or 3D fused experts tensor)
            if per_expert and (p.ndim == 3 or any(k in lname for k in expert_keywords)):
                buckets.setdefault((True, 1, 0, 1, True), []).append(p)
                continue

            # Attention per-head parameters (Q / K / V / O / fused QKV)
            if per_head and p.ndim == 2 and num_heads is not None and num_heads > 1:
                m, n = p.shape
                if (lname.endswith("q_proj.weight") or ".q_proj." in lname) and (m % num_heads == 0) and (m // num_heads >= 16):
                    buckets.setdefault((True, int(num_heads), 0, 1, False), []).append(p)
                    continue
                if (lname.endswith("k_proj.weight") or lname.endswith("v_proj.weight")) and num_kv_heads is not None and num_kv_heads > 1 and (m % num_kv_heads == 0) and (m // num_kv_heads >= 16):
                    buckets.setdefault((True, int(num_kv_heads), 0, 1, False), []).append(p)
                    continue
                if (lname.endswith("o_proj.weight") or ".o_proj." in lname) and (n % num_heads == 0) and (n // num_heads >= 16):
                    buckets.setdefault((True, int(num_heads), 1, 1, False), []).append(p)
                    continue
                if ".attn.qkv." in lname or ".c_attn." in lname:
                    # Fused QKV: pool_groups=3 keeps Q, K, and V head pooling strictly separate!
                    if (m == 3 * n) and (m % (3 * num_heads) == 0) and (m // (3 * num_heads) >= 16):
                        buckets.setdefault((True, int(3 * num_heads), 0, 3, False), []).append(p)
                        continue
                    if (n == 3 * m) and (n % (3 * num_heads) == 0) and (n // (3 * num_heads) >= 16):
                        buckets.setdefault((True, int(3 * num_heads), 1, 3, False), []).append(p)
                        continue
                if (".attn.proj." in lname or ".c_proj." in lname) and ("attn" in lname):
                    sdim_proj = 0 if ".c_proj." in lname else 1
                    dim_len = m if sdim_proj == 0 else n
                    if (dim_len % num_heads == 0) and (dim_len // num_heads >= 16):
                        buckets.setdefault((True, int(num_heads), sdim_proj, 1, False), []).append(p)
                        continue

            # Standard dense 2D hidden matrix
            buckets.setdefault((True, 1, 0, 1, False), []).append(p)

        param_groups = []
        for (use_matrix, nh, sdim, pgrp, is_exp), params in buckets.items():
            if not params:
                continue
            param_groups.append({
                "params": params,
                "use_matrix": use_matrix,
                "lr": lr if use_matrix else aux_lr,
                "weight_decay": weight_decay if use_matrix else 0.0,
                "num_heads": nh,
                "split_dim": sdim,
                "pool_groups": pgrp,
                "is_expert": is_exp,
            })

        if verbose:
            summary = [
                (g["use_matrix"], g["num_heads"], g["split_dim"], g["pool_groups"], g["is_expert"], len(g["params"]))
                for g in param_groups
            ]
            print(f"[{cls.__name__}.from_model] groups (matrix, heads, sdim, pgrp, expert, count): {summary}")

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
    Drop-in WaveMuon v4 optimizer:
      - Exact 15-matmul cubic-quintic high-pass filtration (Lean 4 Thm J)
      - Signed Block-Folded Sketch (unbiased any-K, 0 localized spike var, Lean 4 Thm P)
      - Correlation-Exact Hierarchical Empirical-Bayes pooling (Lean 4 Thm M)
      - Bounded Energy-Balanced Shrinkage + Anti-Inversion Spike Floor (Lean 4 Thm N)
      - High-Pass Warm-Start + Lag-1 Overshoot Brake + Per-Head Trust-Region Cap (Lean 4 Thm O)
      - Sketch-Based Redistribution Norm, Zero-Sync 3D MoE, Active 2D Expert Cross-Layer
        Bucketing, Gap-Aware MoE Decay, and optional Native Blockwise int8 Momentum (`mom_int8=True`)
    """

    DEFAULT_MODE = "wavemuon_v4"
