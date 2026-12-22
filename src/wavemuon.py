"""
WaveMuon v3 (backward-compatible with v2 & v1):
Distribution-Free, Zero-Overhead Spectral Wavelet Gating Unifying Matrix Optimization
Across Pretraining, RLVR, Multi-Head Attention, and MoE.

Key Mathematical & Systems Upgrades:
  1. 15-Matmul Cubic-Quintic High-Pass Filtration (v3, Lean Thm J):
       Step-1 residual factorization of p_opt(x) = (9/4) x - (5/2) x^3 + (5/4) x^5:
         F0_v3(s) = 2 s^3 - s^5 = s^3 (2 - s^2),    X1 = (9/4) X0 - (5/4) F0_v3
       yields the exact 15-matmul monotone dyadic chain 0 <= F0_v3 <= X0 <= X5 <= 1
       with cubic high-pass D0 = 2s^3 - s^5 (200x sharper noise suppression at s=0.05
       than v2's linear floor s) and zero-endpoint mid-band D1 = s(1 - s^2)^2,
       matching vanilla Muon NS5's exact 15 matrix multiplications.
     (v2 15-matmul basis [X0, X1, X5] and v1 16-matmul basis [s^5, s, X5] are preserved.)
  2. Adaptive Cache-Line Stratified Partition Sketch (v3, Lean Thm H):
       Adaptive width r(D) = min(D, max(16, 16 * ceil(2 * sqrt(D) / 16))) paired with
       exact disjoint cache-line (16-col) residue classes eliminates wide-MLP spatial
       sketch variance while remaining strictly unbiased for arbitrary non-divisible D.
  3. Detrended First-Difference Variance (v2/v3, Lean Thm H):
       von Neumann successive difference 0.5 * (b_t - b_{t-1})^2 cuts smooth drift
       variance inflation by 800x vs pre-update EMA (722x vs post-update) at d=0.95.
  4. Thresholded Positive-Part James-Stein Gate (v3, Lean Thm K):
       g_k = 1_{bm_k > 0} * (z_k^2 - tau_0)_+ / ((z_k^2 - tau_0)_+ + c_0) (tau_0 = 1.0)
       zeros 84.1% of pure-noise probes (E[g_k] = 0.0753 vs 0.1722) with minimal signal cost.
  5. Unified Hierarchical Empirical-Bayes Unit Pooling (v3, Lean Thm L):
       Shrinks multi-head attention (Q/K/V separated) and sparse MoE expert gates toward
       subgroup priors with exact variance reduction se_shrunk^2 = theta^2 se^2 + (1-theta)^2 se_pool^2.
  6. Confidence-Gated Redistribution (v2/v3, Lean Thm I) & VRAM-Bounded Chunked Shape
     Bucketing (v3, shared across WaveMuon & Muon for apples-to-apples speed parity).
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn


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
        # WaveMuon v2/v3 defaults (None resolves cleanly per mode for exact backward compatibility)
        sketch_cols: Optional[int] = None,      # v3 default: 0 (adaptive r(D)); v2 default: 64
        sketch_mode: Optional[str] = None,      # v3 default: "stratified"; v2 default: "block"
        detrend: bool = True,                   # von Neumann first-difference variance
        redist_max: float = 1.25,               # exact dyadic 5/4 cap, active ONLY when g_max > 0.5
        ema_decay: float = 0.95,
        c0: float = 1.0,
        gate_tau: Optional[float] = None,       # v3 default: 1.0 (chi^2_1 noise-floor); v2 default: 0.0
        hierarchical_eb: Optional[bool] = None, # v3 default: True; v2 default: False
        bucket_max_mb: Optional[float] = None,  # v3 default: 256.0 MB; v2/muon default: 0.0 (opt-in)
        bf16: bool = True,
        mom_bf16: bool = False,                 # optional bf16 momentum buffer for 7B+ models on 40GB GPUs
        mom_offload: bool = False,              # optional CPU-offloaded momentum buffer (bit-identical math, saves 14GB VRAM on 7B)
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
        is_v3 = (mode == "wavemuon_v3")
        self.sketch_cols = (0 if is_v3 else 64) if sketch_cols is None else int(sketch_cols)
        self.sketch_mode = ("stratified" if is_v3 else "block") if sketch_mode is None else sketch_mode
        self.detrend = detrend
        self.redist_max = redist_max
        self.ema_decay = ema_decay
        self.c0 = c0
        self.gate_tau = (1.0 if is_v3 else 0.0) if gate_tau is None else float(gate_tau)
        self.hierarchical_eb = is_v3 if hierarchical_eb is None else bool(hierarchical_eb)
        self.bucket_max_mb = (256.0 if is_v3 else 0.0) if bucket_max_mb is None else float(bucket_max_mb)
        self.bf16 = bf16
        self.mom_bf16 = mom_bf16
        self.mom_offload = mom_offload
        self.sleep_thresh = sleep_thresh
        self.sleep_patience = sleep_patience
        self.sleep_probe_every = sleep_probe_every
        self.probe_every = probe_every
        self.bulk_boost = bulk_boost

        # Precomputed disjoint cache-line stratified partition tables keyed by (dim, r, device)
        self._strat_tables: Dict[Tuple[int, int, torch.device], Tuple[Optional[List[torch.Tensor]], int]] = {}

        # MoE telemetry counters
        self.moe_stats = {
            "total_expert_steps": 0,
            "zero_grad_skips": 0,
            "sleep_skips": 0,
        }

    def _scale_factor(self, m: int, n: int) -> float:
        if self.rms_scale == "moonlight":
            return 0.2 * math.sqrt(max(m, n))
        elif self.rms_scale == "aspect":
            return math.sqrt(max(1.0, m / n))
        return 1.0

    def get_gate_summary(self) -> Dict[str, object]:
        """Returns learned (g_spike, g_mid, g_bulk) summary across all matrices/heads + MoE stats."""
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

    def _get_stratified_table(
        self,
        sketch_dim: int,
        r: int,
        device: torch.device,
    ) -> Tuple[Optional[List], int]:
        """
        Builds and caches an exact disjoint cache-line stratified partition of {0, ..., sketch_dim-1}
        into K residue classes of contiguous 16-element tiles spread uniformly across the full axis.
        Uses a fast strided-view descriptor ("view", n_super, K, tile_w, b) whenever K * tile_w
        divides sketch_dim (standard Transformer dims), falling back to exact LongTensor index
        classes for arbitrary non-divisible/prime dimensions.
        """
        tkey = (sketch_dim, r, device)
        if tkey in self._strat_tables:
            return self._strat_tables[tkey]
        if r >= sketch_dim:
            res = (None, 1)
            self._strat_tables[tkey] = res
            return res
        tile_w = 16 if sketch_dim >= 64 else 1
        n_tiles = (sketch_dim + tile_w - 1) // tile_w
        K = max(1, min(n_tiles, sketch_dim // r))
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
                table.append(torch.tensor(cols, dtype=torch.long, device=device))
        res = (table, K)
        self._strat_tables[tkey] = res
        return res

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
        if self.sketch_mode == "stratified":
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
    def _sketch_project(self, T3: torch.Tensor, sketch_axis: int, sketch_obj, out_dtype: torch.dtype) -> torch.Tensor:
        """
        Projects batched 3D tensor T3 (B, m, n) along `sketch_axis` (1 or 2) into low-dim sketch.
        SLICES FIRST before casting to out_dtype so HBM traffic is reduced proportionally to K!
        """
        if self.sketch_mode == "stratified":
            if sketch_obj is None:
                return T3.to(out_dtype)
            if isinstance(sketch_obj, tuple) and sketch_obj[0] == "view":
                _, n_super, K_s, tile_w, b_idx = sketch_obj
                B_t, m_t, n_t = T3.shape
                if sketch_axis == 2:
                    return T3.reshape(B_t, m_t, n_super, K_s, tile_w)[:, :, :, b_idx, :].reshape(B_t, m_t, n_super * tile_w).to(out_dtype)
                else:
                    return T3.reshape(B_t, n_super, K_s, tile_w, n_t)[:, :, b_idx, :, :].reshape(B_t, n_super * tile_w, n_t).to(out_dtype)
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
    def _apply_hierarchical_eb(
        self,
        bm: torch.Tensor,
        se2: torch.Tensor,
        pool_groups: int = 1,
        warm_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Unified Hierarchical Empirical-Bayes Unit Pooling (Lean 4 Theorem L):
          - For Per-Head Attention (`warm_mask is None`): pools within each subgroup
            (e.g., Q, K, V separated when `pool_groups=3`).
          - For Sparse MoE Experts (`warm_mask` = experts with probe_count >= 2):
            shrinks warm experts toward the active layer-expert prior and warm-starts
            cold experts (`~warm_mask`) with the pooled prior `(mu_pool, se2_pool)`.
          - Shrinks BOTH mean AND variance (`se2_shrunk = theta^2 * se2 + (1-theta)^2 * se2_pool`)
            so high-noise regimes recover exact layer-level SNR without mutating raw EMA state.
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
            se2_pool = se2_mean / float(G)
            v_between = bm_g.var(dim=1, unbiased=True, keepdim=True)
            tau2_sig = (v_between - se2_mean).clamp_min_(0.0)
            theta = tau2_sig / (tau2_sig + se2_g).clamp_min(1e-24)
            one_m_t = 1.0 - theta
            bm_eff = theta * bm_g + one_m_t * mu_pool
            se2_eff = (theta * theta) * se2_g + (one_m_t * one_m_t) * se2_pool
            return bm_eff.view(B, 3), se2_eff.view(B, 3)

        # Sparse MoE hierarchical pooling across warm experts (probe_count >= 2)
        n_warm = int(warm_mask.sum().item())
        if n_warm < 2:
            return bm, se2
        bm_w = bm[warm_mask]      # (nw, 3)
        se2_w = se2[warm_mask]    # (nw, 3)
        mu_pool = bm_w.mean(dim=0, keepdim=True)          # (1, 3)
        se2_mean = se2_w.mean(dim=0, keepdim=True)        # (1, 3)
        se2_pool = se2_mean / float(n_warm)               # (1, 3)
        v_between = bm_w.var(dim=0, unbiased=True, keepdim=True)  # (1, 3)
        tau2_sig = (v_between - se2_mean).clamp_min_(0.0)         # (1, 3)
        theta = tau2_sig / (tau2_sig + se2).clamp_min(1e-24)      # (B, 3)
        one_m_t = 1.0 - theta
        bm_warm_eff = theta * bm + one_m_t * mu_pool
        se2_warm_eff = (theta * theta) * se2 + (one_m_t * one_m_t) * se2_pool
        wm = warm_mask.unsqueeze(1)
        bm_eff = torch.where(wm, bm_warm_eff, mu_pool.expand_as(bm))
        se2_eff = torch.where(wm, se2_warm_eff, se2_pool.expand_as(se2))
        return bm_eff, se2_eff

    @torch.no_grad()
    def _compute_gates_from_stats(self, bm_eff: torch.Tensor, se2_eff: torch.Tensor) -> torch.Tensor:
        """
        Computes positive-part James-Stein / Wiener spectral gates (Lean 4 Theorems F & K):
          g_k = 1_{bm_eff > 0} * (z^2 - gate_tau)_+ / ((z^2 - gate_tau)_+ + c0).
        """
        z2 = (bm_eff * bm_eff) / se2_eff.clamp_min(1e-24)
        if self.gate_tau > 0.0:
            z2 = (z2 - self.gate_tau).clamp_min_(0.0)
        g_new = z2 / (z2 + self.c0)
        g_new.masked_fill_(bm_eff <= 0.0, 0.0)
        return g_new

    @torch.no_grad()
    def _update_v2_gates_dense(self, st: dict, b_t: torch.Tensor, pool_groups: int = 1):
        """
        Ultra-low-overhead in-place Wiener / James-Stein gate update for always-active
        dense/per-head units. Supports Hierarchical EB pooling in v3.
        `b_t` has shape (B, 3) float32 on param device.
        """
        pc = st["probe_count_int"] + 1
        st["probe_count_int"] = pc
        bm = st["b_mean"]
        bv = st["b_var"]
        bp = st["b_prev"]

        if pc == 1:
            bm.copy_(b_t)
            bv.copy_(b_t).mul_(b_t).mul_(0.25).clamp_min_(1e-18)
            bp.copy_(b_t)
            return

        d = min(self.ema_decay, 1.0 - 1.0 / pc)
        one_m_d = 1.0 - d
        if self.detrend:
            diff = b_t - bp
            bv.mul_(d).addcmul_(diff, diff, value=0.5 * one_m_d)
        else:
            diff = b_t - bm
            bv.mul_(d).addcmul_(diff, diff, value=one_m_d)
        bm.mul_(d).add_(b_t, alpha=one_m_d)
        bp.copy_(b_t)

        n_eff = min(float(pc), (1.0 + d) / max(one_m_d, 1e-6))
        se2 = bv.clamp_min(1e-24).div(n_eff)
        bm_eff, se2_eff = self._apply_hierarchical_eb(bm, se2, pool_groups=pool_groups)
        g_new = self._compute_gates_from_stats(bm_eff, se2_eff)
        st["g"].copy_(g_new)

    @torch.no_grad()
    def _update_v2_gates_batched(self, st: dict, b_t: torch.Tensor, active_mask: Optional[torch.Tensor] = None):
        """
        Masked per-unit (B, 3) EMA mean, detrended first-difference variance, and Wiener/JS gates
        for sparse MoE experts where individual experts have distinct probe counts.
        """
        if active_mask is None:
            self._update_v2_gates_dense(st, b_t)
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

        d = torch.minimum(
            torch.full_like(pc, self.ema_decay, dtype=torch.float32),
            1.0 - 1.0 / pc.float().clamp_min(2.0),
        ).unsqueeze(1)

        if self.detrend:
            diff = b_t - bp
            var_obs = 0.5 * (diff * diff)
        else:
            diff = b_t - bm
            var_obs = diff * diff

        bm_sub = d * bm + (1.0 - d) * b_t
        bv_sub = d * bv + (1.0 - d) * var_obs

        bm = torch.where(fm, b_t, torch.where(sm, bm_sub, bm))
        bv = torch.where(fm, (b_t * b_t * 0.25).clamp_min(1e-18), torch.where(sm, bv_sub, bv))
        bp = torch.where(active_mask.unsqueeze(1), b_t, bp)

        n_eff = torch.minimum(pc.float().clamp_min(1.0).unsqueeze(1), (1.0 + d) / (1.0 - d).clamp_min(1e-6))
        se2 = bv.clamp_min(1e-24) / n_eff

        warm_mask = pc >= 2
        has_warm_prior = self.hierarchical_eb and (int(warm_mask.sum().item()) >= 2)
        if has_warm_prior:
            bm_eff, se2_eff = self._apply_hierarchical_eb(bm, se2, pool_groups=1, warm_mask=warm_mask)
            g_new = self._compute_gates_from_stats(bm_eff, se2_eff)
            # Update both warm active experts AND newly seen cold experts using the active prior
            upd_mask = (sub_mask & warm_mask) | first_mask
            st["g"] = torch.where(upd_mask.unsqueeze(1), g_new, st["g"])
        else:
            g_new = self._compute_gates_from_stats(bm, se2)
            st["g"] = torch.where((sub_mask & warm_mask).unsqueeze(1), g_new, st["g"])

        st["b_mean"] = bm
        st["b_var"] = bv
        st["b_prev"] = bp

    @torch.no_grad()
    def _filtration_3band(self, M_eff3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "wavemuon_v3":
            return extremal_monotone_3band_v3(M_eff3, ns_steps=5, bf16=self.bf16)
        return extremal_monotone_3band_v2(M_eff3, ns_steps=5, bf16=self.bf16)

    @torch.no_grad()
    def _alloc_mom(self, p: torch.Tensor) -> torch.Tensor:
        m_dtype = torch.bfloat16 if (self.mom_bf16 and p.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
        if self.mom_offload and p.is_cuda:
            return torch.zeros(p.shape, dtype=m_dtype, device="cpu")
        return torch.zeros_like(p, dtype=m_dtype)

    @torch.no_grad()
    def _init_wavemuon_state(
        self,
        p: torch.Tensor,
        B: int,
        is_expert: bool,
    ) -> dict:
        st = self.state[p]
        if len(st) == 0:
            dev = p.device
            st["step"] = 0
            st["M"] = self._alloc_mom(p)
            st["probe_count_int"] = 0
            if is_expert:
                st["sleep_streak_int"] = 0
                if B > 1:
                    st["probe_count"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["sleep_streak"] = torch.zeros(B, dtype=torch.long, device=dev)
                    st["prev_computed"] = torch.zeros(B, dtype=torch.bool, device=dev)
            st["b_mean"] = torch.zeros(B, 3, dtype=torch.float32, device=dev)
            st["b_var"] = torch.full((B, 3), 1e-12, dtype=torch.float32, device=dev)
            st["b_prev"] = torch.zeros(B, 3, dtype=torch.float32, device=dev)
            st["g"] = torch.ones(B, 3, dtype=torch.float32, device=dev)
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
    ):
        orig_shape = tuple(p.shape)
        G3 = _split_to_batched(G_t, num_heads, split_dim)  # (B, m, n)
        B, m, n = G3.shape
        dev = p.device

        # Canonical sketch along the LARGER dimension so sketch VRAM <= 3 * min(m,n) * r
        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m

        st = self._init_wavemuon_state(p, B, is_expert)
        st["step"] += 1

        # ---------------------------------------------------------------------
        # 1. MoE Per-Expert Zero-Grad Fast-Skip & Auto-Sleep Check
        # ---------------------------------------------------------------------
        nonzero_g = None
        if is_expert:
            self.moe_stats["total_expert_steps"] += B
            if B == 1:
                # Unrouted 2D experts have p.grad is None (skipped in 0.0ms in step()).
                # Sleeping 2D experts stay awake on TWO consecutive steps of each wake cycle
                # (step % K == 0 refreshes Y_prev; (step-1) % K == 0 probes & updates sleep_streak)
                # and freeze weights (no NS, no weight decay) on sleeping steps.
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
            if is_expert and B > 1 and self.mode == "wavemuon_v3" and "expert_sketches" in st:
                # Persistent per-expert probing: unrouted experts keep their frozen last-active
                # Y_prev & sketch descriptor, enabling 100% repeat-visit probing on sparse MoEs!
                probe_mask = nonzero_g & st["prev_computed"]
                b_t = torch.zeros(B, 3, dtype=torch.float32, device=dev)
                if probe_mask.any():
                    probe_idx = probe_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                    # Group by saved sketch descriptor id for batched inner products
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
                        fs_g = (Y_g * Z_g.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(s_sc)  # (3, g)
                        bt_g = fs_g.transpose(0, 1).clone()
                        bt_g[:, 1:].sub_(fs_g[:2].transpose(0, 1))
                        b_t[idx_t] = bt_g
                self._update_v2_gates_batched(st, b_t, active_mask=probe_mask)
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
                # f_k[b] = scale * <Z[b], Y_prev[k, b]>_F in fp32 without materializing fp32 tensors
                fs = (Y_prev * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])  # (3, B)
                b_t = fs.transpose(0, 1).clone()  # (B, 3)
                b_t[:, 1:].sub_(fs[:2].transpose(0, 1))
                if is_expert and B > 1:
                    probe_mask = nonzero_g & st["prev_computed"]
                    self._update_v2_gates_batched(st, b_t, active_mask=probe_mask)
                    g_max_b = st["g"].max(dim=1).values
                    is_low = (g_max_b < self.sleep_thresh) & (st["probe_count"] >= 5)
                    st["sleep_streak"] = torch.where(
                        probe_mask,
                        torch.where(is_low, st["sleep_streak"] + 1, torch.zeros_like(st["sleep_streak"])),
                        st["sleep_streak"],
                    )
                else:
                    self._update_v2_gates_dense(st, b_t, pool_groups=pool_groups)
                    if is_expert and st["probe_count_int"] >= 5 and (st["step"] % 2 == 0):
                        if float(st["g"].max().item()) < self.sleep_thresh:
                            st["sleep_streak_int"] += 1
                        else:
                            st["sleep_streak_int"] = 0

        # ---------------------------------------------------------------------
        # 3. Momentum EMA + Nesterov Lookahead (zero extra fp32 grad copies!)
        # ---------------------------------------------------------------------
        M_store = st["M"]
        offloaded = (M_store.device != dev)
        M_full = M_store.to(dev) if offloaded else M_store
        if is_expert and B > 1 and not nonzero_g.all():
            M3 = _split_to_batched(M_full, num_heads, split_dim)
            act = nonzero_g.view(B, 1, 1)
            M3_upd = M3.mul(beta).add_(G3, alpha=1.0 - beta)
            M3_new = torch.where(act, M3_upd, M3)
            del M3_upd
            M_full.copy_(_unsplit_from_batched(M3_new, orig_shape, num_heads, split_dim))
            if offloaded:
                M_store.copy_(M_full)
                del M_full
            M_eff3 = (M3_new.mul(beta).add_(G3, alpha=1.0 - beta)) if nesterov else M3_new
            del M3_new
        else:
            M_full.mul_(beta).add_(G_t, alpha=1.0 - beta)
            if offloaded:
                M_store.copy_(M_full)
            M_eff_full = M_full.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M_full
            if offloaded and nesterov:
                del M_full
            M_eff3 = _split_to_batched(M_eff_full, num_heads, split_dim)
            if offloaded and nesterov:
                del M_eff_full

        # Check Auto-Sleep for fused 3D MoE experts (B > 1).
        # Two-step wake window guarantees waking experts refresh Y_prev on step % K == 0
        # AND actually get probed on (step - 1) % K == 0 (when prev_computed is True)!
        active_idx = None
        if is_expert and B > 1:
            wake_window = (
                (st["step"] % self.sleep_probe_every) == 0
                or ((st["step"] - 1) % self.sleep_probe_every) == 0
            )
            sleeping = nonzero_g & (st["sleep_streak"] >= self.sleep_patience) & (not wake_window)
            n_sleep = int(sleeping.sum().item())
            if n_sleep > 0:
                self.moe_stats["sleep_skips"] += n_sleep
                if n_sleep == B:
                    if self.mode != "wavemuon_v3":
                        st["prev_computed"].fill_(False)
                    return
            compute_mask = nonzero_g & (~sleeping)
            n_comp = int(compute_mask.sum().item())
            if n_comp == 0:
                if self.mode != "wavemuon_v3":
                    st["prev_computed"].fill_(False)
                return
            if n_comp < B:
                # Sub-batch fused 3D experts so inactive/sleeping experts use ZERO NS FLOPs!
                active_idx = compute_mask.nonzero(as_tuple=False).squeeze(-1)

        # ---------------------------------------------------------------------
        # 4. Zero-Extra-Matmul 3-Band Monotone Filtration (F0=X0, F1=X1, F2=X5)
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
            if self.mode == "wavemuon_v3":
                # Persist frozen unrouted experts' cached Y_prev instead of wiping!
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
            c0 = (g_a[:, 0] - g_a[:, 1]).view(Ba, 1, 1).to(F0_a.dtype)
            c1 = (g_a[:, 1] - g_a[:, 2]).view(Ba, 1, 1).to(F0_a.dtype)
            c2 = g_a[:, 2].view(Ba, 1, 1).to(F0_a.dtype)
            norm_f2 = torch.linalg.vector_norm(F2_a, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12) if self.redist_max > 1.0 else None
            F0_a.mul_(c0).addcmul_(F1_a, c1).addcmul_(F2_a, c2)
            if self.redist_max > 1.0:
                g_max = g_a.max(dim=1).values
                w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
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
        if is_expert and B > 1:
            st["prev_computed"].fill_(True)
            if self.mode == "wavemuon_v3":
                st["expert_sketches"] = [(s_obj, s_scale, Y0.size(1), Y0.size(2))] * B

        # ---------------------------------------------------------------------
        # 5. In-Place Telescoping Gated Reconstruction (0 full-matrix allocs!)
        # ---------------------------------------------------------------------
        g = st["g"]  # (B, 3)
        norm_f2 = torch.linalg.vector_norm(F2, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12) if self.redist_max > 1.0 else None
        c0 = (g[:, 0] - g[:, 1]).view(B, 1, 1).to(F0.dtype)
        c1 = (g[:, 1] - g[:, 2]).view(B, 1, 1).to(F0.dtype)
        c2 = g[:, 2].view(B, 1, 1).to(F0.dtype)
        F0.mul_(c0).addcmul_(F1, c1).addcmul_(F2, c2)

        if self.redist_max > 1.0:
            g_max = g.max(dim=1).values  # (B,)
            w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
            norm_d = torch.linalg.vector_norm(F0, dim=(1, 2), dtype=torch.float32)
            r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
            boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
            F0.mul_(boost.to(F0.dtype).view(B, 1, 1))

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
    ):
        """
        VRAM-bounded cross-layer chunked shape bucketing for dense & per-head WaveMuon v2/v3.
        Stacks P identically shaped parameters into ONE batched 3D Newton-Schulz + sketch +
        telescoping pass while keeping per-layer state & Hierarchical EB strictly layer-local.
        Produces mathematically identical updates to unbucketed per-layer execution.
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
            st = self._init_wavemuon_state(p, B, is_expert=False)
            st["step"] += 1
            states.append(st)
            if idx > 0:
                G3_list.append(_split_to_batched(G_t, num_heads, split_dim))

        # 1. Batched cross-step sketched probe BEFORE updating M
        # Check if all parameters in the chunk share the same previous sketch (always true for t >= 2)
        all_have_prev = all(st["Y_prev"] is not None for st in states)
        same_prev_sketch = all_have_prev and all(
            (st["sketch_obj"] is states[0]["sketch_obj"]) and (st["sketch_scale"] == states[0]["sketch_scale"])
            for st in states[1:]
        )
        if same_prev_sketch:
            G_cat = torch.cat(G3_list, dim=0)  # (P*B, m, n)
            Z_cat = self._sketch_project(G_cat, sketch_axis, states[0]["sketch_obj"], sketch_dtype)
            Y_cat = torch.cat([st["Y_prev"] for st in states], dim=1)  # (3, P*B, ms, ns)
            fs_cat = (Y_cat * Z_cat.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(states[0]["sketch_scale"])
            b_cat = fs_cat.transpose(0, 1).clone()  # (P*B, 3)
            b_cat[:, 1:].sub_(fs_cat[:2].transpose(0, 1))
            for i, st in enumerate(states):
                self._update_v2_gates_dense(st, b_cat[i * B:(i + 1) * B], pool_groups=pool_groups)
        else:
            for i, st in enumerate(states):
                if st["Y_prev"] is not None:
                    Z = self._sketch_project(G3_list[i], sketch_axis, st["sketch_obj"], sketch_dtype)
                    Y_prev = st["Y_prev"]
                    fs = (Y_prev * Z.unsqueeze(0)).sum(dim=(2, 3), dtype=torch.float32).mul_(st["sketch_scale"])
                    b_t = fs.transpose(0, 1).clone()
                    b_t[:, 1:].sub_(fs[:2].transpose(0, 1))
                    self._update_v2_gates_dense(st, b_t, pool_groups=pool_groups)

        # 2. Update momentum buffers & stack M_eff into ONE (P*B, m, n) 3D tensor
        M_eff_list = []
        for (p, G_t), st in zip(chunk, states):
            M_store = st["M"]
            offloaded = (M_store.device != dev)
            M_full = M_store.to(dev) if offloaded else M_store
            M_full.mul_(beta).add_(G_t, alpha=1.0 - beta)
            if offloaded:
                M_store.copy_(M_full)
            M_eff_full = M_full.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M_full
            M_eff_list.append(_split_to_batched(M_eff_full, num_heads, split_dim))
            if offloaded and nesterov:
                del M_full
        M_eff_cat = torch.cat(M_eff_list, dim=0)  # (P*B, m, n)
        del M_eff_list

        # 3. ONE batched 3D 15-matmul filtration pass across all P layers!
        F0, F1, F2 = self._filtration_3band(M_eff_cat)
        del M_eff_cat

        # 4. ONE batched sketch projection & cache split per layer
        s_obj, s_scale = self._make_sketch_index_or_matrix(sketch_dim, dev, sketch_dtype, sketch_cache)
        Y0_cat = self._sketch_project(F0, sketch_axis, s_obj, sketch_dtype)
        Y1_cat = self._sketch_project(F1, sketch_axis, s_obj, sketch_dtype)
        Y2_cat = self._sketch_project(F2, sketch_axis, s_obj, sketch_dtype)
        Y_all = torch.stack((Y0_cat, Y1_cat, Y2_cat), dim=0)  # (3, P*B, ms, ns)
        for i, st in enumerate(states):
            st["sketch_obj"] = s_obj
            st["sketch_scale"] = s_scale
            st["Y_prev"] = Y_all[:, i * B:(i + 1) * B].contiguous()

        # 5. ONE batched telescoping + confidence-gated redistribution pass!
        g_cat = torch.cat([st["g"] for st in states], dim=0)  # (P*B, 3)
        PB = P * B
        norm_f2 = torch.linalg.vector_norm(F2, dim=(1, 2), dtype=torch.float32).clamp_min_(1e-12) if self.redist_max > 1.0 else None
        c0 = (g_cat[:, 0] - g_cat[:, 1]).view(PB, 1, 1).to(F0.dtype)
        c1 = (g_cat[:, 1] - g_cat[:, 2]).view(PB, 1, 1).to(F0.dtype)
        c2 = g_cat[:, 2].view(PB, 1, 1).to(F0.dtype)
        F0.mul_(c0).addcmul_(F1, c1).addcmul_(F2, c2)

        if self.redist_max > 1.0:
            g_max = g_cat.max(dim=1).values
            w_conf = (2.0 * g_max - 1.0).clamp_min_(0.0).pow_(2)
            norm_d = torch.linalg.vector_norm(F0, dim=(1, 2), dtype=torch.float32)
            r_f = norm_d.div_(norm_f2).clamp_(0.0, 1.0)
            boost = (1.0 + w_conf * (1.0 - r_f) / r_f.clamp_min(1.0 / self.redist_max)).clamp_max_(self.redist_max)
            F0.mul_(boost.to(F0.dtype).view(PB, 1, 1))

        scale = self._scale_factor(m, n)
        for i, (p, _) in enumerate(chunk):
            delta = _unsplit_from_batched(F0[i * B:(i + 1) * B], orig_shape, num_heads, split_dim)
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(delta.to(p.dtype), alpha=-lr * scale)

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
        (also honors `num_heads` / `split_dim` for unconfounded Muon + Per-Head evaluation).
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
            M_store = st["M"]
            offloaded = (M_store.device != p.device)
            M = M_store.to(p.device) if offloaded else M_store
            M.mul_(beta).add_(G_t, alpha=1.0 - beta)
            if offloaded:
                M_store.copy_(M)
            M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M
            M_eff_list.append(_split_to_batched(M_eff, num_heads, split_dim))
            if offloaded and nesterov:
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

        sketch_cache: dict = {}
        is_wavemuon_fast = self.mode in ("wavemuon", "wavemuon_v3")
        use_bucketing = (self.bucket_max_mb > 0.0) and (self.mode in ("wavemuon_v3", "wavemuon", "muon"))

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
                    # 4 temp matrices for WaveMuon (M_eff, F0, F1, F2), 2 for Muon (M_eff, D)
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
                M_store = st["M"]
                offloaded = (M_store.device != p.device)
                M = M_store.to(p.device) if offloaded else M_store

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
                if offloaded:
                    M_store.copy_(M)
                M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M
                if offloaded and nesterov:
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
# Public 1-Line Drop-In Optimizer Classes: WaveMuon (v2) & WaveMuonV3 (v3)
# =============================================================================

class WaveMuon(HybridSpectralOptimizer):
    """
    Drop-in WaveMuon optimizer (v2 default for backward compatibility; pass
    `mode="wavemuon_v3"` or use `WaveMuonV3` for the v3 architecture).

    Example (Pretraining, SFT, or TRL GRPOTrainer):
        optimizer = WaveMuonV3.from_model(model, lr=5e-5, per_head=True, per_expert=True)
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
        sleep_thresh: float = 0.03,
        sleep_patience: int = 3,
        sleep_probe_every: int = 4,
        bf16: bool = True,
        mom_bf16: bool = False,
        mom_offload: bool = False,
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
            sleep_thresh=sleep_thresh,
            sleep_patience=sleep_patience,
            sleep_probe_every=sleep_probe_every,
            probe_every=probe_every,
            bulk_boost=bulk_boost,
            bf16=bf16,
            mom_bf16=mom_bf16,
            mom_offload=mom_offload,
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
