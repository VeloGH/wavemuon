"""
WaveMuon v2: Distribution-Free, Zero-Overhead Spectral Wavelet Gating
Unifying Matrix Optimization Across Pretraining, RLVR, Multi-Head Attention, and MoE.

Key v2 Mathematical & Systems Upgrades over v1:
  1. Zero-Extra-Matmul 3-Band Monotone Filtration (Theorem 5 / Lean Thm G):
       0 <= X0 = s <= X1 = p_opt(s) <= X5 = p_opt^5(s) <= 1
       D0 = s (Linear floor / spikes), D1 = (5/4) s (1 - s^2)^2 (Zero-endpoint mid-band),
       D2 = X5 - X1 (Bulk lift)
     Uses exact 4-bit dyadic extremal monotone quintic p_opt(x) = 2.25 x - 2.5 x^3 + 1.25 x^5
     and Schatten-8 upper-bound normalization ||M||_op <= ||(M M^T)^2||_F^{1/4} with the
     EXACT same matrix-multiply count as vanilla Muon NS5 (15 matmuls, vs 16 in v1's s^5).
  2. Zero-NS-Overhead Sketched Temporal Cross-Alignment (Theorem 6 / Lean Thm H):
     Reuses (F0, F1, F2) already computed at step t-1 via an O(1)-view stratified disjoint
     contiguous block sketch along max(m, n) (unbiased even when r does not divide max(m, n)),
     probing EVERY step with zero second Newton-Schulz pass (sketch memory = 3r / max(m, n)
     of bf16 matrix memory, e.g. 4.7% at 4096x4096 and 1.7% at 4096x11008).
  3. Detrended First-Difference Variance (Theorem 6 / Lean Thm H):
     Replaces lagged EMA deviation with von Neumann successive difference 0.5 * (b_t - b_{t-1})^2,
     eliminating smooth drift variance inflation by 800x vs pre-update EMA (722x vs post-update) at d=0.95.
  4. Confidence-Gated Surviving-Band Energy Redistribution (Theorem I):
     w_conf(g_max) = max(0, 2*g_max - 1)^2 smoothly redistributes Frobenius energy up to
     rho_max = 1.25 (5/4) ONLY in high-SNR pretraining (g_max > 0.5), while remaining strictly
     inactive (||Delta||_op <= 1.0) in low/medium-SNR RLVR and secant-braked layers.
  5. Per-Head Attention Gating, MoE Per-Expert Auto-Sleep, and 1-Line API:
     `WaveMuon.from_model(model, lr=..., per_head=True, per_expert=True)` auto-detects
     HuggingFace/PyTorch Attention heads (batched 3D NS), MoE experts (zero-grad fast-skip
     + pure-noise Auto-Sleep), dense hidden matrices, and auxiliary AdamW parameters.

Also preserves `wavemuon_v1` and all apples-to-apples spectral baselines:
  - muon, polar_express, pion (2605.19282), bulkboost (2610.07497),
    stm_below & stm_above (2610.10965), wavemuon_v1, wavemuon (v2 default).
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
    """Pion fixed high-pass two-stage Newton-Schulz (Fan et al., arXiv:2605.19282)."""
    transposed = M.size(0) > M.size(1)
    X_in = M.T if transposed else M
    frob = X_in.float().norm()
    if frob < 1e-12:
        return torch.zeros_like(M)
    bf16_ok = bf16 and M.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
    Xf = (X_in.float() / frob).to(compute_dtype)
    Af = Xf @ Xf.T
    s8 = (Af @ Af).float().norm().pow(0.25).clamp_min(1e-12)
    X = (Xf / (1.005 * s8)).to(compute_dtype)

    A = X @ X.T
    X = 1.5 * X - 0.5 * (A @ X)
    for _ in range(2):
        A = X @ X.T
        X = 2.5 * (A @ X) - 1.5 * ((A @ A) @ X)
    for _ in range(2):
        A = X @ X.T
        X = 1.5 * X - 0.5 * (A @ X)
    return X.T if transposed else X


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
      mode="wavemuon"      : WaveMuon v2 (Zero-extra-matmul + Random Sketch + Detrended Var
                             + Confidence Redistribution + Per-Head + MoE Auto-Sleep)
      mode="wavemuon_v1"   : WaveMuon v1 baseline (for exact v1-vs-v2 head-to-head ablations)
      mode="muon"          : Standard Muon (NS5)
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
        # WaveMuon v2 universal defaults (never tuned per task)
        sketch_cols: int = 64,
        sketch_mode: str = "block",     # "block" (O(1) contiguous stratified slice), "col", or "rademacher"
        detrend: bool = True,           # von Neumann first-difference variance
        redist_max: float = 1.25,       # exact dyadic 5/4 cap, active ONLY when g_max > 0.5
        ema_decay: float = 0.95,
        c0: float = 1.0,
        bf16: bool = True,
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
            is_expert=False,
        )
        super().__init__(param_groups, defaults)
        self.mode = mode
        self.rms_scale = rms_scale
        self.sketch_cols = sketch_cols
        self.sketch_mode = sketch_mode
        self.detrend = detrend
        self.redist_max = redist_max
        self.ema_decay = ema_decay
        self.c0 = c0
        self.bf16 = bf16
        self.sleep_thresh = sleep_thresh
        self.sleep_patience = sleep_patience
        self.sleep_probe_every = sleep_probe_every
        self.probe_every = probe_every
        self.bulk_boost = bulk_boost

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

    def _make_sketch_index_or_matrix(
        self,
        sketch_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        cache: dict,
    ):
        """Shares one lightweight random sketch per dimension per step across all layers."""
        key = (self.sketch_mode, sketch_dim, device, dtype)
        if key in cache:
            return cache[key]
        r = min(self.sketch_cols, sketch_dim)
        if self.sketch_mode == "block":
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
        SLICES FIRST before casting to out_dtype so HBM traffic is reduced by 64x!
        """
        if self.sketch_mode == "block":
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
    def _update_v2_gates_dense(self, st: dict, b_t: torch.Tensor):
        """
        Ultra-low-overhead in-place Wiener gate update for always-active dense/per-head units.
        Uses Python int/float counters to eliminate ~35 tiny CUDA kernel launches per layer!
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
        z2 = bm.mul(bm).mul_(n_eff).div_(bv.clamp_min(1e-24))
        g_new = z2.div(z2.add(self.c0))
        g_new.masked_fill_(bm <= 0.0, 0.0)
        st["g"].copy_(g_new)

    @torch.no_grad()
    def _update_v2_gates_batched(self, st: dict, b_t: torch.Tensor, active_mask: Optional[torch.Tensor] = None):
        """
        Masked per-unit (B, 3) EMA mean, detrended first-difference variance, and Wiener gates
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

        n_eff = torch.minimum(pc.float().unsqueeze(1), (1.0 + d) / (1.0 - d).clamp_min(1e-6))
        se2 = bv.clamp_min(1e-24) / n_eff
        z2 = (bm * bm) / se2
        g_new = torch.where(bm > 0.0, z2 / (z2 + self.c0), torch.zeros_like(z2))
        st["g"] = torch.where(sm & (pc.unsqueeze(1) >= 2), g_new, st["g"])

        st["b_mean"] = bm
        st["b_var"] = bv
        st["b_prev"] = bp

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
    ):
        orig_shape = tuple(p.shape)
        G3 = _split_to_batched(G_t, num_heads, split_dim)  # (B, m, n)
        B, m, n = G3.shape
        dev = p.device

        # Canonical sketch along the LARGER dimension so sketch VRAM <= 3 * min(m,n) * r
        sketch_axis = 2 if n >= m else 1
        sketch_dim = n if sketch_axis == 2 else m

        st = self.state[p]
        if len(st) == 0:
            st["step"] = 0
            st["M"] = torch.zeros_like(p, dtype=torch.float32)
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
                self._update_v2_gates_dense(st, b_t)
                if is_expert and st["probe_count_int"] >= 5 and (st["step"] % 2 == 0):
                    if float(st["g"].max().item()) < self.sleep_thresh:
                        st["sleep_streak_int"] += 1
                    else:
                        st["sleep_streak_int"] = 0

        # ---------------------------------------------------------------------
        # 3. Momentum EMA + Nesterov Lookahead (zero extra fp32 grad copies!)
        # ---------------------------------------------------------------------
        M_full = st["M"]
        if is_expert and B > 1 and not nonzero_g.all():
            M3 = _split_to_batched(M_full, num_heads, split_dim)
            act = nonzero_g.view(B, 1, 1)
            M3_upd = M3.mul(beta).add_(G3, alpha=1.0 - beta)
            M3_new = torch.where(act, M3_upd, M3)
            del M3_upd
            M_full.copy_(_unsplit_from_batched(M3_new, orig_shape, num_heads, split_dim))
            M_eff3 = (M3_new.mul(beta).add_(G3, alpha=1.0 - beta)) if nesterov else M3_new
            del M3_new
        else:
            M_full.mul_(beta).add_(G_t, alpha=1.0 - beta)
            M_eff_full = M_full.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M_full
            M_eff3 = _split_to_batched(M_eff_full, num_heads, split_dim)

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
                    st["prev_computed"].fill_(False)
                    return
            compute_mask = nonzero_g & (~sleeping)
            n_comp = int(compute_mask.sum().item())
            if n_comp == 0:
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
            F0_a, F1_a, F2_a = extremal_monotone_3band_v2(M_sub, ns_steps=5, bf16=self.bf16)
            del M_sub
            Y0_a = self._sketch_project(F0_a, sketch_axis, s_obj, sketch_dtype)
            Y1_a = self._sketch_project(F1_a, sketch_axis, s_obj, sketch_dtype)
            Y2_a = self._sketch_project(F2_a, sketch_axis, s_obj, sketch_dtype)
            Y_full = torch.zeros((3, B, Y0_a.size(1), Y0_a.size(2)), device=dev, dtype=sketch_dtype)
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

        F0, F1, F2 = extremal_monotone_3band_v2(M_eff3, ns_steps=5, bf16=self.bf16)

        # Save lightweight sketch of (F0, F1, F2) for NEXT step's zero-NS probe!
        Y0 = self._sketch_project(F0, sketch_axis, s_obj, sketch_dtype)
        Y1 = self._sketch_project(F1, sketch_axis, s_obj, sketch_dtype)
        Y2 = self._sketch_project(F2, sketch_axis, s_obj, sketch_dtype)
        st["sketch_obj"] = s_obj
        st["sketch_scale"] = s_scale
        st["Y_prev"] = torch.stack((Y0, Y1, Y2), dim=0)
        if is_expert and B > 1:
            st["prev_computed"].fill_(True)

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
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        sketch_cache: dict = {}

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
            is_expert = group.get("is_expert", False)

            for p in group["params"]:
                if p.grad is None:
                    if self.mode == "wavemuon" and is_expert:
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

                if self.mode == "wavemuon":
                    self._step_wavemuon_v2(
                        p, G_t, lr, wd, beta, nesterov,
                        num_heads, split_dim, is_expert, sketch_cache,
                    )
                    continue

                # --- Legacy v1 & Baselines (2D matrices) ---
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["M"] = torch.zeros_like(p, dtype=torch.float32)
                    if self.mode == "wavemuon_v1":
                        st["probe_count"] = 0
                        st["b_mean"] = [0.0, 0.0, 0.0]
                        st["b_var"] = [1e-12, 1e-12, 1e-12]
                        st["g"] = [1.0, 1.0, 1.0]

                st["step"] += 1
                M = st["M"]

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
                M_eff = M.mul(beta).add_(G_t, alpha=1.0 - beta) if nesterov else M

                if self.mode == "wavemuon_v1":
                    F0, F1, F2 = extremal_monotone_3band_v1(M_eff, bf16=self.bf16)
                    g0, g1, g2 = st["g"]
                    delta = (g0 - g1) * F0 + (g1 - g2) * F1 + g2 * F2
                elif self.mode == "muon":
                    delta = muon_ns5_kernel(M_eff, bf16=self.bf16)
                elif self.mode == "polar_express":
                    delta = polar_express_kernel(M_eff, bf16=self.bf16)
                elif self.mode == "pion":
                    delta = pion_highpass_kernel(M_eff, bf16=self.bf16)
                elif self.mode == "bulkboost":
                    delta = bulkboost_kernel(M_eff, boost=self.bulk_boost)
                elif self.mode == "stm_below":
                    delta = stm_kernel(M_eff, tau=0.25, target="below", bf16=self.bf16)
                elif self.mode == "stm_above":
                    delta = stm_kernel(M_eff, tau=0.25, target="above", bf16=self.bf16)
                else:
                    raise ValueError(f"Unknown mode: {self.mode}")

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                scale = self._scale_factor(p.size(-2), p.size(-1))
                p.add_(delta.to(p.dtype), alpha=-lr * scale)

        return loss


# =============================================================================
# Public 1-Line Drop-In Optimizer Class: WaveMuon.from_model(model, ...)
# =============================================================================

class WaveMuon(HybridSpectralOptimizer):
    """
    Drop-in WaveMuon v2 optimizer with automatic architecture-aware parameter grouping.

    Example (Pretraining, SFT, or TRL GRPOTrainer):
        optimizer = WaveMuon.from_model(model, lr=5e-5, per_head=True, per_expert=True)
    """

    def __init__(self, param_groups: List[dict], **kwargs):
        kwargs.setdefault("mode", "wavemuon")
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
        sketch_cols: int = 64,
        sketch_mode: str = "block",
        detrend: bool = True,
        redist_max: float = 1.25,
        ema_decay: float = 0.95,
        c0: float = 1.0,
        sleep_thresh: float = 0.03,
        sleep_patience: int = 3,
        sleep_probe_every: int = 4,
        bf16: bool = True,
        mode: str = "wavemuon",
        probe_every: int = 4,
        bulk_boost: float = 1.5,
        verbose: bool = False,
    ) -> "WaveMuon":
        """
        One-line factory that automatically partitions a Transformer / MoE model into:
          - Per-head Attention projection groups (Q/K/V/O/QKV) when `per_head=True`
          - Per-expert MoE groups with zero-grad fast-skip & Auto-Sleep when `per_expert=True`
          - Dense 2D hidden matrix group (MLP / linear layers)
          - Auxiliary decoupled AdamW group (embeddings, lm_head, norms, biases, MoE routers)
        """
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

        # Bucket params cleanly by (use_matrix, num_heads, split_dim, is_expert)
        buckets: Dict[Tuple[bool, int, int, bool], List[torch.nn.Parameter]] = {}
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()

            # 1D tensors, embeddings, lm_head, norms, and MoE routers -> AdamW
            is_router = (lname.endswith(".mlp.gate.weight") or ".router." in lname or ".gate.weight" in lname and "experts" not in lname and "gate_proj" not in lname)
            if p.ndim not in (2, 3) or any(k in lname for k in aux_keywords) or is_router:
                buckets.setdefault((False, 1, 0, False), []).append(p)
                continue

            # MoE expert parameters (2D per-expert Linear or 3D fused experts tensor)
            if per_expert and (p.ndim == 3 or any(k in lname for k in expert_keywords)):
                buckets.setdefault((True, 1, 0, True), []).append(p)
                continue

            # Attention per-head parameters (Q / K / V / O / fused QKV)
            if per_head and p.ndim == 2 and num_heads is not None and num_heads > 1:
                m, n = p.shape
                if (lname.endswith("q_proj.weight") or ".q_proj." in lname) and (m % num_heads == 0) and (m // num_heads >= 16):
                    buckets.setdefault((True, int(num_heads), 0, False), []).append(p)
                    continue
                if (lname.endswith("k_proj.weight") or lname.endswith("v_proj.weight")) and num_kv_heads is not None and num_kv_heads > 1 and (m % num_kv_heads == 0) and (m // num_kv_heads >= 16):
                    buckets.setdefault((True, int(num_kv_heads), 0, False), []).append(p)
                    continue
                if (lname.endswith("o_proj.weight") or ".o_proj." in lname) and (n % num_heads == 0) and (n // num_heads >= 16):
                    buckets.setdefault((True, int(num_heads), 1, False), []).append(p)
                    continue
                if ".attn.qkv." in lname or ".c_attn." in lname:
                    # Standard nn.Linear QKV is (3*d, d) -> split dim 0; HF GPT-2 Conv1D c_attn is (d, 3*d) -> split dim 1.
                    if (m == 3 * n) and (m % (3 * num_heads) == 0) and (m // (3 * num_heads) >= 16):
                        buckets.setdefault((True, int(3 * num_heads), 0, False), []).append(p)
                        continue
                    if (n == 3 * m) and (n % (3 * num_heads) == 0) and (n // (3 * num_heads) >= 16):
                        buckets.setdefault((True, int(3 * num_heads), 1, False), []).append(p)
                        continue
                if (".attn.proj." in lname or ".c_proj." in lname) and ("attn" in lname):
                    # Standard nn.Linear proj is (d_out, d_in) -> split input heads on dim 1;
                    # HF GPT-2 Conv1D c_proj is (d_in, d_out) -> split input heads on dim 0.
                    sdim_proj = 0 if ".c_proj." in lname else 1
                    dim_len = m if sdim_proj == 0 else n
                    if (dim_len % num_heads == 0) and (dim_len // num_heads >= 16):
                        buckets.setdefault((True, int(num_heads), sdim_proj, False), []).append(p)
                        continue

            # Standard dense 2D hidden matrix
            buckets.setdefault((True, 1, 0, False), []).append(p)

        param_groups = []
        for (use_matrix, nh, sdim, is_exp), params in buckets.items():
            if not params:
                continue
            param_groups.append({
                "params": params,
                "use_matrix": use_matrix,
                "lr": lr if use_matrix else aux_lr,
                "weight_decay": weight_decay if use_matrix else 0.0,
                "num_heads": nh,
                "split_dim": sdim,
                "is_expert": is_exp,
            })

        if verbose:
            summary = [(g["use_matrix"], g["num_heads"], g["split_dim"], g["is_expert"], len(g["params"])) for g in param_groups]
            print(f"[WaveMuon.from_model] groups (matrix, heads, sdim, expert, count): {summary}")

        return cls(
            param_groups,
            mode=mode,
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
            sleep_thresh=sleep_thresh,
            sleep_patience=sleep_patience,
            sleep_probe_every=sleep_probe_every,
            probe_every=probe_every,
            bulk_boost=bulk_boost,
            bf16=bf16,
        )
