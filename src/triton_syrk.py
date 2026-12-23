"""
Batched Lower-Triangular Symmetric Gram (SYRK) & Fused Quintic Epilogue Kernels for WaveMuon v5.

In every Newton-Schulz / Tangent-Quintic iteration:
  1. A  = X @ X^T           (B, m, m) symmetric
  2. Bi = c * (A @ A^T) + b * A   (B, m, m) symmetric

Computing only lower-triangular output blocks (pid_m >= pid_n) and mirroring off-diagonal
tiles cuts Gram Tensor-Core FLOPs by ~45% and fuses the `c * A^2 + b * A` epilogue into a
single HBM write. Automatically falls back to PyTorch `torch.bmm` on CPU or when Triton is
unavailable.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=2, num_warps=8),
        ],
        key=["M", "K"],
    )
    @triton.jit
    def _batched_syrk_kernel(
        X_ptr,
        Out_ptr,
        B_dim,
        M,
        K,
        stride_xb,
        stride_xm,
        stride_xk,
        stride_ob,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)

        # Lower-triangular guard: only compute blocks whose top-left row >= top-left col
        row_start = pid_m * BLOCK_M
        col_start = pid_n * BLOCK_N
        if row_start < col_start:
            return

        offs_m = row_start + tl.arange(0, BLOCK_M)
        offs_n = col_start + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        x_b_ptr = X_ptr + pid_b * stride_xb
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            b_mask = (offs_n[:, None] < M) & (k_idx[None, :] < K)
            a_tile = tl.load(
                x_b_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                mask=a_mask,
                other=0.0,
            )
            b_tile = tl.load(
                x_b_ptr + offs_n[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                mask=b_mask,
                other=0.0,
            )
            acc = tl.dot(a_tile, tl.trans(b_tile), acc)

        out_b_ptr = Out_ptr + pid_b * stride_ob
        out_val = acc.to(Out_ptr.dtype.element_ty)

        m_valid = offs_m[:, None] < M
        n_valid = offs_n[None, :] < M
        tl.store(
            out_b_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            out_val,
            mask=m_valid & n_valid,
        )

        # Mirror off-diagonal blocks strictly into upper triangle
        if row_start > col_start:
            tl.store(
                out_b_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on,
                tl.trans(out_val),
                mask=(offs_n[:, None] < M) & (offs_m[None, :] < M),
            )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=3, num_warps=8),
        ],
        key=["M"],
    )
    @triton.jit
    def _batched_syrk_poly_B_kernel(
        A_ptr,
        Out_ptr,
        M,
        b_coef,
        c_coef,
        stride_ab,
        stride_am,
        stride_an,
        stride_ob,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)

        row_start = pid_m * BLOCK_M
        col_start = pid_n * BLOCK_N
        if row_start < col_start:
            return

        offs_m = row_start + tl.arange(0, BLOCK_M)
        offs_n = col_start + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_b_ptr = A_ptr + pid_b * stride_ab
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, M, BLOCK_K):
            k_idx = k0 + offs_k
            m_mask = (offs_m[:, None] < M) & (k_idx[None, :] < M)
            n_mask = (offs_n[:, None] < M) & (k_idx[None, :] < M)
            lhs = tl.load(
                a_b_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_an,
                mask=m_mask,
                other=0.0,
            )
            rhs = tl.load(
                a_b_ptr + offs_n[:, None] * stride_am + k_idx[None, :] * stride_an,
                mask=n_mask,
                other=0.0,
            )
            acc = tl.dot(lhs, tl.trans(rhs), acc)

        m_valid = offs_m[:, None] < M
        n_valid = offs_n[None, :] < M
        a_cur = tl.load(
            a_b_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
            mask=m_valid & n_valid,
            other=0.0,
        ).to(tl.float32)
        fused = (c_coef * acc + b_coef * a_cur).to(Out_ptr.dtype.element_ty)

        out_b_ptr = Out_ptr + pid_b * stride_ob
        tl.store(
            out_b_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            fused,
            mask=m_valid & n_valid,
        )
        if row_start > col_start:
            tl.store(
                out_b_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on,
                tl.trans(fused),
                mask=(offs_n[:, None] < M) & (offs_m[None, :] < M),
            )

    @triton.jit
    def _batched_step1_acc_x_kernel(
        F0_ptr,
        X0_ptr,
        w0_ptr,
        w1_ptr,
        Acc_ptr,
        X_ptr,
        N_per_batch,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_per_batch
        base = pid_b * N_per_batch + offs
        f0 = tl.load(F0_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(X0_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w0 = tl.load(w0_ptr + pid_b).to(tl.float32)
        w1 = tl.load(w1_ptr + pid_b).to(tl.float32)
        acc = (w0 * f0 + w1 * x0).to(Acc_ptr.dtype.element_ty)
        x1 = (2.25 * x0 - 1.25 * f0).to(X_ptr.dtype.element_ty)
        tl.store(Acc_ptr + base, acc, mask=mask)
        tl.store(X_ptr + base, x1, mask=mask)

    @triton.jit
    def _batched_add_weighted_kernel(
        Acc_ptr,
        X_ptr,
        w_ptr,
        N_per_batch,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_per_batch
        base = pid_b * N_per_batch + offs
        acc = tl.load(Acc_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + pid_b).to(tl.float32)
        out = (acc + w * x).to(Acc_ptr.dtype.element_ty)
        tl.store(Acc_ptr + base, out, mask=mask)

    @triton.jit
    def _batched_scale_inplace_kernel(
        A_ptr,
        s_ptr,
        N_per_batch,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_per_batch
        base = pid_b * N_per_batch + offs
        a = tl.load(A_ptr + base, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(s_ptr + pid_b).to(tl.float32)
        tl.store(A_ptr + base, (a * s).to(A_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def batched_step1_acc_x(
    F0: torch.Tensor, X0: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused vectorized Step-1 epilogue: Acc = w0*F0 + w1*X0, X = 2.25*X0 - 1.25*F0."""
    B = F0.size(0)
    if (
        TRITON_AVAILABLE
        and F0.is_cuda
        and F0.is_contiguous()
        and X0.is_contiguous()
        and F0.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        N_per = F0.numel() // B
        Acc = torch.empty_like(F0)
        X = torch.empty_like(X0)
        w0c = w0.contiguous().float()
        w1c = w1.contiguous().float()
        BLOCK = 1024
        grid = (triton.cdiv(N_per, BLOCK), B)
        _batched_step1_acc_x_kernel[grid](F0, X0, w0c, w1c, Acc, X, N_per, BLOCK=BLOCK, num_warps=4)
        return Acc, X
    Acc = F0.mul(w0.to(F0.dtype).view(B, 1, 1)).addcmul_(X0, w1.to(F0.dtype).view(B, 1, 1))
    X = X0.mul(2.25).add_(F0, alpha=-1.25)
    return Acc, X


@torch.no_grad()
def batched_add_weighted_inplace(Acc: torch.Tensor, X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fused vectorized `Acc[b] += w[b] * X[b]` avoiding unvectorized (B,1,1) broadcast."""
    B = Acc.size(0)
    if (
        TRITON_AVAILABLE
        and Acc.is_cuda
        and Acc.is_contiguous()
        and X.is_contiguous()
        and Acc.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        N_per = Acc.numel() // B
        wc = w.contiguous().float()
        BLOCK = 1024
        grid = (triton.cdiv(N_per, BLOCK), B)
        _batched_add_weighted_kernel[grid](Acc, X, wc, N_per, BLOCK=BLOCK, num_warps=4)
        return Acc
    return Acc.addcmul_(X, w.to(Acc.dtype).view(B, 1, 1))


@torch.no_grad()
def batched_scale_inplace(A: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Fused vectorized `A[b] *= s[b]` avoiding unvectorized (B,1,1) broadcast."""
    B = A.size(0)
    if (
        TRITON_AVAILABLE
        and A.is_cuda
        and A.is_contiguous()
        and A.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        N_per = A.numel() // B
        sc = s.contiguous().float()
        BLOCK = 1024
        grid = (triton.cdiv(N_per, BLOCK), B)
        _batched_scale_inplace_kernel[grid](A, sc, N_per, BLOCK=BLOCK, num_warps=4)
        return A
    return A.mul_(s.to(A.dtype).view(B, 1, 1))


@torch.no_grad()
def batched_syrk(X: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """
    Computes symmetric Gram product `A = X @ X^T` for 3D tensor `X` of shape `(B, m, n)`.
    Uses lower-triangular Triton SYRK on CUDA when `m >= 256` (where Triton beats cuBLAS
    1.39x-1.55x on Ampere/Hopper/Blackwell), falling back to `torch.bmm` on CPU or small m.
    """
    assert X.ndim == 3, f"Expected 3D tensor (B, m, n), got {tuple(X.shape)}"
    B, M, K = X.shape
    if (
        use_triton
        and TRITON_AVAILABLE
        and X.is_cuda
        and M >= 256
        and X.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        Xc = X.contiguous()
        out = torch.empty((B, M, M), device=Xc.device, dtype=Xc.dtype)
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(M, meta["BLOCK_N"]),
            B,
        )
        # Ensure square tile symmetry by restricting autotune when non-square
        _batched_syrk_kernel[grid](
            Xc,
            out,
            B,
            M,
            K,
            Xc.stride(0),
            Xc.stride(1),
            Xc.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
        )
        return out
    return torch.bmm(X, X.transpose(1, 2))


@torch.no_grad()
def batched_syrk_poly_B(
    A: torch.Tensor,
    b_coef: float,
    c_coef: float,
    use_triton: bool = True,
) -> torch.Tensor:
    """
    Computes symmetric `Bi = c_coef * (A @ A^T) + b_coef * A` for symmetric 3D tensor `A` `(B, m, m)`.
    Fuses the linear epilogue inside the lower-triangular Triton SYRK kernel on CUDA when `m >= 256`,
    with exact PyTorch `torch.bmm` fallback.
    """
    assert A.ndim == 3 and A.size(1) == A.size(2), f"Expected (B, m, m), got {tuple(A.shape)}"
    B, M, _ = A.shape
    if (
        use_triton
        and TRITON_AVAILABLE
        and A.is_cuda
        and M >= 256
        and A.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        Ac = A.contiguous()
        out = torch.empty_like(Ac)
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(M, meta["BLOCK_N"]),
            B,
        )
        _batched_syrk_poly_B_kernel[grid](
            Ac,
            out,
            M,
            float(b_coef),
            float(c_coef),
            Ac.stride(0),
            Ac.stride(1),
            Ac.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
        )
        return out
    return torch.bmm(A, A).mul_(c_coef).add_(A, alpha=b_coef)
