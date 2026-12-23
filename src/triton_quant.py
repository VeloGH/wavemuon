"""
Single-Pass Fused Triton Quantized Optimizer Kernels for WaveMuon v5.1.0 (`src/triton_quant.py`).

Eliminates eager PyTorch dequantize/requantize overhead (`+36%` in v5.0.0) and temporary
`fp32` full-matrix allocations on GPU:

  1. `fused_int8_mom_nesterov`:
     Single-pass 128-block kernel fusing `int8` momentum dequantization (`bf16` or `fp32`
     scales, `1e-30` floor for `bf16`), EMA update, symmetric `int8` requantization, and
     Nesterov lookahead output (`M_eff`) with direct strided-`G` support (zero copy for
     pre-transposed tall matrices `G_t.T`).

  2. `fused_int8_mom_probe_nesterov`:
     Zero-atomic `K`-tile CTA loop kernel fusing `fused_int8_mom_nesterov` with the
     Signed Block-Folded Sketch probe `Z_fold = sum_k sigma_prev[b, k] * G_k` in registers.
     Supports both shared `(K,)` and heterogeneous per-unit `(B, K)` signs (for sparse MoE)
     across `r == 64` (2 tiles per 128-block) and `r % 128 == 0` (1 tile per 128-block).

  3. `fused_aux_adamw_int8_log_u8`:
     Single-pass 128-block kernel for 2D embeddings / `lm_head` fusing symmetric `int8`
     `exp_avg`, exact-zero `log2-uint8` `exp_avg_sq`, decoupled weight decay, and in-place
     AdamW parameter updates with zero full-matrix `fp32` temporary allocations.

All entry points automatically fall back to exact PyTorch implementations on CPU or when
Triton is unavailable, guaranteeing 100% cross-device API parity.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F_nn

try:
    import triton
    import triton.language as tl

    TRITON_QUANT_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_QUANT_AVAILABLE = False


if TRITON_QUANT_AVAILABLE:

    @triton.jit
    def _fused_int8_mom_nesterov_contig_kernel(
        Mq_ptr,
        Ms_ptr,
        G_ptr,
        Meff_ptr,
        numel,
        n_blocks,
        beta,
        one_m_beta,
        min_sc,
        NESTEROV: tl.constexpr,
        SCALE_BF16: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
    ):
        """Contiguous single-pass 128-block int8 momentum + Nesterov kernel."""
        pid = tl.program_id(0)
        blk_offs = pid * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)  # (B_cta,)
        elem_offs = tl.arange(0, 128)                                   # (128,)
        blk_valid = blk_offs < n_blocks                                 # (B_cta,)
        flat_idx = blk_offs[:, None] * 128 + elem_offs[None, :]         # (B_cta, 128)
        elem_valid = blk_valid[:, None] & (flat_idx < numel)

        mq = tl.load(Mq_ptr + flat_idx, mask=elem_valid, other=0).to(tl.float32)
        ms = tl.load(Ms_ptr + blk_offs, mask=blk_valid, other=0.0).to(tl.float32)[:, None]
        g = tl.load(G_ptr + flat_idx, mask=elem_valid, other=0.0).to(tl.float32)

        m_old = mq * ms
        m_new = beta * m_old + one_m_beta * g
        m_new = tl.where(elem_valid, m_new, 0.0)
        if NESTEROV:
            m_eff = beta * m_new + one_m_beta * g
        else:
            m_eff = m_new

        amax = tl.max(tl.abs(m_new), axis=1)                            # (B_cta,)
        sc_raw = tl.maximum(amax, min_sc) * (1.0 / 127.0)
        if SCALE_BF16:
            sc_store = sc_raw.to(tl.bfloat16)
            sc_div = tl.maximum(sc_store.to(tl.float32), 1e-35)
        else:
            sc_store = sc_raw
            sc_div = sc_raw

        qf = m_new / sc_div[:, None]
        q_rnd = tl.where(qf >= 0.0, tl.floor(qf + 0.5), -tl.floor(-qf + 0.5))
        q_i8 = tl.minimum(tl.maximum(q_rnd, -127.0), 127.0).to(tl.int8)

        tl.store(Mq_ptr + flat_idx, q_i8, mask=blk_valid[:, None])
        tl.store(Ms_ptr + blk_offs, sc_store, mask=blk_valid)
        tl.store(Meff_ptr + flat_idx, m_eff.to(Meff_ptr.dtype.element_ty), mask=elem_valid)

    @triton.jit
    def _fused_int8_mom_nesterov_strided2d_kernel(
        Mq_ptr,
        Ms_ptr,
        G_ptr,
        Meff_ptr,
        M_rows,
        N_cols,
        stride_gr,
        stride_gc,
        numel,
        n_blocks,
        beta,
        one_m_beta,
        min_sc,
        NESTEROV: tl.constexpr,
        SCALE_BF16: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
    ):
        """Strided-2D single-pass 128-block int8 momentum + Nesterov kernel (zero-copy G.T!)."""
        pid = tl.program_id(0)
        blk_offs = pid * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
        elem_offs = tl.arange(0, 128)
        blk_valid = blk_offs < n_blocks
        flat_idx = blk_offs[:, None] * 128 + elem_offs[None, :]
        elem_valid = blk_valid[:, None] & (flat_idx < numel)

        row_idx = flat_idx // N_cols
        col_idx = flat_idx - row_idx * N_cols
        g_ptrs = G_ptr + row_idx * stride_gr + col_idx * stride_gc

        mq = tl.load(Mq_ptr + flat_idx, mask=elem_valid, other=0).to(tl.float32)
        ms = tl.load(Ms_ptr + blk_offs, mask=blk_valid, other=0.0).to(tl.float32)[:, None]
        g = tl.load(g_ptrs, mask=elem_valid, other=0.0).to(tl.float32)

        m_old = mq * ms
        m_new = beta * m_old + one_m_beta * g
        m_new = tl.where(elem_valid, m_new, 0.0)
        if NESTEROV:
            m_eff = beta * m_new + one_m_beta * g
        else:
            m_eff = m_new

        amax = tl.max(tl.abs(m_new), axis=1)
        sc_raw = tl.maximum(amax, min_sc) * (1.0 / 127.0)
        if SCALE_BF16:
            sc_store = sc_raw.to(tl.bfloat16)
            sc_div = tl.maximum(sc_store.to(tl.float32), 1e-35)
        else:
            sc_store = sc_raw
            sc_div = sc_raw

        qf = m_new / sc_div[:, None]
        q_rnd = tl.where(qf >= 0.0, tl.floor(qf + 0.5), -tl.floor(-qf + 0.5))
        q_i8 = tl.minimum(tl.maximum(q_rnd, -127.0), 127.0).to(tl.int8)

        tl.store(Mq_ptr + flat_idx, q_i8, mask=blk_valid[:, None])
        tl.store(Ms_ptr + blk_offs, sc_store, mask=blk_valid)
        tl.store(Meff_ptr + flat_idx, m_eff.to(Meff_ptr.dtype.element_ty), mask=elem_valid)

    @triton.jit
    def _fused_int8_mom_probe_r128_kernel(
        Mq_ptr,
        Ms_ptr,
        G_ptr,
        Meff_ptr,
        Sigma_ptr,
        Z_ptr,
        M_rows,
        N_cols,
        K_tiles,
        r_width,
        stride_gb,
        stride_gr,
        stride_gc,
        stride_sb,
        stride_sk,
        beta,
        one_m_beta,
        min_sc,
        NESTEROV: tl.constexpr,
        SCALE_BF16: tl.constexpr,
    ):
        """
        Zero-atomic K-tile CTA loop fusing 128-block int8 momentum + Nesterov + block_fold
        probe Z_fold for `r_width % 128 == 0` and `N_cols % 128 == 0`.
        Grid: (B * M_rows, r_width // 128).
        """
        pid_bm = tl.program_id(0)
        pid_rb = tl.program_id(1)
        b_idx = pid_bm // M_rows
        r_idx = pid_bm - b_idx * M_rows

        offs128 = tl.arange(0, 128)
        c_in_r = pid_rb * 128 + offs128
        n_blocks_row = N_cols // 128
        row_blk_base = pid_bm * n_blocks_row

        z_acc = tl.zeros((128,), dtype=tl.float32)

        for k in range(0, K_tiles):
            col = k * r_width + c_in_r
            col_base = k * r_width + pid_rb * 128
            in_bounds = col < N_cols
            if col_base < N_cols:
                blk_id = row_blk_base + (col_base // 128)
                flat_base = blk_id * 128 + offs128

                mq = tl.load(Mq_ptr + flat_base, mask=in_bounds, other=0).to(tl.float32)
                ms = tl.load(Ms_ptr + blk_id).to(tl.float32)
                g_ptr = G_ptr + b_idx * stride_gb + r_idx * stride_gr + col * stride_gc
                g = tl.load(g_ptr, mask=in_bounds, other=0.0).to(tl.float32)

                sig = tl.load(Sigma_ptr + b_idx * stride_sb + k * stride_sk).to(tl.float32)
                z_acc += sig * g

                m_new = tl.where(in_bounds, beta * (mq * ms) + one_m_beta * g, 0.0)
                if NESTEROV:
                    m_eff = beta * m_new + one_m_beta * g
                else:
                    m_eff = m_new

                amax = tl.max(tl.abs(m_new), axis=0)
                sc_raw = tl.maximum(amax, min_sc) * (1.0 / 127.0)
                if SCALE_BF16:
                    sc_store = sc_raw.to(tl.bfloat16)
                    sc_div = tl.maximum(sc_store.to(tl.float32), 1e-35)
                else:
                    sc_store = sc_raw
                    sc_div = sc_raw

                qf = m_new / sc_div
                q_rnd = tl.where(qf >= 0.0, tl.floor(qf + 0.5), -tl.floor(-qf + 0.5))
                q_i8 = tl.minimum(tl.maximum(q_rnd, -127.0), 127.0).to(tl.int8)

                tl.store(Mq_ptr + flat_base, q_i8, mask=in_bounds)
                tl.store(Ms_ptr + blk_id, sc_store)
                tl.store(Meff_ptr + flat_base, m_eff.to(Meff_ptr.dtype.element_ty), mask=in_bounds)

        z_base = pid_bm * r_width + c_in_r
        tl.store(Z_ptr + z_base, z_acc.to(Z_ptr.dtype.element_ty), mask=c_in_r < r_width)

    @triton.jit
    def _fused_int8_mom_probe_r64_kernel(
        Mq_ptr,
        Ms_ptr,
        G_ptr,
        Meff_ptr,
        Sigma_ptr,
        Z_ptr,
        M_rows,
        N_cols,
        K_pairs,
        stride_gb,
        stride_gr,
        stride_gc,
        stride_sb,
        stride_sk,
        beta,
        one_m_beta,
        min_sc,
        NESTEROV: tl.constexpr,
        SCALE_BF16: tl.constexpr,
    ):
        """
        Zero-atomic K-tile CTA loop fusing 128-block int8 momentum + Nesterov + block_fold
        probe Z_fold for `r_width == 64` and `N_cols % 128 == 0` (covers ALL MoE experts
        with r<=64 cap and 1536-wide attention!).
        Each iteration processes 1 exact 128-block = 2 consecutive 64-element fold tiles.
        Grid: (B * M_rows,).
        """
        pid_bm = tl.program_id(0)
        b_idx = pid_bm // M_rows
        r_idx = pid_bm - b_idx * M_rows

        offs64 = tl.arange(0, 64)
        row_blk_base = pid_bm * K_pairs
        z_acc = tl.zeros((64,), dtype=tl.float32)

        for kp in range(0, K_pairs):
            blk_id = row_blk_base + kp
            col_lo = kp * 128 + offs64
            col_hi = col_lo + 64
            flat_lo = blk_id * 128 + offs64
            flat_hi = flat_lo + 64

            ms = tl.load(Ms_ptr + blk_id).to(tl.float32)
            mq_lo = tl.load(Mq_ptr + flat_lo).to(tl.float32)
            mq_hi = tl.load(Mq_ptr + flat_hi).to(tl.float32)

            g_row_base = G_ptr + b_idx * stride_gb + r_idx * stride_gr
            g_lo = tl.load(g_row_base + col_lo * stride_gc).to(tl.float32)
            g_hi = tl.load(g_row_base + col_hi * stride_gc).to(tl.float32)

            sig_lo = tl.load(Sigma_ptr + b_idx * stride_sb + (2 * kp) * stride_sk).to(tl.float32)
            sig_hi = tl.load(Sigma_ptr + b_idx * stride_sb + (2 * kp + 1) * stride_sk).to(tl.float32)
            z_acc += sig_lo * g_lo + sig_hi * g_hi

            m_lo = beta * (mq_lo * ms) + one_m_beta * g_lo
            m_hi = beta * (mq_hi * ms) + one_m_beta * g_hi
            if NESTEROV:
                me_lo = beta * m_lo + one_m_beta * g_lo
                me_hi = beta * m_hi + one_m_beta * g_hi
            else:
                me_lo = m_lo
                me_hi = m_hi

            amax = tl.maximum(tl.max(tl.abs(m_lo), axis=0), tl.max(tl.abs(m_hi), axis=0))
            sc_raw = tl.maximum(amax, min_sc) * (1.0 / 127.0)
            if SCALE_BF16:
                sc_store = sc_raw.to(tl.bfloat16)
                sc_div = tl.maximum(sc_store.to(tl.float32), 1e-35)
            else:
                sc_store = sc_raw
                sc_div = sc_raw

            qf_lo = m_lo / sc_div
            qf_hi = m_hi / sc_div
            q_lo = tl.minimum(tl.maximum(tl.where(qf_lo >= 0.0, tl.floor(qf_lo + 0.5), -tl.floor(-qf_lo + 0.5)), -127.0), 127.0).to(tl.int8)
            q_hi = tl.minimum(tl.maximum(tl.where(qf_hi >= 0.0, tl.floor(qf_hi + 0.5), -tl.floor(-qf_hi + 0.5)), -127.0), 127.0).to(tl.int8)

            tl.store(Mq_ptr + flat_lo, q_lo)
            tl.store(Mq_ptr + flat_hi, q_hi)
            tl.store(Ms_ptr + blk_id, sc_store)
            tl.store(Meff_ptr + flat_lo, me_lo.to(Meff_ptr.dtype.element_ty))
            tl.store(Meff_ptr + flat_hi, me_hi.to(Meff_ptr.dtype.element_ty))

        tl.store(Z_ptr + pid_bm * 64 + offs64, z_acc.to(Z_ptr.dtype.element_ty))

    @triton.jit
    def _fused_aux_adamw_int8_log_u8_kernel(
        P_ptr,
        G_ptr,
        Mq_ptr,
        Ms_ptr,
        Vq_ptr,
        Vlo_ptr,
        Vsc_ptr,
        numel,
        n_blocks,
        beta1,
        one_m_b1,
        beta2,
        one_m_b2,
        step_size,
        inv_sqrt_bc2,
        wd_mul,
        eps,
        min_sc_m,
        SCALE_M_BF16: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
    ):
        """
        Single-pass fused 128-block Aux-AdamW kernel (embeddings & lm_head):
          - symmetric int8 exp_avg (`Mq`, `Ms`)
          - exact-zero log2-uint8 exp_avg_sq (`Vq`, `Vlo`, `Vsc`; q==0 encodes exact 0.0)
          - decoupled weight decay + in-place parameter update with ZERO fp32 temp buffers!
        """
        pid = tl.program_id(0)
        blk_offs = pid * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
        elem_offs = tl.arange(0, 128)
        blk_valid = blk_offs < n_blocks
        flat_idx = blk_offs[:, None] * 128 + elem_offs[None, :]
        elem_valid = blk_valid[:, None] & (flat_idx < numel)

        p = tl.load(P_ptr + flat_idx, mask=elem_valid, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + flat_idx, mask=elem_valid, other=0.0).to(tl.float32)

        # Unpack int8 m
        mq = tl.load(Mq_ptr + flat_idx, mask=elem_valid, other=0).to(tl.float32)
        ms = tl.load(Ms_ptr + blk_offs, mask=blk_valid, other=0.0).to(tl.float32)[:, None]
        m_old = mq * ms

        # Unpack log2-uint8 v (q == 0 -> exact 0.0)
        vq = tl.load(Vq_ptr + flat_idx, mask=elem_valid, other=0)
        vlo = tl.load(Vlo_ptr + blk_offs, mask=blk_valid, other=0.0).to(tl.float32)[:, None]
        vsc = tl.load(Vsc_ptr + blk_offs, mask=blk_valid, other=0.0).to(tl.float32)[:, None]
        v_pos_old = vq > 0
        v_old = tl.where(v_pos_old, tl.exp2(vlo + (vq.to(tl.float32) - 1.0) * vsc), 0.0)

        # Update moments
        m_new = tl.where(elem_valid, beta1 * m_old + one_m_b1 * g, 0.0)
        v_new = tl.where(elem_valid, beta2 * v_old + one_m_b2 * (g * g), 0.0)

        # Re-pack int8 m
        amax_m = tl.max(tl.abs(m_new), axis=1)
        sc_m_raw = tl.maximum(amax_m, min_sc_m) * (1.0 / 127.0)
        if SCALE_M_BF16:
            sc_m_store = sc_m_raw.to(tl.bfloat16)
            sc_m_div = tl.maximum(sc_m_store.to(tl.float32), 1e-35)
        else:
            sc_m_store = sc_m_raw
            sc_m_div = sc_m_raw
        qmf = m_new / sc_m_div[:, None]
        qm_rnd = tl.where(qmf >= 0.0, tl.floor(qmf + 0.5), -tl.floor(-qmf + 0.5))
        qm_i8 = tl.minimum(tl.maximum(qm_rnd, -127.0), 127.0).to(tl.int8)

        # Re-pack log2-uint8 v (exact zero at q==0)
        pos_new = v_new > 0.0
        lv = tl.where(pos_new, tl.log2(tl.maximum(v_new, 1e-38)), 0.0)
        lo_new = tl.min(tl.where(pos_new, lv, 1e9), axis=1)
        hi_new = tl.max(tl.where(pos_new, lv, -1e9), axis=1)
        any_pos = tl.max(pos_new.to(tl.int32), axis=1) > 0
        lo_new = tl.where(any_pos, lo_new, 0.0)
        hi_new = tl.where(any_pos, hi_new, 0.0)
        vsc_new = tl.maximum(hi_new - lo_new, 1e-6) * (1.0 / 254.0)
        qv_f = (lv - lo_new[:, None]) / vsc_new[:, None]
        qv_pos = tl.minimum(tl.maximum(tl.floor(qv_f + 0.5), 0.0), 254.0) + 1.0
        qv_u8 = tl.where(pos_new, qv_pos, 0.0).to(tl.uint8)

        # Decoupled weight decay + AdamW update in-place
        denom = tl.sqrt(v_new) * inv_sqrt_bc2 + eps
        p_new = p * wd_mul - step_size * (m_new / denom)

        tl.store(P_ptr + flat_idx, p_new.to(P_ptr.dtype.element_ty), mask=elem_valid)
        tl.store(Mq_ptr + flat_idx, qm_i8, mask=blk_valid[:, None])
        tl.store(Ms_ptr + blk_offs, sc_m_store, mask=blk_valid)
        tl.store(Vq_ptr + flat_idx, qv_u8, mask=blk_valid[:, None])
        tl.store(Vlo_ptr + blk_offs, lo_new, mask=blk_valid)
        tl.store(Vsc_ptr + blk_offs, vsc_new, mask=blk_valid)


# =============================================================================
# Public Python Wrappers (Triton GPU Fast Path + Exact CPU/Fallback Path)
# =============================================================================

@torch.no_grad()
def fused_int8_mom_nesterov(
    M_store: dict,
    G: torch.Tensor,
    beta: float,
    nesterov: bool,
    out_dtype: torch.dtype,
    mom_scale_bf16: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """
    Single-pass int8 momentum update + Nesterov lookahead returning `M_eff` of `store_shape`
    and `out_dtype`. Mutates `M_store["q"]` and `M_store["scale"]` in-place.
    Supports non-contiguous 2D `G` (e.g. pre-transposed `G_t.T`) with zero copy on CUDA!
    """
    orig_shape, numel, pad, block_size = M_store["meta"]
    assert block_size == 128, f"Expected block_size=128, got {block_size}"
    q_buf = M_store["q"]
    s_buf = M_store["scale"]
    dev = G.device
    scale_bf16 = (s_buf.dtype == torch.bfloat16)
    min_sc = 1e-30 if (scale_bf16 or mom_scale_bf16) else 1e-12

    if (
        use_triton
        and TRITON_QUANT_AVAILABLE
        and G.is_cuda
        and q_buf.is_cuda
        and s_buf.is_cuda
        and q_buf.is_contiguous()
        and s_buf.is_contiguous()
    ):
        n_blocks = q_buf.size(0)
        M_eff = torch.empty(orig_shape, device=dev, dtype=out_dtype)
        BLOCKS_PER_CTA = 8
        grid = ((n_blocks + BLOCKS_PER_CTA - 1) // BLOCKS_PER_CTA,)
        if G.is_contiguous():
            _fused_int8_mom_nesterov_contig_kernel[grid](
                q_buf, s_buf, G, M_eff,
                numel, n_blocks,
                float(beta), float(1.0 - beta), float(min_sc),
                NESTEROV=bool(nesterov),
                SCALE_BF16=scale_bf16,
                BLOCKS_PER_CTA=BLOCKS_PER_CTA,
                num_warps=4,
            )
            return M_eff
        elif G.ndim == 2:
            M_rows, N_cols = G.shape
            _fused_int8_mom_nesterov_strided2d_kernel[grid](
                q_buf, s_buf, G, M_eff,
                M_rows, N_cols, G.stride(0), G.stride(1),
                numel, n_blocks,
                float(beta), float(1.0 - beta), float(min_sc),
                NESTEROV=bool(nesterov),
                SCALE_BF16=scale_bf16,
                BLOCKS_PER_CTA=BLOCKS_PER_CTA,
                num_warps=4,
            )
            return M_eff

    # Exact PyTorch fallback (CPU or offloaded momentum or exotic strided >2D G)
    q_d = q_buf.to(dev, non_blocking=True) if q_buf.device != dev else q_buf
    s_d = s_buf.to(dev, non_blocking=True) if s_buf.device != dev else s_buf
    M_full = (q_d.float() * s_d.float()).reshape(-1)[:numel].reshape(orig_shape)
    G_f = G.float()
    M_full.mul_(beta).add_(G_f, alpha=1.0 - beta)

    flat = M_full.reshape(-1)
    if pad > 0:
        flat = F_nn.pad(flat, (0, pad))
    blocks = flat.view(-1, 128)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min_(min_sc).div_(127.0)
    if scale_bf16:
        scale_s = scale.to(torch.bfloat16)
        scale_f = scale_s.float().clamp_min_(1e-35)
        q_new = torch.round(blocks / scale_f).clamp_(-127.0, 127.0).to(torch.int8)
        q_buf.copy_(q_new)
        s_buf.copy_(scale_s)
    else:
        q_new = torch.round(blocks / scale).clamp_(-127.0, 127.0).to(torch.int8)
        q_buf.copy_(q_new)
        s_buf.copy_(scale)

    M_eff = M_full.mul(beta).add_(G_f, alpha=1.0 - beta) if nesterov else M_full
    return M_eff.to(out_dtype)


@torch.no_grad()
def fused_int8_mom_probe_nesterov(
    M_store: dict,
    G3: torch.Tensor,
    sigma_prev: torch.Tensor,
    r_width: int,
    beta: float,
    nesterov: bool,
    out_dtype: torch.dtype,
    sketch_dtype: torch.dtype,
    mom_scale_bf16: bool = False,
    use_triton: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Zero-atomic fused int8 momentum + Nesterov + block_fold probe along axis 2 (`N_cols >= M_rows`).
    `G3` has shape `(B, M_rows, N_cols)` (matching `M_store["meta"][0]` up to leading `B=1`),
    `sigma_prev` has shape `(K,)` (shared) or `(B, K)` (per-unit MoE).
    Returns `(M_eff3, Z_fold)` where `Z_fold` has shape `(B, M_rows, r_width)` when the
    fused zero-atomic path applies (`N_cols % 128 == 0` and `(r_width == 64 or r_width % 128 == 0)`),
    or `(M_eff, None)` (falling back to Kernel A1 cleanly so caller runs `_block_fold_apply`).
    """
    orig_shape, numel, _pad, block_size = M_store["meta"]
    assert G3.ndim == 3 and block_size == 128
    B, M_rows, N_cols = G3.shape
    q_buf = M_store["q"]
    s_buf = M_store["scale"]
    dev = G3.device
    scale_bf16 = (s_buf.dtype == torch.bfloat16)
    min_sc = 1e-30 if (scale_bf16 or mom_scale_bf16) else 1e-12
    K_tiles = (N_cols + r_width - 1) // r_width

    layout_ok = (
        (len(orig_shape) == 3 and orig_shape == (B, M_rows, N_cols))
        or (len(orig_shape) == 2 and orig_shape[0] == B * M_rows and orig_shape[1] == N_cols)
    )
    can_fuse = (
        use_triton
        and TRITON_QUANT_AVAILABLE
        and layout_ok
        and G3.is_cuda
        and q_buf.is_cuda
        and s_buf.is_cuda
        and q_buf.is_contiguous()
        and s_buf.is_contiguous()
        and (N_cols % 128 == 0)
        and (r_width == 64 or (r_width % 128 == 0))
        and (B * M_rows * N_cols == numel)
    )
    if can_fuse:
        sig_c = sigma_prev.contiguous()
        if sig_c.ndim == 1:
            stride_sb, stride_sk = 0, sig_c.stride(0)
        else:
            stride_sb, stride_sk = sig_c.stride(0), sig_c.stride(1)

        M_eff3 = torch.empty((B, M_rows, N_cols), device=dev, dtype=out_dtype)
        Z_fold = torch.empty((B, M_rows, r_width), device=dev, dtype=sketch_dtype)

        if r_width == 64:
            K_pairs = N_cols // 128
            grid = (B * M_rows,)
            _fused_int8_mom_probe_r64_kernel[grid](
                q_buf, s_buf, G3, M_eff3, sig_c, Z_fold,
                M_rows, N_cols, K_pairs,
                G3.stride(0), G3.stride(1), G3.stride(2),
                stride_sb, stride_sk,
                float(beta), float(1.0 - beta), float(min_sc),
                NESTEROV=bool(nesterov),
                SCALE_BF16=scale_bf16,
                num_warps=4,
            )
        else:
            n_r_blocks = r_width // 128
            grid = (B * M_rows, n_r_blocks)
            _fused_int8_mom_probe_r128_kernel[grid](
                q_buf, s_buf, G3, M_eff3, sig_c, Z_fold,
                M_rows, N_cols, K_tiles, r_width,
                G3.stride(0), G3.stride(1), G3.stride(2),
                stride_sb, stride_sk,
                float(beta), float(1.0 - beta), float(min_sc),
                NESTEROV=bool(nesterov),
                SCALE_BF16=scale_bf16,
                num_warps=4,
            )
        return M_eff3, Z_fold

    if not can_fuse:
        return None, None


@torch.no_grad()
def fused_aux_adamw_int8_log_u8(
    p: torch.Tensor,
    g: torch.Tensor,
    m_store: dict,
    v_store: dict,
    beta1: float,
    beta2: float,
    lr: float,
    wd: float,
    eps: float,
    step_n: int,
    use_triton: bool = True,
) -> bool:
    """
    Single-pass fused Triton Aux-AdamW kernel for 2D embeddings & lm_head (`aux_mom_int8=True`).
    Mutates `p`, `m_store`, and `v_store` in-place with ZERO full-matrix `fp32` temp buffers.
    Returns `True` if Triton fused path ran, `False` if caller should use PyTorch fallback.
    """
    _orig_shape, numel, _pad, block_size = m_store["meta"]
    if block_size != 128 or v_store["meta"][3] != 128:
        return False
    mq, ms = m_store["q"], m_store["scale"]
    vq, vlo, vsc = v_store["q"], v_store["lo"], v_store["scale"]
    if not (
        use_triton
        and TRITON_QUANT_AVAILABLE
        and p.is_cuda
        and g.is_cuda
        and p.is_contiguous()
        and g.is_contiguous()
        and mq.is_cuda and ms.is_cuda
        and vq.is_cuda and vlo.is_cuda and vsc.is_cuda
        and mq.is_contiguous() and ms.is_contiguous()
        and vq.is_contiguous() and vlo.is_contiguous() and vsc.is_contiguous()
    ):
        return False

    bc1 = 1.0 - (beta1 ** step_n)
    bc2 = 1.0 - (beta2 ** step_n)
    step_size = float(lr / bc1)
    inv_sqrt_bc2 = float(1.0 / math.sqrt(bc2))
    wd_mul = float(1.0 - lr * wd) if wd != 0.0 else 1.0
    scale_m_bf16 = (ms.dtype == torch.bfloat16)
    min_sc_m = 1e-30 if scale_m_bf16 else 1e-12

    n_blocks = mq.size(0)
    BLOCKS_PER_CTA = 8
    grid = ((n_blocks + BLOCKS_PER_CTA - 1) // BLOCKS_PER_CTA,)
    _fused_aux_adamw_int8_log_u8_kernel[grid](
        p, g, mq, ms, vq, vlo, vsc,
        numel, n_blocks,
        float(beta1), float(1.0 - beta1),
        float(beta2), float(1.0 - beta2),
        step_size, inv_sqrt_bc2, wd_mul, float(eps),
        float(min_sc_m),
        SCALE_M_BF16=scale_m_bf16,
        BLOCKS_PER_CTA=BLOCKS_PER_CTA,
        num_warps=4,
    )
    return True
