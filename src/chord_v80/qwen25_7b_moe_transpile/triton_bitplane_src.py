# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused Triton Batched (`M >= 1`) & Prefill Bit-Plane SwiGLU kernels (Lean #65 4+4 split-nibble)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "TRITON_BITPLANE_SWIGLU_SRC_V80",
    "run_bitplane_triton_batched_v80",
    "run_bitplane_triton_prefill_v80",
]

TRITON_BITPLANE_SWIGLU_SRC_V80: str = r'''
import triton
import triton.language as tl


@triton.jit
def bp_stage1_scan_hist_kernel(
    x_ptr,
    wg_hi_ptr,
    wu_hi_ptr,
    scg_ptr,
    scu_ptr,
    wd_norm_ptr,
    g_hi_out_ptr,
    u_hi_out_ptr,
    score_out_ptr,
    bin_out_ptr,
    hist_ptr,
    d_ff,
    n_groups,
    hi_bias,
    stride_x_t,
    stride_w_m,
    stride_sc_m,
    WRITE_HIST: tl.constexpr,
    EVICT_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KW: tl.constexpr,
) -> None:
    """Stage 1 batched INT32 W4_hi gate + up scan + optional 512-bin log-histogram (grid=(M, cdiv(d_ff, BM)))."""
    pid_t = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < d_ff
    offs_kw = tl.arange(0, BLOCK_KW)

    x_row_ptr = x_ptr + pid_t * stride_x_t
    g_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    u_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    row_w_base = offs_m[:, None] * stride_w_m
    row_sc_base = offs_m * stride_sc_m

    for grp in range(0, n_groups):
        x_base = grp * (8 * BLOCK_KW) + offs_kw
        x0 = tl.load(x_row_ptr + x_base + 0 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x1 = tl.load(x_row_ptr + x_base + 1 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x2 = tl.load(x_row_ptr + x_base + 2 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x3 = tl.load(x_row_ptr + x_base + 3 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x4 = tl.load(x_row_ptr + x_base + 4 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x5 = tl.load(x_row_ptr + x_base + 5 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x6 = tl.load(x_row_ptr + x_base + 6 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x7 = tl.load(x_row_ptr + x_base + 7 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x_bias = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0) * hi_bias
        w_off = grp * BLOCK_KW + offs_kw

        wg = tl.load(
            wg_hi_ptr + row_w_base + w_off[None, :],
            mask=mask_m[:, None],
            other=0,
            eviction_policy=EVICT_W,
        )
        gd = (
            (wg & 15).to(tl.float32) * x0[None, :]
            + ((wg >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((wg >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((wg >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((wg >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((wg >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((wg >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((wg >> 28) & 15).to(tl.float32) * x7[None, :]
        )
        scg = tl.load(scg_ptr + row_sc_base + grp, mask=mask_m, other=0.0).to(tl.float32) * 16.0
        g_acc += (tl.sum(gd, axis=1) - x_bias) * scg

        wu = tl.load(
            wu_hi_ptr + row_w_base + w_off[None, :],
            mask=mask_m[:, None],
            other=0,
            eviction_policy=EVICT_W,
        )
        ud = (
            (wu & 15).to(tl.float32) * x0[None, :]
            + ((wu >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((wu >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((wu >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((wu >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((wu >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((wu >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((wu >> 28) & 15).to(tl.float32) * x7[None, :]
        )
        scu = tl.load(scu_ptr + row_sc_base + grp, mask=mask_m, other=0.0).to(tl.float32) * 16.0
        u_acc += (tl.sum(ud, axis=1) - x_bias) * scu

    tok_m_off = pid_t * d_ff + offs_m
    tl.store(g_hi_out_ptr + tok_m_off, g_acc, mask=mask_m)
    tl.store(u_hi_out_ptr + tok_m_off, u_acc, mask=mask_m)
    score = tl.abs((g_acc * tl.sigmoid(g_acc)) * u_acc) * tl.load(
        wd_norm_ptr + offs_m, mask=mask_m, other=0.0
    ).to(tl.float32)
    if WRITE_HIST:
        s_bits = score.to(tl.int32, bitcast=True)
        bin_i = tl.minimum(tl.maximum((s_bits >> 19) - 1840, 0), 511)
        tl.store(bin_out_ptr + tok_m_off, bin_i, mask=mask_m)
        tl.atomic_add(hist_ptr + pid_t * 512 + bin_i, 1, mask=mask_m)
    else:
        tl.store(score_out_ptr + tok_m_off, score, mask=mask_m)


@triton.jit
def bp_hist_select_compact_kernel(
    hist_ptr,
    bin_ptr,
    idx_out_ptr,
    d_ff,
    k_act,
    BLOCK_C: tl.constexpr,
) -> None:
    """Per-token CTA deterministic 512-bin quantile solver + zero-atomic ascending-index compaction (grid=(M,)).

    Finds exact ``(b_thr, k_rem)``, auto-zeros ``hist_ptr`` for CUDAGraph repeatability, and compacts all
    neurons with ``b > b_thr`` plus the exact first ``k_rem`` neurons with ``b == b_thr`` in strict
    ascending neuron-index order (matching ``torch.argsort(bins, dim=-1, descending=True, stable=True)[:, :k_act]``).
    """
    pid_t = tl.program_id(0)
    h_base = hist_ptr + pid_t * 512
    b_base = bin_ptr + pid_t * d_ff
    i_base = idx_out_ptr + pid_t * k_act

    offs_h = tl.arange(0, 512)
    h = tl.load(h_base + offs_h)
    tl.store(h_base + offs_h, 0)
    cum_le = tl.cumsum(h, axis=0)
    cum_gt = d_ff - cum_le
    cum_ge = cum_gt + h
    is_thr = (cum_gt < k_act) & (cum_ge >= k_act)
    b_thr = tl.sum(tl.where(is_thr, offs_h, 0), axis=0)
    k_rem = tl.sum(tl.where(is_thr, k_act - cum_gt, 0), axis=0)

    offs_c = tl.arange(0, BLOCK_C)
    eq_cursor = 0
    out_cursor = 0
    for base in range(0, d_ff, BLOCK_C):
        offs_m = base + offs_c
        mask_m = offs_m < d_ff
        b = tl.load(b_base + offs_m, mask=mask_m, other=-1)
        is_gt_i = (mask_m & (b > b_thr)).to(tl.int32)
        is_eq_i = (mask_m & (b == b_thr)).to(tl.int32)
        eq_pos = eq_cursor + tl.cumsum(is_eq_i, axis=0) - 1
        take_eq_i = ((is_eq_i != 0) & (eq_pos < k_rem)).to(tl.int32)
        take_i = is_gt_i | take_eq_i
        out_pos = out_cursor + tl.cumsum(take_i, axis=0) - 1
        tl.store(i_base + out_pos, offs_m, mask=(take_i != 0))
        eq_cursor += tl.sum(is_eq_i, axis=0)
        out_cursor += tl.sum(take_i, axis=0)


@triton.jit
def bp_stage2_refine_kernel(
    x_ptr,
    idx_ptr,
    wg_lo_ptr,
    wu_lo_ptr,
    scg_ptr,
    scu_ptr,
    g_hi_ptr,
    u_hi_ptr,
    act_out_ptr,
    d_ff,
    k_act,
    n_groups,
    lo_bias,
    stride_x_t,
    stride_w_m,
    stride_sc_m,
    EVICT_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KW: tl.constexpr,
) -> None:
    """Stage 2 batched sparse INT32 W4_lo gate + up refine ONLY on active top-K neurons (grid=(M, cdiv(k_act, BM)))."""
    pid_t = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_k = pid_k * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_k = offs_k < k_act
    tok_k_off = pid_t * k_act + offs_k
    orig_m = tl.load(idx_ptr + tok_k_off, mask=mask_k, other=0)
    offs_kw = tl.arange(0, BLOCK_KW)

    x_row_ptr = x_ptr + pid_t * stride_x_t
    tok_m_base = pid_t * d_ff
    g_acc = tl.load(g_hi_ptr + tok_m_base + orig_m, mask=mask_k, other=0.0).to(tl.float32)
    u_acc = tl.load(u_hi_ptr + tok_m_base + orig_m, mask=mask_k, other=0.0).to(tl.float32)
    row_w_base = orig_m[:, None] * stride_w_m
    row_sc_base = orig_m * stride_sc_m

    for grp in range(0, n_groups):
        x_base = grp * (8 * BLOCK_KW) + offs_kw
        x0 = tl.load(x_row_ptr + x_base + 0 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x1 = tl.load(x_row_ptr + x_base + 1 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x2 = tl.load(x_row_ptr + x_base + 2 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x3 = tl.load(x_row_ptr + x_base + 3 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x4 = tl.load(x_row_ptr + x_base + 4 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x5 = tl.load(x_row_ptr + x_base + 5 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x6 = tl.load(x_row_ptr + x_base + 6 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x7 = tl.load(x_row_ptr + x_base + 7 * BLOCK_KW, eviction_policy="evict_last").to(tl.float32)
        x_bias = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0) * lo_bias
        w_off = grp * BLOCK_KW + offs_kw

        wg = tl.load(
            wg_lo_ptr + row_w_base + w_off[None, :],
            mask=mask_k[:, None],
            other=0,
            eviction_policy=EVICT_W,
        )
        gd = (
            (wg & 15).to(tl.float32) * x0[None, :]
            + ((wg >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((wg >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((wg >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((wg >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((wg >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((wg >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((wg >> 28) & 15).to(tl.float32) * x7[None, :]
        )
        scg = tl.load(scg_ptr + row_sc_base + grp, mask=mask_k, other=0.0).to(tl.float32)
        g_acc += (tl.sum(gd, axis=1) - x_bias) * scg

        wu = tl.load(
            wu_lo_ptr + row_w_base + w_off[None, :],
            mask=mask_k[:, None],
            other=0,
            eviction_policy=EVICT_W,
        )
        ud = (
            (wu & 15).to(tl.float32) * x0[None, :]
            + ((wu >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((wu >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((wu >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((wu >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((wu >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((wu >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((wu >> 28) & 15).to(tl.float32) * x7[None, :]
        )
        scu = tl.load(scu_ptr + row_sc_base + grp, mask=mask_k, other=0.0).to(tl.float32)
        u_acc += (tl.sum(ud, axis=1) - x_bias) * scu

    act = (g_acc * tl.sigmoid(g_acc)) * u_acc
    tl.store(act_out_ptr + tok_k_off, act, mask=mask_k)


@triton.jit
def bp_stage3_sparse_down_kernel(
    act_ptr,
    idx_ptr,
    wd_q_ptr,
    scd_ptr,
    partial_out_ptr,
    k_act,
    d_m_pad,
    stride_wd_m,
    stride_scd_m,
    stride_po_s,
    EVICT_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
) -> None:
    """Stage 3 batched sparse W8 W_down^T reduction (grid=(M, cdiv(d_m_pad, BN), SPLIT_K))."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < d_m_pad

    k_per_s = tl.cdiv(k_act, SPLIT_K)
    k_start = pid_s * k_per_s
    k_end = tl.minimum(k_act, k_start + k_per_s)
    tok_k_base = pid_t * k_act
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        orig_m = tl.load(idx_ptr + tok_k_base + offs_k, mask=mask_k, other=0)
        a_val = tl.load(act_ptr + tok_k_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        scd = tl.load(scd_ptr + orig_m * stride_scd_m + pid_n, mask=mask_k, other=0.0).to(tl.float32)
        w_eff = a_val * scd
        wq = tl.load(
            wd_q_ptr + orig_m[:, None] * stride_wd_m + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0,
            eviction_policy=EVICT_W,
        ).to(tl.float32)
        acc += tl.sum(w_eff[:, None] * wq, axis=0)

    tl.store(partial_out_ptr + (pid_t * SPLIT_K + pid_s) * stride_po_s + offs_n, acc, mask=mask_n)


@triton.jit
def bp_unpack_plane_kernel(
    w_hi_ptr,
    w_lo_ptr,
    sc_ptr,
    out_ptr,
    out_r,
    d_in,
    hi_bias,
    lo_bias,
    stride_w_m,
    stride_sc_m,
    stride_out_m,
    HAS_LO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KW: tl.constexpr,
) -> None:
    """Single-pass fused nibble unpacker for fast Tensor-Core prefill (`M > triton_max_batch`)."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < out_r
    offs_kw = tl.arange(0, BLOCK_KW)
    w_off = pid_g * BLOCK_KW + offs_kw

    w_hi = tl.load(w_hi_ptr + offs_m[:, None] * stride_w_m + w_off[None, :], mask=mask_m[:, None], other=0)
    sc = tl.load(sc_ptr + offs_m * stride_sc_m + pid_g, mask=mask_m, other=0.0).to(tl.float32)[:, None]
    if HAS_LO:
        w_lo = tl.load(w_lo_ptr + offs_m[:, None] * stride_w_m + w_off[None, :], mask=mask_m[:, None], other=0)

    grp_col_base = pid_g * (8 * BLOCK_KW)
    out_row_base = offs_m[:, None] * stride_out_m
    for ln in tl.static_range(0, 8):
        u_h = ((w_hi >> (4 * ln)) & 15).to(tl.float32) - hi_bias
        if HAS_LO:
            u_l = ((w_lo >> (4 * ln)) & 15).to(tl.float32) - lo_bias
            val = (16.0 * u_h + u_l) * sc
        else:
            val = (16.0 * u_h) * sc
        out_col = grp_col_base + ln * BLOCK_KW + offs_kw
        tl.store(
            out_ptr + out_row_base + out_col[None, :],
            val.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & (out_col[None, :] < d_in),
        )
'''


@torch.no_grad()
def run_bitplane_triton_batched_v80(layer: Any, x: Tensor, tmod: Any, triton_mod: Any) -> Tensor:
    """Fused 3-stage Triton bit-plane decode for any ``M >= 1`` (``[..., d_m]`` -> ``[..., d_m]``)."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, layer.d_m).contiguous()
    m_tok = int(x2.shape[0])
    xp = F.pad(x2, (0, layer.in_pad - layer.d_m)).contiguous() if layer.in_pad > layer.d_m else x2

    use_hist = layer.cfg.selector == "hist_512"
    bm, nw, sk = int(layer.cfg.block_m), int(layer.cfg.num_warps), int(layer.cfg.split_k)
    evict_w = "evict_first" if m_tok == 1 else ""
    if m_tok == 1:
        g_buf, u_buf = layer._g_hi_buf.unsqueeze(0), layer._u_hi_buf.unsqueeze(0)
        s_buf, b_buf, h_buf = layer._score_buf.unsqueeze(0), layer._bin_buf.unsqueeze(0), layer._hist_buf.unsqueeze(0)
        i_buf, a_buf, p_buf = layer._idx_buf.unsqueeze(0), layer._act_buf.unsqueeze(0), layer._part_buf.unsqueeze(0)
    else:
        dev = xp.device
        g_buf = torch.empty((m_tok, layer.d_ff), device=dev, dtype=torch.float32)
        u_buf = torch.empty((m_tok, layer.d_ff), device=dev, dtype=torch.float32)
        s_buf = torch.empty((m_tok, layer.d_ff), device=dev, dtype=torch.float32)
        b_buf = torch.empty((m_tok, layer.d_ff), device=dev, dtype=torch.int32)
        h_buf = torch.zeros((m_tok, 512), device=dev, dtype=torch.int32)
        i_buf = torch.empty((m_tok, layer.k_act), device=dev, dtype=torch.int32)
        a_buf = torch.empty((m_tok, layer.k_act), device=dev, dtype=torch.float32)
        p_buf = torch.empty((m_tok, sk, layer.in_pad), device=dev, dtype=torch.float32)

    stride_x_t = int(xp.stride(0))
    tmod.bp_stage1_scan_hist_kernel[(m_tok, triton_mod.cdiv(layer.d_ff, bm))](
        xp, layer.wg_hi, layer.wu_hi, layer.sc_g, layer.sc_u, layer.wd_norm,
        g_buf, u_buf, s_buf, b_buf, h_buf,
        layer.d_ff, layer.n_groups, float(layer.spec.hi_bias),
        stride_x_t, int(layer.wg_hi.stride(0)), int(layer.sc_g.stride(0)),
        WRITE_HIST=use_hist, EVICT_W=evict_w, BLOCK_M=bm, BLOCK_KW=layer.kw, num_warps=nw, num_stages=2,
    )
    if layer.k_act >= layer.d_ff:
        if use_hist:
            h_buf.zero_()
        top_idx = layer._idx_all.unsqueeze(0).expand(m_tok, layer.d_ff).contiguous()
    elif use_hist:
        tmod.bp_hist_select_compact_kernel[(m_tok,)](
            h_buf, b_buf, i_buf, layer.d_ff, layer.k_act, BLOCK_C=256, num_warps=4
        )
        top_idx = i_buf
    else:
        top_idx = torch.topk(s_buf, k=layer.k_act, dim=-1, sorted=False).indices.to(torch.int32).contiguous()

    tmod.bp_stage2_refine_kernel[(m_tok, triton_mod.cdiv(layer.k_act, bm))](
        xp, top_idx, layer.wg_lo, layer.wu_lo, layer.sc_g, layer.sc_u, g_buf, u_buf, a_buf,
        layer.d_ff, layer.k_act, layer.n_groups, float(layer.spec.lo_bias),
        stride_x_t, int(layer.wg_lo.stride(0)), int(layer.sc_g.stride(0)),
        EVICT_W=evict_w, BLOCK_M=bm, BLOCK_KW=layer.kw, num_warps=nw, num_stages=2,
    )
    tmod.bp_stage3_sparse_down_kernel[(m_tok, triton_mod.cdiv(layer.in_pad, layer.group_size), sk)](
        a_buf, top_idx, layer.wd_q, layer.sc_d, p_buf,
        layer.k_act, layer.in_pad, int(layer.wd_q.stride(0)), int(layer.sc_d.stride(0)), int(p_buf.stride(1)),
        EVICT_W=evict_w, BLOCK_K=32, BLOCK_N=layer.group_size, SPLIT_K=sk, num_warps=4, num_stages=2,
    )
    return p_buf.sum(dim=1)[:, : layer.d_m].to(dtype=x.dtype).reshape(*orig, layer.d_m)


@torch.no_grad()
def run_bitplane_triton_prefill_v80(layer: Any, x: Tensor, tmod: Any, triton_mod: Any) -> Tensor:
    """Fast Tensor-Core prefill (`M > triton_max_batch`): single-pass Triton unpack + exact W8 GEMM."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, layer.d_m).contiguous()
    m_tok = int(x2.shape[0])
    out_r, d_in, ng, kw = layer.d_ff, layer.d_m, layer.n_groups, layer.kw
    grid_u = (triton_mod.cdiv(out_r, 16), ng)
    w_buf = torch.empty((out_r, d_in), device=x.device, dtype=x2.dtype)

    def _unpack(w_hi: Tensor, w_lo: Tensor, sc: Tensor, has_lo: bool) -> Tensor:
        tmod.bp_unpack_plane_kernel[grid_u](
            w_hi, w_lo, sc, w_buf, out_r, d_in, float(layer.spec.hi_bias), float(layer.spec.lo_bias),
            int(w_hi.stride(0)), int(sc.stride(0)), int(w_buf.stride(0)),
            HAS_LO=has_lo, BLOCK_M=16, BLOCK_KW=kw, num_warps=4,
        )
        return w_buf

    if layer.k_act < out_r:
        g_hi = F.linear(x2, _unpack(layer.wg_hi, layer.wg_lo, layer.sc_g, False)).to(torch.float32)
        u_hi = F.linear(x2, _unpack(layer.wu_hi, layer.wu_lo, layer.sc_u, False)).to(torch.float32)
        scores = (F.silu(g_hi) * u_hi).abs() * layer.wd_norm.unsqueeze(0)
        if layer.cfg.selector == "hist_512":
            s_bits = scores.contiguous().view(torch.int32)
            bins = ((s_bits >> 19) - 1840).clamp(0, 511)
            top_i = torch.argsort(bins, dim=-1, descending=True, stable=True)[:, : layer.k_act]
        else:
            top_i = torch.topk(scores, k=layer.k_act, dim=-1).indices
        mask: Tensor | None = torch.zeros((m_tok, out_r), device=x.device, dtype=torch.float32)
        mask.scatter_(1, top_i, 1.0)
    else:
        mask = None

    g_full = F.linear(x2, _unpack(layer.wg_hi, layer.wg_lo, layer.sc_g, True)).to(torch.float32)
    u_full = F.linear(x2, _unpack(layer.wu_hi, layer.wu_lo, layer.sc_u, True)).to(torch.float32)
    act = F.silu(g_full) * u_full
    if mask is not None:
        act = act * mask

    wd_t = (
        layer.wd_q.reshape(out_r, ng, layer.group_size).to(x2.dtype) * layer.sc_d.to(x2.dtype).unsqueeze(-1)
    ).reshape(out_r, layer.in_pad)[:, :d_in]
    y = act.to(x2.dtype) @ wd_t
    return y.to(dtype=x.dtype).reshape(*orig, d_in)
