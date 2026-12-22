# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded resident ``sm_89`` Triton dyadic frontier selection megakernel (0/0 register spills)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_FRONTIER_KERNEL_SRC",
    "can_use_triton_frontier_v80",
    "frontier_workspace_dims_v80",
]

_TRITON_FRONTIER_MOD_CACHE: dict[tuple[str, bool], Any] = {}

TRITON_FRONTIER_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _is_fin(x):
    return (x == x) & (tl.abs(x) != float("inf"))


@triton.jit
def _logaddexp_safe_f64(a, b):
    any_nan = (a != a) | (b != b)
    hi = tl.maximum(a, b)
    lo = tl.minimum(a, b)
    both_ninf = hi == -float("inf")
    any_pinf = hi == float("inf")
    skip = both_ninf | any_pinf | any_nan
    diff = tl.minimum(tl.where(skip, 0.0, lo) - tl.where(skip, 0.0, hi), 0.0)
    e = tl.exp(diff)
    l1p = tl.where(e < 1.0e-4, e * (1.0 - e * (0.5 - e * (0.3333333333333333 - 0.25 * e))), tl.log(1.0 + e))
    res = tl.where(both_ninf | any_pinf, hi, hi + l1p)
    return tl.where(any_nan, float("nan"), res)


@triton.jit
def _minimax_gap_f64(w_f32):
    d = tl.maximum(w_f32.to(tl.float64), 0.0)
    is_sm = d < 1.0e-3
    d_s = tl.where(is_sm, 1.0, d)
    exp_n = tl.exp(-d_s)
    neg_expm1 = tl.maximum(1.0 - exp_n, 1.0e-300)
    alpha_b = neg_expm1 / d_s
    gap_b = tl.maximum(d_s + tl.log(tl.maximum(alpha_b, 1.0e-300)) - 1.0 + exp_n / alpha_b, 0.0)
    d2 = d * d
    gap_s = d2 * (0.125 - d2 * (1.0 / 576.0))
    return tl.where(is_sm, gap_s, gap_b)


@triton.jit
def _log_1m_exp_neg_f64(gap):
    g = tl.maximum(gap, 0.0)
    is_sm = g < 1.0e-4
    t_sm = g * (1.0 - g * (0.5 - g * (0.16666666666666666 - g * (0.041666666666666664 - g * 0.008333333333333333))))
    val = tl.where(is_sm, t_sm, 1.0 - tl.exp(-g))
    return tl.log(tl.maximum(val, 1.0e-300))


@triton.jit
def _eval_enclosure_one(
    nid, q_w, q_norm, is_zero_q, q_nonfin, gamma_d,
    KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
    bhkv_n_base, D_HEAD: tl.constexpr, TINY_F32: tl.constexpr,
):
    d_ar = tl.arange(0, D_HEAD).to(tl.int64)
    s_o = bhkv_n_base + nid.to(tl.int64)
    v_o = s_o * D_HEAD + d_ar
    kmin = tl.load(KMIN_ptr + v_o).to(tl.float32)
    kmax = tl.load(KMAX_ptr + v_o).to(tl.float32)
    k_bad = (~_is_fin(kmin)) | (~_is_fin(kmax))
    kmin_s, kmax_s = tl.where(k_bad, 0.0, kmin), tl.where(k_bad, 0.0, kmax)
    q_ws = tl.where(q_nonfin, 0.0, q_w)
    k_abs_max = tl.maximum(tl.abs(kmin_s), tl.abs(kmax_s))
    nnz_any = tl.sum(tl.where((q_ws != 0.0) & (k_abs_max != 0.0), 1, 0), axis=0)
    const_eq = tl.sum(tl.where((q_ws == 0.0) | (kmin_s == kmax_s), 0, 1), axis=0) == 0
    err_floor = tl.where(nnz_any > 0, TINY_F32, 0.0)
    # FP64 dot accumulation ensures channel-permutation invariance on equal-priority ties!
    qp_s, qn_s = tl.maximum(q_ws, 0.0), tl.minimum(q_ws, 0.0)
    u_box = tl.sum((qp_s * kmax_s + qn_s * kmin_s).to(tl.float64), axis=0).to(tl.float32)
    l_box = tl.sum((qp_s * kmin_s + qn_s * kmax_s).to(tl.float64), axis=0).to(tl.float32)
    box_err = (gamma_d * tl.sum((tl.abs(q_ws) * k_abs_max).to(tl.float64), axis=0)).to(tl.float32) + err_floor
    kmin_kmax_bad = tl.sum(tl.where(k_bad, 1, 0), axis=0) > 0

    kmean, rad = tl.load(KMEAN_ptr + v_o).to(tl.float32), tl.load(RAD_ptr + s_o).to(tl.float32)
    cst_tree = tl.load(CONST_ptr + s_o) != 0
    km_bad = ~_is_fin(kmean)
    kmean_s = tl.where(km_bad, 0.0, kmean)
    node_bad = q_nonfin | kmin_kmax_bad | (tl.sum(tl.where(km_bad, 1, 0), axis=0) > 0) | (~_is_fin(rad))
    const_on_q = const_eq & (~node_bad)
    bar_x = tl.sum((q_ws * kmean_s).to(tl.float64), axis=0).to(tl.float32)
    bx_err = (gamma_d * tl.sum((tl.abs(q_ws) * tl.abs(kmean_s)).to(tl.float64), axis=0)).to(tl.float32) + err_floor

    const_g = (cst_tree | const_on_q) & (~node_bad)
    rad_s = tl.where(_is_fin(rad), rad, 0.0)
    q_ns = tl.where(_is_fin(q_norm), q_norm, 0.0)
    ball_half = q_ns * rad_s * (1.0 + gamma_d) + bx_err
    exact_zero = (is_zero_q | (nnz_any == 0)) & (~node_bad)
    lo_gen = tl.minimum(tl.maximum(l_box - box_err, bar_x - ball_half), bar_x)
    hi_gen = tl.maximum(tl.minimum(u_box + box_err, bar_x + ball_half), bar_x)
    lo_f = tl.where(exact_zero, bar_x, tl.where(const_g, bar_x - bx_err, lo_gen))
    hi_f = tl.where(exact_zero, bar_x, tl.where(const_g, bar_x + bx_err, hi_gen))
    w_f = tl.where(exact_zero, 0.0, tl.maximum(hi_f - lo_f, 0.0))
    bxe_f = tl.where(exact_zero, 0.0, bx_err)
    nan_f = float("nan")
    lo_out = tl.where(node_bad, nan_f, lo_f)
    hi_out = tl.where(node_bad, nan_f, hi_f)
    w_out = tl.where(node_bad, nan_f, w_f)
    bx_out = tl.where(node_bad, nan_f, bar_x)
    bxe_out = tl.where(node_bad, nan_f, bxe_f)
    return lo_out, hi_out, w_out, bx_out, bxe_out, const_on_q, node_bad


@triton.jit
def _triton_frontier_select_kernel(
    Q_SC_ptr, K_ptr,
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
    NODE_START_ptr, LCHILD_ptr, RCHILD_ptr, LEAF_PAGE_ptr, LVL_OFF_ptr,
    Q_POS_ptr, ROW_LENS_ptr, ROW_LEAVES_ptr,
    PHI_OUT_ptr,
    CN_OUT_ptr, CV_OUT_ptr, CLO_OUT_ptr, CW_OUT_ptr, CBX_OUT_ptr,
    OP_OUT_ptr, OV_OUT_ptr,
    ALARM_OUT_ptr, ALARM_CL_OUT_ptr, ZLOW_OUT_ptr, MAXU_OUT_ptr,
    Q_len, Max_T, H_q, H_kv, G_rep, N_nodes,
    Sink_len, Local_win, Page_sz,
    gamma_d, wake_bits_i64, width_thresh,
    D_HEAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LVL_TOP: tl.constexpr,
    B_OPEN: tl.constexpr,
    BEAM_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    F_CLOSED: tl.constexpr,
    BLOCK_F: tl.constexpr,
    GATE_BY_ALARM: tl.constexpr,
    HAS_WIDTH_THRESH: tl.constexpr,
    TINY_F32: tl.constexpr,
):
    """Resident single-CTA ``O(log T + W + B_open)`` prefix-bounds + dyadic frontier megakernel (0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_q = tl.program_id(1).to(tl.int64)
    q_len64, max_t64 = z64 + Q_len, z64 + Max_T
    h_q64, h_kv64, g_rep64, n_nodes64 = z64 + H_q, z64 + H_kv, z64 + G_rep, z64 + N_nodes
    sink64, loc_win64, page64 = z64 + Sink_len, z64 + Local_win, z64 + Page_sz
    b_idx, hq_idx = pid_bh // h_q64, pid_bh % h_q64
    bhkv_idx = b_idx * h_kv64 + (hq_idx // g_rep64)
    wake_thresh_f64 = (z64 + wake_bits_i64).to(tl.float64, bitcast=True)

    q_pos_raw = tl.load(Q_POS_ptr + b_idx * q_len64 + pid_q).to(tl.int64)
    q_pos_safe = tl.maximum(q_pos_raw, 0)
    row_tlen = tl.load(ROW_LENS_ptr + b_idx).to(tl.int64)
    row_leaves = tl.load(ROW_LEAVES_ptr + b_idx).to(tl.int64)

    rem_len = tl.maximum(q_pos_safe - loc_win64 + 1 - sink64, 0)
    p_hi = tl.minimum(rem_len // page64, row_leaves)
    if hq_idx == 0:
        tl.store(PHI_OUT_ptr + b_idx * q_len64 + pid_q, p_hi)

    d_ar = tl.arange(0, D_HEAD).to(tl.int64)
    q_off = (pid_bh * q_len64 + pid_q) * D_HEAD + d_ar
    q_w = tl.load(Q_SC_ptr + q_off).to(tl.float32)
    q_nonfin = tl.sum(tl.where(~_is_fin(q_w), 1, 0), axis=0) > 0
    q_ws = tl.where(q_nonfin, 0.0, q_w)
    q_as = tl.abs(q_ws)
    q_sc_max = tl.max(q_as, axis=0)
    is_zero_q = (q_sc_max == 0.0) & (~q_nonfin)
    q_sc_s = tl.where(is_zero_q | q_nonfin, 1.0, q_sc_max)
    q_u = tl.where(is_zero_q | q_nonfin, 0.0, q_ws / q_sc_s)
    q_norm_raw = tl.where(is_zero_q, 0.0, q_sc_max * tl.sqrt(tl.maximum(tl.sum(q_u * q_u, axis=0), 1.0)))
    q_norm_u = (q_norm_raw.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True)
    q_norm = tl.where(q_nonfin, float("nan"), tl.where((~is_zero_q) & (q_sc_max < TINY_F32), q_norm_u, q_norm_raw))

    # 1. Inline exact prefix bounds (lse_ex_low, rem_ex_max_hi) in FP64 with full non-finite tracking
    kv_base = bhkv_idx * max_t64 * D_HEAD
    k_ar = tl.arange(0, BLOCK_K).to(tl.int64)
    ninf64, nan64 = tl.full((), -float("inf"), dtype=tl.float64), tl.full((), float("nan"), dtype=tl.float64)
    lse_ex_low = ninf64
    rem_max_hi = ninf64
    ex_nonfin = False
    rem_nonfin_acc = False

    sink_lim = tl.minimum(Sink_len, Max_T)
    if sink_lim > 0:
        has_s = False
        mx_s = tl.full((), 0.0, dtype=tl.float64)
        sm_s = tl.full((), 0.0, dtype=tl.float64)
        for k0 in range(0, sink_lim, BLOCK_K):
            kp = k0 + k_ar
            m_k = (kp < sink_lim) & (kp < row_tlen) & (kp <= q_pos_safe)
            k_safe = tl.where(m_k, kp, 0)
            k_ptrs = K_ptr + kv_base + k_safe[:, None] * D_HEAD + d_ar[None, :]
            k_t = tl.load(k_ptrs, mask=m_k[:, None], other=0.0).to(tl.float32)
            k_bad = tl.sum(tl.where(~_is_fin(k_t), 1, 0), axis=1) > 0
            k_ts = tl.where(_is_fin(k_t), k_t, 0.0)
            sc = tl.sum(q_ws[None, :] * k_ts, axis=1).to(tl.float64)
            err = (gamma_d * tl.sum(q_as[None, :] * tl.abs(k_ts), axis=1)).to(tl.float64)
            bad_k = m_k & (k_bad | q_nonfin | (~_is_fin(sc)) | (~_is_fin(err)))
            ex_nonfin = ex_nonfin | (tl.sum(tl.where(bad_k, 1, 0), axis=0) > 0)
            ok_k = m_k & (~bad_k)
            sc_l = tl.where(ok_k, sc - err, ninf64)
            b_has = tl.sum(tl.where(ok_k, 1, 0), axis=0) > 0
            b_mx = tl.where(b_has, tl.max(sc_l, axis=0), 0.0)
            n_mx = tl.where(has_s & b_has, tl.maximum(mx_s, b_mx), tl.where(b_has, b_mx, mx_s))
            sm_s = tl.where(has_s, sm_s * tl.exp(tl.minimum(mx_s - n_mx, 0.0)), 0.0)
            sm_s = sm_s + tl.sum(tl.where(ok_k, tl.exp(tl.minimum(tl.where(ok_k, sc_l - n_mx, 0.0), 0.0)), 0.0), axis=0)
            mx_s = n_mx
            has_s = has_s | b_has
        lse_s = tl.where(has_s, mx_s + tl.log(tl.maximum(sm_s, 1.0e-300)), ninf64)
        lse_ex_low = _logaddexp_safe_f64(lse_ex_low, lse_s)

    loc_span = tl.minimum(Max_T, Local_win + Page_sz)
    if loc_span > 0:
        row_sink_lim = tl.minimum(row_tlen, z64 + sink_lim)
        win_start = tl.where(p_hi > 0, sink64 + p_hi * page64, row_sink_lim)
        loc_start = tl.maximum(q_pos_safe - loc_win64 + 1, sink64)
        has_r = False
        mx_r = tl.full((), 0.0, dtype=tl.float64)
        sm_r = tl.full((), 0.0, dtype=tl.float64)
        for k0 in range(0, loc_span, BLOCK_K):
            kp = win_start + k0 + k_ar
            m_k = ((k0 + k_ar) < loc_span) & (kp < row_tlen) & (kp <= q_pos_safe)
            k_safe = tl.where(m_k, kp, 0)
            k_ptrs = K_ptr + kv_base + k_safe[:, None] * D_HEAD + d_ar[None, :]
            k_t = tl.load(k_ptrs, mask=m_k[:, None], other=0.0).to(tl.float32)
            k_bad = tl.sum(tl.where(~_is_fin(k_t), 1, 0), axis=1) > 0
            k_ts = tl.where(_is_fin(k_t), k_t, 0.0)
            sc = tl.sum(q_ws[None, :] * k_ts, axis=1).to(tl.float64)
            err = (gamma_d * tl.sum(q_as[None, :] * tl.abs(k_ts), axis=1)).to(tl.float64)
            bad_k = m_k & (k_bad | q_nonfin | (~_is_fin(sc)) | (~_is_fin(err)))
            ex_nonfin = ex_nonfin | (tl.sum(tl.where(bad_k, 1, 0), axis=0) > 0)
            ok_k = m_k & (~bad_k)
            sc_l = tl.where(ok_k, sc - err, ninf64)
            b_has = tl.sum(tl.where(ok_k, 1, 0), axis=0) > 0
            b_mx = tl.where(b_has, tl.max(sc_l, axis=0), 0.0)
            n_mx = tl.where(has_r & b_has, tl.maximum(mx_r, b_mx), tl.where(b_has, b_mx, mx_r))
            sm_r = tl.where(has_r, sm_r * tl.exp(tl.minimum(mx_r - n_mx, 0.0)), 0.0)
            sm_r = sm_r + tl.sum(tl.where(ok_k, tl.exp(tl.minimum(tl.where(ok_k, sc_l - n_mx, 0.0), 0.0)), 0.0), axis=0)
            mx_r = n_mx
            has_r = has_r | b_has
            is_rem = m_k & (kp >= sink64) & (kp < loc_start)
            rem_bad_k = is_rem & bad_k
            rem_nonfin_acc = rem_nonfin_acc | (tl.sum(tl.where(rem_bad_k, 1, 0), axis=0) > 0)
            ok_rem = is_rem & (~bad_k)
            has_rr = tl.sum(tl.where(ok_rem, 1, 0), axis=0) > 0
            rm_b = tl.where(has_rr, tl.max(tl.where(ok_rem, sc + err, ninf64), axis=0), ninf64)
            rem_max_hi = tl.maximum(rem_max_hi, rm_b)
        lse_r = tl.where(has_r, mx_r + tl.log(tl.maximum(sm_r, 1.0e-300)), ninf64)
        lse_ex_low = _logaddexp_safe_f64(lse_ex_low, lse_r)
    lse_ex_low = tl.where(ex_nonfin, nan64, lse_ex_low)
    rem_max_hi = tl.where(rem_nonfin_acc, nan64, rem_max_hi)

    # 2. Inline binary dyadic cover + initial enclosures + Jensen wake alarm
    bhkv_n_base, l_ar = bhkv_idx * n_nodes64, tl.arange(0, 16)
    init_n = tl.zeros((16,), dtype=tl.int32)
    init_v, init_cst = tl.zeros((16,), dtype=tl.int32), tl.zeros((16,), dtype=tl.int32)
    init_lo, init_hi = tl.zeros((16,), dtype=tl.float32), tl.zeros((16,), dtype=tl.float32)
    init_w, init_bx = tl.zeros((16,), dtype=tl.float32), tl.zeros((16,), dtype=tl.float32)

    r_cur, has_c0, nonfin_c0 = p_hi.to(tl.int32), False, False
    mx_j, sm_j, max_init_u = tl.full((), 0.0, dtype=tl.float64), tl.full((), 0.0, dtype=tl.float64), ninf64
    max_w0 = tl.full((), 0.0, dtype=tl.float32)

    for lvl in range(0, LVL_TOP):
        emit = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        if emit:
            off_l = tl.load(LVL_OFF_ptr + lvl).to(tl.int32)
            nid = off_l + r_dec
            lo_i, hi_i, w_i, bx_i, bxe_i, cst_i, bad_i = _eval_enclosure_one(
                nid, q_w, q_norm, is_zero_q, q_nonfin, gamma_d,
                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
                bhkv_n_base, D_HEAD, TINY_F32,
            )
            fin_ok = (~bad_i) & _is_fin(lo_i) & _is_fin(hi_i) & _is_fin(bx_i)
            nonfin_c0 = nonfin_c0 | (~fin_ok)
            cnt_i = tl.load(CNT_ptr + bhkv_n_base + nid.to(tl.int64)).to(tl.float64)
            jt = tl.where(fin_ok, tl.log(tl.maximum(cnt_i, 1.0)) + bx_i.to(tl.float64) - bxe_i.to(tl.float64), 0.0)
            n_mx_j = tl.where(has_c0, tl.maximum(mx_j, jt), jt)
            sm_j = (
                tl.where(has_c0, sm_j * tl.exp(tl.minimum(mx_j - n_mx_j, 0.0)), 0.0)
                + tl.exp(tl.minimum(jt - n_mx_j, 0.0))
            )
            mx_j = n_mx_j
            has_c0 = True
            hi_64 = hi_i.to(tl.float64)
            max_init_u = tl.where((hi_64 != hi_64) | (max_init_u != max_init_u), nan64, tl.maximum(max_init_u, hi_64))
            max_w0 = tl.maximum(max_w0, tl.where(fin_ok, w_i, 0.0))
            slot_m = l_ar == lvl
            init_n = tl.where(slot_m, nid, init_n)
            init_v = tl.where(slot_m, 1, init_v)
            init_lo = tl.where(slot_m, lo_i, init_lo)
            init_hi = tl.where(slot_m, hi_i, init_hi)
            init_w = tl.where(slot_m, w_i, init_w)
            init_bx = tl.where(slot_m, bx_i, init_bx)
            init_cst = tl.where(slot_m, tl.where(cst_i, 1, 0), init_cst)
        r_cur = tl.where(emit, r_dec, r_cur) >> 1

    lse_cl_low = tl.where(nonfin_c0, nan64, tl.where(has_c0, mx_j + tl.log(tl.maximum(sm_j, 1.0e-300)), ninf64))
    z_low_log = _logaddexp_safe_f64(lse_ex_low, lse_cl_low)
    alarm_closed = (has_c0 & (max_init_u >= wake_thresh_f64 + z_low_log)) | nonfin_c0
    has_rem_ex = (rem_max_hi != -float("inf")) | rem_nonfin_acc
    rem_nonfin = has_rem_ex & (rem_nonfin_acc | (~((rem_max_hi == rem_max_hi) & (tl.abs(rem_max_hi) != float("inf")))))
    z_nonfin = (has_c0 | has_rem_ex | ex_nonfin) & (~((z_low_log == z_low_log) & (tl.abs(z_low_log) != float("inf"))))
    alarm_mask = alarm_closed | rem_nonfin | z_nonfin | (has_rem_ex & (rem_max_hi >= wake_thresh_f64 + z_low_log))

    sc_out_o = pid_bh * q_len64 + pid_q
    refine_q = True
    if GATE_BY_ALARM:
        need_w = False
        if HAS_WIDTH_THRESH:
            need_w = max_w0 > width_thresh
        refine_q = alarm_closed | need_w

    cl_base = sc_out_o * F_CLOSED
    cl_cnt = 0
    op_base = sc_out_o * B_OPEN
    n_opened = 0
    desc_nonfin = False

    if (B_OPEN == 0) | (~refine_q):
        for lvl in range(0, LVL_TOP):
            m_l = l_ar == lvl
            v_l = tl.sum(tl.where(m_l, init_v, 0), axis=0) != 0
            if v_l:
                nid_l = tl.sum(tl.where(m_l, init_n, 0), axis=0)
                lo_l = tl.sum(tl.where(m_l, init_lo, 0.0), axis=0)
                w_l = tl.sum(tl.where(m_l, init_w, 0.0), axis=0)
                bx_l = tl.sum(tl.where(m_l, init_bx, 0.0), axis=0)
                cst_l = tl.sum(tl.where(m_l, init_cst, 0), axis=0) != 0
                tl.store(CN_OUT_ptr + cl_base + cl_cnt, nid_l.to(tl.int64))
                tl.store(CLO_OUT_ptr + cl_base + cl_cnt, tl.where(cst_l, bx_l, lo_l))
                tl.store(CW_OUT_ptr + cl_base + cl_cnt, tl.where(cst_l, 0.0, w_l))
                tl.store(CBX_OUT_ptr + cl_base + cl_cnt, bx_l)
                cl_cnt += 1
    else:
        c_ar, n_cand, big_i32 = tl.arange(0, BLOCK_C), 0, 1073741824
        cand_n, cand_cst = tl.zeros((BLOCK_C,), dtype=tl.int32), tl.zeros((BLOCK_C,), dtype=tl.int32)
        cand_lo, cand_hi = tl.zeros((BLOCK_C,), dtype=tl.float32), tl.zeros((BLOCK_C,), dtype=tl.float32)
        cand_w, cand_bx = tl.zeros((BLOCK_C,), dtype=tl.float32), tl.zeros((BLOCK_C,), dtype=tl.float32)

        for lvl in range(LVL_TOP - 1, -1, -1):
            m_l = l_ar == lvl
            v_l = tl.sum(tl.where(m_l, init_v, 0), axis=0) != 0
            if v_l:
                slot_c = c_ar == n_cand
                cand_n = tl.where(slot_c, tl.sum(tl.where(m_l, init_n, 0), axis=0), cand_n)
                cand_lo = tl.where(slot_c, tl.sum(tl.where(m_l, init_lo, 0.0), axis=0), cand_lo)
                cand_hi = tl.where(slot_c, tl.sum(tl.where(m_l, init_hi, 0.0), axis=0), cand_hi)
                cand_w = tl.where(slot_c, tl.sum(tl.where(m_l, init_w, 0.0), axis=0), cand_w)
                cand_bx = tl.where(slot_c, tl.sum(tl.where(m_l, init_bx, 0.0), axis=0), cand_bx)
                cand_cst = tl.where(slot_c, tl.sum(tl.where(m_l, init_cst, 0), axis=0), cand_cst)
                n_cand += 1

            if n_cand > 0:
                is_lvl0 = lvl == 0
                k_lim = tl.where(is_lvl0, B_OPEN, BEAM_W + ((B_OPEN - 1) >> lvl))
                k_sel = tl.minimum(k_lim, n_cand)
                elig = c_ar < n_cand
                sel_mask = tl.zeros((BLOCK_C,), dtype=tl.int1)

                if k_sel >= n_cand:
                    sel_mask = elig
                else:
                    cand_st = tl.load(NODE_START_ptr + cand_n.to(tl.int64), mask=elig, other=big_i32).to(tl.int32)
                    hi64 = cand_hi.to(tl.float64)
                    hi_fin = (hi64 == hi64) & (tl.abs(hi64) != float("inf"))
                    sr_base = tl.where(hi_fin, hi64, -1.0e300)
                    k_retr = (k_sel + 1) // 2
                    k_sm = k_sel - k_retr
                    for _ in range(0, k_retr):
                        rem_e = elig & (~sel_mask)
                        sc_r = tl.where(rem_e, sr_base, ninf64)
                        mx_p = tl.max(sc_r, axis=0)
                        is_t = rem_e & (sc_r == mx_p)
                        mn_st = tl.min(tl.where(is_t, cand_st, big_i32), axis=0)
                        w_idx = tl.min(tl.where(is_t & (cand_st == mn_st), c_ar, BLOCK_C), axis=0)
                        sel_mask = sel_mask | (c_ar == w_idx)
                    if k_sm > 0:
                        c_ptrs = CNT_ptr + bhkv_n_base + cand_n.to(tl.int64)
                        cnt_c = tl.load(c_ptrs, mask=elig, other=1.0).to(tl.float64)
                        pri_sm = tl.log(tl.maximum(cnt_c, 1.0)) + hi64 + _log_1m_exp_neg_f64(_minimax_gap_f64(cand_w))
                        ss_base = tl.where(_is_fin(pri_sm), pri_sm, -1.0e300)
                        for _ in range(0, k_sm):
                            rem_e = elig & (~sel_mask)
                            sc_s = tl.where(rem_e, ss_base, ninf64)
                            mx_p = tl.max(sc_s, axis=0)
                            is_t = rem_e & (sc_s == mx_p)
                            mn_st = tl.min(tl.where(is_t, cand_st, big_i32), axis=0)
                            w_idx = tl.min(tl.where(is_t & (cand_st == mn_st), c_ar, BLOCK_C), axis=0)
                            sel_mask = sel_mask | (c_ar == w_idx)

                for j in range(0, n_cand):
                    jm = c_ar == j
                    if tl.sum(tl.where(jm & sel_mask, 1, 0), axis=0) == 0:
                        nid_j = tl.sum(tl.where(jm, cand_n, 0), axis=0)
                        lo_j = tl.sum(tl.where(jm, cand_lo, 0.0), axis=0)
                        w_j = tl.sum(tl.where(jm, cand_w, 0.0), axis=0)
                        bx_j = tl.sum(tl.where(jm, cand_bx, 0.0), axis=0)
                        cst_j = tl.sum(tl.where(jm, cand_cst, 0), axis=0) != 0
                        tl.store(CN_OUT_ptr + cl_base + cl_cnt, nid_j.to(tl.int64))
                        tl.store(CLO_OUT_ptr + cl_base + cl_cnt, tl.where(cst_j, bx_j, lo_j))
                        tl.store(CW_OUT_ptr + cl_base + cl_cnt, tl.where(cst_j, 0.0, w_j))
                        tl.store(CBX_OUT_ptr + cl_base + cl_cnt, bx_j)
                        cl_cnt += 1

                if is_lvl0:
                    lp_vec = tl.load(LEAF_PAGE_ptr + cand_n.to(tl.int64), mask=sel_mask, other=big_i32).to(tl.int32)
                    rem_o = sel_mask
                    for _ in range(0, k_sel):
                        mn_p = tl.min(tl.where(rem_o, lp_vec, big_i32), axis=0)
                        w_idx = tl.min(tl.where(rem_o & (lp_vec == mn_p), c_ar, BLOCK_C), axis=0)
                        tl.store(OP_OUT_ptr + op_base + n_opened, mn_p.to(tl.int64))
                        tl.store(OV_OUT_ptr + op_base + n_opened, tl.full((), 1, dtype=tl.int8))
                        rem_o = rem_o & (c_ar != w_idx)
                        n_opened += 1
                    n_cand = 0
                else:
                    par_ids = tl.where(sel_mask, cand_n, -1)
                    n_next = 0
                    for j in range(0, n_cand):
                        pid_j = tl.sum(tl.where(c_ar == j, par_ids, 0), axis=0)
                        if pid_j >= 0:
                            lc = tl.load(LCHILD_ptr + pid_j.to(tl.int64)).to(tl.int32)
                            rc = tl.load(RCHILD_ptr + pid_j.to(tl.int64)).to(tl.int32)
                            lo_l, hi_l, w_l, bx_l, _, cst_l, bad_l = _eval_enclosure_one(
                                lc, q_w, q_norm, is_zero_q, q_nonfin, gamma_d,
                                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
                                bhkv_n_base, D_HEAD, TINY_F32,
                            )
                            desc_nonfin = desc_nonfin | bad_l
                            s0 = c_ar == n_next
                            cand_n = tl.where(s0, lc, cand_n)
                            cand_lo = tl.where(s0, lo_l, cand_lo)
                            cand_hi = tl.where(s0, hi_l, cand_hi)
                            cand_w = tl.where(s0, w_l, cand_w)
                            cand_bx = tl.where(s0, bx_l, cand_bx)
                            cand_cst = tl.where(s0, tl.where(cst_l, 1, 0), cand_cst)
                            n_next += 1
                            lo_r, hi_r, w_r, bx_r, _, cst_r, bad_r = _eval_enclosure_one(
                                rc, q_w, q_norm, is_zero_q, q_nonfin, gamma_d,
                                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
                                bhkv_n_base, D_HEAD, TINY_F32,
                            )
                            desc_nonfin = desc_nonfin | bad_r
                            s1 = c_ar == n_next
                            cand_n = tl.where(s1, rc, cand_n)
                            cand_lo = tl.where(s1, lo_r, cand_lo)
                            cand_hi = tl.where(s1, hi_r, cand_hi)
                            cand_w = tl.where(s1, w_r, cand_w)
                            cand_bx = tl.where(s1, bx_r, cand_bx)
                            cand_cst = tl.where(s1, tl.where(cst_r, 1, 0), cand_cst)
                            n_next += 1
                    n_cand = n_next

    alarm_closed = alarm_closed | desc_nonfin
    alarm_mask = alarm_mask | desc_nonfin
    tl.store(ALARM_OUT_ptr + sc_out_o, tl.where(alarm_mask, 1, 0).to(tl.int8))
    tl.store(ALARM_CL_OUT_ptr + sc_out_o, tl.where(alarm_closed, 1, 0).to(tl.int8))
    tl.store(ZLOW_OUT_ptr + sc_out_o, z_low_log)
    tl.store(MAXU_OUT_ptr + sc_out_o, max_init_u)

    for k in range(n_opened, B_OPEN):
        tl.store(OP_OUT_ptr + op_base + k, tl.full((), 0, dtype=tl.int64))
        tl.store(OV_OUT_ptr + op_base + k, tl.full((), 0, dtype=tl.int8))

    # 3. CTA barrier before cross-warp vector reload & canonical node_start sort!
    tl.debug_barrier()
    f_ar = tl.arange(0, BLOCK_F)
    f_act = f_ar < cl_cnt
    big_f = 1073741824
    cn_v = tl.load(CN_OUT_ptr + cl_base + f_ar.to(tl.int64), mask=f_act, other=0).to(tl.int32)
    clo_v = tl.load(CLO_OUT_ptr + cl_base + f_ar.to(tl.int64), mask=f_act, other=0.0).to(tl.float32)
    cw_v = tl.load(CW_OUT_ptr + cl_base + f_ar.to(tl.int64), mask=f_act, other=0.0).to(tl.float32)
    cbx_v = tl.load(CBX_OUT_ptr + cl_base + f_ar.to(tl.int64), mask=f_act, other=0.0).to(tl.float32)
    cst_v = tl.load(NODE_START_ptr + cn_v.to(tl.int64), mask=f_act, other=big_f).to(tl.int32)
    tl.debug_barrier()

    rem_f = f_act
    for out_i in range(0, cl_cnt):
        mn_s = tl.min(tl.where(rem_f, cst_v, big_f), axis=0)
        w_f = tl.min(tl.where(rem_f & (cst_v == mn_s), f_ar, BLOCK_F), axis=0)
        wm = f_ar == w_f
        tl.store(CN_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cn_v, 0), axis=0).to(tl.int64))
        tl.store(CV_OUT_ptr + cl_base + out_i, tl.full((), 1, dtype=tl.int8))
        tl.store(CLO_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, clo_v, 0.0), axis=0))
        tl.store(CW_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cw_v, 0.0), axis=0))
        tl.store(CBX_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cbx_v, 0.0), axis=0))
        rem_f = rem_f & (~wm)

    for out_i in range(cl_cnt, F_CLOSED):
        tl.store(CN_OUT_ptr + cl_base + out_i, tl.full((), 0, dtype=tl.int64))
        tl.store(CV_OUT_ptr + cl_base + out_i, tl.full((), 0, dtype=tl.int8))
        tl.store(CLO_OUT_ptr + cl_base + out_i, tl.full((), 0.0, dtype=tl.float32))
        tl.store(CW_OUT_ptr + cl_base + out_i, tl.full((), 0.0, dtype=tl.float32))
        tl.store(CBX_OUT_ptr + cl_base + out_i, tl.full((), 0.0, dtype=tl.float32))
'''


def _next_pow2(n: int) -> int:
    v = 1
    while v < max(1, int(n)):
        v <<= 1
    return v


def frontier_workspace_dims_v80(lvl_top: int, b_open: int, beam_width: int) -> tuple[int, int, int]:
    """Exact tight ``(block_c, f_closed, block_f)`` guaranteeing 0 valid-closed truncation."""
    lt = max(1, int(lvl_top))
    b_op = max(0, int(b_open))
    bm = max(1, int(beam_width))
    if b_op == 0:
        return 16, lt, _next_pow2(max(16, lt))
    max_cand, sum_closed, carry = 1, 0, 0
    for lvl in range(lt - 1, 0, -1):
        c_cnt = 1 + carry
        max_cand = max(max_cand, c_cnt)
        k_sp = min(bm + ((b_op - 1) >> lvl), c_cnt)
        sum_closed += max(0, c_cnt - k_sp)
        carry = 2 * k_sp
    c_leaf = 1 + carry
    max_cand = max(max_cand, c_leaf)
    f_closed = max(lt, sum_closed + max(0, c_leaf - b_op))
    return _next_pow2(max(16, max_cand)), f_closed, _next_pow2(max(16, f_closed))


def can_use_triton_frontier_v80(
    q_sc: Tensor, *, acc_dtype: torch.dtype, num_levels: int, b_open: int, beam_width: int
) -> bool:
    """Return True iff the resident Triton dyadic frontier megakernel is admissible."""
    if _is_fake_mode_active() or acc_dtype != torch.float32 or int(q_sc.size(-1)) not in (64, 128):
        return False
    if int(num_levels) < 1 or int(num_levels) > 16:
        return False
    block_c, _, block_f = frontier_workspace_dims_v80(num_levels, b_open, beam_width)
    if block_c > 128 or block_f > 64 or int(b_open) > 64:
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = q_sc.is_cuda and (q_sc.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


def _load_triton_frontier_module_v80() -> Any | None:
    """Materialize content-hashed ``TRITON_FRONTIER_KERNEL_SRC`` on disk so Triton can inspect source."""
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    try:
        import triton
    except Exception:
        return None
    tl_sum = getattr(getattr(getattr(triton, "language", None), "standard", None), "sum", None)
    if tl_sum is not None and (type(tl_sum).__name__ == "InterpretedFunction") != interpret:
        return None
    rt_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    if rt_knobs is not None:
        rt_knobs.interpret = interpret
    key = hashlib.sha256(TRITON_FRONTIER_KERNEL_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_FRONTIER_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_frontier_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_FRONTIER_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_triton_frontier_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_FRONTIER_MOD_CACHE[(key, interpret)] = mod
    return mod
