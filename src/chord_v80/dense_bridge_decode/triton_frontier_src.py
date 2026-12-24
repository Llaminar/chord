# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Zero-FP64 Triton dyadic frontier megakernel (K1, #2040/#2043 spec, 0 .f64, 0 st.shared)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_frontier_helpers_src import TRITON_FRONTIER_HELPERS_SRC
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_FRONTIER_KERNEL_SRC",
    "can_use_triton_frontier_v80",
    "frontier_workspace_dims_v80",
    "tau_wake_to_thresh_lo_f32_v80",
]

_TRITON_FRONTIER_MOD_CACHE: dict[tuple[str, bool], Any] = {}


def _next_pow2_int(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def frontier_workspace_dims_v80(lvl_top: int, b_open: int, beam_width: int) -> tuple[int, int, int]:
    """Compute exact worst-case static capacities ``(block_c, f_closed, block_f)`` over all ``b_h in [0..b_open]``."""
    lt = max(1, int(lvl_top))
    b_op = max(0, int(b_open))
    bm = max(1, int(beam_width))
    if b_op == 0:
        return 16, lt, max(16, _next_pow2_int(lt))
    max_cand = 1
    max_closed = lt
    for bh in range(1, b_op + 1):
        carry = 0
        cl_h = 0
        for lvl in range(lt - 1, -1, -1):
            cand_in = carry + 1
            max_cand = max(max_cand, cand_in)
            k_base = bh if lvl == 0 else (bm + ((bh - 1) >> lvl))
            k_lim = k_base + (1 if (lvl >= 1 and k_base >= 2) else 0)
            k_sel = min(k_lim, cand_in)
            cl_h += cand_in - k_sel
            carry = 2 * k_sel
        max_closed = max(max_closed, cl_h)
    block_c = max(16, _next_pow2_int(max_cand))
    block_f = max(16, _next_pow2_int(max_closed))
    return block_c, max_closed, block_f


def _step_f32_down_ulp(val: float) -> float:
    """Step a finite IEEE-754 binary32 value strictly downward by 1 binary32 ULP (toward -inf)."""
    u32 = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    if u32 == 0x00000000 or u32 == 0x80000000:
        u32_dn = 0x80000001  # -2^-149
    elif (u32 & 0x80000000) == 0:
        u32_dn = u32 - 1
    else:
        u32_dn = u32 + 1
    return float(struct.unpack(">f", struct.pack(">I", u32_dn))[0])


def tau_wake_to_thresh_lo_f32_v80(tau_wake: float) -> float:
    """Certified strictly downward FP32 lower bound on ``ln(tau_wake / 8.0)`` (#2040 §2.5).

    Drops the unsound ``max(tau, 1e-12)`` upward clamp; rejects non-finite or out-of-(0, 1] values.
    For positive sub-FP32 ``tau_wake < 2^-126``, returns ``-inf`` (conservative always-wake).
    """
    if not isinstance(tau_wake, (int, float)) or isinstance(tau_wake, bool):
        raise ValueError("tau_wake must be a finite real float in (0, 1].")
    t = float(tau_wake)
    if not math.isfinite(t) or t <= 0.0 or t > 1.0:
        raise ValueError(f"tau_wake must be finite and in (0, 1], got {tau_wake!r}.")
    bits64 = struct.unpack(">Q", struct.pack(">d", t))[0]
    exp64 = (bits64 >> 52) & 0x7FF
    frac64 = bits64 & ((1 << 52) - 1)
    if exp64 < 897:
        return float("-inf")
    k = exp64 - 1023
    b_bits = (127 << 23) | (frac64 >> 29)
    b_f32 = float(struct.unpack(">f", struct.pack(">I", b_bits))[0])
    exact_ln = math.log(b_f32) + float(k - 3) * math.log(2.0)
    f32_val = float(struct.unpack(">f", struct.pack(">f", exact_ln))[0])
    if f32_val > exact_ln:
        f32_val = _step_f32_down_ulp(f32_val)
    # 1 extra binary32 ULP downward covers any 1-ULP binary64 math.log rounding on exact_ln.
    return _step_f32_down_ulp(f32_val)


def can_use_triton_frontier_v80(
    q_sc: Tensor,
    *,
    acc_dtype: torch.dtype,
    num_levels: int,
    b_open: int,
    beam_width: int,
) -> bool:
    """Return True iff the resident zero-FP64 Triton frontier megakernel is admissible."""
    if _is_fake_mode_active():
        return False
    if acc_dtype != torch.float32:
        return False
    d_h = int(q_sc.size(-1))
    if d_h <= 0 or (d_h & (d_h - 1)) != 0 or d_h > 256:
        return False
    if int(num_levels) < 1 or int(num_levels) > 16:
        return False
    block_c, _, block_f = frontier_workspace_dims_v80(num_levels, b_open, beam_width)
    if block_c > 128 or block_f > 128:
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


TRITON_FRONTIER_KERNEL_SRC: str = TRITON_FRONTIER_HELPERS_SRC + '''

@triton.jit
def _triton_frontier_select_kernel(
    Q_SC_ptr, K_ptr,
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr,
    NODE_START_ptr, LCHILD_ptr, RCHILD_ptr, LEAF_PAGE_ptr, LVL_OFF_ptr,
    SLOW_MASK_ptr, SLOW_ACT_ptr,
    Q_POS_ptr, ROW_LENS_ptr, ROW_LEAVES_ptr, HEAD_BOPEN_ptr,
    PHI_OUT_ptr,
    CN_OUT_ptr, CV_OUT_ptr, CLO_OUT_ptr, CW_OUT_ptr, CBX_OUT_ptr,
    OP_OUT_ptr, OV_OUT_ptr,
    ALARM_OUT_ptr, ALARM_CL_OUT_ptr, ZLOW_OUT_ptr, MAXU_OUT_ptr,
    Q_len, Max_T, H_q, H_kv, G_rep, N_nodes,
    Sink_len, Local_win, Page_sz,
    gamma_d_safe, wake_thresh_lo, width_thresh,
    D_HEAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LVL_TOP: tl.constexpr,
    B_OPEN: tl.constexpr,
    BEAM_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    F_CLOSED: tl.constexpr,
    BLOCK_F: tl.constexpr,
    COMPUTE_ALARM: tl.constexpr,
    GATE_BY_ALARM: tl.constexpr,
    HAS_WIDTH_THRESH: tl.constexpr,
):
    """K1: 1-warp Zero-FP64 resident dyadic frontier megakernel (0 .f64, 0 st.shared, 0/0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    f32_u = tl.full((), 5.960464477539063e-08, dtype=tl.float32)
    two_u = tl.full((), 2.0, dtype=tl.float32) * f32_u
    tiny_f32 = tl.full((), 1.1754943508222875e-38, dtype=tl.float32)
    ninf32 = tl.full((), -float("inf"), dtype=tl.float32)
    nan32 = tl.full((), float("nan"), dtype=tl.float32)

    pid_bh = tl.program_id(0).to(tl.int64)
    pid_q = tl.program_id(1).to(tl.int64)
    q_len64, max_t64 = z64 + Q_len, z64 + Max_T
    h_q64, h_kv64, g_rep64, n_nodes64 = z64 + H_q, z64 + H_kv, z64 + G_rep, z64 + N_nodes
    sink64, loc_win64, page64 = z64 + Sink_len, z64 + Local_win, z64 + Page_sz
    b_idx, hq_idx = pid_bh // h_q64, pid_bh % h_q64
    bhkv_idx = b_idx * h_kv64 + (hq_idx // g_rep64)

    q_pos_raw = tl.load(Q_POS_ptr + b_idx * q_len64 + pid_q).to(tl.int64)
    q_pos_safe = tl.maximum(q_pos_raw, z64)
    row_tlen = tl.minimum(tl.maximum(tl.load(ROW_LENS_ptr + b_idx).to(tl.int64), z64), max_t64)
    max_lv_cap = tl.maximum(max_t64 - sink64, z64) // page64
    row_leaves = tl.minimum(tl.maximum(tl.load(ROW_LEAVES_ptr + b_idx).to(tl.int64), z64), max_lv_cap)

    rem_len = tl.where(q_pos_raw >= 0, tl.maximum(q_pos_safe - loc_win64 + 1 - sink64, z64), z64)
    p_hi = tl.minimum(rem_len // page64, row_leaves)
    if hq_idx == 0:
        tl.store(PHI_OUT_ptr + b_idx * q_len64 + pid_q, p_hi)

    d_ar = tl.arange(0, D_HEAD).to(tl.int64)
    q_off = (pid_bh * q_len64 + pid_q) * D_HEAD + d_ar
    q_w = tl.load(Q_SC_ptr + q_off).to(tl.float32)
    q_nonfin = tl.sum(tl.where(~_is_fin(q_w), 1, 0), axis=0) > 0
    q_ws = tl.where(q_nonfin, zero, q_w)
    q_sc_max = tl.max(tl.abs(q_ws), axis=0)
    is_zero_q = (q_sc_max == zero) & (~q_nonfin)
    q_sc_s = tl.where(is_zero_q | q_nonfin, one, q_sc_max)
    q_u = tl.where(is_zero_q | q_nonfin, zero, q_ws / q_sc_s)
    q_u_norm = tl.sqrt(tl.maximum(tl.sum(q_u * q_u, axis=0), one))
    f32_max_safe = tl.full((), 3.4028232e38, dtype=tl.float32)
    q_norm_scale = q_u_norm * (one + gamma_d_safe)
    q_norm_fits = (~q_nonfin) & (q_sc_max <= (f32_max_safe / q_norm_scale))
    q_sc_fit = tl.where(q_norm_fits, q_sc_max, zero)
    q_norm_raw = tl.where(is_zero_q, zero, (q_sc_fit * q_u_norm) * (one + gamma_d_safe))
    q_norm = tl.where(
        q_nonfin, nan32,
        tl.where(q_norm_fits, _next_up_pos_f32(q_norm_raw), tl.full((), float("inf"), dtype=tl.float32)),
    )

    has_z, m_z, s_z = False, zero, zero
    rem_max_hi = ninf32
    ex_nonfin = False
    rem_nonfin_acc = False

    if COMPUTE_ALARM:
        kv_base = bhkv_idx * max_t64 * D_HEAD
        d_ok = d_ar >= 0
        d_no = tl.zeros((D_HEAD,), dtype=tl.int1)
        q_abs = tl.abs(q_ws)
        tiny_q = tl.where(~is_zero_q, tiny_f32, zero)
        sink_lim = tl.minimum(Sink_len, Max_T)
        if sink_lim > 0:
            s_end = tl.minimum(z64 + sink_lim, tl.minimum(row_tlen, q_pos_safe + 1))
            k0 = z64
            while k0 < s_end:
                kp0, kp1, kp2, kp3 = k0, k0 + 1, k0 + 2, k0 + 3
                v0, v1, v2, v3 = kp0 < s_end, kp1 < s_end, kp2 < s_end, kp3 < s_end
                p0 = K_ptr + kv_base + tl.where(v0, kp0, z64) * D_HEAD + d_ar
                p1 = K_ptr + kv_base + tl.where(v1, kp1, z64) * D_HEAD + d_ar
                p2 = K_ptr + kv_base + tl.where(v2, kp2, z64) * D_HEAD + d_ar
                p3 = K_ptr + kv_base + tl.where(v3, kp3, z64) * D_HEAD + d_ar
                kt0 = tl.load(p0, mask=tl.where(v0, d_ok, d_no), other=0.0).to(tl.float32)
                kt1 = tl.load(p1, mask=tl.where(v1, d_ok, d_no), other=0.0).to(tl.float32)
                kt2 = tl.load(p2, mask=tl.where(v2, d_ok, d_no), other=0.0).to(tl.float32)
                kt3 = tl.load(p3, mask=tl.where(v3, d_ok, d_no), other=0.0).to(tl.float32)
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt0, v0, False, q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt1, v1, False, q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt2, v2, False, q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt3, v3, False, q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                k0 += 4

        loc_span = tl.minimum(Max_T, Local_win + Page_sz)
        if loc_span > 0:
            row_sink_lim = tl.minimum(row_tlen, z64 + sink_lim)
            win_start = tl.where(p_hi > 0, sink64 + p_hi * page64, row_sink_lim)
            loc_start = tl.maximum(q_pos_safe - loc_win64 + 1, sink64)
            w_end = tl.minimum(win_start + loc_span, tl.minimum(row_tlen, q_pos_safe + 1))
            w_cnt = tl.maximum(w_end - win_start, z64)
            k0 = z64
            while k0 < w_cnt:
                kp0, kp1 = win_start + k0, win_start + k0 + 1
                kp2, kp3 = win_start + k0 + 2, win_start + k0 + 3
                v0, v1, v2, v3 = kp0 < w_end, kp1 < w_end, kp2 < w_end, kp3 < w_end
                p0 = K_ptr + kv_base + tl.where(v0, kp0, z64) * D_HEAD + d_ar
                p1 = K_ptr + kv_base + tl.where(v1, kp1, z64) * D_HEAD + d_ar
                p2 = K_ptr + kv_base + tl.where(v2, kp2, z64) * D_HEAD + d_ar
                p3 = K_ptr + kv_base + tl.where(v3, kp3, z64) * D_HEAD + d_ar
                kt0 = tl.load(p0, mask=tl.where(v0, d_ok, d_no), other=0.0).to(tl.float32)
                kt1 = tl.load(p1, mask=tl.where(v1, d_ok, d_no), other=0.0).to(tl.float32)
                kt2 = tl.load(p2, mask=tl.where(v2, d_ok, d_no), other=0.0).to(tl.float32)
                kt3 = tl.load(p3, mask=tl.where(v3, d_ok, d_no), other=0.0).to(tl.float32)
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt0, v0, (kp0 >= sink64) & (kp0 < loc_start), q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt1, v1, (kp1 >= sink64) & (kp1 < loc_start), q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt2, v2, (kp2 >= sink64) & (kp2 < loc_start), q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi = _accum_alarm_tok_f32(
                    kt3, v3, (kp3 >= sink64) & (kp3 < loc_start), q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
                    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
                )
                k0 += 4
        rem_max_hi = tl.where(rem_nonfin_acc, nan32, rem_max_hi)

    bhkv_n_base, l_ar = bhkv_idx * n_nodes64, tl.arange(0, 16)
    init_n = tl.zeros((16,), dtype=tl.int32)
    init_v, init_cst = tl.zeros((16,), dtype=tl.int32), tl.zeros((16,), dtype=tl.int32)
    init_lo, init_hi = tl.zeros((16,), dtype=tl.float32), tl.zeros((16,), dtype=tl.float32)
    init_w, init_bx = tl.zeros((16,), dtype=tl.float32), tl.zeros((16,), dtype=tl.float32)
    init_ulow = tl.zeros((16,), dtype=tl.float32)

    r_cur, has_c0, nonfin_c0 = p_hi.to(tl.int32), False, False
    max_init_u, max_w0 = ninf32, zero

    for lvl in range(0, LVL_TOP):
        emit = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        if emit:
            off_l = tl.load(LVL_OFF_ptr + lvl).to(tl.int32)
            nid = off_l + r_dec
            lo_i, hi_i, w_i, bx_i, bxe_i, ulow_i, cst_i, bad_i = _eval_enclosure_one_f32(
                nid, lvl, q_ws, q_norm, is_zero_q, q_nonfin, gamma_d_safe, tiny_f32,
                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr, SLOW_MASK_ptr, SLOW_ACT_ptr,
                bhkv_n_base, D_HEAD,
            )
            if COMPUTE_ALARM:
                cnt_i = tl.load(CNT_ptr + bhkv_n_base + nid.to(tl.int64)).to(tl.float32)
                bx_lo_i = bx_i - bxe_i
                fin_ok = (
                    (~bad_i) & _is_fin(lo_i) & _is_fin(hi_i) & _is_fin(bx_i)
                    & _is_fin(bx_lo_i) & _is_fin(cnt_i) & (cnt_i >= one)
                )
                nonfin_c0 = nonfin_c0 | (~fin_ok)
                if fin_ok:
                    # Certified Jensen lower bound on mean score: bx_i - bxe_i <= mean (exact parity with PyTorch!).
                    has_z, m_z, s_z = _merge_ms_f32(has_z, m_z, s_z, bx_lo_i, cnt_i)
                max_init_u = tl.where((hi_i != hi_i) | (max_init_u != max_init_u), nan32, tl.maximum(max_init_u, hi_i))
                has_c0 = True
                max_w0 = tl.maximum(max_w0, tl.where(fin_ok, w_i, zero))
            slot_m = l_ar == lvl
            init_n, init_v = tl.where(slot_m, nid, init_n), tl.where(slot_m, 1, init_v)
            init_lo, init_hi = tl.where(slot_m, lo_i, init_lo), tl.where(slot_m, hi_i, init_hi)
            init_w, init_bx = tl.where(slot_m, w_i, init_w), tl.where(slot_m, bx_i, init_bx)
            init_ulow = tl.where(slot_m, ulow_i, init_ulow)
            init_cst = tl.where(slot_m, tl.where(cst_i, 1, 0), init_cst)
        r_cur = tl.where(emit, r_dec, r_cur) >> 1

    alarm_closed, alarm_mask, z_low_log = False, False, ninf32
    if COMPUTE_ALARM:
        z_bad = ex_nonfin | nonfin_c0 | (has_z & ((~_is_fin(m_z)) | (~_is_fin(s_z)) | (s_z < one)))
        log_s = _log_lo_f32(tl.where(has_z & (~z_bad), s_z, one))
        zl_r = m_z + log_s
        zl_lo = zl_r - two_u * (tl.abs(m_z) + tl.abs(log_s))
        z_low_log = tl.where(z_bad, nan32, tl.where(has_z, zl_lo, ninf32))
        thr_r = wake_thresh_lo + z_low_log
        thr_lo_r = thr_r - two_u * (tl.abs(wake_thresh_lo) + tl.abs(z_low_log))
        thr_low = tl.where(wake_thresh_lo == ninf32, ninf32, thr_lo_r)
        alarm_closed = nonfin_c0 | (has_c0 & (~z_bad) & (max_init_u >= thr_low))
        has_rem_ex = (rem_max_hi != ninf32) | rem_nonfin_acc
        rem_nonfin = has_rem_ex & (rem_nonfin_acc | (~_is_fin(rem_max_hi)))
        z_nonfin = (has_c0 | has_rem_ex | ex_nonfin) & (~_is_fin(z_low_log))
        alarm_mask = alarm_closed | rem_nonfin | z_nonfin | (has_rem_ex & (rem_max_hi >= thr_low))

    sc_out_o = pid_bh * q_len64 + pid_q
    refine_q = True
    if GATE_BY_ALARM:
        need_w = (max_w0 > width_thresh) if HAS_WIDTH_THRESH else False
        refine_q = alarm_closed | need_w

    # 100% register-resident closed-node staging (ZERO global write-then-reload!)
    f_ar = tl.arange(0, BLOCK_F)
    cl_n = tl.zeros((BLOCK_F,), dtype=tl.int32)
    cl_lo = tl.zeros((BLOCK_F,), dtype=tl.float32)
    cl_w = tl.zeros((BLOCK_F,), dtype=tl.float32)
    cl_bx = tl.zeros((BLOCK_F,), dtype=tl.float32)
    cl_cnt, op_base, n_opened, desc_nonfin = 0, sc_out_o * B_OPEN, 0, False

    # Rule 6 mandatory per-head budget ABI: 1 scalar register load per (layer, head) CTA (0 recompiles!).
    b_op_h = tl.minimum(tl.maximum(tl.load(HEAD_BOPEN_ptr + hq_idx).to(tl.int32), 0), B_OPEN)

    if (b_op_h == 0) | (~refine_q):
        for lvl in range(0, LVL_TOP):
            m_l = l_ar == lvl
            if tl.sum(tl.where(m_l, init_v, 0), axis=0) != 0:
                nid_l = tl.sum(tl.where(m_l, init_n, 0), axis=0)
                lo_l = tl.sum(tl.where(m_l, init_lo, zero), axis=0)
                w_l = tl.sum(tl.where(m_l, init_w, zero), axis=0)
                bx_l = tl.sum(tl.where(m_l, init_bx, zero), axis=0)
                cst_l = tl.sum(tl.where(m_l, init_cst, 0), axis=0) != 0
                fm = f_ar == cl_cnt
                cl_n = tl.where(fm, nid_l, cl_n)
                cl_lo = tl.where(fm, tl.where(cst_l, bx_l, lo_l), cl_lo)
                cl_w = tl.where(fm, tl.where(cst_l, zero, w_l), cl_w)
                cl_bx = tl.where(fm, bx_l, cl_bx)
                cl_cnt += 1
    else:
        c_ar, n_cand, big_i32 = tl.arange(0, BLOCK_C), 0, 1073741824
        cand_n, cand_cst = tl.zeros((BLOCK_C,), dtype=tl.int32), tl.zeros((BLOCK_C,), dtype=tl.int32)
        cand_lo, cand_hi = tl.zeros((BLOCK_C,), dtype=tl.float32), tl.zeros((BLOCK_C,), dtype=tl.float32)
        cand_w, cand_bx = tl.zeros((BLOCK_C,), dtype=tl.float32), tl.zeros((BLOCK_C,), dtype=tl.float32)
        cand_ulow = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for lvl in range(LVL_TOP - 1, -1, -1):
            m_l = l_ar == lvl
            if tl.sum(tl.where(m_l, init_v, 0), axis=0) != 0:
                slot_c = c_ar == n_cand
                cand_n = tl.where(slot_c, tl.sum(tl.where(m_l, init_n, 0), axis=0), cand_n)
                cand_lo = tl.where(slot_c, tl.sum(tl.where(m_l, init_lo, zero), axis=0), cand_lo)
                cand_hi = tl.where(slot_c, tl.sum(tl.where(m_l, init_hi, zero), axis=0), cand_hi)
                cand_w = tl.where(slot_c, tl.sum(tl.where(m_l, init_w, zero), axis=0), cand_w)
                cand_bx = tl.where(slot_c, tl.sum(tl.where(m_l, init_bx, zero), axis=0), cand_bx)
                cand_ulow = tl.where(slot_c, tl.sum(tl.where(m_l, init_ulow, zero), axis=0), cand_ulow)
                cand_cst = tl.where(slot_c, tl.sum(tl.where(m_l, init_cst, 0), axis=0), cand_cst)
                n_cand += 1

            if n_cand > 0:
                is_lvl0 = lvl == 0
                k_base = tl.where(is_lvl0, b_op_h, BEAM_W + ((b_op_h - 1) >> lvl))
                has_slow_l = tl.load(SLOW_ACT_ptr + lvl) != 0
                k_low = tl.where(has_slow_l & (k_base >= 2), 1, 0)
                k_eff = tl.minimum(k_base if is_lvl0 else (k_base + k_low), n_cand)
                elig = c_ar < n_cand
                sel_i32 = tl.zeros((BLOCK_C,), dtype=tl.int32)
                if k_eff >= n_cand:
                    sel_i32 = tl.where(elig, 1, 0)
                else:
                    cand_st = tl.load(NODE_START_ptr + cand_n.to(tl.int64), mask=elig, other=big_i32).to(tl.int32)
                    fin_r = _is_fin(cand_hi)
                    k_retr = (k_base + 1) // 2
                    k_sm = (k_base - k_retr - k_low) if is_lvl0 else (k_base - k_retr)
                    for _ in range(0, k_retr):
                        sel_i32 = _pick_one_slot_i32(
                            elig, sel_i32, cand_hi, fin_r, cand_st, c_ar, zero, ninf32, big_i32, BLOCK_C
                        )
                    if k_low > 0:
                        sel_i32 = _pick_one_slot_i32(
                            elig, sel_i32, cand_ulow, _is_fin(cand_ulow), cand_st, c_ar, zero, ninf32, big_i32, BLOCK_C
                        )
                    if k_sm > 0:
                        cnt_c = tl.load(
                            CNT_ptr + bhkv_n_base + cand_n.to(tl.int64), mask=elig, other=1.0
                        ).to(tl.float32)
                        pri_sm = tl.log(tl.maximum(cnt_c, one)) + cand_hi + _log_1m_exp_neg_gap_f32(cand_w)
                        fin_s = _is_fin(pri_sm)
                        for _ in range(0, k_sm):
                            sel_i32 = _pick_one_slot_i32(
                                elig, sel_i32, pri_sm, fin_s, cand_st, c_ar, zero, ninf32, big_i32, BLOCK_C
                            )
                sel_mask = sel_i32 != 0

                for j in range(0, n_cand):
                    jm = c_ar == j
                    if tl.sum(tl.where(jm & sel_mask, 1, 0), axis=0) == 0:
                        nid_j = tl.sum(tl.where(jm, cand_n, 0), axis=0)
                        lo_j = tl.sum(tl.where(jm, cand_lo, zero), axis=0)
                        w_j = tl.sum(tl.where(jm, cand_w, zero), axis=0)
                        bx_j = tl.sum(tl.where(jm, cand_bx, zero), axis=0)
                        cst_j = tl.sum(tl.where(jm, cand_cst, 0), axis=0) != 0
                        fm = f_ar == cl_cnt
                        cl_n = tl.where(fm, nid_j, cl_n)
                        cl_lo = tl.where(fm, tl.where(cst_j, bx_j, lo_j), cl_lo)
                        cl_w = tl.where(fm, tl.where(cst_j, zero, w_j), cl_w)
                        cl_bx = tl.where(fm, bx_j, cl_bx)
                        cl_cnt += 1

                if is_lvl0:
                    lp_vec = tl.load(LEAF_PAGE_ptr + cand_n.to(tl.int64), mask=sel_mask, other=big_i32).to(tl.int32)
                    rem_o_i32 = sel_i32
                    for _ in range(0, k_eff):
                        mn_p = tl.min(tl.where(rem_o_i32 != 0, lp_vec, big_i32), axis=0)
                        w_idx = tl.min(tl.where((rem_o_i32 != 0) & (lp_vec == mn_p), c_ar, BLOCK_C), axis=0)
                        tl.store(OP_OUT_ptr + op_base + n_opened, mn_p.to(tl.int64))
                        tl.store(OV_OUT_ptr + op_base + n_opened, tl.full((), 1, dtype=tl.int8))
                        rem_o_i32 = tl.where(c_ar == w_idx, 0, rem_o_i32)
                        n_opened += 1
                    n_cand = 0
                else:
                    cand_i64 = cand_n.to(tl.int64)
                    lc_vec = tl.load(LCHILD_ptr + cand_i64, mask=sel_mask, other=-1).to(tl.int32)
                    rc_vec = tl.load(RCHILD_ptr + cand_i64, mask=sel_mask, other=-1).to(tl.int32)
                    rem_p = sel_mask
                    n_next = 0
                    lvl_c = lvl - 1
                    for _p in range(0, k_eff):
                        j_p = tl.min(tl.where(rem_p, c_ar, BLOCK_C), axis=0)
                        if j_p < BLOCK_C:
                            pm = c_ar == j_p
                            rem_p = rem_p & (~pm)
                            lc = tl.sum(tl.where(pm, lc_vec, 0), axis=0)
                            rc = tl.sum(tl.where(pm, rc_vec, 0), axis=0)
                            lo_l, hi_l, w_l, bx_l, _, ul_l, cst_l, bad_l = _eval_enclosure_one_f32(
                                lc, lvl_c, q_ws, q_norm, is_zero_q, q_nonfin, gamma_d_safe, tiny_f32,
                                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr, SLOW_MASK_ptr, SLOW_ACT_ptr,
                                bhkv_n_base, D_HEAD,
                            )
                            if COMPUTE_ALARM:
                                desc_nonfin = desc_nonfin | bad_l
                            s0 = c_ar == n_next
                            cand_n, cand_lo = tl.where(s0, lc, cand_n), tl.where(s0, lo_l, cand_lo)
                            cand_hi, cand_w = tl.where(s0, hi_l, cand_hi), tl.where(s0, w_l, cand_w)
                            cand_bx, cand_ulow = tl.where(s0, bx_l, cand_bx), tl.where(s0, ul_l, cand_ulow)
                            cand_cst = tl.where(s0, tl.where(cst_l, 1, 0), cand_cst)
                            n_next += 1
                            lo_r, hi_r, w_r, bx_r, _, ul_r, cst_r, bad_r = _eval_enclosure_one_f32(
                                rc, lvl_c, q_ws, q_norm, is_zero_q, q_nonfin, gamma_d_safe, tiny_f32,
                                KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr, SLOW_MASK_ptr, SLOW_ACT_ptr,
                                bhkv_n_base, D_HEAD,
                            )
                            if COMPUTE_ALARM:
                                desc_nonfin = desc_nonfin | bad_r
                            s1 = c_ar == n_next
                            cand_n, cand_lo = tl.where(s1, rc, cand_n), tl.where(s1, lo_r, cand_lo)
                            cand_hi, cand_w = tl.where(s1, hi_r, cand_hi), tl.where(s1, w_r, cand_w)
                            cand_bx, cand_ulow = tl.where(s1, bx_r, cand_bx), tl.where(s1, ul_r, cand_ulow)
                            cand_cst = tl.where(s1, tl.where(cst_r, 1, 0), cand_cst)
                            n_next += 1
                    n_cand = n_next

    if COMPUTE_ALARM:
        alarm_closed = alarm_closed | desc_nonfin
        alarm_mask = alarm_mask | desc_nonfin
        tl.store(ALARM_OUT_ptr + sc_out_o, tl.where(alarm_mask, 1, 0).to(tl.int8))
        tl.store(ALARM_CL_OUT_ptr + sc_out_o, tl.where(alarm_closed, 1, 0).to(tl.int8))
        tl.store(ZLOW_OUT_ptr + sc_out_o, z_low_log)
        tl.store(MAXU_OUT_ptr + sc_out_o, max_init_u)
    else:
        tl.store(ALARM_OUT_ptr + sc_out_o, tl.full((), 0, dtype=tl.int8))
        tl.store(ALARM_CL_OUT_ptr + sc_out_o, tl.full((), 0, dtype=tl.int8))
        tl.store(ZLOW_OUT_ptr + sc_out_o, ninf32)
        tl.store(MAXU_OUT_ptr + sc_out_o, ninf32)

    for k in range(n_opened, B_OPEN):
        tl.store(OP_OUT_ptr + op_base + k, z64)
        tl.store(OV_OUT_ptr + op_base + k, tl.full((), 0, dtype=tl.int8))

    cl_base = sc_out_o * F_CLOSED
    f_act, big_f = f_ar < cl_cnt, 1073741824
    cst_v = tl.load(NODE_START_ptr + cl_n.to(tl.int64), mask=f_act, other=big_f).to(tl.int32)
    rem_f = tl.where(f_act, 1, 0)
    for out_i in range(0, cl_cnt):
        mn_s = tl.min(tl.where(rem_f != 0, cst_v, big_f), axis=0)
        w_f = tl.min(tl.where((rem_f != 0) & (cst_v == mn_s), f_ar, BLOCK_F), axis=0)
        wm = f_ar == w_f
        tl.store(CN_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cl_n, 0), axis=0).to(tl.int64))
        tl.store(CV_OUT_ptr + cl_base + out_i, tl.full((), 1, dtype=tl.int8))
        tl.store(CLO_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cl_lo, zero), axis=0))
        tl.store(CW_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cl_w, zero), axis=0))
        tl.store(CBX_OUT_ptr + cl_base + out_i, tl.sum(tl.where(wm, cl_bx, zero), axis=0))
        rem_f = tl.where(wm, 0, rem_f)

    for out_i in range(cl_cnt, F_CLOSED):
        tl.store(CN_OUT_ptr + cl_base + out_i, z64)
        tl.store(CV_OUT_ptr + cl_base + out_i, tl.full((), 0, dtype=tl.int8))
        tl.store(CLO_OUT_ptr + cl_base + out_i, zero)
        tl.store(CW_OUT_ptr + cl_base + out_i, zero)
        tl.store(CBX_OUT_ptr + cl_base + out_i, zero)
'''


def _load_triton_frontier_module_v80() -> Any | None:
    """Materialize content-hashed TRITON_FRONTIER_KERNEL_SRC on disk so Triton can inspect source."""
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
    mod_path = cache_dir / f"chord_v80_frontier_k1_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_FRONTIER_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_frontier_k1_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_FRONTIER_MOD_CACHE[(key, interpret)] = mod
    return mod
