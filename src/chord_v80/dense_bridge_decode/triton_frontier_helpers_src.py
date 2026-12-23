# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-FP64 Triton FP32 Certified Enclosure, TwoSum, and Directed Alarm Helpers (#2040 §2.1-2.8)."""

from __future__ import annotations

__all__ = [
    "TRITON_FRONTIER_HELPERS_SRC",
]

TRITON_FRONTIER_HELPERS_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _is_fin(x):
    return (x == x) & (tl.abs(x) != float("inf"))


@triton.jit
def _twosum_combine(s_a, e_a, s_b, e_b):
    """Error-free Knuth TwoSum tree-reduction operator (pure FP32, preserves [1,2] vs [1,9] tie)."""
    s = s_a + s_b
    bb = s - s_a
    err = (s_a - (s - bb)) + (s_b - bb)
    return s, (e_a + e_b) + err


@triton.jit
def _twosum_sum_f32(x):
    """Compensated FP32 vector sum along axis=0 (0 .f64 PTX, exact on half-ULP ties)."""
    z = tl.zeros_like(x)
    s, e = tl.reduce((x, z), axis=0, combine_fn=_twosum_combine)
    return s + e


@triton.jit
def _next_up_pos_f32(x):
    """Step strictly positive finite FP32 x upward by 1 ULP (may produce +inf on FLT_MAX)."""
    xf = x.to(tl.float32)
    pos = _is_fin(xf) & (xf > 0.0)
    safe = tl.where(pos, xf, tl.full((), 1.0, dtype=tl.float32))
    up = (safe.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True)
    return tl.where(pos, up, xf)


@triton.jit
def _exp_lo_f32(d):
    """Certified downward lower bound on exp(d) for d <= 0 (#2040 §2.5, 0 .f64 PTX)."""
    f32_u = tl.full((), 5.960464477539063e-08, dtype=tl.float32)
    log2e_up = tl.full((), 1.442695140838623, dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    is_z = d == zero
    is_tiny = d < tl.full((), -80.0, dtype=tl.float32)
    d_s = tl.where(is_z | is_tiny, zero, d)
    arg_lo = (d_s * log2e_up) * (one + tl.full((), 2.0, dtype=tl.float32) * f32_u)
    y = tl.exp2(arg_lo)
    val = tl.maximum(zero, (one - tl.full((), 8.0, dtype=tl.float32) * f32_u) * y)
    return tl.where(is_z, one, tl.where(is_tiny, zero, val))


@triton.jit
def _log_lo_f32(s_val):
    """Certified downward lower bound on ln(s_val) for s_val >= 1.0 (#2040 §2.5, 0 .f64 PTX)."""
    f32_u = tl.full((), 5.960464477539063e-08, dtype=tl.float32)
    ln2_down = tl.full((), 0.6931471228599548, dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    two = tl.full((), 2.0, dtype=tl.float32)
    s_c = tl.maximum(s_val, one)
    y = tl.log2(s_c)
    b = tl.where(
        s_c < two,
        tl.maximum(zero, y - tl.full((), 5.0, dtype=tl.float32) * f32_u),
        y * (one - tl.full((), 6.0, dtype=tl.float32) * f32_u),
    )
    return (b * ln2_down) * (one - f32_u)


@triton.jit
def _merge_ms_f32(has_a, m_a, s_a, a_val, n_val):
    """Merge (a_val, n_val) into weighted-max state (m_a, s_a) maintaining e^m * S <= Z_seen."""
    f32_u = tl.full((), 5.960464477539063e-08, dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    two_u = tl.full((), 2.0, dtype=tl.float32) * f32_u
    m_new = tl.where(has_a, tl.maximum(m_a, a_val), a_val)
    dm_raw = tl.minimum(tl.where(has_a, m_a - m_new, zero), zero)
    da_raw = tl.minimum(a_val - m_new, zero)
    ma_abs = tl.abs(tl.where(has_a, m_a, zero)) + tl.abs(m_new)
    dm_lo = tl.where(dm_raw == zero, zero, dm_raw * (one + two_u) - two_u * ma_abs)
    da_lo = tl.where(da_raw == zero, zero, da_raw * (one + two_u) - two_u * (tl.abs(a_val) + tl.abs(m_new)))
    s1 = tl.where(has_a, (s_a * _exp_lo_f32(dm_lo)) * (one - two_u), zero)
    s2 = (n_val * _exp_lo_f32(da_lo)) * (one - two_u)
    s_new = tl.maximum(one, (s1 + s2) * (one - two_u))
    return True, m_new, s_new


@triton.jit
def _log_1m_exp_neg_gap_f32(w_f32):
    """FP32 log(1 - exp(-G(w))) with #2040 §2.8 crossovers (d<=3/8 deg-6, g<=1/16 deg-5, no d^2 underflow)."""
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    d = tl.maximum(w_f32.to(tl.float32), zero)
    is_z = d == zero
    is_sm = (~is_z) & (d <= tl.full((), 0.375, dtype=tl.float32))
    d_pos = tl.where(is_sm, d, one)
    d2 = d_pos * d_pos
    c_1_8 = tl.full((), 0.125, dtype=tl.float32)
    c_m1_576 = tl.full((), -1.0 / 576.0, dtype=tl.float32)
    c_1_25920 = tl.full((), 1.0 / 25920.0, dtype=tl.float32)
    g_over_d2 = c_1_8 + d2 * (c_m1_576 + d2 * c_1_25920)
    g_sm = d2 * g_over_d2
    c_m1_2 = tl.full((), -0.5, dtype=tl.float32)
    c_1_6 = tl.full((), 1.0 / 6.0, dtype=tl.float32)
    c_m1_24 = tl.full((), -1.0 / 24.0, dtype=tl.float32)
    c_1_120 = tl.full((), 1.0 / 120.0, dtype=tl.float32)
    h_over_g = one + g_sm * (c_m1_2 + g_sm * (c_1_6 + g_sm * (c_m1_24 + g_sm * c_1_120)))
    log_h_sm = tl.full((), 2.0, dtype=tl.float32) * tl.log(d_pos) + tl.log(g_over_d2) + tl.log(h_over_g)

    d_big = tl.where(is_z | is_sm, one, d)
    exp_n = tl.exp(-d_big)
    alpha_b = (one - exp_n) / d_big
    gap_b = tl.maximum(((d_big + tl.log(alpha_b)) - one) + exp_n / alpha_b, zero)
    g_small_b = gap_b <= tl.full((), 0.0625, dtype=tl.float32)
    h_poly = gap_b * (one + gap_b * (c_m1_2 + gap_b * (c_1_6 + gap_b * (c_m1_24 + gap_b * c_1_120))))
    h_big = tl.where(g_small_b, h_poly, one - tl.exp(-gap_b))
    log_h_big = tl.where(h_big > zero, tl.log(tl.where(h_big > zero, h_big, one)), ninf)
    return tl.where(is_z, ninf, tl.where(is_sm, log_h_sm, log_h_big))


@triton.jit
def _accum_alarm_tok_f32(
    k_t, v_ok, is_rem, q_ws, q_abs, q_nonfin, gamma_d_safe, tiny_q,
    has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi,
):
    """Exact alarm Z-lower-bound + remainder-hi accumulation for one prefetched K vector."""
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    if v_ok:
        k_fin = _is_fin(k_t)
        k_bad = tl.sum(tl.where(~k_fin, 1, 0), axis=0) > 0
        k_ts = tl.where(k_fin, k_t, zero)
        sc = tl.sum(q_ws * k_ts, axis=0)
        err = gamma_d_safe * tl.sum(q_abs * tl.abs(k_ts), axis=0) + tiny_q
        bad_k = k_bad | q_nonfin | (~_is_fin(sc)) | (~_is_fin(err))
        ex_nonfin = ex_nonfin | bad_k
        if ~bad_k:
            has_z, m_z, s_z = _merge_ms_f32(has_z, m_z, s_z, sc - err, one)
        rem_nonfin_acc = rem_nonfin_acc | (is_rem & bad_k)
        if is_rem & (~bad_k):
            rem_max_hi = tl.maximum(rem_max_hi, sc + err)
    return has_z, m_z, s_z, ex_nonfin, rem_nonfin_acc, rem_max_hi


@triton.jit
def _pick_one_slot_i32(elig, sel_i32, score, fin_m, cand_st, c_ar, zero, ninf32, big_i32, BLOCK_C: tl.constexpr):
    """Deterministic finite-first argmax selection with (node_start, slot) tie-break."""
    rem_e = elig & (sel_i32 == 0)
    has_fin = tl.sum(tl.where(rem_e & fin_m, 1, 0), axis=0) > 0
    pool = tl.where(has_fin, rem_e & fin_m, rem_e)
    sc = tl.where(pool, tl.where(fin_m, score, zero), ninf32)
    mx_p = tl.max(sc, axis=0)
    is_t = pool & (sc == mx_p)
    mn_st = tl.min(tl.where(is_t, cand_st, big_i32), axis=0)
    w_i = tl.min(tl.where(is_t & (cand_st == mn_st), c_ar, BLOCK_C), axis=0)
    return tl.where(c_ar == w_i, 1, sel_i32)


@triton.jit
def _eval_enclosure_one_f32(
    nid, lvl_i, q_w, q_norm, is_zero_q, q_nonfin, gamma_d_safe, tiny_f32,
    KMIN_ptr, KMAX_ptr, KMEAN_ptr, RAD_ptr, CONST_ptr, SLOW_MASK_ptr, SLOW_ACT_ptr,
    bhkv_n_base, D_HEAD: tl.constexpr,
):
    """Pure FP32 certified enclosure (#2040 §2.1-2.4): TwoSum dots, box-only on nonfinite q_norm, upward w."""
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    d_ar = tl.arange(0, D_HEAD).to(tl.int64)
    s_o = bhkv_n_base + nid.to(tl.int64)
    v_o = s_o * D_HEAD + d_ar
    # Issue all 5 node descriptor loads together so L2 pipelines them in 1 burst!
    kmin = tl.load(KMIN_ptr + v_o).to(tl.float32)
    kmax = tl.load(KMAX_ptr + v_o).to(tl.float32)
    kmean = tl.load(KMEAN_ptr + v_o).to(tl.float32)
    rad = tl.load(RAD_ptr + s_o).to(tl.float32)
    cst_tree = tl.load(CONST_ptr + s_o) != 0
    k_bad = (~_is_fin(kmin)) | (~_is_fin(kmax)) | (kmin > kmax)
    kmin_s, kmax_s = tl.where(k_bad, zero, kmin), tl.where(k_bad, zero, kmax)
    q_ws = tl.where(q_nonfin, zero, q_w)
    q_abs = tl.abs(q_ws)
    k_abs_max = tl.maximum(tl.abs(kmin_s), tl.abs(kmax_s))
    nnz_any = tl.sum(tl.where((q_ws != zero) & (k_abs_max != zero), 1, 0), axis=0)
    const_eq = tl.sum(tl.where((q_ws == zero) | (kmin_s == kmax_s), 0, 1), axis=0) == 0
    err_floor = tl.where(nnz_any > 0, tiny_f32, zero)

    u_coords = tl.where(q_ws >= zero, q_ws * kmax_s, q_ws * kmin_s)
    u_box = _twosum_sum_f32(u_coords)
    l_box = _twosum_sum_f32(tl.where(q_ws >= zero, q_ws * kmin_s, q_ws * kmax_s))
    box_err = gamma_d_safe * tl.sum(q_abs * k_abs_max, axis=0) + err_floor
    # Universal Lean #64 per-level unspun slow-band box upper bound (any RoPE/YaRN/partial-RoPE/NoPE, L1-pinned!)
    lvl64 = tl.full((), 0, dtype=tl.int64) + lvl_i
    has_slow = tl.load(SLOW_ACT_ptr + lvl64) != 0
    slow_m = tl.load(SLOW_MASK_ptr + lvl64 * D_HEAD + d_ar) != 0
    u_slow_box = _twosum_sum_f32(tl.where(slow_m, u_coords, zero))
    slow_err = gamma_d_safe * tl.sum(tl.where(slow_m, q_abs * k_abs_max, zero), axis=0) + err_floor
    kmin_kmax_bad = tl.sum(tl.where(k_bad, 1, 0), axis=0) > 0
    km_bad = ~_is_fin(kmean)
    kmean_s = tl.where(km_bad, zero, kmean)
    rad_bad = (~_is_fin(rad)) | (rad < zero)
    in_bad = q_nonfin | kmin_kmax_bad | (tl.sum(tl.where(km_bad, 1, 0), axis=0) > 0) | rad_bad
    const_on_q = const_eq & (~in_bad)
    bar_x = _twosum_sum_f32(q_ws * kmean_s)
    bx_err = gamma_d_safe * tl.sum(q_abs * tl.abs(kmean_s), axis=0) + err_floor

    const_g = (cst_tree | const_on_q) & (~in_bad)
    # #2040 §2.1 CRITICAL FIX: skip ball intersection (box-only fallback) whenever q_norm or ball_half is nonfinite!
    f32_max_safe = tl.full((), 3.4028232e38, dtype=tl.float32)
    q_n_fin = _is_fin(q_norm)
    rad_s = tl.where(rad_bad, zero, rad)
    q_ns = tl.where(q_n_fin, q_norm, zero)
    rad_fits = rad_s <= (f32_max_safe / (one + gamma_d_safe))
    bh_scale = tl.where(rad_fits, rad_s, zero) * (one + gamma_d_safe)
    bx_fin = _is_fin(bx_err)
    bx_s = tl.where(bx_fin, bx_err, zero)
    bh_cap = tl.maximum(f32_max_safe - tl.minimum(bx_s, f32_max_safe), zero)
    bh_den = tl.maximum(bh_scale, one)
    bh_fits = q_n_fin & rad_fits & bx_fin & ((bh_scale <= zero) | (q_ns <= (bh_cap / bh_den)))
    q_bh = tl.where(bh_fits, q_ns, zero)
    ball_half_r = q_bh * bh_scale + bx_s
    ball_ok = bh_fits & _is_fin(ball_half_r)
    exact_zero = (is_zero_q | (nnz_any == 0)) & (~in_bad)
    lo_box = l_box - box_err
    hi_box = u_box + box_err
    lo_gen = tl.minimum(tl.where(ball_ok, tl.maximum(lo_box, bar_x - ball_half_r), lo_box), bar_x)
    hi_gen = tl.maximum(tl.where(ball_ok, tl.minimum(hi_box, bar_x + ball_half_r), hi_box), bar_x)
    lo_f = tl.where(exact_zero, bar_x, tl.where(const_g, bar_x - bx_err, lo_gen))
    hi_f = tl.where(exact_zero, bar_x, tl.where(const_g, bar_x + bx_err, hi_gen))
    # #2040 §2.3 outward width w = up(U - L) so lo_f + w_f >= hi_f ALWAYS holds.
    w_f = tl.where(exact_zero, zero, _next_up_pos_f32(tl.maximum(hi_f - lo_f, zero)))
    bxe_f = tl.where(exact_zero, zero, bx_err)
    u_low_raw = tl.where(has_slow, u_slow_box + slow_err, hi_f)
    u_low_f = tl.where(exact_zero, bar_x, u_low_raw)
    ovf_bad = (
        (~_is_fin(u_box)) | (~_is_fin(l_box)) | (~_is_fin(box_err))
        | (~_is_fin(bar_x)) | (~_is_fin(bx_err))
        | (~_is_fin(lo_f)) | (~_is_fin(hi_f)) | (~_is_fin(w_f))
        | (lo_f > hi_f)
    )
    node_bad = in_bad | ovf_bad
    nan_f = tl.full((), float("nan"), dtype=tl.float32)
    return (
        tl.where(node_bad, nan_f, lo_f),
        tl.where(node_bad, nan_f, hi_f),
        tl.where(node_bad, nan_f, w_f),
        tl.where(node_bad, nan_f, bar_x),
        tl.where(node_bad, nan_f, bxe_f),
        tl.where(node_bad, nan_f, u_low_f),
        const_on_q & (~ovf_bad),
        node_bad,
    )
'''
