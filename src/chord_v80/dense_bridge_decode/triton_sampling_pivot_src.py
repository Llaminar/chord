# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded ``sm_89``/``sm_80`` multi-CTA pure-FP32 Radix-256 Q30 nucleus-pivot kernels (0 .f64, 0/0/0 spills)."""

from __future__ import annotations

__all__ = ["TRITON_SAMPLING_PIVOT_KERNEL_SRC"]

TRITON_SAMPLING_PIVOT_KERNEL_SRC: str = '''
@triton.jit
def _triton_radix_topk_split_kernel(
    LOGITS_ptr, R_HFIN_ptr, R_NFIN_ptr, PREFIX_ptr, BIN_CNT_ptr,
    top_k_i64, V, SHIFT: tl.constexpr, IS_FIRST: tl.constexpr, N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-CTA Radix-256 count histogram for exact top-k ordinal cutoff (associative int64 atomic_add)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, pid_s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if (tl.load(R_HFIN_ptr + pid_b) == 0) | (tl.load(R_NFIN_ptr + pid_b) <= top_k_i64):
        return
    pref = z64 if IS_FIRST else tl.load(PREFIX_ptr + pid_b).to(tl.int64)
    v64 = z64 + V
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    bin_base = pid_b * 256
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    one64 = tl.full((BLOCK_V,), 1, dtype=tl.int64)

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        fin_m = m_v & _is_fin_f32(x)
        ox = _f32_to_ord64(tl.where(fin_m, x, zero))
        match = fin_m if IS_FIRST else (fin_m & ((ox >> (SHIFT + 8)) == pref))
        if tl.sum(tl.where(match, 1, 0), axis=0) > 0:
            b = (ox >> SHIFT) & 255
            tl.atomic_add(BIN_CNT_ptr + bin_base + b, one64, mask=match)
        v0 += BLOCK_V

@triton.jit
def _triton_radix_topk_reduce_kernel(
    R_HFIN_ptr, R_NFIN_ptr, R_MINO_ptr, PREFIX_ptr, GT_CNT_ptr, BIN_CNT_ptr, TAU_K_ptr, EQ_K_ptr,
    top_k_i64, V, IS_FIRST: tl.constexpr, IS_LAST: tl.constexpr, IS_BF16: tl.constexpr,
):
    """Single-warp Radix-256 top-k reducer + in-place bin reset (0 extra zero_ launches)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b = tl.program_id(0).to(tl.int64)
    b_ar = tl.arange(0, 256).to(tl.int64)
    bin_ptrs = BIN_CNT_ptr + pid_b * 256 + b_ar
    cnt = tl.load(bin_ptrs).to(tl.int64)
    tl.store(bin_ptrs, tl.zeros((256,), dtype=tl.int64))
    has_fin = tl.load(R_HFIN_ptr + pid_b) != 0
    n_fin = tl.load(R_NFIN_ptr + pid_b).to(tl.int64)
    if (not has_fin) | (n_fin <= top_k_i64):
        if IS_LAST:
            tl.store(TAU_K_ptr + pid_b, z64 - 1)
            tl.store(EQ_K_ptr + pid_b, z64)
        return
    pref = z64 if IS_FIRST else tl.load(PREFIX_ptr + pid_b).to(tl.int64)
    gt_c = z64 if IS_FIRST else tl.load(GT_CNT_ptr + pid_b).to(tl.int64)
    tot = tl.sum(cnt, axis=0)
    rev = (tot - tl.cumsum(cnt, axis=0)) + cnt
    ge_m = (gt_c + rev) >= top_k_i64
    b_star = tl.max(tl.where(ge_m, b_ar, z64), axis=0)
    c_star = tl.sum(tl.where(b_ar == b_star, cnt, z64), axis=0)
    rev_star = tl.sum(tl.where(b_ar == b_star, rev, z64), axis=0)
    new_gt = gt_c + (rev_star - c_star)
    new_pref = (pref << 8) | b_star
    tl.store(PREFIX_ptr + pid_b, new_pref)
    tl.store(GT_CNT_ptr + pid_b, new_gt)
    if IS_LAST:
        if IS_BF16:
            tau_o = (new_pref << 16) | tl.where(new_pref >= 32768, z64, tl.full((), 65535, dtype=tl.int64))
        else:
            tau_o = new_pref
        tl.store(TAU_K_ptr + pid_b, tau_o)
        tl.store(EQ_K_ptr + pid_b, tl.maximum(top_k_i64 - new_gt, z64 + 1))

@triton.jit
def _triton_radix_topp_split_kernel(
    LOGITS_ptr, R_MAX_ptr, R_HFIN_ptr, R_MAXO_ptr, TAU_K_ptr, PREFIX_ptr, BIN_MASS_ptr,
    temp_f32, min_p_f32, V,
    HAS_TOPK: tl.constexpr, SHIFT: tl.constexpr, IS_FIRST: tl.constexpr,
    N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-CTA Radix-256 Q30-mass histogram for exact top-p nucleus cutoff (0 .f64, associative int64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, pid_s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if tl.load(R_HFIN_ptr + pid_b) == 0:
        return
    row_max = tl.load(R_MAX_ptr + pid_b).to(tl.float32)
    max_ord = tl.load(R_MAXO_ptr + pid_b).to(tl.int64)
    tau_k = tl.load(TAU_K_ptr + pid_b).to(tl.int64) if HAS_TOPK else z64
    pref = z64 if IS_FIRST else tl.load(PREFIX_ptr + pid_b).to(tl.int64)
    t_f = tl.full((), 0.0, dtype=tl.float32) + temp_f32
    mp_f = tl.full((), 0.0, dtype=tl.float32) + min_p_f32

    v64 = z64 + V
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    bin_base = pid_b * 256
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        fin_m = m_v & _is_fin_f32(x)
        ox = _f32_to_ord64(tl.where(fin_m, x, zero))
        in_k = (fin_m & (ox > tau_k)) if HAS_TOPK else fin_m
        match = in_k if IS_FIRST else (in_k & ((ox >> (SHIFT + 8)) == pref))
        if tl.sum(tl.where(match, 1, 0), axis=0) > 0:
            w = _safe_exp_scaled_f32(match, x, row_max, t_f)
            keep = match & ((ox == max_ord) | (w >= mp_f))
            w_q = tl.where(keep, _w_to_q30_i64(w), z64)
            nz = keep & (w_q > 0)
            if tl.sum(tl.where(nz, 1, 0), axis=0) > 0:
                b = (ox >> SHIFT) & 255
                tl.atomic_add(BIN_MASS_ptr + bin_base + b, w_q, mask=nz)
        v0 += BLOCK_V

@triton.jit
def _triton_radix_topp_reduce_kernel(
    R_MAX_ptr, R_HFIN_ptr, R_MAXO_ptr, TAU_K_ptr, EQ_K_ptr,
    PREFIX_ptr, GT_MASS_ptr, TGT_Q_ptr, BIN_MASS_ptr, TAU_P_ptr, EQ_P_ptr,
    temp_f32, min_p_f32, top_p_q_i64,
    HAS_TOPK: tl.constexpr, SHIFT: tl.constexpr, IS_FIRST: tl.constexpr,
    IS_LAST: tl.constexpr, IS_BF16: tl.constexpr,
):
    """Single-warp Radix-256 Q30-mass top-p reducer + in-place bin reset (0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b = tl.program_id(0).to(tl.int64)
    b_ar = tl.arange(0, 256).to(tl.int64)
    bin_ptrs = BIN_MASS_ptr + pid_b * 256 + b_ar
    mass = tl.load(bin_ptrs).to(tl.int64)
    tl.store(bin_ptrs, tl.zeros((256,), dtype=tl.int64))
    if tl.load(R_HFIN_ptr + pid_b) == 0:
        if IS_LAST:
            tl.store(TAU_P_ptr + pid_b, z64)
            tl.store(EQ_P_ptr + pid_b, z64)
        return
    row_max = tl.load(R_MAX_ptr + pid_b).to(tl.float32)
    max_ord = tl.load(R_MAXO_ptr + pid_b).to(tl.int64)
    t_f = tl.full((), 0.0, dtype=tl.float32) + temp_f32
    mp_f = tl.full((), 0.0, dtype=tl.float32) + min_p_f32
    pref = z64 if IS_FIRST else tl.load(PREFIX_ptr + pid_b).to(tl.int64)
    gt_m = z64 if IS_FIRST else tl.load(GT_MASS_ptr + pid_b).to(tl.int64)

    if HAS_TOPK:
        tau_k = tl.load(TAU_K_ptr + pid_b).to(tl.int64)
        eq_k = tl.load(EQ_K_ptr + pid_b).to(tl.int64)
        tk_match = True if IS_FIRST else ((tau_k >> (SHIFT + 8)) == pref)
        if tk_match & (eq_k > 0):
            w_tk = _safe_exp_scaled_f32(True, _ord64_to_f32(tau_k), row_max, t_f)
            if (tau_k == max_ord) | (w_tk >= mp_f):
                add_q = eq_k * _w_to_q30_i64(w_tk)
                b_tk = (tau_k >> SHIFT) & 255
                mass = tl.where(b_ar == b_tk, mass + add_q, mass)

    tot = tl.sum(mass, axis=0)
    if IS_FIRST:
        tgt_q = tl.maximum(_mul_q24_ceil_i64(tot, top_p_q_i64), z64 + 1)
        tl.store(TGT_Q_ptr + pid_b, tgt_q)
    else:
        tgt_q = tl.load(TGT_Q_ptr + pid_b).to(tl.int64)

    rev = (tot - tl.cumsum(mass, axis=0)) + mass
    ge_m = (gt_m + rev) >= tgt_q
    b_star = tl.max(tl.where(ge_m, b_ar, z64), axis=0)
    m_star = tl.sum(tl.where(b_ar == b_star, mass, z64), axis=0)
    rev_star = tl.sum(tl.where(b_ar == b_star, rev, z64), axis=0)
    new_gt = gt_m + (rev_star - m_star)
    new_pref = (pref << 8) | b_star
    tl.store(PREFIX_ptr + pid_b, new_pref)
    tl.store(GT_MASS_ptr + pid_b, new_gt)
    if IS_LAST:
        if IS_BF16:
            tau_p = (new_pref << 16) | tl.where(new_pref >= 32768, z64, tl.full((), 65535, dtype=tl.int64))
        else:
            tau_p = new_pref
        w_tp = _safe_exp_scaled_f32(True, _ord64_to_f32(tau_p), row_max, t_f)
        w_tp_q = tl.maximum(_w_to_q30_i64(w_tp), z64 + 1)
        rem_q = tl.maximum(tgt_q - new_gt, z64 + 1)
        eq_p = (rem_q + w_tp_q - 1) // w_tp_q
        if HAS_TOPK:
            tau_k = tl.load(TAU_K_ptr + pid_b).to(tl.int64)
            eq_k = tl.load(EQ_K_ptr + pid_b).to(tl.int64)
            eq_p = tl.where(tau_p == tau_k, tl.minimum(eq_p, eq_k), eq_p)
        tl.store(TAU_P_ptr + pid_b, tau_p)
        tl.store(EQ_P_ptr + pid_b, eq_p)

@triton.jit
def _triton_cdf_split_kernel(
    LOGITS_ptr, R_MAX_ptr, R_HFIN_ptr, R_MAXO_ptr, TAU_P_ptr, S_GT_MASS_ptr, S_EQ_CNT_ptr,
    temp_f32, min_p_f32, V, N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-CTA split-V exact Q30 mass (> tau_p) and tie count (== tau_p) pass (0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, pid_s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    out_o = pid_b * N_SPLITS + pid_s
    if tl.load(R_HFIN_ptr + pid_b) == 0:
        tl.store(S_GT_MASS_ptr + out_o, z64)
        tl.store(S_EQ_CNT_ptr + out_o, z64)
        return
    row_max = tl.load(R_MAX_ptr + pid_b).to(tl.float32)
    max_ord = tl.load(R_MAXO_ptr + pid_b).to(tl.int64)
    tau_p = tl.load(TAU_P_ptr + pid_b).to(tl.int64)
    t_f = tl.full((), 0.0, dtype=tl.float32) + temp_f32
    mp_f = tl.full((), 0.0, dtype=tl.float32) + min_p_f32

    v64 = z64 + V
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    gt_mass, eq_cnt = z64, z64

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        fin_m = m_v & _is_fin_f32(x)
        ox = _f32_to_ord64(tl.where(fin_m, x, zero))
        gt_m = fin_m & (ox > tau_p)
        eq_m = fin_m & (ox == tau_p)
        if tl.sum(tl.where(gt_m, 1, 0), axis=0) > 0:
            w = _safe_exp_scaled_f32(gt_m, x, row_max, t_f)
            keep = gt_m & ((ox == max_ord) | (w >= mp_f))
            gt_mass = gt_mass + tl.sum(tl.where(keep, _w_to_q30_i64(w), z64), axis=0)
        eq_cnt = eq_cnt + tl.sum(tl.where(eq_m, 1, 0), axis=0).to(tl.int64)
        v0 += BLOCK_V

    tl.store(S_GT_MASS_ptr + out_o, gt_mass)
    tl.store(S_EQ_CNT_ptr + out_o, eq_cnt)

@triton.jit
def _triton_cdf_pick_kernel(
    LOGITS_ptr, STEP_IDX_ptr, R_MAX_ptr, R_HFIN_ptr, R_HBAD_ptr, R_MAXO_ptr,
    TAU_P_ptr, EQ_P_ptr, S_GT_MASS_ptr, S_EQ_CNT_ptr, OUT_TOK_ptr, HAS_NONFIN_ptr,
    seed_lo, seed_hi, temp_f32, min_p_f32, V, N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Locate unique winning split s* in O(N_SPLITS) then scan ONLY 1/N_SPLITS slice for exact CDF pick."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b = tl.program_id(0).to(tl.int64)
    has_nf = tl.load(R_HBAD_ptr + pid_b)
    if tl.load(R_HFIN_ptr + pid_b) == 0:
        tl.store(OUT_TOK_ptr + pid_b, z64)
        tl.store(HAS_NONFIN_ptr + pid_b, has_nf)
        return
    row_max = tl.load(R_MAX_ptr + pid_b).to(tl.float32)
    max_ord = tl.load(R_MAXO_ptr + pid_b).to(tl.int64)
    tau_p = tl.load(TAU_P_ptr + pid_b).to(tl.int64)
    eq_p = tl.load(EQ_P_ptr + pid_b).to(tl.int64)
    t_f = tl.full((), 0.0, dtype=tl.float32) + temp_f32
    mp_f = tl.full((), 0.0, dtype=tl.float32) + min_p_f32

    w_tp = _safe_exp_scaled_f32(True, _ord64_to_f32(tau_p), row_max, t_f)
    tp_ok = (tau_p == max_ord) | (w_tp >= mp_f)
    w_tp_q = tl.where(tp_ok, _w_to_q30_i64(w_tp), z64)

    s_ar = tl.arange(0, N_SPLITS).to(tl.int64)
    s_base = pid_b * N_SPLITS
    s_gt = tl.load(S_GT_MASS_ptr + s_base + s_ar).to(tl.int64)
    s_eq = tl.load(S_EQ_CNT_ptr + s_base + s_ar).to(tl.int64)
    eq_end = tl.cumsum(s_eq, axis=0)
    eq_bef = eq_end - s_eq
    eq_rem = tl.maximum(eq_p - eq_bef, z64)
    eq_take = tl.minimum(eq_rem, s_eq)
    s_mass = s_gt + eq_take * w_tp_q

    z_nuc_q = tl.sum(s_mass, axis=0)
    step_v = tl.load(STEP_IDX_ptr + pid_b).to(tl.int64)
    u_q = _philox4x32_10_u24_q(
        z64 + seed_lo, z64 + seed_hi,
        step_v & 4294967295, (step_v >> 32) & 4294967295, pid_b & 4294967295, z64,
    )
    thresh_q = _mul_q24_floor_i64(z_nuc_q, u_q)
    s_cum = tl.cumsum(s_mass, axis=0)
    hit_s = (s_mass > 0) & (s_cum > thresh_q)
    s_win = tl.min(tl.where(hit_s, s_ar, z64 + N_SPLITS), axis=0)
    s_last = tl.max(tl.where(s_mass > 0, s_ar, z64), axis=0)
    s_sel = tl.where(s_win < N_SPLITS, s_win, s_last)
    cum_q = tl.sum(tl.where(s_ar == s_sel, s_cum - s_mass, z64), axis=0)
    eq_seen = tl.sum(tl.where(s_ar == s_sel, eq_bef, z64), axis=0)

    v64 = z64 + V
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = s_sel * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    big_v = v64 + 1
    picked, pick_tok, last_tok = False, z64, z64

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        fin_m = m_v & _is_fin_f32(x)
        ox = _f32_to_ord64(tl.where(fin_m, x, zero))
        is_eq = tl.where(fin_m & (ox == tau_p), 1, 0)
        rk = eq_seen + tl.cumsum(is_eq, axis=0).to(tl.int64) - 1
        eq_seen = eq_seen + tl.sum(is_eq, axis=0).to(tl.int64)
        in_p = fin_m & ((ox > tau_p) | ((is_eq != 0) & (rk < eq_p)))
        w = _safe_exp_scaled_f32(in_p, x, row_max, t_f)
        keep = in_p & ((ox == max_ord) | (w >= mp_f))
        w_q = tl.where(keep, _w_to_q30_i64(w), z64)
        pos = keep & (w_q > 0)
        has_p = tl.sum(tl.where(pos, 1, 0), axis=0) > 0
        last_tok = tl.where(has_p, tl.max(tl.where(pos, offs, z64), axis=0), last_tok)
        cw = tl.sum(w_q, axis=0)
        if (not picked) & (cum_q + cw > thresh_q) & has_p:
            hm = pos & (cum_q + tl.cumsum(w_q, axis=0) > thresh_q)
            if tl.sum(tl.where(hm, 1, 0), axis=0) > 0:
                pick_tok = tl.min(tl.where(hm, offs, big_v), axis=0)
                picked = True
        cum_q = cum_q + cw
        v0 += BLOCK_V

    tl.store(OUT_TOK_ptr + pid_b, tl.where(picked, pick_tok, last_tok))
    tl.store(HAS_NONFIN_ptr + pid_b, has_nf)
'''
