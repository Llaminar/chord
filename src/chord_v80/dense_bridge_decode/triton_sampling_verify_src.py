# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded ``sm_89``/``sm_80`` pure-FP32 Triton speculative-verify kernel (0 .f64, 0 Kulisch, 0/0/0 spills).

Uses deterministic pure-FP32 ``exp((x - max_x) / T)`` with exact associative Q30 ``int64`` row
normalizers and residual/bonus CDF inverse-transform sampling (order-invariant across permutations
and full-vs-sliced draft support, exact intra-backend batch invariance, zero ``.f64`` instructions).
"""

from __future__ import annotations

__all__ = ["TRITON_SPEC_VERIFY_KERNEL_SRC"]

TRITON_SPEC_VERIFY_KERNEL_SRC: str = '''
@triton.jit
def _row_max_zq_f32(ptr_base, V_len, t_f32, BLOCK_V: tl.constexpr):
    """Pure-FP32 row max + exact associative Q30 int64 partition sum (0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    v64, v_ar = z64 + V_len, tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    big_v = v64 + 1
    has_bad, has_fin, mx, best_i = False, False, ninf, z64
    for v0 in range(0, V_len, BLOCK_V):
        offs = (z64 + v0) + v_ar
        m_v = offs < v64
        x = tl.load(ptr_base + offs, mask=m_v, other=ninf).to(tl.float32)
        has_bad = has_bad | (tl.sum(tl.where(m_v & _is_bad_logit_f32(x), 1, 0), axis=0) > 0)
        fin_m = m_v & _is_fin_f32(x)
        c_has = tl.sum(tl.where(fin_m, 1, 0), axis=0) > 0
        if c_has:
            x_s = tl.where(fin_m, x, ninf)
            cm = tl.max(x_s, axis=0)
            ci = tl.min(tl.where(fin_m & (x_s == cm), offs, big_v), axis=0)
            take = tl.where(has_fin, (cm > mx) | ((cm == mx) & (ci < best_i)), True)
            mx, best_i, has_fin = tl.where(take, cm, mx), tl.where(take, ci, best_i), True
    z_q = z64
    mx_f = tl.where(has_fin, mx, tl.full((), 0.0, dtype=tl.float32))
    if has_fin:
        for v0 in range(0, V_len, BLOCK_V):
            offs = (z64 + v0) + v_ar
            m_v = offs < v64
            x = tl.load(ptr_base + offs, mask=m_v, other=ninf).to(tl.float32)
            w_v = _safe_exp_scaled_f32(m_v & _is_fin_f32(x), x, mx_f, t_f32)
            z_q = z_q + tl.sum(_w_to_q30_i64(w_v), axis=0)
    inv_q30 = tl.full((), 9.313225746154785e-10, dtype=tl.float32)
    z_f = tl.maximum(z_q.to(tl.float32) * inv_q30, tl.full((), 1.0, dtype=tl.float32))
    return mx_f, z_f, best_i, has_fin, has_bad

@triton.jit
def _chunk_pq_probs_f32(
    offs, m_v, TARGET_ptr, t_base, p_mx, p_z, DRAFT_LOGITS_ptr, d_base,
    SUPPORT_IDX_ptr, sup_base, vd64, q_fin, q_mx, q_z, t_f32,
    IS_SLICED: tl.constexpr, BSEARCH_STEPS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    z64 = tl.full((), 0, dtype=tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    pr = tl.load(TARGET_ptr + t_base + offs, mask=m_v, other=ninf).to(tl.float32)
    pp = _safe_exp_scaled_f32(m_v & _is_fin_f32(pr), pr, p_mx, t_f32) / p_z
    if IS_SLICED:
        ls, hs = tl.zeros((BLOCK_V,), dtype=tl.int64), tl.full((BLOCK_V,), vd64, dtype=tl.int64)
        for _ in range(BSEARCH_STEPS):
            ms = (ls + hs) >> 1
            ok_m = ms < vd64
            sv_v = tl.load(SUPPORT_IDX_ptr + sup_base + tl.where(ok_m, ms, z64), mask=ok_m, other=0).to(tl.int64)
            gr = ok_m & (sv_v < offs)
            ls, hs = tl.where(gr, ms + 1, ls), tl.where(gr, hs, ms)
        ins = m_v & (ls < vd64)
        sv_e = tl.load(SUPPORT_IDX_ptr + sup_base + tl.where(ins, ls, z64), mask=ins, other=-1).to(tl.int64)
        hv = ins & (sv_e == offs)
        qr = tl.load(DRAFT_LOGITS_ptr + d_base + tl.where(hv, ls, z64), mask=hv, other=ninf).to(tl.float32)
        qm = hv & _is_fin_f32(qr)
    else:
        qr = tl.load(DRAFT_LOGITS_ptr + d_base + offs, mask=m_v, other=ninf).to(tl.float32)
        qm = m_v & _is_fin_f32(qr)
    qp = _safe_exp_scaled_f32(tl.where(q_fin, qm, False), qr, q_mx, t_f32) / q_z
    return pp, qp

@triton.jit
def _cdf_q30_chunk_step(offs, w_q, thresh_q, cum_q, picked, ptok, ltok, big_v, z64):
    pos = w_q > 0
    has_p = tl.sum(tl.where(pos, 1, 0), axis=0) > 0
    cw = tl.sum(w_q, axis=0)
    ltok = tl.where(has_p, tl.max(tl.where(pos, offs, z64), axis=0), ltok)
    if (not picked) & (cum_q + cw > thresh_q) & has_p:
        hm = pos & (cum_q + tl.cumsum(w_q, axis=0) > thresh_q)
        if tl.sum(tl.where(hm, 1, 0), axis=0) > 0:
            ptok, picked = tl.min(tl.where(hm, offs, big_v), axis=0), True
    return cum_q + cw, picked, ptok, ltok

@triton.jit
def _triton_spec_verify_sample_kernel(
    TARGET_ptr, DRAFT_TOK_ptr, DRAFT_LOGITS_ptr, SUPPORT_IDX_ptr, STEP_IDX_ptr,
    OUT_TOK_ptr, N_EMITTED_ptr, N_ACCEPTED_ptr, HAS_NONFIN_ptr,
    seed_lo, seed_hi, temp_f32, V, V_draft, Gamma,
    DO_SAMPLE: tl.constexpr, IS_SLICED: tl.constexpr, BSEARCH_STEPS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Pure-FP32 + Q30 int64 batched speculative-verify kernel (0 .f64, 0 Kulisch, 0/0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, v64, vd64, g64 = tl.program_id(0).to(tl.int64), z64 + V, z64 + V_draft, z64 + Gamma
    gp1 = g64 + 1
    zero = tl.full((), 0.0, dtype=tl.float32)
    t_f = (zero + temp_f32) if DO_SAMPLE else tl.full((), 1.0, dtype=tl.float32)
    step_v = tl.load(STEP_IDX_ptr + pid_b).to(tl.int64)
    c0, c1, c2 = step_v & 4294967295, (step_v >> 32) & 4294967295, pid_b & 4294967295
    sl64, sh64 = z64 + seed_lo, z64 + seed_hi
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    big_v, sup_base = v64 + 1, pid_b * vd64
    has_bad, rejected, n_acc, n_emit, sup_bad = False, False, z64, z64, False

    if IS_SLICED:
        for s0 in range(0, V_draft, BLOCK_V):
            so = (z64 + s0) + v_ar
            ms = so < vd64
            sv = tl.load(SUPPORT_IDX_ptr + sup_base + so, mask=ms, other=0).to(tl.int64)
            mp = ms & (so > 0)
            pv = tl.load(SUPPORT_IDX_ptr + sup_base + tl.where(mp, so - 1, z64), mask=mp, other=-1).to(tl.int64)
            sup_bad = sup_bad | (tl.sum(tl.where(ms & ((sv < 0) | (sv >= v64) | (mp & (sv <= pv))), 1, 0), axis=0) > 0)
        has_bad = has_bad | sup_bad

    for k in range(0, Gamma):
        if not rejected:
            k64 = z64 + k
            t_base, d_base = (pid_b * gp1 + k64) * v64, (pid_b * g64 + k64) * vd64
            d_tok = tl.load(DRAFT_TOK_ptr + pid_b * g64 + k64).to(tl.int64)
            p_mx, p_z, p_arg, p_fin, p_bad = _row_max_zq_f32(TARGET_ptr + t_base, V, t_f, BLOCK_V)
            has_bad = has_bad | p_bad | tl.where(p_fin, False, True)
            if not DO_SAMPLE:
                if p_fin & tl.where(sup_bad, False, True) & (d_tok == p_arg):
                    tl.store(OUT_TOK_ptr + pid_b * gp1 + k64, d_tok)
                    n_acc, n_emit = n_acc + 1, k64 + 1
                else:
                    tl.store(OUT_TOK_ptr + pid_b * gp1 + k64, tl.where(p_fin, p_arg, z64))
                    n_emit, rejected = k64 + 1, True
            else:
                q_mx, q_z, _, q_fin_r, q_bad = _row_max_zq_f32(DRAFT_LOGITS_ptr + d_base, V_draft, t_f, BLOCK_V)
                has_bad = has_bad | q_bad | tl.where(q_fin_r, False, True)
                q_fin = q_fin_r & tl.where(sup_bad, False, True)
                dt_ok = (d_tok >= 0) & (d_tok < v64)
                p_raw = tl.load(TARGET_ptr + t_base + tl.where(dt_ok, d_tok, z64)).to(tl.float32)
                p_ok = p_fin & dt_ok & _is_fin_f32(p_raw)
                if IS_SLICED:
                    lo_d, hi_d = z64, vd64
                    for _ in range(BSEARCH_STEPS):
                        mid_d = (lo_d + hi_d) >> 1
                        ok_d = mid_d < vd64
                        sv = tl.load(SUPPORT_IDX_ptr + sup_base + tl.where(ok_d, mid_d, z64)).to(tl.int64)
                        go_r = ok_d & (sv < d_tok)
                        lo_d, hi_d = tl.where(go_r, mid_d + 1, lo_d), tl.where(go_r, hi_d, mid_d)
                    in_s = (lo_d < vd64) & tl.where(sup_bad, False, True)
                    sv_f = tl.load(SUPPORT_IDX_ptr + sup_base + tl.where(in_s, lo_d, z64)).to(tl.int64)
                    hit_d = in_s & (sv_f == d_tok)
                    q_raw = tl.load(DRAFT_LOGITS_ptr + d_base + tl.where(hit_d, lo_d, z64)).to(tl.float32)
                    q_hit = q_fin & hit_d & _is_fin_f32(q_raw)
                else:
                    q_raw = tl.load(DRAFT_LOGITS_ptr + d_base + tl.where(dt_ok, d_tok, z64)).to(tl.float32)
                    q_hit = q_fin & dt_ok & _is_fin_f32(q_raw)
                p_rep = _safe_exp_scaled_f32(p_ok, p_raw, p_mx, t_f) / p_z
                q_rep = _safe_exp_scaled_f32(q_hit, q_raw, q_mx, t_f) / q_z
                u_acc = _philox4x32_10_u01_f32(sl64, sh64, c0, c1, c2, 1073741824 | k64, False)
                acc_ok = p_fin & (p_rep > zero) & (q_rep > zero) & ((p_rep >= q_rep) | (u_acc * q_rep < p_rep))
                if acc_ok:
                    tl.store(OUT_TOK_ptr + pid_b * gp1 + k64, d_tok)
                    n_acc, n_emit = n_acc + 1, k64 + 1
                else:
                    r_max = zero
                    if p_fin:
                        for v0 in range(0, V, BLOCK_V):
                            offs = (z64 + v0) + v_ar
                            pp, qp = _chunk_pq_probs_f32(
                                offs, offs < v64, TARGET_ptr, t_base, p_mx, p_z, DRAFT_LOGITS_ptr, d_base,
                                SUPPORT_IDX_ptr, sup_base, vd64, q_fin, q_mx, q_z, t_f,
                                IS_SLICED, BSEARCH_STEPS, BLOCK_V,
                            )
                            r_max = tl.maximum(r_max, tl.max(tl.maximum(pp - qp, zero), axis=0))
                    use_res = r_max > zero
                    r_den = tl.where(use_res, r_max, tl.full((), 1.0, dtype=tl.float32))
                    z_eff_q = z64
                    if p_fin:
                        for v0 in range(0, V, BLOCK_V):
                            offs = (z64 + v0) + v_ar
                            pp, qp = _chunk_pq_probs_f32(
                                offs, offs < v64, TARGET_ptr, t_base, p_mx, p_z, DRAFT_LOGITS_ptr, d_base,
                                SUPPORT_IDX_ptr, sup_base, vd64, q_fin, q_mx, q_z, t_f,
                                IS_SLICED, BSEARCH_STEPS, BLOCK_V,
                            )
                            w_v = tl.where(use_res, tl.maximum(pp - qp, zero) / r_den, pp * p_z)
                            z_eff_q = z_eff_q + tl.sum(_w_to_q30_i64(w_v), axis=0)
                    u_res_q = _philox4x32_10_u24_q(sl64, sh64, c0, c1, c2, 2147483648 | k64)
                    thr_q = _mul_q24_floor_i64(z_eff_q, u_res_q)
                    cum_q, picked, ptok, ltok = z64, False, z64, z64
                    if p_fin:
                        for v0 in range(0, V, BLOCK_V):
                            offs = (z64 + v0) + v_ar
                            pp, qp = _chunk_pq_probs_f32(
                                offs, offs < v64, TARGET_ptr, t_base, p_mx, p_z, DRAFT_LOGITS_ptr, d_base,
                                SUPPORT_IDX_ptr, sup_base, vd64, q_fin, q_mx, q_z, t_f,
                                IS_SLICED, BSEARCH_STEPS, BLOCK_V,
                            )
                            w_q = _w_to_q30_i64(tl.where(use_res, tl.maximum(pp - qp, zero) / r_den, pp * p_z))
                            cum_q, picked, ptok, ltok = _cdf_q30_chunk_step(
                                offs, w_q, thr_q, cum_q, picked, ptok, ltok, big_v, z64
                            )
                    tl.store(OUT_TOK_ptr + pid_b * gp1 + k64, tl.where(p_fin, tl.where(picked, ptok, ltok), z64))
                    n_emit, rejected = k64 + 1, True

    if not rejected:
        t_base = (pid_b * gp1 + g64) * v64
        p_mx, _, p_arg, p_fin, p_bad = _row_max_zq_f32(TARGET_ptr + t_base, V, t_f, BLOCK_V)
        no_pfin = tl.where(p_fin, False, True)
        has_bad = has_bad | p_bad | no_pfin
        if (not DO_SAMPLE) | no_pfin:
            tl.store(OUT_TOK_ptr + pid_b * gp1 + g64, tl.where(p_fin, p_arg, z64))
        else:
            u_bon_q = _philox4x32_10_u24_q(sl64, sh64, c0, c1, c2, 3221225472 | g64)
            z_b_q = z64
            for v0 in range(0, V, BLOCK_V):
                offs = (z64 + v0) + v_ar
                m_v = offs < v64
                pr = tl.load(TARGET_ptr + t_base + offs, mask=m_v, other=ninf).to(tl.float32)
                w_v = _safe_exp_scaled_f32(m_v & _is_fin_f32(pr), pr, p_mx, t_f)
                z_b_q = z_b_q + tl.sum(_w_to_q30_i64(w_v), axis=0)
            thr_q = _mul_q24_floor_i64(z_b_q, u_bon_q)
            cum_q, picked, ptok, ltok = z64, False, z64, z64
            for v0 in range(0, V, BLOCK_V):
                offs = (z64 + v0) + v_ar
                m_v = offs < v64
                pr = tl.load(TARGET_ptr + t_base + offs, mask=m_v, other=ninf).to(tl.float32)
                w_q = _w_to_q30_i64(_safe_exp_scaled_f32(m_v & _is_fin_f32(pr), pr, p_mx, t_f))
                cum_q, picked, ptok, ltok = _cdf_q30_chunk_step(
                    offs, w_q, thr_q, cum_q, picked, ptok, ltok, big_v, z64
                )
            tl.store(OUT_TOK_ptr + pid_b * gp1 + g64, tl.where(picked, ptok, ltok))
        n_emit = gp1

    for k_pad in range(0, Gamma + 1):
        if (z64 + k_pad) >= n_emit:
            tl.store(OUT_TOK_ptr + pid_b * gp1 + (z64 + k_pad), tl.full((), -1, dtype=tl.int64))
    tl.store(N_EMITTED_ptr + pid_b, n_emit)
    tl.store(N_ACCEPTED_ptr + pid_b, n_acc)
    tl.store(HAS_NONFIN_ptr + pid_b, tl.where(has_bad, 1, 0).to(tl.int8))
'''
