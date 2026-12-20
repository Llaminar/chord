# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Persistent 1-launch Triton megakernel source & loader for Adaptive Envelope Attention."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import atomic_write_text

_TRITON_ADAPTIVE_KERNEL_SRC = '''# Auto-materialized persistent Triton megakernel for chord_v80.adaptive_retrieval
import triton
import triton.language as tl


@triton.jit
def _triton_adaptive_envelope_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    seg_s_ptr,
    q_pos_ptr,
    q_norm_ptr,
    q_pnorm_ptr,
    lo_ptr,
    hi_ptr,
    mk_ptr,
    mv_ptr,
    rad_ptr,
    rho_ptr,
    fin_ptr,
    cnt_ptr,
    ns_ptr,
    lc_ptr,
    rc_ptr,
    lvl_w_ptr,
    lvl_off_ptr,
    lvl_cap_ptr,
    lvl_q_ptr,
    out_ptr,
    cert_ptr,
    unres_ptr,
    best_ptr,
    mcu_ptr,
    eta_ptr,
    sp_ptr,
    tv_ptr,
    kl_ptr,
    opens_ptr,
    splits_ptr,
    evals_ptr,
    sc_idx_ptr,
    sc_vis_ptr,
    sc_pl_ptr,
    sc_pu_ptr,
    sc_u_ptr,
    sc_l_ptr,
    sc_mdot_ptr,
    sc_ns_ptr,
    sc_cnt_ptr,
    sc_fin_ptr,
    sc_sel_ptr,
    sc_cidx_ptr,
    sc_cvis_ptr,
    sc_cl_ptr,
    sc_cu_ptr,
    bsz,
    h_q,
    h_kv,
    g_rep,
    q_len,
    t_kv,
    d_k,
    d_v,
    m_cap,
    half_r,
    n_levels,
    s_tok,
    w_sz,
    p_sz,
    b_open,
    inv_sqrt_d,
    c_dot,
    c_norm_mul,
    tiny_pad,
    eps_w,
    use_safe_prune: tl.constexpr,
    compute_certs: tl.constexpr,
    use_pair: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    MAX_F: tl.constexpr,
):
    """Persistent 1-launch resident megakernel: sinks + local + all nl levels + page open + certs."""
    pid_bh = tl.program_id(0)
    pid_q = tl.program_id(1)
    n_q_ctas = tl.num_programs(1)
    cta_id = pid_bh * n_q_ctas + pid_q
    sc_base = cta_id * MAX_F

    b = pid_bh // h_q
    hq = pid_bh % h_q
    hkv = hq // g_rep
    kv_bh = b * h_kv + hkv

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < d_k
    dv_mask = d_offs < d_v
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < half_r
    rot_eff = 2 * half_r
    nope_mask = (d_offs >= rot_eff) & d_mask

    for qi in range(pid_q, q_len, n_q_ctas):
        q_row_off = ((b * h_q + hq) * q_len + qi) * d_k
        q_vec = tl.load(q_ptr + q_row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        q_abs = tl.abs(q_vec)
        q_bad = tl.sum(tl.where(d_mask & (q_vec != q_vec), 1, 0), axis=0) > 0
        q_inf = tl.sum(tl.where(d_mask & (q_abs == float("inf")), 1, 0), axis=0) > 0
        q_fin = ~(q_bad | q_inf)
        row_bad = ~q_fin

        q_norm = tl.load(q_norm_ptr + (b * h_q + hq) * q_len + qi).to(tl.float32)
        if use_pair:
            q_pn = tl.load(
                q_pnorm_ptr + ((b * h_q + hq) * q_len + qi) * half_r + r_offs, mask=r_mask, other=0.0
            ).to(tl.float32)
            q_r0 = tl.load(q_ptr + q_row_off + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            q_r1 = tl.load(q_ptr + q_row_off + half_r + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            q_r0_abs = tl.abs(q_r0)
            q_r1_abs = tl.abs(q_r1)
        else:
            q_pn = tl.zeros((BLOCK_R,), dtype=tl.float32)
            q_r0 = tl.zeros((BLOCK_R,), dtype=tl.float32)
            q_r1 = tl.zeros((BLOCK_R,), dtype=tl.float32)
            q_r0_abs = tl.zeros((BLOCK_R,), dtype=tl.float32)
            q_r1_abs = tl.zeros((BLOCK_R,), dtype=tl.float32)

        ss = tl.load(seg_s_ptr + b * q_len + qi)
        qpos = tl.load(q_pos_ptr + b * q_len + qi)
        m_len = tl.maximum(qpos - ss + 1, 1)
        h_sinks = tl.minimum(tl.maximum(m_len - w_sz, 0), s_tok)
        n_pages = tl.maximum(m_len - w_sz - s_tok, 0) // p_sz
        rem_base = ss + h_sinks
        rem_end = rem_base + n_pages * p_sz

        m_cur = tl.full((), -float("inf"), dtype=tl.float32)
        z_cur = tl.zeros((), dtype=tl.float32)
        o_cur = tl.zeros((BLOCK_D,), dtype=tl.float32)
        best_lb = tl.full((), -float("inf"), dtype=tl.float32)
        max_cu = tl.full((), -float("inf"), dtype=tl.float32)
        max_sp = tl.zeros((), dtype=tl.float32)
        log_h_m = tl.full((), -float("inf"), dtype=tl.float32)
        log_h_s = tl.zeros((), dtype=tl.float32)
        row_opens = tl.zeros((), dtype=tl.int64)
        q_splits = tl.zeros((), dtype=tl.int64)
        q_evals = tl.zeros((), dtype=tl.int64)

        # Step A1: Direct Sinks [ss, ss + h_sinks)
        for si in range(0, h_sinks):
            kpos = tl.minimum(tl.maximum(ss + si, 0), t_kv - 1)
            kv_off = (kv_bh * t_kv + kpos) * d_k
            vv_off = (kv_bh * t_kv + kpos) * d_v
            kv = tl.load(k_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            vv = tl.load(v_ptr + vv_off + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
            raw = tl.sum(q_vec * kv, axis=0)
            adot = tl.sum(q_abs * tl.abs(kv), axis=0)
            fin_kv = (raw == raw) & (tl.abs(raw) != float("inf")) & (adot == adot) & (adot != float("inf"))
            v_bad = tl.sum(tl.where(dv_mask & ((vv != vv) | (tl.abs(vv) == float("inf"))), 1, 0), axis=0) > 0
            row_bad = row_bad | (~fin_kv) | v_bad
            rlb = tl.where(fin_kv, raw - (c_dot * adot + tiny_pad), -float("inf"))
            best_lb = tl.maximum(best_lb, rlb)
            lg = raw * inv_sqrt_d
            m_new = tl.maximum(m_cur, lg)
            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
            a_blk = tl.exp(lg - m_safe)
            z_cur = a_cur * z_cur + a_blk
            o_cur = a_cur * o_cur + a_blk * vv
            m_cur = m_safe

        # Step A2: Local Window [rem_end, qpos]
        loc_cnt = qpos - rem_end + 1
        for li in range(0, loc_cnt):
            kpos = tl.minimum(tl.maximum(rem_end + li, 0), t_kv - 1)
            kv_off = (kv_bh * t_kv + kpos) * d_k
            vv_off = (kv_bh * t_kv + kpos) * d_v
            kv = tl.load(k_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            vv = tl.load(v_ptr + vv_off + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
            raw = tl.sum(q_vec * kv, axis=0)
            adot = tl.sum(q_abs * tl.abs(kv), axis=0)
            fin_kv = (raw == raw) & (tl.abs(raw) != float("inf")) & (adot == adot) & (adot != float("inf"))
            v_bad = tl.sum(tl.where(dv_mask & ((vv != vv) | (tl.abs(vv) == float("inf"))), 1, 0), axis=0) > 0
            row_bad = row_bad | (~fin_kv) | v_bad
            rlb = tl.where(fin_kv, raw - (c_dot * adot + tiny_pad), -float("inf"))
            best_lb = tl.maximum(best_lb, rlb)
            lg = raw * inv_sqrt_d
            m_new = tl.maximum(m_cur, lg)
            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
            a_blk = tl.exp(lg - m_safe)
            z_cur = a_cur * z_cur + a_blk
            o_cur = a_cur * o_cur + a_blk * vv
            m_cur = m_safe

        # Step B: Top-Down Level-by-Level Exact-Envelope Refinement (lvl = n_levels - 1 .. 0)
        n_carry = tl.zeros((), dtype=tl.int32)
        for step_i in range(0, n_levels):
            lvl = n_levels - 1 - step_i
            w_l = tl.load(lvl_w_ptr + lvl)
            off_l = tl.load(lvl_off_ptr + lvl)
            cap_l = tl.load(lvl_cap_ptr + lvl)
            q_j = tl.load(lvl_q_ptr + lvl).to(tl.int32)

            # Exact static roots for level `lvl` from `n_pages`
            n_cur = n_pages
            for _sub in range(0, lvl):
                n_cur = tl.maximum(n_cur - 2, 0) // 2
            n_older = tl.maximum(n_cur - 2, 0) // 2
            k_keep = n_cur - 2 * n_older
            blk_base = rem_base + (2 * n_older) * w_l

            for ci in range(0, n_carry):
                tl.store(sc_idx_ptr + sc_base + ci, tl.load(sc_cidx_ptr + sc_base + ci))
                tl.store(sc_vis_ptr + sc_base + ci, tl.load(sc_cvis_ptr + sc_base + ci))
                tl.store(sc_pl_ptr + sc_base + ci, tl.load(sc_cl_ptr + sc_base + ci))
                tl.store(sc_pu_ptr + sc_base + ci, tl.load(sc_cu_ptr + sc_base + ci))

            for s3 in range(0, 3):
                vis_s = s3 < k_keep
                b_st = blk_base + s3 * w_l
                sl_s = tl.minimum(tl.maximum(off_l + b_st // w_l, off_l), off_l + tl.maximum(cap_l - 1, 0))
                sl_s = tl.where(vis_s, sl_s, off_l)
                fpos = n_carry + s3
                tl.store(sc_idx_ptr + sc_base + fpos, sl_s)
                tl.store(sc_vis_ptr + sc_base + fpos, tl.where(vis_s, 1, 0))
                tl.store(sc_pl_ptr + sc_base + fpos, -float("inf"))
                tl.store(sc_pu_ptr + sc_base + fpos, float("inf"))

            n_f = n_carry + 3

            # Score every frontier slot in FP32 registers (exact box_ball_pair + Higham rounding!)
            for slot in range(0, n_f):
                f_i = tl.load(sc_idx_ptr + sc_base + slot)
                f_v_i = tl.load(sc_vis_ptr + sc_base + slot)
                cnt_s = tl.load(cnt_ptr + b * m_cap + f_i).to(tl.float32)
                f_v = (f_v_i != 0) & (cnt_s > 0.0)
                tl.store(sc_vis_ptr + sc_base + slot, tl.where(f_v, 1, 0))
                tl.store(sc_cnt_ptr + sc_base + slot, cnt_s)
                tl.store(sc_sel_ptr + sc_base + slot, 0)
                ns_s = tl.load(ns_ptr + b * m_cap + f_i)
                tl.store(sc_ns_ptr + sc_base + slot, ns_s)
                if f_v:
                    q_evals = q_evals + 1
                    n_off_k = (kv_bh * m_cap + f_i) * d_k
                    lo_v = tl.load(lo_ptr + n_off_k + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    hi_v = tl.load(hi_ptr + n_off_k + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    mk_v = tl.load(mk_ptr + n_off_k + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    rad_s = tl.load(rad_ptr + kv_bh * m_cap + f_i).to(tl.float32)
                    n_fin = tl.load(fin_ptr + kv_bh * m_cap + f_i) != 0

                    plo = q_vec * lo_v
                    phi = q_vec * hi_v
                    eu = tl.maximum(plo, phi)
                    el = tl.minimum(plo, phi)
                    eabs = q_abs * tl.maximum(tl.abs(lo_v), tl.abs(hi_v))

                    if use_pair:
                        rho_off = (kv_bh * m_cap + f_i) * half_r
                        rho_v = tl.load(rho_ptr + rho_off + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                        circ_u = q_pn * rho_v * c_norm_mul + tiny_pad
                        lo0 = tl.load(lo_ptr + n_off_k + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                        hi0 = tl.load(hi_ptr + n_off_k + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                        lo1 = tl.load(lo_ptr + n_off_k + half_r + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                        hi1 = tl.load(hi_ptr + n_off_k + half_r + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                        eu0 = tl.maximum(q_r0 * lo0, q_r0 * hi0)
                        el0 = tl.minimum(q_r0 * lo0, q_r0 * hi0)
                        ea0 = q_r0_abs * tl.maximum(tl.abs(lo0), tl.abs(hi0))
                        eu1 = tl.maximum(q_r1 * lo1, q_r1 * hi1)
                        el1 = tl.minimum(q_r1 * lo1, q_r1 * hi1)
                        ea1 = q_r1_abs * tl.maximum(tl.abs(lo1), tl.abs(hi1))
                        pbu = eu0 + eu1
                        pbl = el0 + el1
                        pab = ea0 + ea1
                        perr = c_dot * pab + tiny_pad
                        rtu = tl.minimum(pbu + perr, circ_u)
                        rtl = tl.maximum(pbl - perr, -circ_u)
                        rerr = (
                            c_dot * tl.sum(tl.where(r_mask, tl.maximum(tl.abs(rtu), tl.abs(rtl)), 0.0), axis=0)
                            + tiny_pad
                        )
                        rot_u = tl.sum(tl.where(r_mask, rtu, 0.0), axis=0) + rerr
                        rot_l = tl.sum(tl.where(r_mask, rtl, 0.0), axis=0) - rerr
                        if rot_eff < d_k:
                            n_abs = tl.sum(tl.where(nope_mask, eabs, 0.0), axis=0)
                            n_err = c_dot * n_abs + tiny_pad
                            u_box = (
                                rot_u
                                + tl.sum(tl.where(nope_mask, eu, 0.0), axis=0)
                                + n_err
                                + c_dot * (tl.abs(rot_u) + n_abs)
                            )
                            l_box = (
                                rot_l
                                + tl.sum(tl.where(nope_mask, el, 0.0), axis=0)
                                - n_err
                                - c_dot * (tl.abs(rot_l) + n_abs)
                            )
                        else:
                            u_box = rot_u
                            l_box = rot_l
                    else:
                        berr = c_dot * tl.sum(tl.where(d_mask, eabs, 0.0), axis=0) + tiny_pad
                        u_box = tl.sum(tl.where(d_mask, eu, 0.0), axis=0) + berr
                        l_box = tl.sum(tl.where(d_mask, el, 0.0), axis=0) - berr

                    mdot = tl.sum(q_vec * mk_v, axis=0)
                    merr = c_dot * tl.sum(q_abs * tl.abs(mk_v), axis=0) + tiny_pad
                    q_rad = q_norm * rad_s * c_norm_mul + tiny_pad
                    u_ball = (mdot + merr) + q_rad + tiny_pad
                    l_ball = (mdot - merr) - q_rad - tiny_pad
                    u_c = tl.minimum(u_box, u_ball)
                    l_c = tl.maximum(l_box, l_ball)
                    u_c = tl.minimum(u_c, tl.load(sc_pu_ptr + sc_base + slot))
                    l_c = tl.maximum(l_c, tl.load(sc_pl_ptr + sc_base + slot))
                    l_c = tl.minimum(l_c, u_c)
                    fin_ok = (
                        n_fin
                        & q_fin
                        & (u_c == u_c)
                        & (tl.abs(u_c) != float("inf"))
                        & (l_c == l_c)
                        & (tl.abs(l_c) != float("inf"))
                        & (mdot == mdot)
                        & (tl.abs(mdot) != float("inf"))
                    )
                    row_bad = row_bad | (~fin_ok)
                    u_out = tl.where(fin_ok, u_c, float("inf"))
                    l_out = tl.where(fin_ok, l_c, -float("inf"))
                    tl.store(sc_u_ptr + sc_base + slot, u_out)
                    tl.store(sc_l_ptr + sc_base + slot, l_out)
                    tl.store(sc_mdot_ptr + sc_base + slot, mdot)
                    tl.store(sc_fin_ptr + sc_base + slot, tl.where(fin_ok, 1, 0))
                else:
                    tl.store(sc_u_ptr + sc_base + slot, -float("inf"))
                    tl.store(sc_l_ptr + sc_base + slot, float("inf"))
                    tl.store(sc_mdot_ptr + sc_base + slot, 0.0)
                    tl.store(sc_fin_ptr + sc_base + slot, 0)

            # Branchless exact lexicographic top-q_j selection: (elig desc, u desc, ns asc) — ZERO argsort!
            n_sel = tl.zeros((), dtype=tl.int32)
            for _pick in range(0, q_j):
                best_s = tl.full((), -1, dtype=tl.int32)
                best_u = tl.full((), -float("inf"), dtype=tl.float32)
                best_ns = tl.full((), 4611686018427387903, dtype=tl.int64)
                for s in range(0, n_f):
                    fv = tl.load(sc_vis_ptr + sc_base + s) != 0
                    already = tl.load(sc_sel_ptr + sc_base + s) != 0
                    us = tl.load(sc_u_ptr + sc_base + s)
                    us_n = tl.where(us == 0.0, 0.0, us)
                    if use_safe_prune:
                        elig = fv & (~already) & (us_n >= best_lb)
                    else:
                        elig = fv & (~already)
                    ns_s = tl.load(sc_ns_ptr + sc_base + s)
                    better = elig & ((best_s < 0) | (us_n > best_u) | ((us_n == best_u) & (ns_s < best_ns)))
                    best_s = tl.where(better, s, best_s)
                    best_u = tl.where(better, us_n, best_u)
                    best_ns = tl.where(better, ns_s, best_ns)
                if best_s >= 0:
                    tl.store(sc_sel_ptr + sc_base + best_s, 1)
                    if lvl > 0:
                        sn_i = tl.load(sc_idx_ptr + sc_base + best_s)
                        lc_i = tl.load(lc_ptr + b * m_cap + sn_i)
                        rc_i = tl.load(rc_ptr + b * m_cap + sn_i)
                        ch_l = tl.load(sc_l_ptr + sc_base + best_s)
                        ch_u = tl.load(sc_u_ptr + sc_base + best_s)
                        cpos = 2 * n_sel
                        tl.store(sc_cidx_ptr + sc_base + cpos, lc_i)
                        tl.store(sc_cidx_ptr + sc_base + cpos + 1, rc_i)
                        tl.store(sc_cvis_ptr + sc_base + cpos, 1)
                        tl.store(sc_cvis_ptr + sc_base + cpos + 1, 1)
                        tl.store(sc_cl_ptr + sc_base + cpos, ch_l)
                        tl.store(sc_cl_ptr + sc_base + cpos + 1, ch_l)
                        tl.store(sc_cu_ptr + sc_base + cpos, ch_u)
                        tl.store(sc_cu_ptr + sc_base + cpos + 1, ch_u)
                        q_splits = q_splits + 1
                    n_sel = n_sel + 1

            # Merge closed cells ONCE with post-max-shift multiplicative cnt_f + update certs!
            for s in range(0, n_f):
                fv = tl.load(sc_vis_ptr + sc_base + s) != 0
                sel = tl.load(sc_sel_ptr + sc_base + s) != 0
                if fv & (~sel):
                    f_i = tl.load(sc_idx_ptr + sc_base + s)
                    cnt_s = tl.load(sc_cnt_ptr + sc_base + s)
                    mdot_s = tl.load(sc_mdot_ptr + sc_base + s)
                    mv_off = (kv_bh * m_cap + f_i) * d_v
                    mv_v = tl.load(mv_ptr + mv_off + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
                    mv_bad = (
                        tl.sum(tl.where(dv_mask & ((mv_v != mv_v) | (tl.abs(mv_v) == float("inf"))), 1, 0), axis=0) > 0
                    )
                    row_bad = row_bad | mv_bad
                    lg = mdot_s * inv_sqrt_d
                    m_new = tl.maximum(m_cur, lg)
                    m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
                    a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
                    a_blk = cnt_s * tl.exp(lg - m_safe)
                    z_cur = a_cur * z_cur + a_blk
                    o_cur = a_cur * o_cur + a_blk * mv_v
                    m_cur = m_safe
                    if compute_certs:
                        us = tl.load(sc_u_ptr + sc_base + s)
                        ls = tl.load(sc_l_ptr + sc_base + s)
                        fs = tl.load(sc_fin_ptr + sc_base + s) != 0
                        max_cu = tl.maximum(max_cu, us)
                        sp_s = tl.where(fs, tl.maximum(us - ls, 0.0) * inv_sqrt_d, float("inf"))
                        max_sp = tl.maximum(max_sp, sp_s)
                        if fs:
                            uh = us * inv_sqrt_d
                            has_prev = log_h_s > 0.0
                            hm_new = tl.where(has_prev, tl.maximum(log_h_m, uh), uh)
                            hm_safe = tl.where(tl.abs(hm_new) != float("inf"), hm_new, 0.0)
                            log_h_s = (
                                tl.where(has_prev, tl.exp(log_h_m - hm_safe), 0.0) * log_h_s
                                + cnt_s * tl.exp(uh - hm_safe)
                            )
                            log_h_m = hm_safe

            if lvl > 0:
                n_carry = 2 * n_sel
            else:
                row_opens = n_sel.to(tl.int64)
                for s in range(0, n_f):
                    if tl.load(sc_sel_ptr + sc_base + s) != 0:
                        op_st = tl.load(sc_ns_ptr + sc_base + s)
                        for pi in range(0, p_sz):
                            kpos = tl.minimum(tl.maximum(op_st + pi, 0), t_kv - 1)
                            kv_off = (kv_bh * t_kv + kpos) * d_k
                            vv_off = (kv_bh * t_kv + kpos) * d_v
                            kv = tl.load(k_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            vv = tl.load(v_ptr + vv_off + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
                            raw = tl.sum(q_vec * kv, axis=0)
                            adot = tl.sum(q_abs * tl.abs(kv), axis=0)
                            fin_kv = (
                                (raw == raw)
                                & (tl.abs(raw) != float("inf"))
                                & (adot == adot)
                                & (adot != float("inf"))
                            )
                            v_bad = (
                                tl.sum(tl.where(dv_mask & ((vv != vv) | (tl.abs(vv) == float("inf"))), 1, 0), axis=0)
                                > 0
                            )
                            row_bad = row_bad | (~fin_kv) | v_bad
                            rlb = tl.where(fin_kv, raw - (c_dot * adot + tiny_pad), -float("inf"))
                            best_lb = tl.maximum(best_lb, rlb)
                            lg = raw * inv_sqrt_d
                            m_new = tl.maximum(m_cur, lg)
                            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
                            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
                            a_blk = tl.exp(lg - m_safe)
                            z_cur = a_cur * z_cur + a_blk
                            o_cur = a_cur * o_cur + a_blk * vv
                            m_cur = m_safe

        # Finalize output & certificates
        z_safe = tl.maximum(z_cur, 1e-38)
        o_fin = o_cur / z_safe
        o_bad = (
            (z_cur != z_cur)
            | (tl.abs(z_cur) == float("inf"))
            | (z_cur <= 0.0)
            | (tl.sum(tl.where(dv_mask & ((o_fin != o_fin) | (tl.abs(o_fin) == float("inf"))), 1, 0), axis=0) > 0)
        )
        row_bad = row_bad | o_bad
        out_off = ((b * q_len + qi) * h_q + hq) * d_v
        tl.store(out_ptr + out_off + d_offs, o_fin, mask=dv_mask)

        stat_off = (b * h_q + hq) * q_len + qi
        tl.store(best_ptr + stat_off, best_lb)
        tl.store(opens_ptr + stat_off, row_opens)
        tl.atomic_add(splits_ptr, q_splits)
        tl.atomic_add(evals_ptr, q_evals)

        if compute_certs:
            tl.store(mcu_ptr + stat_off, max_cu)
            best_fin = (best_lb == best_lb) & (tl.abs(best_lb) != float("inf"))
            cert_h = (~row_bad) & best_fin & (max_cu < best_lb)
            tl.store(cert_ptr + stat_off, tl.where(cert_h, 1, 0))
            tl.store(unres_ptr + stat_off, tl.where(row_bad | (~cert_h), 1, 0))
            log_z0 = m_cur + tl.log(z_safe)
            has_h = log_h_s > 0.0
            log_h_val = log_h_m + tl.log(tl.maximum(log_h_s, 1e-38))
            diff_hz = tl.minimum(tl.maximum(log_h_val - log_z0, -80.0), 80.0)
            eta_raw = tl.where(has_h, tl.exp(diff_hz) * (1.0 + 8.0 * eps_w), 0.0)
            eta_c = tl.where(row_bad, 1.0, tl.minimum(tl.maximum(eta_raw, 0.0), 1.0))
            sp_c = tl.where(row_bad, float("inf"), max_sp * (1.0 + 4.0 * eps_w))
            sp_cl = tl.minimum(tl.maximum(sp_c, 0.0), 80.0)
            om_exp = tl.where(sp_cl <= 1e-4, sp_cl - 0.5 * sp_cl * sp_cl, 1.0 - tl.exp(-sp_cl))
            tv_raw = tl.minimum(tl.maximum(eta_c * om_exp * (1.0 + 4.0 * eps_w), 0.0), 1.0)
            tv_c = tl.where(row_bad, 1.0, tv_raw)
            kl_raw = tl.minimum(eta_c * sp_c, 2.0 * sp_c * tv_c) * (1.0 + 4.0 * eps_w)
            kl_c = tl.where(row_bad, float("inf"), kl_raw)
            tl.store(eta_ptr + stat_off, eta_c)
            tl.store(sp_ptr + stat_off, sp_c)
            tl.store(tv_ptr + stat_off, tv_c)
            tl.store(kl_ptr + stat_off, kl_c)
        else:
            tl.store(mcu_ptr + stat_off, float("inf"))
            tl.store(cert_ptr + stat_off, 0)
            tl.store(unres_ptr + stat_off, 1)
            tl.store(eta_ptr + stat_off, 1.0)
            tl.store(sp_ptr + stat_off, float("inf"))
            tl.store(tv_ptr + stat_off, 1.0)
            tl.store(kl_ptr + stat_off, float("inf"))
'''

_TRITON_ADR_MOD_CACHE: dict[str, Any] = {}


def _load_triton_adaptive_module() -> Any | None:
    """Lazily materialize & compile the 1-launch persistent Triton Adaptive Envelope megakernel."""
    if "mod" in _TRITON_ADR_MOD_CACHE:
        return _TRITON_ADR_MOD_CACHE["mod"]
    try:
        import triton  # noqa: F401
    except ImportError:
        _TRITON_ADR_MOD_CACHE["mod"] = None
        return None
    digest = hashlib.sha256(_TRITON_ADAPTIVE_KERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    kpath = Path(tempfile.gettempdir()) / f"chord_v80_triton_adaptive_{digest}.py"
    if not kpath.is_file():
        atomic_write_text(kpath, _TRITON_ADAPTIVE_KERNEL_SRC)
    spec = importlib.util.spec_from_file_location(f"_chord_triton_adaptive_{digest}", kpath)
    if spec is None or spec.loader is None:
        _TRITON_ADR_MOD_CACHE["mod"] = None
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_ADR_MOD_CACHE["mod"] = mod
    return mod


__all__ = ["_TRITON_ADAPTIVE_KERNEL_SRC", "_load_triton_adaptive_module"]
