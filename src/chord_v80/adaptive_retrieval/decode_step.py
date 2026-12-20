# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device single-step incremental decode execution across all 5 retrieval arms."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
)
from chord_v80.adaptive_retrieval.numerics import (
    _rotary_pair_norms_ub,
    _safe_l2_norm_ub,
)
from chord_v80.adaptive_retrieval.scoring import (
    _compute_static_dyadic_roots_for_chunk,
    _exact_dot_and_lb,
    _gather_kv_node_vec,
    _online_softmax_merge,
    score_envelopes_device_v80,
    stable_select_topw_device_v80,
)
from chord_v80.adaptive_retrieval.triton_adaptive_kernels import (
    can_use_triton_adaptive_cuda,
    run_triton_adaptive_decode_step_v80,
)
from chord_v80.adaptive_retrieval.triton_fixed_beam_kernels import (
    can_use_triton_fixed_beam_cuda,
    run_triton_fixed_beam_decode_step_v80,
)


def decode_step_body_v80(
    cache: Any,
    q_new: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    t_idx: int,
    m_total: int,
    cfg: AdaptiveDyadicConfigV80,
    dev: torch.device,
    work_dt: torch.dtype,
    eps_w: float,
    g_rep: int,
    inv_sqrt_d: float,
    c_dot: float,
    tiny_pad: float,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    q_sub = q_new.transpose(1, 2).to(dtype=work_dt).view(cache.bsz, cache.h_kv, g_rep, 1, cache.d_k)

    # ---- Dense exact decode (`B05` finiteness-checked, multi-doc & key_valid_mask aware!) ----
    if cfg.routing_mode == "dense_exact":
        k_pos = torch.arange(m_total, device=dev, dtype=torch.int64).view(1, 1, 1, 1, m_total)
        valid = k_pos >= cache.run_start.view(cache.bsz, 1, 1, 1, 1)
        if cache.has_key_mask:
            valid = valid & cache.key_valid_cache[:, :m_total].view(cache.bsz, 1, 1, 1, m_total)
        valid = valid.expand(cache.bsz, cache.h_kv, g_rep, 1, m_total)
        kf = (
            cache.k_cache[:, :, :m_total, :]
            .to(dtype=work_dt)
            .unsqueeze(2)
            .unsqueeze(3)
            .expand(-1, -1, g_rep, 1, -1, -1)
        )
        vf = (
            cache.v_cache[:, :, :m_total, :]
            .to(dtype=work_dt)
            .unsqueeze(2)
            .unsqueeze(3)
            .expand(-1, -1, g_rep, 1, -1, -1)
        )
        raw, raw_lb, k_bad = _exact_dot_and_lb(q_sub, kf, valid, c_dot, tiny_pad)
        v_bad = (valid & (~torch.isfinite(vf).all(dim=-1))).any(dim=-1)
        m_cur = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, cache.d_v), device=dev, dtype=work_dt)
        m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw * inv_sqrt_d, vf, valid)
        o_work = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_work.to(dtype=cache.dtype)
        row_bad = (
            (~torch.isfinite(q_sub).all(dim=-1))
            | k_bad
            | v_bad
            | (~torch.isfinite(z_cur.squeeze(-1)))
            | (z_cur.squeeze(-1) <= 0.0)
            | (~torch.isfinite(o_work).all(dim=-1))
            | (~torch.isfinite(o_cast).all(dim=-1))
        ).reshape(cache.bsz, cache.h_q, 1)
        br = raw_lb.amax(dim=-1).reshape(cache.bsz, cache.h_q, 1)
        zf = torch.zeros((cache.bsz, cache.h_q, 1), device=dev, dtype=work_dt)
        zi = torch.zeros((cache.bsz, cache.h_q, 1), device=dev, dtype=torch.int64)
        hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
        hist[0] = cache.bsz * cache.h_q
        cache.decode_hist.add_(hist)
        cert = (~row_bad) & torch.isfinite(br) if cfg.compute_certificates else torch.zeros_like(row_bad)
        unres = row_bad | (~cert)
        return o_cast.reshape(cache.bsz, cache.h_q, 1, cache.d_v).transpose(1, 2), AdaptiveAttentionStatsV80(
            argmax_certified=cert,
            row_unresolved=unres,
            best_exact_raw=br,
            max_closed_u=torch.full_like(br, float("-inf") if cfg.compute_certificates else float("inf")),
            eta_ub=torch.where(unres, torch.ones_like(zf), zf),
            max_closed_spread=torch.where(unres, torch.full_like(zf, float("inf")), zf),
            tv_bound=torch.where(unres, torch.ones_like(zf), zf),
            kl_bound=torch.where(unres, torch.full_like(zf, float("inf")), zf),
            opened_pages=zi,
            opened_histogram=hist,
            histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
            total_splits=torch.zeros((), device=dev, dtype=torch.int64),
            total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
        )

    # ---- True O(log T) Incremental Carry-Chain Closure (Adaptive + Fixed K1/K9 + Beam K9!) ----
    cache._close_carry_chain_batched(t_idx)

    lay = cache.layout
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    b_open = cfg.extra_page_budget

    q_pos = torch.full((cache.bsz, 1), t_idx, device=dev, dtype=torch.int64)
    ss_q = cache.run_start.unsqueeze(1)
    if not cache.has_key_mask:
        if cfg.routing_mode == "adaptive_envelope" and can_use_triton_adaptive_cuda(
            q_new, cfg, lay, key_valid_mask=None
        ):
            env_tree = cache._as_adaptive_tree(ss_q, q_pos + 1, k_new, v_new)
            return run_triton_adaptive_decode_step_v80(cache, q_new, ss_q, q_pos, env_tree)
        if (
            cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9")
            and can_use_triton_fixed_beam_cuda(q_new, cfg, key_valid_mask=None)
        ):
            return run_triton_fixed_beam_decode_step_v80(cache, q_new, ss_q, q_pos)
    st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)

    m_cur = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 1), float("-inf"), device=dev, dtype=work_dt)
    z_cur = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 1), device=dev, dtype=work_dt)
    o_cur = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, cache.d_v), device=dev, dtype=work_dt)
    best_raw_lb = torch.full((cache.bsz, cache.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
    row_bad = ~torch.isfinite(q_sub).all(dim=-1)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    # 1. Direct Sinks
    if s_tok > 0:
        sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)
        s_vis = sink_ar < h_sinks.unsqueeze(-1)
        s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, m_total - 1))
        if cache.has_key_mask:
            s_vis = s_vis & cache.key_valid_cache.gather(1, s_pos.reshape(cache.bsz, s_tok)).view(cache.bsz, 1, s_tok)
        s_flat = s_pos.reshape(cache.bsz, 1, s_tok, 1)
        ks = (
            cache.k_cache.gather(2, s_flat.expand(cache.bsz, cache.h_kv, s_tok, cache.d_k))
            .to(dtype=work_dt)
            .view(cache.bsz, cache.h_kv, 1, 1, s_tok, cache.d_k)
            .expand(-1, -1, g_rep, -1, -1, -1)
        )
        vs = (
            cache.v_cache.gather(2, s_flat.expand(cache.bsz, cache.h_kv, s_tok, cache.d_v))
            .to(dtype=work_dt)
            .view(cache.bsz, cache.h_kv, 1, 1, s_tok, cache.d_v)
            .expand(-1, -1, g_rep, -1, -1, -1)
        )
        sv_exp = s_vis.view(cache.bsz, 1, 1, 1, s_tok).expand(-1, cache.h_kv, g_rep, -1, -1)
        raw_s, raw_s_lb, s_kbad = _exact_dot_and_lb(q_sub, ks, sv_exp, c_dot, tiny_pad)
        s_vbad = (sv_exp & (~torch.isfinite(vs).all(dim=-1))).any(dim=-1)
        row_bad = row_bad | s_kbad | s_vbad
        best_raw_lb = torch.maximum(best_raw_lb, raw_s_lb.amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs, sv_exp)

    # 2. Exact Local Window [rem_end, t_idx]
    max_loc = min(m_total, w_sz + p_sz - 1)
    loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
    loc_pos = rem_end.unsqueeze(-1) + loc_ar
    loc_vis = loc_pos <= q_pos.unsqueeze(-1)
    loc_safe = loc_pos.clamp(min=0, max=max(0, m_total - 1))
    if cache.has_key_mask:
        loc_vis = loc_vis & cache.key_valid_cache.gather(1, loc_safe.reshape(cache.bsz, max_loc)).view(
            cache.bsz, 1, max_loc
        )
    l_flat = loc_safe.reshape(cache.bsz, 1, max_loc, 1)
    kl = (
        cache.k_cache.gather(2, l_flat.expand(cache.bsz, cache.h_kv, max_loc, cache.d_k))
        .to(dtype=work_dt)
        .view(cache.bsz, cache.h_kv, 1, 1, max_loc, cache.d_k)
        .expand(-1, -1, g_rep, -1, -1, -1)
    )
    vl = (
        cache.v_cache.gather(2, l_flat.expand(cache.bsz, cache.h_kv, max_loc, cache.d_v))
        .to(dtype=work_dt)
        .view(cache.bsz, cache.h_kv, 1, 1, max_loc, cache.d_v)
        .expand(-1, -1, g_rep, -1, -1, -1)
    )
    lv_exp = loc_vis.view(cache.bsz, 1, 1, 1, max_loc).expand(-1, cache.h_kv, g_rep, -1, -1)
    raw_l, raw_l_lb, l_kbad = _exact_dot_and_lb(q_sub, kl, lv_exp, c_dot, tiny_pad)
    l_vbad = (lv_exp & (~torch.isfinite(vl).all(dim=-1))).any(dim=-1)
    row_bad = row_bad | l_kbad | l_vbad
    best_raw_lb = torch.maximum(best_raw_lb, raw_l_lb.amax(dim=-1))
    m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl, lv_exp)

    # ---- 3A: True Incremental Fixed K1 / K9 / Beam-2 K9 Decode (`B10`, `R2-07`, ZERO prefix rebuild!) ----
    if cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
        assert cache.fb_node_k is not None and cache.fb_node_v is not None and cache.fb_node_cnt is not None
        assert cache.node_start is not None and cache.node_left is not None and cache.node_right is not None
        bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0
        k_tot = cache.fb_k_tot
        nk_res = cache.fb_node_k[:, :, :, k_tot, :]
        carry_idx = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 2 * bw), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 2 * bw), device=dev, dtype=torch.bool)
        for lvl in range(lay.n_levels - 1, -1, -1):
            si = st_idx[lvl].view(cache.bsz, 1, 1, 1, 3).expand(cache.bsz, cache.h_kv, g_rep, 1, 3)
            sv = st_vis[lvl].view(cache.bsz, 1, 1, 1, 3).expand(cache.bsz, cache.h_kv, g_rep, 1, 3)
            f_idx = torch.cat((carry_idx, si), dim=-1) if bw > 0 else si
            f_vis = torch.cat((carry_vis, sv), dim=-1) if bw > 0 else sv
            if lvl > 0 and bw > 0:
                rk_f = _gather_kv_node_vec(nk_res, f_idx)
                r_sc = (q_sub.unsqueeze(-2) * rk_f).sum(dim=-1)
                # Exact V73 Beam-2 lowest-frontier-slot tie-breaking (`R2-07`)!
                slot_tie = (
                    torch.arange(int(f_idx.size(-1)), device=dev, dtype=torch.int64)
                    .view(1, 1, 1, 1, -1)
                    .expand_as(f_idx)
                )
                sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(r_sc, slot_tie, f_vis, bw)
                total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
                total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
                emit_vis = f_vis & (~sel_mask)
                sn_idx = f_idx.gather(-1, ch_slots).reshape(cache.bsz, -1)
                lc = cache.node_left.gather(1, sn_idx).reshape(cache.bsz, cache.h_kv, g_rep, 1, bw)
                rc = cache.node_right.gather(1, sn_idx).reshape(cache.bsz, cache.h_kv, g_rep, 1, bw)
                carry_idx = torch.cat((lc, rc), dim=-1)
                carry_vis = torch.cat((ch_val, ch_val), dim=-1)
            else:
                emit_vis = f_vis

            c_f = int(f_idx.size(-1))
            flat_n = f_idx.reshape(cache.bsz, cache.h_kv, g_rep * c_f)
            gk = cache.fb_node_k.gather(
                2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, cache.d_k)
            ).reshape(cache.bsz, cache.h_kv, g_rep, 1, c_f * (k_tot + 1), cache.d_k)
            gv = cache.fb_node_v.gather(
                2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, cache.d_v)
            ).reshape(cache.bsz, cache.h_kv, g_rep, 1, c_f * (k_tot + 1), cache.d_v)
            gc = cache.fb_node_cnt.gather(2, flat_n.unsqueeze(-1).expand(-1, -1, -1, k_tot + 1)).reshape(
                cache.bsz, cache.h_kv, g_rep, 1, c_f * (k_tot + 1)
            )
            gvis = emit_vis.unsqueeze(-1).expand(-1, -1, -1, -1, -1, k_tot + 1).reshape(
                cache.bsz, cache.h_kv, g_rep, 1, c_f * (k_tot + 1)
            ) & (gc > 0.0)
            g_raw = torch.einsum("bhgqd,bhgqcd->bhgqc", q_sub, gk)
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, g_raw * inv_sqrt_d, gv, gvis, mult_weights=gc
            )

        o_fin = (
            (o_cur / z_cur.clamp_min(1e-38))
            .reshape(cache.bsz, cache.h_q, 1, cache.d_v)
            .transpose(1, 2)
            .to(dtype=cache.dtype)
        )
        br = best_raw_lb.reshape(cache.bsz, cache.h_q, 1)
        step_hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
        step_hist[0] = cache.bsz * cache.h_q
        cache.decode_hist.add_(step_hist)
        return o_fin, AdaptiveAttentionStatsV80(
            argmax_certified=torch.zeros((cache.bsz, cache.h_q, 1), device=dev, dtype=torch.bool),
            row_unresolved=torch.ones((cache.bsz, cache.h_q, 1), device=dev, dtype=torch.bool),
            best_exact_raw=br,
            max_closed_u=torch.full_like(br, float("inf")),
            eta_ub=torch.ones((cache.bsz, cache.h_q, 1), device=dev, dtype=work_dt),
            max_closed_spread=torch.full_like(br, float("inf")),
            tv_bound=torch.ones((cache.bsz, cache.h_q, 1), device=dev, dtype=work_dt),
            kl_bound=torch.full_like(br, float("inf")),
            opened_pages=torch.zeros((cache.bsz, cache.h_q, 1), device=dev, dtype=torch.int64),
            opened_histogram=step_hist,
            histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
            total_splits=total_splits,
            total_envelope_evals=total_evals,
        )

    # ---- 3B: True Incremental Adaptive Exact-Envelope Decode (`O(log T + B_open)`) ----
    assert cache.node_start is not None and cache.node_left is not None and cache.node_right is not None
    q_norm_ub = _safe_l2_norm_ub(q_sub, dim=-1).to(dtype=work_dt)
    q_pnorm_ub = (
        _rotary_pair_norms_ub(q_sub, cache.rot_eff, cfg.rope_layout).to(dtype=work_dt) if cache.use_pair else None
    )
    env_tree = cache._as_adaptive_tree(cache.run_start.unsqueeze(1), q_pos + 1, k_new, v_new)

    max_closed_u = torch.full((cache.bsz, cache.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
    max_spread = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1), device=dev, dtype=work_dt)
    log_h_m = torch.full((cache.bsz, cache.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
    log_h_s = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1), device=dev, dtype=work_dt)
    row_opens = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1), device=dev, dtype=torch.int64)

    carry_idx = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 0), device=dev, dtype=torch.int64)
    carry_vis = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 0), device=dev, dtype=torch.bool)
    carry_l = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 0), float("-inf"), device=dev, dtype=work_dt)
    carry_u = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 0), float("inf"), device=dev, dtype=work_dt)
    page_ar = torch.arange(p_sz, device=dev, dtype=torch.int64)

    for lvl in range(lay.n_levels - 1, -1, -1):
        q_j = lay.level_quotas[lvl]
        si = st_idx[lvl].view(cache.bsz, 1, 1, 1, 3).expand(cache.bsz, cache.h_kv, g_rep, 1, 3)
        sv = st_vis[lvl].view(cache.bsz, 1, 1, 1, 3).expand(cache.bsz, cache.h_kv, g_rep, 1, 3)
        st_l = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 3), float("-inf"), device=dev, dtype=work_dt)
        st_u = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 3), float("inf"), device=dev, dtype=work_dt)
        if int(carry_idx.size(-1)) > 0:
            f_idx = torch.cat((carry_idx, si), dim=-1)
            f_vis = torch.cat((carry_vis, sv), dim=-1)
            p_l = torch.cat((carry_l, st_l), dim=-1)
            p_u = torch.cat((carry_u, st_u), dim=-1)
        else:
            f_idx, f_vis, p_l, p_u = si, sv, st_l, st_u

        assert cache.node_count is not None
        cnt_f = cache.node_count.gather(1, f_idx.reshape(cache.bsz, -1)).reshape(f_idx.shape)
        f_vis = f_vis & (cnt_f > 0.0)

        u_f, l_f, mdot_f, mv_f, fin_f = score_envelopes_device_v80(
            q_sub, q_norm_ub, q_pnorm_ub, env_tree, f_idx, f_vis, p_l, p_u
        )
        total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
        row_bad = row_bad | (f_vis & (~fin_f)).any(dim=-1)

        ns_f = cache.node_start.gather(1, f_idx.reshape(cache.bsz, -1)).reshape(f_idx.shape)
        elig = f_vis & (u_f >= best_raw_lb.unsqueeze(-1)) if cfg.use_safe_threshold_prune else f_vis
        sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(u_f, ns_f, elig, q_j)
        closed_vis = f_vis & (~sel_mask)

        row_bad = row_bad | (closed_vis & (~torch.isfinite(mv_f).all(dim=-1))).any(dim=-1)
        m_cur, z_cur, o_cur = _online_softmax_merge(
            m_cur, z_cur, o_cur, mdot_f * inv_sqrt_d, mv_f, closed_vis, mult_weights=cnt_f
        )
        if cfg.compute_certificates:
            cu_vals = torch.where(closed_vis, u_f, torch.full_like(u_f, float("-inf")))
            max_closed_u = torch.maximum(max_closed_u, cu_vals.amax(dim=-1))
            sp_vals = torch.where(
                closed_vis & fin_f,
                (u_f - l_f).clamp_min(0.0) * inv_sqrt_d,
                torch.where(closed_vis, torch.full_like(u_f, float("inf")), torch.zeros_like(u_f)),
            )
            max_spread = torch.maximum(max_spread, sp_vals.amax(dim=-1))
            uh_scaled = torch.where(closed_vis & fin_f, u_f * inv_sqrt_d, torch.full_like(u_f, float("-inf")))
            has_cl = (closed_vis & fin_f).any(dim=-1)
            uh_mx = uh_scaled.amax(dim=-1)
            uh_mx_safe = torch.where(has_cl & torch.isfinite(uh_mx), uh_mx, torch.zeros_like(uh_mx))
            uh_sum = torch.where(
                closed_vis & fin_f,
                cnt_f * torch.exp(uh_scaled - uh_mx_safe.unsqueeze(-1)),
                torch.zeros_like(uh_scaled),
            ).sum(dim=-1)
            has_prev = log_h_s > 0.0
            hm_new = torch.where(
                has_prev & has_cl,
                torch.maximum(log_h_m, uh_mx_safe),
                torch.where(has_cl, uh_mx_safe, log_h_m),
            )
            hm_safe = torch.where(torch.isfinite(hm_new), hm_new, torch.zeros_like(hm_new))
            log_h_s = (
                torch.where(has_prev, torch.exp(log_h_m - hm_safe), torch.zeros_like(log_h_m)) * log_h_s
                + torch.where(has_cl, torch.exp(uh_mx_safe - hm_safe), torch.zeros_like(uh_mx_safe)) * uh_sum
            )
            log_h_m = hm_safe

        if lvl > 0:
            total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
            if q_j > 0:
                sn_idx = f_idx.gather(-1, ch_slots).reshape(cache.bsz, -1)
                lc = cache.node_left.gather(1, sn_idx).reshape(cache.bsz, cache.h_kv, g_rep, 1, q_j)
                rc = cache.node_right.gather(1, sn_idx).reshape(cache.bsz, cache.h_kv, g_rep, 1, q_j)
                ch_l = l_f.gather(-1, ch_slots)
                ch_u = u_f.gather(-1, ch_slots)
                carry_idx = torch.cat((lc, rc), dim=-1)
                carry_vis = torch.cat((ch_val, ch_val), dim=-1)
                carry_l = torch.cat((ch_l, ch_l), dim=-1)
                carry_u = torch.cat((ch_u, ch_u), dim=-1)
            else:
                carry_idx = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 0), device=dev, dtype=torch.int64)
                carry_vis = torch.zeros((cache.bsz, cache.h_kv, g_rep, 1, 0), device=dev, dtype=torch.bool)
                carry_l = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 0), float("-inf"), device=dev, dtype=work_dt)
                carry_u = torch.full((cache.bsz, cache.h_kv, g_rep, 1, 0), float("inf"), device=dev, dtype=work_dt)
        else:
            row_opens = sel_mask.to(dtype=torch.int64).sum(dim=-1)
            if b_open > 0:
                op_nodes = f_idx.gather(-1, ch_slots)
                op_starts = cache.node_start.gather(1, op_nodes.reshape(cache.bsz, -1)).reshape(
                    cache.bsz, cache.h_kv, g_rep, 1, b_open
                )
                tok_pos = (op_starts.unsqueeze(-1) + page_ar.view(1, 1, 1, 1, 1, p_sz)).clamp(
                    min=0, max=max(0, m_total - 1)
                )
                tok_vis = (
                    ch_val.unsqueeze(-1)
                    .expand(-1, -1, -1, -1, -1, p_sz)
                    .reshape(cache.bsz, cache.h_kv, g_rep, 1, b_open * p_sz)
                )
                if cache.has_key_mask:
                    kv_op = cache.key_valid_cache.gather(1, tok_pos.reshape(cache.bsz, -1)).reshape(tok_vis.shape)
                    tok_vis = tok_vis & kv_op
                t_flat = tok_pos.reshape(cache.bsz, cache.h_kv, g_rep * b_open * p_sz, 1)
                k_op = (
                    cache.k_cache.gather(2, t_flat.expand(-1, -1, -1, cache.d_k))
                    .to(dtype=work_dt)
                    .reshape(cache.bsz, cache.h_kv, g_rep, 1, b_open * p_sz, cache.d_k)
                )
                v_op = (
                    cache.v_cache.gather(2, t_flat.expand(-1, -1, -1, cache.d_v))
                    .to(dtype=work_dt)
                    .reshape(cache.bsz, cache.h_kv, g_rep, 1, b_open * p_sz, cache.d_v)
                )
                raw_op, raw_op_lb, op_kbad = _exact_dot_and_lb(q_sub, k_op, tok_vis, c_dot, tiny_pad)
                op_vbad = (tok_vis & (~torch.isfinite(v_op).all(dim=-1))).any(dim=-1)
                row_bad = row_bad | op_kbad | op_vbad
                best_raw_lb = torch.maximum(best_raw_lb, raw_op_lb.amax(dim=-1))
                m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_op * inv_sqrt_d, v_op, tok_vis)

    o_work = o_cur / z_cur.clamp_min(1e-38)
    o_cast = o_work.to(dtype=cache.dtype)
    acc_bad = (
        (~torch.isfinite(z_cur.squeeze(-1)))
        | (z_cur.squeeze(-1) <= 0.0)
        | (~torch.isfinite(o_work).all(dim=-1))
        | (~torch.isfinite(o_cast).all(dim=-1))
    )
    row_bad = row_bad | acc_bad
    best_h = best_raw_lb.reshape(cache.bsz, cache.h_q, 1)
    bad_h = row_bad.reshape(cache.bsz, cache.h_q, 1)
    opens_h = row_opens.reshape(cache.bsz, cache.h_q, 1)

    step_hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
    flat_op = opens_h.reshape(-1)
    ovf_mask = (flat_op < 0) | (flat_op > b_open)
    hist_ovf = ovf_mask.to(dtype=torch.int64).sum()
    step_hist.scatter_add_(0, flat_op.clamp(min=0, max=b_open), (~ovf_mask).to(dtype=torch.int64))
    cache.decode_hist.add_(step_hist)

    if cfg.compute_certificates:
        mcu_h = max_closed_u.reshape(cache.bsz, cache.h_q, 1)
        cert_h = (~bad_h) & torch.isfinite(best_h) & (mcu_h < best_h)
        # Uncertified rows MUST remain unresolved (`R2-03`)!
        unres_h = bad_h | (~cert_h)
        log_z0 = m_cur.squeeze(-1) + torch.log(z_cur.squeeze(-1).clamp_min(1e-38))
        has_h = log_h_s > 0.0
        log_h_val = log_h_m + torch.log(log_h_s.clamp_min(1e-38))
        eta_raw = torch.where(
            has_h,
            torch.exp((log_h_val - log_z0).clamp(min=-80.0, max=80.0)) * (1.0 + 8.0 * eps_w),
            torch.zeros_like(log_z0),
        )
        eta_c = torch.where(row_bad, torch.ones_like(eta_raw), eta_raw.clamp(min=0.0, max=1.0)).reshape(
            cache.bsz, cache.h_q, 1
        )
        sp_c = torch.where(
            row_bad, torch.full_like(max_spread, float("inf")), max_spread * (1.0 + 4.0 * eps_w)
        ).reshape(cache.bsz, cache.h_q, 1)
        one_minus_exp = -torch.expm1(-sp_c.clamp(min=0.0, max=80.0))
        tv_c = torch.where(
            bad_h, torch.ones_like(eta_c), (eta_c * one_minus_exp * (1.0 + 4.0 * eps_w)).clamp(min=0.0, max=1.0)
        )
        kl_c = torch.where(
            bad_h,
            torch.full_like(eta_c, float("inf")),
            torch.minimum(eta_c * sp_c, 2.0 * sp_c * tv_c) * (1.0 + 4.0 * eps_w),
        )
    else:
        mcu_h = torch.full_like(best_h, float("inf"))
        cert_h = torch.zeros_like(bad_h)
        unres_h = torch.ones_like(bad_h)
        eta_c = torch.ones((cache.bsz, cache.h_q, 1), device=dev, dtype=work_dt)
        sp_c = torch.full((cache.bsz, cache.h_q, 1), float("inf"), device=dev, dtype=work_dt)
        tv_c = torch.ones((cache.bsz, cache.h_q, 1), device=dev, dtype=work_dt)
        kl_c = torch.full((cache.bsz, cache.h_q, 1), float("inf"), device=dev, dtype=work_dt)

    return o_cast.reshape(cache.bsz, cache.h_q, 1, cache.d_v).transpose(1, 2), AdaptiveAttentionStatsV80(
        argmax_certified=cert_h,
        row_unresolved=unres_h,
        best_exact_raw=best_h,
        max_closed_u=mcu_h,
        eta_ub=eta_c,
        max_closed_spread=sp_c,
        tv_bound=tv_c,
        kl_bound=kl_c,
        opened_pages=opens_h,
        opened_histogram=step_hist,
        histogram_overflow=hist_ovf,
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )
