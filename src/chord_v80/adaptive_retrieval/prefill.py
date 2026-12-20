# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Query-dependent adaptive dyadic branch-and-bound prefill attention engine."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.baselines import (
    _dense_causal_attention_tiled_v80,
    _fixed_or_beam_baseline_attention_v80,
)
from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    compute_adaptive_tree_layout_v80,
)
from chord_v80.adaptive_retrieval.fixed_beam_tree import FixedBeamTreeV80
from chord_v80.adaptive_retrieval.numerics import (
    _no_autocast_ctx,
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
    _validate_qkv_shapes,
    compute_doc_runs_device_v80,
)
from chord_v80.adaptive_retrieval.scoring import (
    _compute_static_dyadic_roots_for_chunk,
    _exact_dot_and_lb,
    _online_softmax_merge,
    score_envelopes_device_v80,
    stable_select_topw_device_v80,
)
from chord_v80.adaptive_retrieval.tree import (
    AdaptiveEnvelopeTreeV80,
    _validate_external_tree_v80,
    build_adaptive_envelope_tree_v80,
)
from chord_v80.adaptive_retrieval.triton_adaptive_kernels import (
    can_use_triton_adaptive_cuda,
    run_triton_adaptive_envelope_attn_v80,
)


def adaptive_dyadic_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    doc_ids: Tensor | None = None,
    tree: AdaptiveEnvelopeTreeV80 | None = None,
    key_valid_mask: Tensor | None = None,
    dir_bank: Tensor | None = None,
    _internal_segs: tuple[Tensor, Tensor] | None = None,
    _internal_fb_tree: FixedBeamTreeV80 | None = None,
    _trust_internal_tree: bool = False,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Chord v8.0 GPU-Native Adaptive Query-Dependent Dyadic Attention (`O(T log T + T * B_open)`)."""
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, doc_ids, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    if key_valid_mask is not None:
        if (
            tuple(key_valid_mask.shape) != (bsz, t_len)
            or key_valid_mask.dtype != torch.bool
            or key_valid_mask.device != dev
        ):
            raise ValueError(f"key_valid_mask must be bool tensor ({bsz}, {t_len}) on {dev}")
    # Preserve document continuity strictly via `doc_ids` (NEVER split documents on interior `key_valid_mask` `R2-06`!)
    if _internal_segs is not None:
        seg_start, seg_end = _internal_segs
    else:
        seg_start, seg_end = compute_doc_runs_device_v80(bsz, t_len, dev, doc_ids)

    if t_len == 0:
        empty_o = torch.empty((bsz, 0, h_q, d_v), device=dev, dtype=orig_dt)
        empty_b = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.bool)
        empty_f = torch.empty((bsz, h_q, 0), device=dev, dtype=work_dt)
        empty_i = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.int64)
        hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
        return empty_o, AdaptiveAttentionStatsV80(
            argmax_certified=empty_b,
            row_unresolved=empty_b,
            best_exact_raw=empty_f,
            max_closed_u=empty_f,
            eta_ub=empty_f,
            max_closed_spread=empty_f,
            tv_bound=empty_f,
            kl_bound=empty_f,
            opened_pages=empty_i,
            opened_histogram=hist,
            histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
            total_splits=torch.zeros((), device=dev, dtype=torch.int64),
            total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
        )

    with _no_autocast_ctx(dev):
        if cfg.routing_mode == "dense_exact":
            return _dense_causal_attention_tiled_v80(q, k, v, seg_start, cfg, key_valid_mask=key_valid_mask)
        if cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            return _fixed_or_beam_baseline_attention_v80(
                q,
                k,
                v,
                seg_start,
                seg_end,
                cfg,
                fb_tree=_internal_fb_tree,
                dir_bank=dir_bank,
                key_valid_mask=key_valid_mask,
            )

        if tree is not None:
            _validate_external_tree_v80(
                tree,
                k,
                v,
                seg_start,
                seg_end,
                cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                trust_internal_tree=_trust_internal_tree,
            )
            env_tree = tree
            lay = tree.layout
        else:
            lay = compute_adaptive_tree_layout_v80(t_len, cfg)
            env_tree = build_adaptive_envelope_tree_v80(
                k, v, seg_start, seg_end, cfg, lay, key_valid_mask=key_valid_mask
            )

        return _adaptive_dyadic_attention_body_v80(
            q, k, v, seg_start, cfg, env_tree, lay, key_valid_mask=key_valid_mask
        )


def _adaptive_dyadic_attention_body_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    env_tree: AdaptiveEnvelopeTreeV80,
    lay: AdaptiveTreeLayoutV80,
    *,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, d_v = int(k.size(2)), int(v.size(3))
    dev = q.device
    if can_use_triton_adaptive_cuda(q, cfg, lay, key_valid_mask=key_valid_mask):
        q_pos_all = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_len)
        return run_triton_adaptive_envelope_attn_v80(
            q,
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            seg_start,
            q_pos_all,
            cfg,
            env_tree,
            lay,
        )
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    eps_w = float(torch.finfo(work_dt).eps)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    c_dot, _, tiny_pad = _rounding_consts(work_dt, d_k)
    g_rep = h_q // h_kv
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    q_chk = cfg.query_chunk_size
    b_open = cfg.extra_page_budget
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (env_tree.node_pair_rho is not None) and (rot_eff >= 2)

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    cert_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    unres_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    best_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    max_cu_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    eta_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    spread_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    tv_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    kl_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    opens_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
    hist_ovf = torch.zeros((), device=dev, dtype=torch.int64)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    max_loc = w_sz + p_sz - 1
    loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
    sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)
    page_ar = torch.arange(p_sz, device=dev, dtype=torch.int64)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, ql)
        ss_q = seg_start[:, q0:q1]
        st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)

        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)
        q_norm_ub = _safe_l2_norm_ub(q_sub, dim=-1).to(dtype=work_dt)
        q_pnorm_ub = _rotary_pair_norms_ub(q_sub, rot_eff, cfg.rope_layout).to(dtype=work_dt) if use_pair else None

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)

        best_raw_lb = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        max_closed_u = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        max_spread = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=work_dt)
        log_h_m = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        log_h_s = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=work_dt)
        row_bad = ~torch.isfinite(q_sub).all(dim=-1)
        row_opens = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.int64)

        # Step A1: Direct Sinks [seg_start, seg_start + h) (`B02`, `B05`, `R2-06`)
        if s_tok > 0:
            s_vis = sink_ar < h_sinks.unsqueeze(-1)
            s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, t_len - 1))
            if key_valid_mask is not None:
                s_vis = s_vis & key_valid_mask.gather(1, s_pos.reshape(bsz, ql * s_tok)).view(bsz, ql, s_tok)
            s_flat = s_pos.reshape(bsz, 1, ql * s_tok, 1)
            ks = (
                k_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k))
                .view(bsz, h_kv, 1, ql, s_tok, d_k)
                .expand(-1, -1, g_rep, -1, -1, -1)
            )
            vs = (
                v_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_v))
                .view(bsz, h_kv, 1, ql, s_tok, d_v)
                .expand(-1, -1, g_rep, -1, -1, -1)
            )
            sv_exp = s_vis.view(bsz, 1, 1, ql, s_tok).expand(-1, h_kv, g_rep, -1, -1)
            raw_s, raw_s_lb, s_kbad = _exact_dot_and_lb(q_sub, ks, sv_exp, c_dot, tiny_pad)
            s_vbad = (sv_exp & (~torch.isfinite(vs).all(dim=-1))).any(dim=-1)
            row_bad = row_bad | s_kbad | s_vbad
            best_raw_lb = torch.maximum(best_raw_lb, raw_s_lb.amax(dim=-1))
            m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs, sv_exp)

        # Step A2: Exact Local Window [rem_end, q_pos] (`B02`, `B05`, `R2-06`)
        loc_pos = rem_end.unsqueeze(-1) + loc_ar
        loc_vis = loc_pos <= q_pos.unsqueeze(-1)
        loc_safe = loc_pos.clamp(min=0, max=max(0, t_len - 1))
        if key_valid_mask is not None:
            loc_vis = loc_vis & key_valid_mask.gather(1, loc_safe.reshape(bsz, ql * max_loc)).view(bsz, ql, max_loc)
        l_flat = loc_safe.reshape(bsz, 1, ql * max_loc, 1)
        kl_w = (
            k_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_k))
            .view(bsz, h_kv, 1, ql, max_loc, d_k)
            .expand(-1, -1, g_rep, -1, -1, -1)
        )
        vl_w = (
            v_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_v))
            .view(bsz, h_kv, 1, ql, max_loc, d_v)
            .expand(-1, -1, g_rep, -1, -1, -1)
        )
        lv_exp = loc_vis.view(bsz, 1, 1, ql, max_loc).expand(-1, h_kv, g_rep, -1, -1)
        raw_l, raw_l_lb, l_kbad = _exact_dot_and_lb(q_sub, kl_w, lv_exp, c_dot, tiny_pad)
        l_vbad = (lv_exp & (~torch.isfinite(vl_w).all(dim=-1))).any(dim=-1)
        row_bad = row_bad | l_kbad | l_vbad
        best_raw_lb = torch.maximum(best_raw_lb, raw_l_lb.amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl_w, lv_exp)

        # Step B: Top-Down Level-by-Level Exact-Envelope Adaptive Refinement (`j = L-1 .. 0`)
        carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.bool)
        carry_l = torch.full((bsz, h_kv, g_rep, ql, 0), float("-inf"), device=dev, dtype=work_dt)
        carry_u = torch.full((bsz, h_kv, g_rep, ql, 0), float("inf"), device=dev, dtype=work_dt)

        for lvl in range(lay.n_levels - 1, -1, -1):
            q_j = lay.level_quotas[lvl]

            si = st_idx[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            sv = st_vis[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            st_l = torch.full((bsz, h_kv, g_rep, ql, 3), float("-inf"), device=dev, dtype=work_dt)
            st_u = torch.full((bsz, h_kv, g_rep, ql, 3), float("inf"), device=dev, dtype=work_dt)

            if int(carry_idx.size(-1)) > 0:
                f_idx = torch.cat((carry_idx, si), dim=-1)
                f_vis = torch.cat((carry_vis, sv), dim=-1)
                p_l = torch.cat((carry_l, st_l), dim=-1)
                p_u = torch.cat((carry_u, st_u), dim=-1)
            else:
                f_idx, f_vis, p_l, p_u = si, sv, st_l, st_u

            cnt_f = env_tree.node_count.gather(1, f_idx.reshape(bsz, -1)).reshape(f_idx.shape)
            f_vis = f_vis & (cnt_f > 0.0)

            u_f, l_f, mdot_f, mv_f, fin_f = score_envelopes_device_v80(
                q_sub, q_norm_ub, q_pnorm_ub, env_tree, f_idx, f_vis, p_l, p_u
            )
            total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
            row_bad = row_bad | (f_vis & (~fin_f)).any(dim=-1)

            ns_f = env_tree.node_start.gather(1, f_idx.reshape(bsz, -1)).reshape(f_idx.shape)
            # Safe pruning uses conservative `best_raw_lb` (`B02`/`B03`: NEVER prunes tied or superior keys!)
            elig = f_vis & (u_f >= best_raw_lb.unsqueeze(-1)) if cfg.use_safe_threshold_prune else f_vis
            sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(u_f, ns_f, elig, q_j)
            closed_vis = f_vis & (~sel_mask)

            # Finalize closed cells ONCE using POST-MAX-SHIFT multiplicative `cnt_f` (`B06`, `R2-06`)!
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

                # Stable post-max-shift multiplicative accumulation of H = sum_{closed u} |u| * exp(U_u / sqrt(d))
                # (`B06`)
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
                    sn_idx = f_idx.gather(-1, ch_slots)
                    flat_sn = sn_idx.reshape(bsz, -1)
                    lc = env_tree.node_left_child.gather(1, flat_sn).reshape(bsz, h_kv, g_rep, ql, q_j)
                    rc = env_tree.node_right_child.gather(1, flat_sn).reshape(bsz, h_kv, g_rep, ql, q_j)
                    ch_l = l_f.gather(-1, ch_slots)
                    ch_u = u_f.gather(-1, ch_slots)
                    carry_idx = torch.cat((lc, rc), dim=-1)
                    carry_vis = torch.cat((ch_val, ch_val), dim=-1)
                    carry_l = torch.cat((ch_l, ch_l), dim=-1)
                    carry_u = torch.cat((ch_u, ch_u), dim=-1)
                else:
                    carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.int64)
                    carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.bool)
                    carry_l = torch.full((bsz, h_kv, g_rep, ql, 0), float("-inf"), device=dev, dtype=work_dt)
                    carry_u = torch.full((bsz, h_kv, g_rep, ql, 0), float("inf"), device=dev, dtype=work_dt)
            else:
                row_opens = sel_mask.to(dtype=torch.int64).sum(dim=-1)
                if b_open > 0:
                    op_nodes = f_idx.gather(-1, ch_slots)
                    op_starts = env_tree.node_start.gather(1, op_nodes.reshape(bsz, -1)).reshape(
                        bsz, h_kv, g_rep, ql, b_open
                    )
                    tok_pos = (op_starts.unsqueeze(-1) + page_ar.view(1, 1, 1, 1, 1, p_sz)).clamp(
                        min=0, max=max(0, t_len - 1)
                    )
                    tok_vis = (
                        ch_val.unsqueeze(-1)
                        .expand(-1, -1, -1, -1, -1, p_sz)
                        .reshape(bsz, h_kv, g_rep, ql, b_open * p_sz)
                    )
                    if key_valid_mask is not None:
                        kv_op = key_valid_mask.gather(1, tok_pos.reshape(bsz, -1)).reshape(tok_vis.shape)
                        tok_vis = tok_vis & kv_op
                    t_flat = tok_pos.reshape(bsz, h_kv, g_rep * ql * b_open * p_sz, 1)
                    k_op = k_bhtd.gather(2, t_flat.expand(-1, -1, -1, d_k)).reshape(
                        bsz, h_kv, g_rep, ql, b_open * p_sz, d_k
                    )
                    v_op = v_bhtd.gather(2, t_flat.expand(-1, -1, -1, d_v)).reshape(
                        bsz, h_kv, g_rep, ql, b_open * p_sz, d_v
                    )
                    raw_op, raw_op_lb, op_kbad = _exact_dot_and_lb(q_sub, k_op, tok_vis, c_dot, tiny_pad)
                    op_vbad = (tok_vis & (~torch.isfinite(v_op).all(dim=-1))).any(dim=-1)
                    row_bad = row_bad | op_kbad | op_vbad
                    best_raw_lb = torch.maximum(best_raw_lb, raw_op_lb.amax(dim=-1))
                    m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_op * inv_sqrt_d, v_op, tok_vis)

        # Finalize output & validate output/accumulator finiteness (`B04`, `B05`)
        o_work = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_work.to(dtype=orig_dt)
        acc_bad = (
            (~torch.isfinite(z_cur.squeeze(-1)))
            | (z_cur.squeeze(-1) <= 0.0)
            | (~torch.isfinite(o_work).all(dim=-1))
            | (~torch.isfinite(o_cast).all(dim=-1))
        )
        row_bad = row_bad | acc_bad
        out[:, q0:q1, :, :] = o_cast.reshape(bsz, h_q, ql, d_v).transpose(1, 2)

        best_h = best_raw_lb.reshape(bsz, h_q, ql)
        bad_h = row_bad.reshape(bsz, h_q, ql)
        opens_h = row_opens.reshape(bsz, h_q, ql)
        best_all[:, :, q0:q1] = best_h
        opens_all[:, :, q0:q1] = opens_h

        # Track overflow explicitly before histogram scatter (`B12`)
        flat_op = opens_h.reshape(-1)
        ovf_mask = (flat_op < 0) | (flat_op > b_open)
        hist_ovf = hist_ovf + ovf_mask.to(dtype=torch.int64).sum()
        in_rng = (~ovf_mask).to(dtype=torch.int64)
        hist.scatter_add_(0, flat_op.clamp(min=0, max=b_open), in_rng)

        if cfg.compute_certificates:
            mcu_h = max_closed_u.reshape(bsz, h_q, ql)
            max_cu_all[:, :, q0:q1] = mcu_h
            cert_h = (~bad_h) & torch.isfinite(best_h) & (mcu_h < best_h)
            cert_all[:, :, q0:q1] = cert_h
            # Uncertified rows MUST remain unresolved (`R2-03`)!
            unres_all[:, :, q0:q1] = bad_h | (~cert_h)

            log_z0 = m_cur.squeeze(-1) + torch.log(z_cur.squeeze(-1).clamp_min(1e-38))
            has_h = log_h_s > 0.0
            log_h_val = log_h_m + torch.log(log_h_s.clamp_min(1e-38))
            eta_raw = torch.where(
                has_h,
                torch.exp((log_h_val - log_z0).clamp(min=-80.0, max=80.0)) * (1.0 + 8.0 * eps_w),
                torch.zeros_like(log_z0),
            )
            eta_c = torch.where(row_bad, torch.ones_like(eta_raw), eta_raw.clamp(min=0.0, max=1.0))
            sp_c = torch.where(row_bad, torch.full_like(max_spread, float("inf")), max_spread * (1.0 + 4.0 * eps_w))
            # Cancellation-free `-expm1(-delta)` with conservative outward rounding (`R2-03`)!
            one_minus_exp = -torch.expm1(-sp_c.clamp(min=0.0, max=80.0))
            tv_raw = (eta_c * one_minus_exp * (1.0 + 4.0 * eps_w)).clamp(min=0.0, max=1.0)
            tv_c = torch.where(row_bad, torch.ones_like(eta_c), tv_raw)
            kl_raw = torch.minimum(eta_c * sp_c, 2.0 * sp_c * tv_c) * (1.0 + 4.0 * eps_w)
            kl_c = torch.where(row_bad, torch.full_like(eta_c, float("inf")), kl_raw)

            eta_all[:, :, q0:q1] = eta_c.reshape(bsz, h_q, ql)
            spread_all[:, :, q0:q1] = sp_c.reshape(bsz, h_q, ql)
            tv_all[:, :, q0:q1] = tv_c.reshape(bsz, h_q, ql)
            kl_all[:, :, q0:q1] = kl_c.reshape(bsz, h_q, ql)
        else:
            # Disabled certificates MUST NEVER report argmax_certified=True or 0 error (`B04`)!
            max_cu_all[:, :, q0:q1] = float("inf")
            unres_all[:, :, q0:q1] = True
            cert_all[:, :, q0:q1] = False
            eta_all[:, :, q0:q1] = 1.0
            spread_all[:, :, q0:q1] = float("inf")
            tv_all[:, :, q0:q1] = 1.0
            kl_all[:, :, q0:q1] = float("inf")

    stats = AdaptiveAttentionStatsV80(
        argmax_certified=cert_all,
        row_unresolved=unres_all,
        best_exact_raw=best_all,
        max_closed_u=max_cu_all,
        eta_ub=eta_all,
        max_closed_spread=spread_all,
        tv_bound=tv_all,
        kl_bound=kl_all,
        opened_pages=opens_all,
        opened_histogram=hist,
        histogram_overflow=hist_ovf,
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )
    return out, stats
