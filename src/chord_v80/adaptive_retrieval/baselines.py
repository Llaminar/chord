# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Dense tiled causal attention and v7.3 fixed/beam baseline attention kernels."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
)
from chord_v80.adaptive_retrieval.fixed_beam_tree import FixedBeamTreeV80, _build_fixed_beam_tree_v80
from chord_v80.adaptive_retrieval.numerics import _validate_qkv_shapes
from chord_v80.adaptive_retrieval.scoring import (
    _compute_static_dyadic_roots_for_chunk,
    _gather_kv_node_vec,
    _online_softmax_merge,
    stable_select_topw_device_v80,
)
from chord_v80.adaptive_retrieval.triton_fixed_beam_kernels import (
    can_use_triton_fixed_beam_cuda,
    run_triton_fixed_beam_attn_v80,
)


def _dense_causal_attention_tiled_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Exact tiled causal same-document dense attention reference (`B05` finiteness-checked, `#666` pure)."""
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, None, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    g_rep = h_q // h_kv
    q_chk = cfg.query_chunk_size
    k_chk = max(cfg.query_chunk_size, 128)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    best_raw_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    row_bad_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
        ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)
        best_r = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        row_v_bad = ~torch.isfinite(q_sub).all(dim=-1, keepdim=True)

        for k0 in range(0, q1, k_chk):
            k1 = min(q1, k0 + k_chk)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, k1 - k0)
            valid = (k_pos >= ss_q) & (k_pos <= q_pos)
            if key_valid_mask is not None:
                valid = valid & key_valid_mask[:, k0:k1].view(bsz, 1, 1, 1, k1 - k0)
            k_sub = k_bhtd[:, :, k0:k1, :].unsqueeze(2)
            v_sub = v_bhtd[:, :, k0:k1, :].unsqueeze(2)
            k_fin_mask = torch.isfinite(k_sub).all(dim=-1)
            k_safe = torch.where(torch.isfinite(k_sub), k_sub, torch.zeros_like(k_sub))
            v_fin_mask = torch.isfinite(v_sub).all(dim=-1)
            v_safe = torch.where(torch.isfinite(v_sub), v_sub, torch.zeros_like(v_sub))
            valid_g = valid.expand(bsz, h_kv, g_rep, ql, k1 - k0)
            row_v_bad = row_v_bad | (valid_g & (~v_fin_mask.unsqueeze(3) | ~k_fin_mask.unsqueeze(3))).any(
                dim=-1, keepdim=True
            )
            raw = torch.einsum("bhgqd,bhgkd->bhgqk", q_sub, k_safe.expand(-1, -1, g_rep, -1, -1))
            row_v_bad = row_v_bad | (valid_g & (~torch.isfinite(raw))).any(dim=-1, keepdim=True)
            raw_v = torch.where(valid_g & torch.isfinite(raw), raw, torch.full_like(raw, float("-inf")))
            best_r = torch.maximum(best_r, raw_v.amax(dim=-1))
            logits = raw * inv_sqrt_d
            lg_safe = torch.where(valid_g, logits, torch.full_like(logits, float("-inf")))
            has_any = valid_g.any(dim=-1, keepdim=True)
            m_blk = lg_safe.amax(dim=-1, keepdim=True)
            m_blk_fin = torch.where(has_any & torch.isfinite(m_blk), m_blk, torch.zeros_like(m_blk))
            w_blk = torch.where(valid_g, torch.exp(lg_safe - m_blk_fin), torch.zeros_like(lg_safe))
            z_blk = w_blk.sum(dim=-1, keepdim=True)
            o_blk = torch.einsum("bhgqk,bhgkd->bhgqd", w_blk, v_safe.expand(-1, -1, g_rep, -1, -1))
            has_cur = z_cur > 0.0
            m_new = torch.where(
                has_cur & has_any, torch.maximum(m_cur, m_blk_fin), torch.where(has_any, m_blk_fin, m_cur)
            )
            m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha_cur = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
            alpha_blk = torch.where(has_any, torch.exp(m_blk_fin - m_new_safe), torch.zeros_like(m_blk_fin))
            z_cur = alpha_cur * z_cur + alpha_blk * z_blk
            o_cur = alpha_cur * o_cur + alpha_blk * o_blk
            m_cur = m_new_safe

        o_fin = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_fin.to(dtype=orig_dt)
        out_bad = (
            row_v_bad
            | (~torch.isfinite(o_fin).all(dim=-1, keepdim=True))
            | (~torch.isfinite(o_cast).all(dim=-1, keepdim=True))
            | (~torch.isfinite(z_cur))
            | (z_cur <= 0.0)
        )
        o_fin = torch.where(row_v_bad, torch.full_like(o_fin, float("nan")), o_fin)
        out[:, q0:q1, :, :] = o_fin.reshape(bsz, h_q, ql, d_v).transpose(1, 2).to(dtype=orig_dt)
        best_r = torch.where(out_bad.squeeze(-1), torch.full_like(best_r, float("nan")), best_r)
        best_raw_all[:, :, q0:q1] = best_r.reshape(bsz, h_q, ql)
        row_bad_all[:, :, q0:q1] = out_bad.squeeze(-1).reshape(bsz, h_q, ql)

    zeros_f = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    zeros_i = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
    hist[0] = bsz * h_q * t_len
    cert = (~row_bad_all) & torch.isfinite(best_raw_all) if cfg.compute_certificates else torch.zeros_like(row_bad_all)
    unres = row_bad_all | (~cert)
    stats = AdaptiveAttentionStatsV80(
        argmax_certified=cert,
        row_unresolved=unres,
        best_exact_raw=best_raw_all,
        max_closed_u=torch.full_like(best_raw_all, float("-inf") if cfg.compute_certificates else float("inf")),
        eta_ub=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
        max_closed_spread=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
        tv_bound=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
        kl_bound=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
        opened_pages=zeros_i,
        opened_histogram=hist,
        histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
        total_splits=torch.zeros((), device=dev, dtype=torch.int64),
        total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
    )
    return out, stats


def _fixed_or_beam_baseline_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    fb_tree: FixedBeamTreeV80 | None = None,
    dir_bank: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Fixed Dyadic `K=1`, Fixed Dyadic `K=9`, and Beam-2 `K=9` baselines with exact V73 parity (`B24`, `B06`, `R2-07`,
    `R2-08`).
    """
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, None, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    g_rep = h_q // h_kv
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    q_chk = cfg.query_chunk_size
    bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0

    if fb_tree is None:
        fb_tree = _build_fixed_beam_tree_v80(
            k, v, seg_start, seg_end, cfg, dir_bank=dir_bank, key_valid_mask=key_valid_mask
        )
    lay = fb_tree.layout
    k_tot = fb_tree.k_tot
    if can_use_triton_fixed_beam_cuda(q, cfg, key_valid_mask=key_valid_mask):
        q_pos_all = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_len)
        return run_triton_fixed_beam_attn_v80(
            q,
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            seg_start,
            q_pos_all,
            cfg,
            fb_tree.node_k,
            fb_tree.node_v,
            fb_tree.node_cnt,
            fb_tree.node_left,
            fb_tree.node_right,
            k_tot,
            lay,
        )
    nk_res = fb_tree.node_k[:, :, :, k_tot, :]

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    best_raw_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    max_loc = w_sz + p_sz - 1
    loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
    sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, ql)
        ss_q = seg_start[:, q0:q1]
        st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)
        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)
        best_r = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)

        if s_tok > 0:
            s_vis = sink_ar < h_sinks.unsqueeze(-1)
            s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, t_len - 1))
            if key_valid_mask is not None:
                s_vis = s_vis & key_valid_mask.gather(1, s_pos.reshape(bsz, ql * s_tok)).view(bsz, ql, s_tok)
            s_flat = s_pos.reshape(bsz, 1, ql * s_tok, 1)
            ks = k_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(bsz, h_kv, 1, ql, s_tok, d_k)
            vs = v_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_v)).view(bsz, h_kv, 1, ql, s_tok, d_v)
            raw_s = torch.einsum("bhgqd,bhgqsd->bhgqs", q_sub, ks.expand(-1, -1, g_rep, -1, -1, -1))
            sv_exp = s_vis.view(bsz, 1, 1, ql, s_tok).expand(-1, h_kv, g_rep, -1, -1)
            best_r = torch.maximum(
                best_r, torch.where(sv_exp, raw_s, torch.full_like(raw_s, float("-inf"))).amax(dim=-1)
            )
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs.expand(-1, -1, g_rep, -1, -1, -1), sv_exp
            )

        loc_pos = rem_end.unsqueeze(-1) + loc_ar
        loc_vis = loc_pos <= q_pos.unsqueeze(-1)
        loc_safe = loc_pos.clamp(min=0, max=max(0, t_len - 1))
        if key_valid_mask is not None:
            loc_vis = loc_vis & key_valid_mask.gather(1, loc_safe.reshape(bsz, ql * max_loc)).view(bsz, ql, max_loc)
        l_flat = loc_safe.reshape(bsz, 1, ql * max_loc, 1)
        kl_w = k_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_k)).view(bsz, h_kv, 1, ql, max_loc, d_k)
        vl_w = v_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_v)).view(bsz, h_kv, 1, ql, max_loc, d_v)
        raw_l = torch.einsum("bhgqd,bhgqld->bhgql", q_sub, kl_w.expand(-1, -1, g_rep, -1, -1, -1))
        lv_exp = loc_vis.view(bsz, 1, 1, ql, max_loc).expand(-1, h_kv, g_rep, -1, -1)
        best_r = torch.maximum(best_r, torch.where(lv_exp, raw_l, torch.full_like(raw_l, float("-inf"))).amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(
            m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl_w.expand(-1, -1, g_rep, -1, -1, -1), lv_exp
        )

        carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 2 * bw), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 2 * bw), device=dev, dtype=torch.bool)
        for lvl in range(lay.n_levels - 1, -1, -1):
            si = st_idx[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            sv = st_vis[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            if bw > 0:
                f_idx = torch.cat((carry_idx, si), dim=-1)
                f_vis = torch.cat((carry_vis, sv), dim=-1)
            else:
                f_idx, f_vis = si, sv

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
                sn_idx = f_idx.gather(-1, ch_slots).reshape(bsz, -1)
                lc = fb_tree.node_left.gather(1, sn_idx).reshape(bsz, h_kv, g_rep, ql, bw)
                rc = fb_tree.node_right.gather(1, sn_idx).reshape(bsz, h_kv, g_rep, ql, bw)
                carry_idx = torch.cat((lc, rc), dim=-1)
                carry_vis = torch.cat((ch_val, ch_val), dim=-1)
            else:
                emit_vis = f_vis

            c_f = int(f_idx.size(-1))
            flat_n = f_idx.reshape(bsz, h_kv, g_rep * ql * c_f)
            gk = fb_tree.node_k.gather(
                2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, d_k)
            ).reshape(bsz, h_kv, g_rep, ql, c_f * (k_tot + 1), d_k)
            gv = fb_tree.node_v.gather(
                2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, d_v)
            ).reshape(bsz, h_kv, g_rep, ql, c_f * (k_tot + 1), d_v)
            gc = fb_tree.node_cnt.gather(2, flat_n.unsqueeze(-1).expand(-1, -1, -1, k_tot + 1)).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1)
            )
            gvis = emit_vis.unsqueeze(-1).expand(-1, -1, -1, -1, -1, k_tot + 1).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1)
            ) & (gc > 0.0)
            g_raw = torch.einsum("bhgqd,bhgqcd->bhgqc", q_sub, gk)
            # Post-max-shift multiplicative multiplicity (`B06`, `R3-04`: zero-count masked slots excluded!)
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, g_raw * inv_sqrt_d, gv, gvis, mult_weights=gc
            )

        o_fin = (o_cur / z_cur.clamp_min(1e-38)).reshape(bsz, h_q, ql, d_v).transpose(1, 2)
        out[:, q0:q1, :, :] = o_fin.to(dtype=orig_dt)
        best_raw_all[:, :, q0:q1] = best_r.reshape(bsz, h_q, ql)

    zeros_i = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
    hist[0] = bsz * h_q * t_len
    stats = AdaptiveAttentionStatsV80(
        argmax_certified=torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool),
        row_unresolved=torch.ones((bsz, h_q, t_len), device=dev, dtype=torch.bool),
        best_exact_raw=best_raw_all,
        max_closed_u=torch.full_like(best_raw_all, float("inf")),
        eta_ub=torch.ones((bsz, h_q, t_len), device=dev, dtype=work_dt),
        max_closed_spread=torch.full_like(best_raw_all, float("inf")),
        tv_bound=torch.ones((bsz, h_q, t_len), device=dev, dtype=work_dt),
        kl_bound=torch.full_like(best_raw_all, float("inf")),
        opened_pages=zeros_i,
        opened_histogram=hist,
        histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )
    return out, stats
