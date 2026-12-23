# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact GPU-native prefill and 1-token stateful decode for ``_Qwen35LiveDyadicMixerV73`` (`B02`)."""

from __future__ import annotations

import math
from dataclasses import replace as dc_replace
from typing import Any

import torch
from torch import Tensor


@torch.no_grad()
def _call_dyadic_module_v80(dyadic_attn: Any, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Invoke ``SubquadraticDyadicGroupedPagedAttention`` matching ``_forward_qwen35_live_attn_tiled``."""
    seqlen = int(q.shape[1])
    old_qc = int(dyadic_attn.cfg.query_chunk_size)
    eff_qc = 1 if seqlen <= 1 else min(old_qc, seqlen - 1)
    if eff_qc != old_qc:
        dyadic_attn.cfg = dc_replace(dyadic_attn.cfg, query_chunk_size=eff_qc)
    try:
        out, _ = dyadic_attn(q, k, v, need_cert=False)
    finally:
        if eff_qc != old_qc:
            dyadic_attn.cfg = dc_replace(dyadic_attn.cfg, query_chunk_size=old_qc)
    return out


@torch.no_grad()
def run_dyadic_prefill_v80(
    dyadic_attn: Any,
    q: Tensor,
    k: Tensor,
    v_raw: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    tok_pos: Tensor,
    mask: Tensor | None,
    host_max_pos: int,
) -> Tensor:
    """Exact ``SubquadraticDyadicGroupedPagedAttention`` prefill (0-diff vs ``TunedQwen35LiveStudentV73``)."""
    bsz, seqlen, n_q, d_h = q.shape
    t_max = int(k_cache.shape[2])
    if mask is None and int(host_max_pos) == 0:
        return _call_dyadic_module_v80(dyadic_attn, q, k, v_raw)

    t_cap = min(t_max, int(host_max_pos) + seqlen)
    k_all = k_cache[:, :, :t_cap, :].permute(0, 2, 1, 3)
    v_all = v_cache[:, :, :t_cap, :].permute(0, 2, 1, 3)
    q_ext = torch.zeros((bsz, t_cap + 1, n_q, d_h), device=q.device, dtype=q.dtype)
    if mask is None:
        idx_q = tok_pos.view(bsz, seqlen, 1, 1).expand(bsz, seqlen, n_q, d_h)
        q_ext.scatter_(1, idx_q, q)
    else:
        pos_ext = torch.where(mask, tok_pos, torch.full_like(tok_pos, t_cap))
        idx_q = pos_ext.view(bsz, seqlen, 1, 1).expand(bsz, seqlen, n_q, d_h)
        q_ext.scatter_(1, idx_q, q)
    out_all = _call_dyadic_module_v80(dyadic_attn, q_ext[:, :t_cap, :, :], k_all, v_all)
    g_idx = tok_pos.clamp(0, t_cap - 1).view(bsz, seqlen, 1, 1).expand(bsz, seqlen, n_q, d_h)
    out_h = out_all.gather(1, g_idx)
    if mask is not None:
        out_h = torch.where(mask.view(bsz, seqlen, 1, 1), out_h, torch.zeros_like(out_h))
    return out_h


@torch.no_grad()
def run_dyadic_step_v80(
    dyadic_attn: Any,
    q_step: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    pos_safe: Tensor,
    *,
    t_lim: int | None = None,
    kv_vis: Tensor | None = None,
    return_attn_weights: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Exact 1-token stateful ``SubquadraticDyadicGroupedPagedAttention`` decode step (``CUDAGraph`` pure!)."""
    from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp

    orig_dt = q_step.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    dev = q_step.device
    bsz, _, h_q, d_k = q_step.shape
    h_kv = int(k_cache.shape[1])
    t_max = int(k_cache.shape[2])
    t_len = t_max if t_lim is None else max(1, min(t_max, int(t_lim)))
    cfg = dyadic_attn.cfg
    k_tot = int(cfg.k_total)
    g_node = int(cfg.groups_per_node)
    scale = 1.0 / math.sqrt(float(d_k))
    use_beam = (cfg.routing_mode == "beam_dyadic") and (int(cfg.beam_width) > 0)
    rep_qk = h_q // h_kv

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        qf = q_step.permute(0, 2, 1, 3).to(dtype=work_dt) * scale  # [B, H_q, 1, d_k]
        kf = k_cache[:, :, :t_len, :].to(dtype=work_dt)  # [B, H_kv, T, d_k]
        vf = v_cache[:, :, :t_len, :].to(dtype=work_dt)  # [B, H_kv, T, d_v]
        beta_f = dyadic_attn.dyadic_beta.to(device=dev, dtype=work_dt)
        bias_f = dyadic_attn.dyadic_bias.to(device=dev, dtype=work_dt)

        pos_cl = pos_safe.clamp(0, t_len - 1).to(dtype=torch.long).view(bsz, 1)
        j_all = torch.arange(t_len, device=dev, dtype=torch.long).view(1, 1, t_len)
        j_2d = j_all.view(1, t_len)
        comp_idx: Tensor | None = None
        if kv_vis is not None:
            vis_t = kv_vis[:, :t_len].to(device=dev, dtype=torch.bool)
            vis_caus = vis_t & (j_2d <= pos_cl)
            doc_len = vis_caus.sum(dim=-1, keepdim=True)
            # Pure-tensor stable left-compaction of valid causal KV slots (0 host syncs, 0 nonzero()):
            rank_c = torch.cumsum(vis_caus.to(dtype=torch.long), dim=-1) - 1
            dst_c = torch.where(vis_caus, rank_c, torch.full_like(rank_c, t_len))
            comp_to_orig = torch.zeros((bsz, t_len + 1), device=dev, dtype=torch.long)
            comp_to_orig.scatter_(1, dst_c, j_2d.expand(bsz, t_len))
            comp_idx = comp_to_orig[:, :t_len]  # [B, t_len]
            g_kv = comp_idx.view(bsz, 1, t_len, 1).expand(bsz, h_kv, t_len, d_k)
            valid_c = (j_2d < doc_len).view(bsz, 1, t_len, 1)
            kf = torch.where(valid_c, kf.gather(2, g_kv), torch.zeros_like(kf))
            vf = torch.where(valid_c, vf.gather(2, g_kv), torch.zeros_like(vf))
        else:
            doc_len = pos_cl + 1
            valid_c = (j_2d < doc_len).view(bsz, 1, t_len, 1)
            vf = torch.where(valid_c, vf, torch.zeros_like(vf))

        seg_start = torch.zeros((bsz, t_len), device=dev, dtype=torch.long)
        seg_end = torch.full((bsz, t_len), t_len, device=dev, dtype=torch.long)
        tree = sgp.build_dyadic_tree(
            kf,
            vf,
            seg_start,
            seg_end,
            dyadic_attn.dir_bank,
            cfg,
            compute_cert_radii=False,
            require_bank_normal_f64=False,
        )
        layout = tree["layout"]
        n_levels = int(layout.n_levels)
        node_k = tree["node_k"]
        node_v = tree["node_v"]
        node_start = tree["node_start"]
        node_prom_pos = tree["node_prom_pos"]
        node_left = tree["node_left_child"]
        node_right = tree["node_right_child"]

        n_sk = (doc_len - int(cfg.window_size)).clamp(min=0, max=int(cfg.sink_tokens))
        n_pg = (doc_len - (int(cfg.window_size) + int(cfg.sink_tokens))).clamp(min=0) // int(cfg.page_size)
        rem_end = n_sk + int(cfg.page_size) * n_pg

        neg_inf = torch.full((), float("-inf"), device=dev, dtype=work_dt)
        zero_f = torch.zeros((), device=dev, dtype=work_dt)
        one_f = torch.ones((), device=dev, dtype=work_dt)

        # 1. Exact local window [rem_end, doc_len - 1]
        vis_loc = ((j_all >= rem_end.unsqueeze(-1)) & (j_all < doc_len.unsqueeze(-1))).unsqueeze(1)
        s_loc = sgp._gqa_qk_matmul(qf, kf)  # [B, H_q, 1, t_len]
        m_shift = torch.where(vis_loc, s_loc, neg_inf).amax(dim=-1)

        # 2. Direct O(S) sinks [0 .. n_sk - 1]
        vis_sink: Tensor | None = None
        s_sink: Tensor | None = None
        v_sink_g: Tensor | None = None
        if int(cfg.sink_tokens) > 0:
            sk_off = torch.arange(int(cfg.sink_tokens), device=dev, dtype=torch.long).view(1, 1, int(cfg.sink_tokens))
            vis_sk_bq = sk_off < n_sk.unsqueeze(-1)
            j_sk = torch.where(vis_sk_bq, sk_off, torch.zeros_like(sk_off)).clamp(0, t_len - 1)
            flat_js = j_sk.reshape(bsz, 1, int(cfg.sink_tokens), 1)
            k_sk_g = kf.gather(2, flat_js.expand(bsz, h_kv, int(cfg.sink_tokens), d_k)).unsqueeze(2)
            v_sink_g = vf.gather(2, flat_js.expand(bsz, h_kv, int(cfg.sink_tokens), d_k)).unsqueeze(2)
            q_rk = qf.reshape(bsz, h_kv, rep_qk, 1, 1, d_k)
            s_sink = (q_rk * k_sk_g.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, 1, int(cfg.sink_tokens))
            vis_sink = vis_sk_bq.unsqueeze(1)
            m_shift = torch.maximum(m_shift, torch.where(vis_sink, s_sink, neg_inf).amax(dim=-1))

        # 3. Dyadic remote nodes for the single query at pos_cl
        lvl_idx_l: list[Tensor] = []
        lvl_vis_list: list[Tensor] = []
        lvl_scores_list: list[Tensor] = []
        lvl_v_list: list[Tensor] = []
        if n_levels > 0:
            s_sub = torch.zeros((bsz, 1), device=dev, dtype=torch.long)
            st_idx_l, st_vis_l = sgp._compute_query_dyadic_nodes_for_chunk(s_sub, n_pg, layout, cfg)
            if use_beam:
                lvl_idx_l, lvl_vis_list = sgp._compute_beam_dyadic_nodes_for_chunk(
                    qf, node_k, node_left, node_right, st_idx_l, st_vis_l, layout, cfg
                )
            else:
                lvl_idx_l, lvl_vis_list = st_idx_l, st_vis_l
            q_rk_n = qf.reshape(bsz, h_kv, rep_qk, 1, 1, 1, d_k)
            q_hq_n = qf.view(bsz, h_q, 1, 1, 1, d_k)
            for lvl in range(n_levels):
                n_idx = lvl_idx_l[lvl]
                n_vis = lvl_vis_list[lvl]
                is_comp = (int(layout.level_widths[lvl]) - k_tot) > 1
                if use_beam:
                    nk_l = sgp._gather_node_kv_hq(node_k, n_idx)
                    nv_l = sgp._gather_node_kv_hq(node_v, n_idx)
                    raw_sc = (q_hq_n * nk_l).sum(dim=-1)
                    n_vis_hq4 = n_vis
                else:
                    nk_l = sgp._gather_node_kv_for_level(node_k, n_idx)
                    nv_l = sgp._gather_node_kv_for_level(node_v, n_idx)
                    raw_sc = (q_rk_n * nk_l.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, 1, 3, g_node)
                    n_vis_hq4 = n_vis.unsqueeze(1)
                n_vis_hq5 = n_vis_hq4.unsqueeze(-1)
                if is_comp:
                    b_l = beta_f[:, lvl].view(1, h_q, 1, 1)
                    o_l = bias_f[:, lvl].view(1, h_q, 1, 1)
                    a_res = b_l * torch.where(n_vis_hq4, raw_sc[..., k_tot], zero_f) + o_l
                    if k_tot > 0:
                        s_prom = torch.where(n_vis_hq5, raw_sc[..., :k_tot], zero_f)
                        sc_l = torch.cat((s_prom, a_res.unsqueeze(-1)), dim=-1)
                    else:
                        sc_l = a_res.unsqueeze(-1)
                else:
                    sc_l = torch.where(n_vis_hq5, raw_sc, zero_f)
                m_shift = torch.maximum(m_shift, torch.where(n_vis_hq5, sc_l, neg_inf).amax(dim=(-2, -1)))
                lvl_scores_list.append(sc_l)
                lvl_v_list.append(nv_l)

        # 4. Multiplicity-aware softmax accumulation
        shift_ok = torch.isfinite(m_shift)
        m_safe = torch.where(shift_ok, m_shift, zero_f)
        ms_e = m_safe.unsqueeze(-1)
        loc_ev = vis_loc & shift_ok.unsqueeze(-1)
        w_loc = torch.where(loc_ev, torch.exp(torch.where(loc_ev, s_loc - ms_e, zero_f)), zero_f)
        z_tot = w_loc.sum(dim=-1)
        num_tot = sgp._gqa_wv_matmul(w_loc, vf)
        w_tok: Tensor | None = w_loc.squeeze(2).clone() if return_attn_weights else None
        j_pos = j_all.view(1, 1, 1, t_len)
        prom_hq = (
            (node_prom_pos.repeat_interleave(rep_qk, dim=1) if rep_qk > 1 else node_prom_pos)
            if (return_attn_weights and n_levels > 0 and k_tot > 0)
            else None
        )

        if int(cfg.sink_tokens) > 0 and vis_sink is not None and s_sink is not None and v_sink_g is not None:
            sk_ev = vis_sink & shift_ok.unsqueeze(-1)
            w_sk = torch.where(sk_ev, torch.exp(torch.where(sk_ev, s_sink - ms_e, zero_f)), zero_f)
            z_tot = z_tot + w_sk.sum(dim=-1)
            w_sk_r = w_sk.reshape(bsz, h_kv, rep_qk, 1, int(cfg.sink_tokens), 1)
            num_tot = num_tot + (w_sk_r * v_sink_g.unsqueeze(2)).sum(dim=-2).reshape(bsz, h_q, 1, d_k)
            if w_tok is not None:
                w_tok.scatter_add_(2, j_sk.expand(bsz, h_q, int(cfg.sink_tokens)), w_sk.squeeze(2))

        for lvl in range(n_levels):
            n_vis = lvl_vis_list[lvl]
            sc_l = lvl_scores_list[lvl]
            nv_l = lvl_v_list[lvl]
            w_lvl = int(layout.level_widths[lvl])
            n_res_f = float(w_lvl - k_tot)
            n_vis_hq5 = n_vis.unsqueeze(-1) if use_beam else n_vis.view(bsz, 1, 1, 3, 1)
            n_ev = n_vis_hq5 & shift_ok.view(bsz, h_q, 1, 1, 1)
            w_base = torch.where(
                n_ev, torch.exp(torch.where(n_ev, sc_l - m_safe.view(bsz, h_q, 1, 1, 1), zero_f)), zero_f
            )
            if k_tot > 0:
                mult_v = torch.ones((1, 1, 1, 1, g_node), device=dev, dtype=work_dt)
                mult_v[..., k_tot] = n_res_f
                w_l = w_base * mult_v
            else:
                w_l = w_base * n_res_f
            z_tot = z_tot + w_l.sum(dim=(-2, -1))
            if use_beam:
                num_tot = num_tot + (w_l.unsqueeze(-1) * nv_l).sum(dim=(-3, -2))
            else:
                w_l_r = w_l.reshape(bsz, h_kv, rep_qk, 1, 3, g_node, 1)
                num_tot = num_tot + (w_l_r * nv_l.unsqueeze(2)).sum(dim=(-3, -2)).reshape(bsz, h_q, 1, d_k)
            if w_tok is not None:
                n_idx = lvl_idx_l[lvl]
                c_slots = int(n_idx.shape[-1])
                n_idx_bhc = n_idx.squeeze(2) if use_beam else n_idx.expand(bsz, h_q, c_slots)
                n_start = node_start.unsqueeze(1).expand(bsz, h_q, -1).gather(2, n_idx_bhc)
                w_res = w_base[..., k_tot].squeeze(2)
                in_node = (j_pos >= n_start.unsqueeze(-1)) & (j_pos < (n_start + w_lvl).unsqueeze(-1))
                if prom_hq is not None:
                    n_prom = prom_hq.gather(2, n_idx_bhc.unsqueeze(-1).expand(bsz, h_q, c_slots, k_tot))
                    is_prom = (j_pos.unsqueeze(-2) == n_prom.unsqueeze(-1)).any(dim=-2)
                    w_tok = w_tok + torch.where(in_node & (~is_prom), w_res.unsqueeze(-1), zero_f).sum(dim=2)
                    w_tok.scatter_add_(
                        2,
                        n_prom.clamp(0, t_len - 1).reshape(bsz, h_q, c_slots * k_tot),
                        w_base[..., :k_tot].squeeze(2).reshape(bsz, h_q, c_slots * k_tot),
                    )
                else:
                    w_tok = w_tok + torch.where(in_node, w_res.unsqueeze(-1), zero_f).sum(dim=2)

        z_safe = torch.where(z_tot > 0.0, z_tot, one_f)
        out_h = torch.where((z_tot > 0.0).unsqueeze(-1), num_tot / z_safe.unsqueeze(-1), zero_f)
        if w_tok is not None:
            attn_w = torch.where(z_tot > 0.0, w_tok / z_safe, zero_f)
            if comp_idx is not None:
                attn_w_orig = torch.zeros_like(attn_w)
                attn_w_orig.scatter_add_(2, comp_idx.unsqueeze(1).expand(bsz, h_q, t_len), attn_w)
                attn_w = attn_w_orig
            if t_len < t_max:
                attn_w = torch.nn.functional.pad(attn_w, (0, t_max - t_len))
            return out_h.to(dtype=orig_dt).permute(0, 2, 1, 3), attn_w
    return out_h.to(dtype=orig_dt).permute(0, 2, 1, 3)  # [B, 1, H_q, d_k]
