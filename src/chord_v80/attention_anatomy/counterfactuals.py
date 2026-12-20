# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 Causal Design-D WY/DeltaProduct, Exact `DHI05` Cumulant & Adaptive Dyadic Tree Counterfactuals (`#1396`)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.design_d_chunked import causal_design_d_smooth_state_gpu_v80
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80


@torch.no_grad()
def _topk_remote_peak_component_gpu_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    v: Tensor,          # [B, H_kv, T, D]
    lse_all: Tensor,    # [B, H_q, T]
    *,
    sink_len: int,
    local_window: int,
    peak_k: int = 8,
    q_block: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact `(m_peak_k, o_peak_k, top_idx)` on deterministic top-`peak_k` remote keys (`B06`/`B09`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(acc_dt)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(acc_dt)

    k_sel_max = max(1, int(peak_k))
    m_pk = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=acc_dt)
    o_pk = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=acc_dt)
    idx_out = torch.full((b_sz, h_q, t_len, k_sel_max), -1, device=dev, dtype=torch.int64)
    neg_inf = -1.0e30
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_s = (q_pos - local_window + 1).clamp_min(sink_len)
        q_blk = q[:, :, q0:q1, :].to(acc_dt)
        k_pos = torch.arange(0, q1, device=dev, dtype=torch.int64)
        sc = torch.matmul(q_blk, k_exp[:, :, :q1, :].transpose(-1, -2)) * scale_f
        rem_2d = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] >= sink_len) & (k_pos[None, :] < loc_s[:, None])
        sc_rem = torch.where(rem_2d[None, None, :, :], sc, torch.full_like(sc, neg_inf))
        k_eff = min(k_sel_max, q1)
        idxs = torch.argsort(sc_rem, dim=-1, descending=True, stable=True)[..., :k_eff]
        vals = torch.gather(sc_rem, -1, idxs)
        valid = vals > (-1.0e29)
        d_k = (vals.to(torch.float64) - lse_all[:, :, q0:q1].to(torch.float64).unsqueeze(-1)).clamp_max(0.0)
        p_k = torch.where(valid, torch.exp(d_k).to(acc_dt), torch.zeros_like(vals))
        m_pk[:, :, q0:q1] = p_k.sum(dim=-1)
        safe_i = idxs.clamp(0, max(0, q1 - 1))
        idx_out[:, :, q0:q1, :k_eff] = torch.where(valid, idxs, torch.full_like(idxs, -1))
        v_sel = torch.gather(
            v_exp[:, :, :q1, :], 2, safe_i.reshape(b_sz, h_q, qb * k_eff).unsqueeze(-1).expand(-1, -1, -1, d_h)
        ).reshape(b_sz, h_q, qb, k_eff, d_h)
        o_pk[:, :, q0:q1, :] = torch.einsum("bhqk,bhqkd->bhqd", p_k, v_sel)
    return m_pk, o_pk, idx_out


@torch.no_grad()
def _masked_conditional_output_gpu_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    v: Tensor,          # [B, H_kv, T, D]
    *,
    sink_len: int,
    local_window: int,
    exclude_idx_k: Tensor | None = None,  # [B, H_q, T, K] exact top-k remote indices to exclude (`B06`)
    lse_all: Tensor | None = None,
    tau_peak: float = 0.01,
    remote_lse_only: bool = False,
    q_block: int = 256,
    k_block: int = 256,
) -> Tensor:
    """Stable tiled masked online softmax over retained keys, or smooth-complement LSE (`remote_lse_only=True`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(acc_dt)
    v_exp = None if remote_lse_only else (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(acc_dt)

    out = (
        torch.full((b_sz, h_q, t_len), -1.0e30, device=dev, dtype=torch.float64)
        if remote_lse_only
        else torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=acc_dt)
    )
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    kb_step = min(int(k_block), max(1, t_len - 1)) if t_len > 1 else 1
    neg_inf = -1.0e30

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_s = (q_pos - local_window + 1).clamp_min(sink_len)
        q_blk = q[:, :, q0:q1, :].to(acc_dt)
        ex_blk = exclude_idx_k[:, :, q0:q1, :] if exclude_idx_k is not None else None
        lse_blk = lse_all[:, :, q0:q1].to(torch.float64) if lse_all is not None else None

        m_max = torch.full((b_sz, h_q, qb), neg_inf, device=dev, dtype=acc_dt)
        l_sum = torch.zeros((b_sz, h_q, qb), device=dev, dtype=acc_dt)
        o_acc = None if remote_lse_only else torch.zeros((b_sz, h_q, qb, d_h), device=dev, dtype=acc_dt)

        for k0 in range(0, q1, kb_step):
            k1 = min(q1, k0 + kb_step)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            is_rem = ((k_pos[None, :] >= sink_len) & (k_pos[None, :] < loc_s[:, None]))[None, None, :, :]
            sc = torch.matmul(q_blk, k_exp[:, :, k0:k1, :].transpose(-1, -2)) * scale_f
            if ex_blk is not None:
                is_ex = (k_pos[None, None, None, :, None] == ex_blk.unsqueeze(3)).any(dim=-1)
                keep = (causal & is_rem & (~is_ex)) if remote_lse_only else (causal & (~is_ex))
            else:
                assert_lse = lse_blk.unsqueeze(-1) if lse_blk is not None else torch.zeros_like(sc, dtype=torch.float64)
                p_orig = torch.exp((sc.to(torch.float64) - assert_lse).clamp_max(0.0)).to(acc_dt)
                keep = causal & (~(is_rem & (p_orig >= float(tau_peak))))
            sc_m = torch.where(keep, sc, torch.full_like(sc, neg_inf))
            nm = torch.maximum(m_max, sc_m.max(dim=-1).values)
            alpha = torch.exp(torch.where(m_max > -1.0e29, m_max - nm, torch.full_like(m_max, neg_inf)))
            w_tile = torch.where(keep, torch.exp((sc_m - nm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc))
            l_sum = l_sum * alpha + w_tile.sum(dim=-1)
            if o_acc is not None and v_exp is not None:
                o_acc = o_acc * alpha.unsqueeze(-1) + torch.matmul(w_tile, v_exp[:, :, k0:k1, :])
            m_max = nm

        if remote_lse_only:
            has_k = (m_max > -1.0e29) & (l_sum > 0.0)
            lse_b = m_max.to(torch.float64) + torch.log(l_sum.to(torch.float64).clamp_min(1e-300))
            out[:, :, q0:q1] = torch.where(has_k, lse_b, torch.full_like(lse_b, neg_inf))
        elif o_acc is not None:
            out[:, :, q0:q1, :] = o_acc / l_sum.clamp_min(1e-30).unsqueeze(-1)
    return out


@torch.no_grad()
def _smooth_complement_lse_gpu_v80(
    q: Tensor, k: Tensor, *, sink_len: int, local_window: int, exclude_idx_k: Tensor
) -> Tensor:
    """Stable tiled log-sum-exp strictly over `I_smooth,k(t) = [S, t-W] \\ TopK_k(t)` (ZERO `1 - m` cancellation!)."""
    return _masked_conditional_output_gpu_v80(
        q, k, k, sink_len=sink_len, local_window=local_window, exclude_idx_k=exclude_idx_k, remote_lse_only=True
    )


@torch.no_grad()
def _peak_dyadic_budget_output_gpu_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lse_all: Tensor,
    *,
    sink_len: int,
    local_window: int,
    tau_peak: float,
    b_open: int,
    peak_k: int | None = 8,
    top_idx_k: Tensor | None = None,
    page_size: int = 16,
    q_block: int = 64,
) -> Tensor:
    """Top-down Adaptive Dyadic Tree retrieval targeting exact top-`k` peaks with exact partial-node boxes (`B09`)."""
    if peak_k is not None and top_idx_k is None:
        _, _, top_idx_k = _topk_remote_peak_component_gpu_v80(
            q, k, v, lse_all, sink_len=sink_len, local_window=local_window, peak_k=int(peak_k), q_block=q_block
        )
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(acc_dt)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(acc_dt)

    n_pages = (t_len + page_size - 1) // page_size
    n_pow2 = 1
    while n_pow2 < n_pages:
        n_pow2 *= 2
    pad_t = n_pow2 * page_size - t_len
    k_pad = F.pad(k_exp, (0, 0, 0, pad_t)) if pad_t > 0 else k_exp
    v_pad = F.pad(v_exp, (0, 0, 0, pad_t)) if pad_t > 0 else v_exp
    k_pg = k_pad.reshape(b_sz, h_q, n_pow2, page_size, d_h)
    v_pg = v_pad.reshape(b_sz, h_q, n_pow2, page_size, d_h)
    tok_pos_pg = torch.arange(n_pow2 * page_size, device=dev, dtype=torch.int64).reshape(n_pow2, page_size)
    valid_tok_pg = (tok_pos_pg >= sink_len) & (tok_pos_pg < t_len)

    k_min_0 = torch.where(valid_tok_pg[None, None, :, :, None], k_pg, torch.full_like(k_pg, 1.0e30)).min(dim=3).values
    k_max_0 = torch.where(valid_tok_pg[None, None, :, :, None], k_pg, torch.full_like(k_pg, -1.0e30)).max(dim=3).values
    tree_min: list[Tensor] = [k_min_0]
    tree_max: list[Tensor] = [k_max_0]
    span = page_size
    spans: list[int] = [span]
    while int(tree_min[-1].size(2)) > 1:
        cm, cx = tree_min[-1], tree_max[-1]
        n_cur = int(cm.size(2))
        tree_min.append(cm.reshape(b_sz, h_q, n_cur // 2, 2, d_h).min(dim=3).values)
        tree_max.append(cx.reshape(b_sz, h_q, n_cur // 2, 2, d_h).max(dim=3).values)
        span *= 2
        spans.append(span)

    o_peak_hat = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=acc_dt)
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    k_budget = max(1, int(b_open))
    pg_ar = torch.arange(page_size, device=dev, dtype=torch.int64)

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_s = (q_pos - local_window + 1).clamp_min(sink_len)  # remote keys: [sink_len, loc_s)
        q_blk = q[:, :, q0:q1, :].to(acc_dt)
        q_pos_p, q_neg_p = q_blk.clamp_min(0.0), q_blk.clamp_max(0.0)

        # B09 FIX: Compute exact causal box of the UNIQUE partial boundary leaf page [p_bd*P, loc_s)
        # and propagate its exact causal union up every ancestor containing loc_s - 1!
        p_bd = ((loc_s - 1).clamp_min(0) // page_size).clamp_max(n_pow2 - 1)  # [qb]
        bd_tok = p_bd[:, None] * page_size + pg_ar[None, :]  # [qb, P]
        bd_val = (bd_tok >= sink_len) & (bd_tok < loc_s[:, None]) & (bd_tok < t_len)
        k_bd = k_pg.index_select(2, p_bd)  # [B, H, qb, P, D]
        bd_min = torch.where(bd_val[None, None, :, :, None], k_bd, torch.full_like(k_bd, 1.0e30)).min(dim=3).values
        bd_max = torch.where(bd_val[None, None, :, :, None], k_bd, torch.full_like(k_bd, -1.0e30)).max(dim=3).values

        # Build exact causal box for the unique partial node at EVERY tree level (0 = leaf -> L-1)
        part_min_lvls: list[Tensor] = [bd_min]
        part_max_lvls: list[Tensor] = [bd_max]
        cur_p = p_bd
        for lvl in range(len(tree_min) - 1):
            is_right = (cur_p % 2) == 1
            left_sib = (cur_p - 1).clamp_min(0)
            l_min = tree_min[lvl].index_select(2, left_sib)
            l_max = tree_max[lvl].index_select(2, left_sib)
            # If boundary node is right child, parent's causal box = union(complete left child, partial right child)!
            # If boundary node is left child, parent's causal box = partial left child ONLY (right child is future)!
            p_min_next = torch.where(
                is_right[None, None, :, None], torch.minimum(l_min, part_min_lvls[-1]), part_min_lvls[-1]
            )
            p_max_next = torch.where(
                is_right[None, None, :, None], torch.maximum(l_max, part_max_lvls[-1]), part_max_lvls[-1]
            )
            part_min_lvls.append(p_min_next)
            part_max_lvls.append(p_max_next)
            cur_p = cur_p // 2

        act_nodes = torch.zeros((b_sz, h_q, qb, 1), device=dev, dtype=torch.int64)
        for lvl in range(len(tree_min) - 1, 0, -1):
            ch = torch.cat((act_nodes * 2, act_nodes * 2 + 1), dim=-1)
            ch_span = spans[lvl - 1]
            ch_start = ch * ch_span
            ch_end = (ch_start + ch_span - 1).clamp_max(t_len - 1)
            ch_valid = (ch_start < loc_s[None, None, :, None]) & (ch_end >= sink_len) & (ch_start < t_len)
            is_partial = ch_valid & ((ch_start + ch_span) > loc_s[None, None, :, None])
            cm_lvl, cx_lvl = tree_min[lvl - 1], tree_max[lvl - 1]
            n_ch = int(ch.size(-1))
            ch_idx = ch.reshape(b_sz, h_q, qb * n_ch).unsqueeze(-1).expand(-1, -1, -1, d_h)
            c_min = torch.gather(cm_lvl, 2, ch_idx).reshape(b_sz, h_q, qb, n_ch, d_h)
            c_max = torch.gather(cx_lvl, 2, ch_idx).reshape(b_sz, h_q, qb, n_ch, d_h)
            # Substitute exact node-specific causal box on the unique partial node!
            pm_e = part_min_lvls[lvl - 1].unsqueeze(3).expand_as(c_min)
            px_e = part_max_lvls[lvl - 1].unsqueeze(3).expand_as(c_max)
            c_min_eff = torch.where(is_partial.unsqueeze(-1), pm_e, c_min)
            c_max_eff = torch.where(is_partial.unsqueeze(-1), px_e, c_max)
            ub = (q_pos_p.unsqueeze(3) * c_max_eff + q_neg_p.unsqueeze(3) * c_min_eff).sum(dim=-1) * scale_f
            ub_m = torch.where(ch_valid, ub, torch.full_like(ub, -1.0e30))
            k_keep = min(k_budget, n_ch)
            top_i = torch.topk(ub_m, k=k_keep, dim=-1, largest=True).indices
            act_nodes = torch.gather(ch, -1, top_i)

        k_sel = int(act_nodes.size(-1))
        pg_flat = act_nodes.reshape(b_sz, h_q, qb * k_sel)
        k_sel_pg = torch.gather(k_pg, 2, pg_flat[:, :, :, None, None].expand(-1, -1, -1, page_size, d_h)).reshape(
            b_sz, h_q, qb, k_sel * page_size, d_h
        )
        v_sel_pg = torch.gather(v_pg, 2, pg_flat[:, :, :, None, None].expand(-1, -1, -1, page_size, d_h)).reshape(
            b_sz, h_q, qb, k_sel * page_size, d_h
        )
        tok_ids = (act_nodes.unsqueeze(-1) * page_size + pg_ar).reshape(b_sz, h_q, qb, k_sel * page_size)
        is_r = (tok_ids >= sink_len) & (tok_ids < loc_s[None, None, :, None]) & (tok_ids < t_len)
        sc = (q_blk.unsqueeze(3) * k_sel_pg).sum(dim=-1) * scale_f
        p_raw = torch.exp(
            (sc.to(torch.float64) - lse_all[:, :, q0:q1].to(torch.float64).unsqueeze(-1)).clamp_max(0.0)
        ).to(acc_dt)

        if peak_k is not None and top_idx_k is not None:
            # B09: Target exact top-k peak set! Keep token iff it is in top_idx_k[q0:q1] AND in an opened leaf page!
            ti_blk = top_idx_k[:, :, q0:q1, :]  # [B, H, qb, K]
            in_topk = (tok_ids.unsqueeze(-1) == ti_blk.unsqueeze(3)).any(dim=-1)
            pp = torch.where(is_r & in_topk, p_raw, torch.zeros_like(p_raw))
        else:
            pp = torch.where(is_r & (p_raw >= tau_peak), p_raw, torch.zeros_like(p_raw))
        o_peak_hat[:, :, q0:q1, :] = torch.einsum("bhqk,bhqkd->bhqd", pp, v_sel_pg)

    return o_peak_hat


@torch.no_grad()
def _combine_fixed_chord_with_normalizer_v80(
    anat: dict[str, Tensor],
    dp_state: dict[str, Tensor],
    *,
    normalizer_mode: str,
    m_peak_override: Tensor | None = None,
    o_peak_override: Tensor | None = None,
    m_smooth_override: Tensor | None = None,
) -> Tensor:
    """Hold fixed Chord smooth estimate `r_hat` & consistent top-k non-smooth outputs fixed; swap ONLY normalizer.

    Gates `z_dense`/`z0`/`dhi05_z2` directly on exact integer smooth-complement existence (`dp_state["has_rem"]`)
    and uses stable log-mass `m_smooth_override = exp(lse_sm - lse_all)` so sharp rows never suppress `DHI05`!
    """
    o_pk_use = anat["o_peak"] if o_peak_override is None else o_peak_override.to(anat["o_sink"].dtype)
    m_pk_use = anat["m_peak"] if m_peak_override is None else m_peak_override.to(anat["m_sink"].dtype)
    o_non_sm = anat["o_sink"] + anat["o_loc"] + o_pk_use
    m_non_sm = (anat["m_sink"] + anat["m_loc"] + m_pk_use).clamp_min(0.0)
    if m_smooth_override is not None:
        m_sm_dense = m_smooth_override.to(o_non_sm.dtype).clamp_min(0.0)
    elif m_peak_override is not None:
        m_sm_dense = (1.0 - m_non_sm).clamp_min(0.0)
    else:
        m_sm_dense = anat["m_smooth"].clamp_min(0.0)
    mu_sm_chord = dp_state["r_hat"].to(o_non_sm.dtype)
    # Gate strictly on exact smooth-complement existence (NEVER `m_sm_dense > 1e-12`, which fails at score >= 22!)
    has_sm = dp_state["has_rem"]

    if normalizer_mode == "z_dense":
        r_hat = torch.where(has_sm, m_sm_dense, torch.zeros_like(m_sm_dense))
    elif normalizer_mode == "z0":
        log_r = (dp_state["l_z0"].to(torch.float64) - anat["lse_all"].to(torch.float64)).clamp(-40.0, 20.0)
        r_hat = torch.where(has_sm, torch.exp(log_r).to(o_non_sm.dtype), torch.zeros_like(m_sm_dense))
    elif normalizer_mode == "dhi05_z2":
        log_r = (dp_state["l_z2"].to(torch.float64) - anat["lse_all"].to(torch.float64)).clamp(-40.0, 20.0)
        r_hat = torch.where(has_sm, torch.exp(log_r).to(o_non_sm.dtype), torch.zeros_like(m_sm_dense))
    else:
        raise ValueError(f"Unsupported normalizer_mode={normalizer_mode!r}")

    denom_tot = (m_non_sm + r_hat).clamp_min(1e-12)
    return (o_non_sm + r_hat.unsqueeze(-1) * mu_sm_chord) / denom_tot.unsqueeze(-1)


@torch.no_grad()
def compute_counterfactual_4way_output_gpu_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mode: str,
    sink_len: int = 4,
    local_window: int = 64,
    tau_peak: float = 0.01,
    peak_k: int | None = 8,
    rank_p: int = 2,
    b_open: int = 8,
    page_size: int = 16,
    keep_peak_mask: Tensor | None = None,
    head_mask: Tensor | None = None,
    use_cuda_graph: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return `(o_dense, o_cf)` for any of the 4 exact zero-conflation Stage 3 counterfactual modes."""
    anat = attn_anatomy_4way_tiled_v80(
        q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, use_cuda_graph=use_cuda_graph
    )
    o_dense = anat["o_sink"] + anat["o_loc"] + anat["o_peak"] + anat["o_smooth"]
    if mode == "smooth_dp_exact_z":
        m_pk, o_pk, top_idx = _topk_remote_peak_component_gpu_v80(
            q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=int(peak_k or 8)
        )
        lse_sm = _smooth_complement_lse_gpu_v80(
            q, k, sink_len=sink_len, local_window=local_window, exclude_idx_k=top_idx
        )
        dp = causal_design_d_smooth_state_gpu_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, rank_p=rank_p, query_peak_indices=top_idx,
        )
        d_sm = (lse_sm.to(torch.float64) - anat["lse_all"].to(torch.float64)).clamp(-80.0, 0.0)
        m_sm_k = torch.where(dp["has_rem"], torch.exp(d_sm).to(o_dense.dtype), torch.zeros_like(m_pk))
        o_cf = anat["o_sink"] + anat["o_loc"] + o_pk + m_sm_k.unsqueeze(-1) * dp["r_hat"].to(o_dense.dtype)
    elif mode == "peak_budget_exact_z":
        if peak_k is not None:
            _m_pk, o_pk_true, top_idx = _topk_remote_peak_component_gpu_v80(
                q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=int(peak_k)
            )
            o_pk_hat = _peak_dyadic_budget_output_gpu_v80(
                q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window,
                tau_peak=tau_peak, b_open=b_open, peak_k=int(peak_k), top_idx_k=top_idx, page_size=page_size,
            )
            o_cf = (o_dense - o_pk_true) + o_pk_hat
        else:
            o_pk_hat = _peak_dyadic_budget_output_gpu_v80(
                q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window,
                tau_peak=tau_peak, b_open=b_open, peak_k=None, top_idx_k=None, page_size=page_size,
            )
            o_cf = anat["o_sink"] + anat["o_loc"] + o_pk_hat + anat["o_smooth"]
    elif mode == "mask_peak_conditional":
        keep = (
            torch.zeros_like(anat["m_peak"], dtype=torch.bool)
            if keep_peak_mask is None
            else keep_peak_mask.to(device=q.device, dtype=torch.bool)
        )
        if peak_k is not None:
            # B06 FIX: Direct stable tiled masked online softmax over retained keys (ZERO cancellation at score >= 26!)
            _, _, top_idx = _topk_remote_peak_component_gpu_v80(
                q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=int(peak_k)
            )
            o_no_pk = _masked_conditional_output_gpu_v80(
                q, k, v, sink_len=sink_len, local_window=local_window, exclude_idx_k=top_idx
            ).to(o_dense.dtype)
        else:
            o_no_pk = _masked_conditional_output_gpu_v80(
                q, k, v, sink_len=sink_len, local_window=local_window,
                exclude_idx_k=None, lse_all=anat["lse_all"], tau_peak=tau_peak,
            ).to(o_dense.dtype)
        o_cf = torch.where(keep.unsqueeze(-1), o_dense, o_no_pk)
    elif mode == "z_dense_exact_anchor":
        o_cf = o_dense
    elif mode in ("z_dense", "z0", "dhi05_z2"):
        if peak_k is not None:
            m_pk, o_pk, top_idx = _topk_remote_peak_component_gpu_v80(
                q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=int(peak_k)
            )
            lse_sm = _smooth_complement_lse_gpu_v80(
                q, k, sink_len=sink_len, local_window=local_window, exclude_idx_k=top_idx
            )
        else:
            m_pk, o_pk, top_idx, lse_sm = None, None, None, None
        dp = causal_design_d_smooth_state_gpu_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, rank_p=rank_p, query_peak_indices=top_idx,
        )
        lse64 = anat["lse_all"].to(torch.float64)
        d_sm_o = None if lse_sm is None else (lse_sm.to(torch.float64) - lse64).clamp(-80.0, 0.0)
        m_sm_ov = (
            torch.where(dp["has_rem"], torch.exp(d_sm_o).to(o_dense.dtype), torch.zeros_like(anat["m_smooth"]))
            if d_sm_o is not None
            else None
        )
        o_cf = _combine_fixed_chord_with_normalizer_v80(
            anat, dp, normalizer_mode=mode,
            m_peak_override=m_pk, o_peak_override=o_pk, m_smooth_override=m_sm_ov,
        )
    else:
        raise ValueError(f"Unsupported counterfactual mode={mode!r}")

    if head_mask is not None:
        hm = head_mask.to(device=q.device, dtype=torch.bool).reshape(1, -1, 1, 1)
        o_cf = torch.where(hm, o_cf, o_dense)
    return o_dense, o_cf
