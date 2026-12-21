# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact pure-PyTorch per-query Minimax Positive Affine Exponential Dyadic Bridge & `O(T(S+W))` band exact (Lean #48).

Closes Round 1 audit items ``B02``, ``B08``, ``B12``, and ``B13``:
- Strictly causal per-query frontier evaluation on slice ``[cover.q_start, cover.q_end)`` (`0.0` future-query leak!).
- Explicit boolean ``has_acc`` online softmax (ZERO ``-1e29`` sentinel: exact ``1.0`` even at ``-2e29``!).
- Sink-aligned pages ``[S + pg*P, S + (pg+1)*P)`` matching Lean ``wholeGroups``.
- Streamed ``q_step = 16`` cross-moment contraction (ZERO ``[B,H,T,T]``, ZERO ``[Q,F,D,D]`` gathers, `< 32 MiB`).
- Pure ``O(T(S+W))`` subquadratic ``compute_band_sink_local_exact_v80`` for Arm ``A9`` (`B12`).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    PerQueryCoverV80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "_bridge_pytorch_tiled_fallback_v80",
    "_build_mgs2_orthogonal_features_v80",
    "clear_a9_projection_cache_v80",
    "compute_band_sink_local_exact_v80",
    "positive_feature_state_attn_v80",
]

_MGS2_PROJ_CACHE: dict[tuple[int, int, int, str], Tensor] = {}


def clear_a9_projection_cache_v80() -> None:
    """Clear cached Arm `A9` MGS2 orthogonal projection matrices (`B14`)."""
    _MGS2_PROJ_CACHE.clear()


@torch.no_grad()
def _bridge_pytorch_tiled_fallback_v80(
    q_slice: Tensor,            # [B, H_q, Q_len, D] queries for [cover.q_start, cover.q_end)
    k: Tensor,                  # [B, H_kv, T, D] full keys
    v: Tensor,                  # [B, H_kv, T, D] full values
    tree: DyadicMomentTreeV80,
    cover: PerQueryCoverV80,
    frontier: AdaptiveFrontierV80,
    *,
    use_cross_moment: bool = True,
    calib_log_bias: Tensor | None = None,  # [B, H_q, Q_len, F_closed]
    return_split: bool = False,
) -> dict[str, Tensor]:
    """Exact pure-PyTorch per-query Minimax Bridge (ZERO `[B,H,T,T]`, boolean `has_acc`, 4-dtype pure)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    dev = q_slice.device
    dt = tree.counts.dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    p_sz, s_len = cover.page_size, cover.sink_len

    q_sc = q_slice.to(dt) * scale_f
    k_dt = k.to(dt)
    v_dt = v.to(dt)
    q_pos = torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)  # [Q_len]

    has_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.bool)
    m_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    l_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    o_acc = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)

    def _merge_exact(sc_t: Tensor, v_t: Tensor, mask_t: Tensor) -> None:
        nonlocal has_acc, m_acc, l_acc, o_acc
        # 5D [B, H_q, Q_len, 1, N] prevents ANY 4D (B, H, T, T) shape even when T == S or T == P (`B02/B08`)!
        blk_has = mask_t.any(dim=-1).squeeze(-1)
        sc_m = torch.where(mask_t, sc_t, torch.full_like(sc_t, -float("inf")))
        blk_m = torch.where(blk_has, sc_m.amax(dim=-1).squeeze(-1), torch.zeros_like(m_acc))
        new_has = has_acc | blk_has
        new_m = torch.where(has_acc & blk_has, torch.maximum(m_acc, blk_m), torch.where(blk_has, blk_m, m_acc))
        sc_old = torch.where(has_acc, torch.exp((m_acc - new_m).clamp_max(0.0)), torch.zeros_like(m_acc))
        p_t = torch.where(
            mask_t, torch.exp((sc_t - new_m.unsqueeze(-1).unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc_t)
        )
        l_acc = l_acc * sc_old + p_t.sum(dim=-1).squeeze(-1)
        o_acc = o_acc * sc_old.unsqueeze(-1) + torch.matmul(p_t, v_t).squeeze(3)
        m_acc = new_m
        has_acc = new_has

    # Phase 1A: Exact sink tokens [0, S) with sequence-independent extent `s_len` (`B02` exact prefix invariance!)
    if s_len > 0 and q_len > 0 and t_len > 0:
        k_pos_s = torch.arange(s_len, device=dev, dtype=torch.int64)
        k_safe_s = k_pos_s.clamp_max(t_len - 1)
        ks = k_dt.index_select(2, k_safe_s)
        vs = v_dt.index_select(2, k_safe_s)
        if g_rep > 1:
            ks = ks.repeat_interleave(g_rep, dim=1)
            vs = vs.repeat_interleave(g_rep, dim=1)
        sc_s = torch.matmul(q_sc.unsqueeze(3), ks.unsqueeze(2).transpose(-1, -2))
        m_s = (
            (k_pos_s.reshape(1, 1, 1, 1, s_len) < t_len)
            & (k_pos_s.reshape(1, 1, 1, 1, s_len) <= q_pos.reshape(1, 1, q_len, 1, 1))
        ).expand(b_sz, h_q, q_len, 1, s_len)
        _merge_exact(sc_s, vs.unsqueeze(2), m_s)
        del ks, vs, sc_s, m_s

    # Phase 1B: Exact local window [S + p_hi(t)*P, t] with CONSTANT extent `W + P` & `q_step=32` (`B02`)!
    loc_span = cover.local_window + p_sz
    if loc_span > 0 and q_len > 0 and t_len > 0:
        win_start = torch.where(
            cover.p_hi_q > 0,
            s_len + cover.p_hi_q * p_sz,
            torch.full_like(q_pos, s_len),
        )
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
        q_step = 32
        for q0 in range(0, q_len, q_step):
            q1 = min(q_len, q0 + q_step)
            ql = q1 - q0
            k_idx = win_start[q0:q1, None] + offs[None, :]  # [ql, loc_span]
            qp_s = q_pos[q0:q1, None]
            k_ok = (k_idx < t_len) & (k_idx <= qp_s)
            k_safe = k_idx.clamp(0, max(0, t_len - 1)).reshape(-1)
            kl_kv = k_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            vl_kv = v_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            kl = kl_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else kl_kv
            vl = vl_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else vl_kv
            del kl_kv, vl_kv
            # Keep 5D [B, H_q, ql, 1, loc_span] so constant `loc_span=W+P` never triggers 4D [B,H,T,T] when T==W+P!
            sc_r = torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), kl.transpose(-1, -2))
            m_r = k_ok.reshape(1, 1, ql, 1, loc_span).expand(b_sz, h_q, ql, 1, loc_span)
            ha_s = has_acc[:, :, q0:q1]
            ma_s = m_acc[:, :, q0:q1]
            la_s = l_acc[:, :, q0:q1]
            oa_s = o_acc[:, :, q0:q1, :]
            bh_s = m_r.any(dim=-1).squeeze(-1)
            bm_s = torch.where(
                bh_s, torch.where(m_r, sc_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1).squeeze(-1), 0.0
            )
            nm_s = torch.where(ha_s & bh_s, torch.maximum(ma_s, bm_s), torch.where(bh_s, bm_s, ma_s))
            so_s = torch.where(ha_s, torch.exp((ma_s - nm_s).clamp_max(0.0)), torch.zeros_like(ma_s))
            pt_s = torch.where(m_r, torch.exp((sc_r - nm_s.unsqueeze(-1).unsqueeze(-1)).clamp_max(0.0)), 0.0)
            l_acc[:, :, q0:q1] = la_s * so_s + pt_s.sum(dim=-1).squeeze(-1)
            o_acc[:, :, q0:q1, :] = oa_s * so_s.unsqueeze(-1) + torch.matmul(pt_s, vl).squeeze(3)
            m_acc[:, :, q0:q1] = nm_s
            has_acc[:, :, q0:q1] = ha_s | bh_s
            del kl, vl, sc_r, m_r, pt_s

    # Phase 2: Opened sink-aligned remote pages O_t: [S + pg*P, S + (pg+1)*P) (5D avoids 4D (B,H,T,T) when T == P!)
    b_op = int(frontier.open_pages.size(-1))
    p_offs = torch.arange(p_sz, device=dev, dtype=torch.int64)
    for oi in range(b_op):
        pg = frontier.open_pages[:, :, :, oi]        # [B, H_q, Q_len]
        ov = frontier.open_valid[:, :, :, oi]        # [B, H_q, Q_len]
        tok_idx = s_len + pg.unsqueeze(-1).unsqueeze(-1) * p_sz + p_offs.reshape(1, 1, 1, 1, p_sz)
        tok_ok = ov.unsqueeze(-1).unsqueeze(-1) & (tok_idx < t_len) & (tok_idx <= q_pos.reshape(1, 1, q_len, 1, 1))
        tok_safe = tok_idx.clamp(0, max(0, t_len - 1))
        idx_kv = tok_safe.reshape(b_sz, h_kv, g_rep * q_len * p_sz).unsqueeze(-1).expand(-1, -1, -1, d_h)
        k_pg = torch.gather(k_dt, 2, idx_kv).reshape(b_sz, h_q, q_len, p_sz, d_h)
        v_pg = torch.gather(v_dt, 2, idx_kv).reshape(b_sz, h_q, q_len, p_sz, d_h)
        sc_p = torch.matmul(q_sc.unsqueeze(3), k_pg.transpose(-1, -2))
        _merge_exact(sc_p, v_pg, tok_ok)
        del k_pg, v_pg, sc_p, tok_ok

    l_floor = 1.0e-300 if dt == torch.float64 else 1.0e-30
    if return_split:
        l_ex_s = l_acc.clamp_min(l_floor)
        o_ex_cond = torch.where(has_acc.unsqueeze(-1), o_acc / l_ex_s.unsqueeze(-1), torch.zeros_like(o_acc))
        lse_ex_out = torch.where(
            has_acc,
            m_acc.to(torch.float64) + torch.log(l_ex_s.to(torch.float64)),
            torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64),
        )
        has_cl = torch.zeros_like(has_acc)
        m_cl = torch.zeros_like(m_acc)
        l_cl = torch.zeros_like(l_acc)
        o_cl = torch.zeros_like(o_acc)

    # Phase 3: Closed cells C_t (streamed per slot fi and q_step=16 -> ZERO [Q, F, D, D] allocation!)
    f_cnt = int(frontier.closed_nodes.size(-1))
    cal_all = (
        torch.zeros_like(frontier.closed_lo, dtype=torch.float64)
        if calib_log_bias is None
        else calib_log_bias.to(device=dev, dtype=torch.float64)
    )
    q_cstep = max(1, min(16, q_len))
    for fi in range(f_cnt):
        nid = frontier.closed_nodes[:, :, :, fi]
        cv = frontier.closed_valid[:, :, :, fi]
        lo_g = frontier.closed_lo[:, :, :, fi].to(torch.float64)
        d_g = frontier.closed_width[:, :, :, fi].to(torch.float64).clamp_min(0.0)
        bx_g = frontier.closed_bar_x[:, :, :, fi].to(torch.float64)
        cal_g = cal_all[:, :, :, fi]

        nid_safe = nid.clamp(0, tree.n_nodes - 1)
        idx_kv = nid_safe.reshape(b_sz, h_kv, g_rep * q_len)
        n_g = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, q_len)
        v_g = torch.gather(tree.v_sum, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(b_sz, h_q, q_len, d_h)

        # FP64-exact minimax alpha, gap, m_g, base_w (`B13`)
        alpha64, gap64 = minimax_alpha_and_gap_v80(d_g)
        m_g = ((lo_g + d_g) - 0.5 * gap64 + cal_g).to(dt)
        dx64 = (bx_g - lo_g).clamp_min(0.0)
        base_w = (torch.exp(-d_g) + alpha64 * dx64).to(dt)
        alpha_dt = alpha64.to(dt)
        wz_g = n_g * base_w
        wv_g = base_w.unsqueeze(-1) * v_g

        if use_cross_moment and q_len > 0:
            qc_out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)
            for q0 in range(0, q_len, q_cstep):
                q1 = min(q_len, q0 + q_cstep)
                ql = q1 - q0
                idx_s = nid_safe[:, :, q0:q1].reshape(b_sz, h_kv, g_rep * ql)
                idx_c = idx_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, d_h, d_h)
                c_g = torch.gather(tree.c_cent, 2, idx_c).reshape(b_sz, h_q, ql, d_h, d_h)
                qc_out[:, :, q0:q1, :] = torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), c_g).squeeze(3)
                del c_g
            wv_g = wv_g + alpha_dt.unsqueeze(-1) * qc_out
            del qc_out

        new_has = has_acc | cv
        new_m = torch.where(has_acc & cv, torch.maximum(m_acc, m_g), torch.where(cv, m_g, m_acc))
        sc_old = torch.where(has_acc, torch.exp((m_acc - new_m).clamp_max(0.0)), torch.zeros_like(m_acc))
        sc_new = torch.where(cv, torch.exp((m_g - new_m).clamp_max(0.0)), torch.zeros_like(m_g))
        l_acc = l_acc * sc_old + wz_g * sc_new
        o_acc = o_acc * sc_old.unsqueeze(-1) + wv_g * sc_new.unsqueeze(-1)
        m_acc = new_m
        has_acc = new_has

        if return_split:
            new_hc = has_cl | cv
            new_mc = torch.where(has_cl & cv, torch.maximum(m_cl, m_g), torch.where(cv, m_g, m_cl))
            sc_oc = torch.where(has_cl, torch.exp((m_cl - new_mc).clamp_max(0.0)), torch.zeros_like(m_cl))
            sc_nc = torch.where(cv, torch.exp((m_g - new_mc).clamp_max(0.0)), torch.zeros_like(m_g))
            l_cl = l_cl * sc_oc + wz_g * sc_nc
            o_cl = o_cl * sc_oc.unsqueeze(-1) + wv_g * sc_nc.unsqueeze(-1)
            m_cl = new_mc
            has_cl = new_hc

    l_safe = l_acc.clamp_min(l_floor)
    o_out = torch.where(has_acc.unsqueeze(-1), o_acc / l_safe.unsqueeze(-1), torch.zeros_like(o_acc))
    lse_out = torch.where(
        has_acc,
        m_acc.to(torch.float64) + torch.log(l_safe.to(torch.float64)),
        torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64),
    )
    out_d: dict[str, Tensor] = {"o_out": o_out, "lse_out": lse_out, "m_out": m_acc, "l_out": l_safe}

    if return_split:
        has_cl_pos = has_cl & (l_cl > 0.0)
        l_cs = l_cl.clamp_min(l_floor)
        o_cl_cond = torch.where(has_cl_pos.unsqueeze(-1), o_cl / l_cs.unsqueeze(-1), torch.zeros_like(o_cl))
        lse_cl_out = torch.where(
            has_cl_pos,
            m_cl.to(torch.float64) + torch.log(l_cs.to(torch.float64)),
            torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64),
        )
        out_d["o_exact_cond"] = o_ex_cond
        out_d["lse_exact"] = lse_ex_out
        out_d["o_closed_cond"] = o_cl_cond
        out_d["lse_closed"] = lse_cl_out
        out_d["has_closed"] = has_cl_pos
    return out_d


@torch.no_grad()
def compute_band_sink_local_exact_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    q_chunk: int = 64,
) -> dict[str, Tensor]:
    """Strictly subquadratic ``O(T * (S + W))`` exact causal sink + local window attention for Arm ``A9`` (`B12`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    s_len = max(0, int(sink_len))
    w_loc = max(1, int(local_window))
    sink_lim = min(s_len, t_len)

    q_sc = q.to(dt) * scale_f
    k_dt = k.to(dt)
    v_dt = v.to(dt)
    o_sl_cond = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=dt)
    lse_sl = torch.full((b_sz, h_q, t_len), -float("inf"), device=dev, dtype=torch.float64)

    ks = k_dt[:, :, :sink_lim, :] if sink_lim > 0 else None
    vs = v_dt[:, :, :sink_lim, :] if sink_lim > 0 else None
    if ks is not None and vs is not None and g_rep > 1:
        ks = ks.repeat_interleave(g_rep, dim=1)
        vs = vs.repeat_interleave(g_rep, dim=1)
    k_pos_s = torch.arange(sink_lim, device=dev, dtype=torch.int64) if sink_lim > 0 else None
    loc_offs = torch.arange(w_loc, device=dev, dtype=torch.int64)
    l_floor = 1.0e-300 if dt == torch.float64 else 1.0e-30

    q_step = min(max(1, int(q_chunk)), max(1, t_len - 1)) if t_len > 1 else 1
    for q0 in range(0, t_len, q_step):
        q1 = min(t_len, q0 + q_step)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        q_c = q_sc[:, :, q0:q1, :]

        has_a = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.bool)
        m_a = torch.zeros((b_sz, h_q, ql), device=dev, dtype=dt)
        l_a = torch.zeros((b_sz, h_q, ql), device=dev, dtype=dt)
        o_a = torch.zeros((b_sz, h_q, ql, d_h), device=dev, dtype=dt)

        if sink_lim > 0 and ks is not None and vs is not None and k_pos_s is not None:
            sc_s = torch.matmul(q_c.unsqueeze(2), ks.unsqueeze(2).transpose(-1, -2)).squeeze(2)
            m_s = (k_pos_s.reshape(1, 1, 1, sink_lim) <= q_pos.reshape(1, 1, ql, 1)).expand(b_sz, h_q, ql, sink_lim)
            bh = m_s.any(dim=-1)
            bm = torch.where(bh, torch.where(m_s, sc_s, torch.full_like(sc_s, -float("inf"))).amax(dim=-1), 0.0)
            p_s = torch.where(m_s, torch.exp((sc_s - bm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc_s))
            l_a = p_s.sum(dim=-1)
            o_a = torch.matmul(p_s.unsqueeze(2), vs.unsqueeze(2)).squeeze(2)
            m_a = bm
            has_a = bh

        # Local window: [max(sink_lim, q_pos - w_loc + 1), q_pos]
        loc_start = (q_pos - w_loc + 1).clamp_min(sink_lim)
        k_idx = loc_start[:, None] + loc_offs[None, :]  # [ql, w_loc]
        k_ok = (k_idx < t_len) & (k_idx <= q_pos[:, None])
        k_safe = k_idx.clamp(0, max(0, t_len - 1)).reshape(-1)
        kl = k_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, w_loc, d_h)
        vl = v_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, w_loc, d_h)
        if g_rep > 1:
            kl = kl.repeat_interleave(g_rep, dim=1)
            vl = vl.repeat_interleave(g_rep, dim=1)
        sc_l = torch.matmul(q_c.unsqueeze(3), kl.transpose(-1, -2)).squeeze(3)
        m_l = k_ok.reshape(1, 1, ql, w_loc).expand(b_sz, h_q, ql, w_loc)
        bh_l = m_l.any(dim=-1)
        bm_l = torch.where(bh_l, torch.where(m_l, sc_l, torch.full_like(sc_l, -float("inf"))).amax(dim=-1), 0.0)
        nm = torch.where(has_a & bh_l, torch.maximum(m_a, bm_l), torch.where(bh_l, bm_l, m_a))
        so = torch.where(has_a, torch.exp((m_a - nm).clamp_max(0.0)), torch.zeros_like(m_a))
        p_l = torch.where(m_l, torch.exp((sc_l - nm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc_l))
        l_a = l_a * so + p_l.sum(dim=-1)
        o_a = o_a * so.unsqueeze(-1) + torch.matmul(p_l.unsqueeze(3), vl).squeeze(3)
        m_a = nm
        has_a = has_a | bh_l

        ls = l_a.clamp_min(l_floor)
        o_sl_cond[:, :, q0:q1, :] = torch.where(has_a.unsqueeze(-1), o_a / ls.unsqueeze(-1), torch.zeros_like(o_a))
        lse_sl[:, :, q0:q1] = torch.where(
            has_a,
            m_a.to(torch.float64) + torch.log(ls.to(torch.float64)),
            torch.full((b_sz, h_q, ql), -float("inf"), device=dev, dtype=torch.float64),
        )
    return {"o_sl_cond": o_sl_cond, "lse_sl": lse_sl}


def _build_mgs2_orthogonal_features_v80(d_h: int, m_feat: int, seed: int, device: torch.device) -> Tensor:
    """Build cached pure-GPU MGS2 orthogonal features ``[D, M]`` in FP64 (ZERO `torch.linalg`, `B12/B14`)."""
    cache_key = (int(d_h), int(m_feat), int(seed), str(device))
    if (not _is_fake_mode_active()) and cache_key in _MGS2_PROJ_CACHE:
        return _MGS2_PROJ_CACHE[cache_key]
    n_el = d_h * m_feat
    idx_ar = torch.arange(n_el, device=device, dtype=torch.int64)
    s_base = int(seed) & 0x7FFFFFFF
    h1 = ((idx_ar * 1103515245 + s_base * 12345 + 1013904223) & 0x7FFFFFFF).to(torch.float64)
    h2 = (((idx_ar + n_el) * 1664525 + s_base * 69069 + 1013904223) & 0x7FFFFFFF).to(torch.float64)
    u1 = ((h1 + 1.0) / float(0x80000001)).clamp(1.0e-7, 1.0 - 1.0e-7)
    u2 = (h2 + 0.5) / float(0x80000000)
    w_raw = (torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)).reshape(d_h, m_feat)

    blocks: list[Tensor] = []
    for b0 in range(0, m_feat, d_h):
        b1 = min(m_feat, b0 + d_h)
        k_cols = b1 - b0
        cols: list[Tensor] = []
        for j in range(k_cols):
            vec = w_raw[:, b0 + j]
            for _ in range(2):
                for prev in cols:
                    vec = vec - (vec * prev).sum() * prev
            nrm = torch.sqrt((vec * vec).sum().clamp_min(1.0e-30))
            cols.append(vec / nrm)
        blocks.append(torch.stack(cols, dim=1))
    out = torch.cat(blocks, dim=1) * math.sqrt(float(d_h))
    if not _is_fake_mode_active():
        _MGS2_PROJ_CACHE[cache_key] = out
    return out


@torch.no_grad()
def positive_feature_state_attn_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    num_features: int = 64,
    seed: int = 20260801,
) -> dict[str, Tensor]:
    """Strictly causal, overflow-free, MGS2-orthogonal, subquadratic Arm `A9` feature-state comparator (`B12`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    m_feat = max(8, int(num_features))
    scale_sqrt = float(d_h) ** (-0.25)

    w_proj = _build_mgs2_orthogonal_features_v80(d_h, m_feat, seed, dev)
    q_s = q.to(torch.float64) * scale_sqrt
    k_s = k.to(torch.float64) * scale_sqrt
    v_s = v.to(torch.float64)

    q_proj = torch.matmul(q_s, w_proj) - 0.5 * (q_s * q_s).sum(dim=-1, keepdim=True)
    k_proj = torch.matmul(k_s, w_proj) - 0.5 * (k_s * k_s).sum(dim=-1, keepdim=True)
    log_inv_m = -0.5 * math.log(float(m_feat))
    q_m = q_proj.amax(dim=-1, keepdim=True)
    phi_q = torch.exp((q_proj - q_m).clamp_max(0.0))
    k_tok_m = k_proj.amax(dim=-1)
    phi_k_loc = torch.exp((k_proj - k_tok_m.unsqueeze(-1)).clamp_max(0.0))

    t_ar = torch.arange(t_len, device=dev, dtype=torch.int64)
    j_ar = t_ar - int(local_window)
    j_safe = j_ar.clamp(0, max(0, t_len - 1))
    j_val = j_ar >= int(sink_len)

    z_rem = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    n_rem = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=torch.float64)
    m_rem_out = torch.full((b_sz, h_q, t_len), -float("inf"), device=dev, dtype=torch.float64)
    has_rem_out = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool)

    has_kv = torch.zeros((b_sz, h_kv), device=dev, dtype=torch.bool)
    m_kv = torch.zeros((b_sz, h_kv), device=dev, dtype=torch.float64)
    z_kv = torch.zeros((b_sz, h_kv, m_feat), device=dev, dtype=torch.float64)
    s_kv = torch.zeros((b_sz, h_kv, m_feat, d_h), device=dev, dtype=torch.float64)

    c_s = min(32, max(1, t_len - 1)) if t_len > 1 else 1
    for c0 in range(0, t_len, c_s):
        c1 = min(t_len, c0 + c_s)
        cl = c1 - c0
        js = j_safe[c0:c1]
        jv = j_val[c0:c1]

        km_c = k_tok_m.index_select(2, js)
        pk_c = phi_k_loc.index_select(2, js) * jv.to(torch.float64)[None, None, :, None]
        v_c = v_s.index_select(2, js)
        pq_c = phi_q[:, :, c0:c1, :]

        km_masked = torch.where(jv[None, None, :], km_c, torch.full_like(km_c, -float("inf")))
        c_idx = torch.arange(cl, device=dev, dtype=torch.int64)
        tril_2d = c_idx[:, None] >= c_idx[None, :]
        km_grid = torch.where(
            tril_2d[None, None, :, :],
            km_masked.unsqueeze(2).expand(b_sz, h_kv, cl, cl),
            torch.full((b_sz, h_kv, cl, cl), -float("inf"), device=dev, dtype=torch.float64),
        )
        m_in = km_grid.amax(dim=-1)
        has_in = torch.isfinite(m_in)
        has_u = has_kv.unsqueeze(-1) | has_in
        m_u = torch.where(
            has_kv.unsqueeze(-1) & has_in,
            torch.maximum(m_kv.unsqueeze(-1), m_in),
            torch.where(has_in, m_in, m_kv.unsqueeze(-1)),
        )

        sc_past = torch.where(has_kv.unsqueeze(-1), torch.exp((m_kv.unsqueeze(-1) - m_u).clamp_max(0.0)), 0.0)
        sc_past_q = sc_past.repeat_interleave(g_rep, dim=1) if g_rep > 1 else sc_past
        z_kv_q = z_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else z_kv
        s_kv_q = s_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else s_kv
        z_past = (pq_c * z_kv_q.unsqueeze(2)).sum(dim=-1) * sc_past_q
        o_past = torch.matmul(pq_c, s_kv_q) * sc_past_q.unsqueeze(-1)

        rel_exp = torch.where(
            tril_2d[None, None, :, :] & jv[None, None, None, :],
            torch.exp((km_c.unsqueeze(2) - m_u.unsqueeze(-1)).clamp_max(0.0)),
            torch.zeros((b_sz, h_kv, cl, cl), device=dev, dtype=torch.float64),
        )
        rel_q = rel_exp.repeat_interleave(g_rep, dim=1) if g_rep > 1 else rel_exp
        pk_cq = pk_c.repeat_interleave(g_rep, dim=1) if g_rep > 1 else pk_c
        v_cq = v_c.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v_c
        k_sim = torch.matmul(pq_c.unsqueeze(2), pk_cq.unsqueeze(2).transpose(-1, -2)).squeeze(2) * rel_q
        z_intra = k_sim.sum(dim=-1)
        o_intra = torch.matmul(k_sim.unsqueeze(2), v_cq.unsqueeze(2)).squeeze(2)

        z_rem[:, :, c0:c1] = z_past + z_intra
        n_rem[:, :, c0:c1, :] = o_past + o_intra
        m_u_q = m_u.repeat_interleave(g_rep, dim=1) if g_rep > 1 else m_u
        has_u_q = has_u.repeat_interleave(g_rep, dim=1) if g_rep > 1 else has_u
        m_rem_out[:, :, c0:c1] = m_u_q
        has_rem_out[:, :, c0:c1] = has_u_q

        m_end = m_u[:, :, -1]
        has_end = has_u[:, :, -1]
        sc_ep = torch.where(has_kv, torch.exp((m_kv - m_end).clamp_max(0.0)), 0.0)
        sc_er = torch.where(jv[None, None, :], torch.exp((km_c - m_end.unsqueeze(-1)).clamp_max(0.0)), 0.0)
        pk_scaled = pk_c * sc_er.unsqueeze(-1)
        z_kv = z_kv * sc_ep.unsqueeze(-1) + pk_scaled.sum(dim=2)
        s_kv = s_kv * sc_ep.unsqueeze(-1).unsqueeze(-1) + torch.matmul(pk_scaled.transpose(-1, -2), v_c)
        m_kv = m_end
        has_kv = has_end

    sl = compute_band_sink_local_exact_v80(q, k, v, sink_len=sink_len, local_window=local_window)
    lse_sl = sl["lse_sl"].to(torch.float64)
    o_sl_cond = sl["o_sl_cond"].to(torch.float64)

    has_rem = has_rem_out & (z_rem > 0.0)
    log_shift = q_m.squeeze(-1) + m_rem_out + 2.0 * log_inv_m
    lse_rem = torch.where(
        has_rem,
        log_shift + torch.log(z_rem.clamp_min(1.0e-300)),
        torch.full_like(lse_sl, -float("inf")),
    )
    o_rem_cond = torch.where(has_rem.unsqueeze(-1), n_rem / z_rem.clamp_min(1.0e-300).unsqueeze(-1), 0.0)

    lse_tot = logaddexp_safe_v80(lse_sl, lse_rem)
    w_sl = torch.where(torch.isfinite(lse_sl), torch.exp((lse_sl - lse_tot).clamp_max(0.0)), 0.0)
    w_rm = torch.where(has_rem, torch.exp((lse_rem - lse_tot).clamp_max(0.0)), 0.0)
    o_out = w_sl.unsqueeze(-1) * o_sl_cond + w_rm.unsqueeze(-1) * o_rem_cond
    return {"o_out": o_out.to(q.dtype), "lse_out": lse_tot}
