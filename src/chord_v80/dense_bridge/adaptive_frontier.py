# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strictly Causal Per-Query Adaptive Dyadic Frontier Refinement & Sound Wake Alarm (Lean #48, `B02/B05/B07/B14`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    PerQueryCoverV80,
    compact_tree_slots_v80,
    compute_cell_enclosures_v80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
    precompute_chunk_node_enclosures_v80,
)

__all__ = [
    "AdaptiveFrontierV80",
    "_exact_dense_topk_and_smooth_v80",
    "compute_exact_prefix_bounds_v80",
    "select_adaptive_frontier_v80",
]


@dataclass(frozen=True)
class AdaptiveFrontierV80:
    """Strictly causal per-query frontier ``(closed_nodes, open_pages)`` for slice ``[q_start, q_end)``."""

    q_start: int
    q_end: int
    closed_nodes: Tensor   # [B, H_q, Q_len, F_closed] int64
    closed_valid: Tensor   # [B, H_q, Q_len, F_closed] bool
    closed_lo: Tensor      # [B, H_q, Q_len, F_closed]
    closed_width: Tensor   # [B, H_q, Q_len, F_closed]
    closed_bar_x: Tensor   # [B, H_q, Q_len, F_closed]
    open_pages: Tensor     # [B, H_q, Q_len, B_open] int64
    open_valid: Tensor     # [B, H_q, Q_len, B_open] bool
    alarm_mask: Tensor     # [B, H_q, Q_len] bool (Lean `wake` full-remote sound alarm: 0 FN!)
    alarm_closed: Tensor   # [B, H_q, Q_len] bool (Lean `wake` closed-cell sound alarm)
    z_low_log: Tensor      # [B, H_q, Q_len] float64 conservative Jensen partition lower bound
    max_init_u: Tensor     # [B, H_q, Q_len] float64 max initial cell upper bound U_g


@torch.no_grad()
def compute_exact_prefix_bounds_v80(
    q_sc: Tensor,               # [B, H_q, Q_len, D] scaled queries for [cover.q_start, cover.q_end)
    k: Tensor,                  # [B, H_kv, T, D] full keys
    cover: PerQueryCoverV80,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact ``(lse_exact, lse_exact_low, rem_ex_max_hi)`` on ``E_exact(t)`` (`B06`, `B07`, ZERO `[B,H,T,T]`).

    With sink-aligned pages ``[S + p*P, S + (p+1)*P)``, ``E_exact(t)`` consists strictly of:
    - Sink ``[0, min(S, t + 1))``
    - Right-boundary + local window ``[S + p_hi(t)*P, t]`` (width ``<= W + P - 1``, strictly ``O(W + P)``!).
    """
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    dev = q_sc.device
    dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    gamma_d = higham_gamma_v80(d_h, dt)
    s_len, p_sz = cover.sink_len, cover.page_size

    q_dt = q_sc.to(dt)
    q_abs = q_dt.abs()
    k_dt = k.to(dt)
    k_abs = k_dt.abs()

    q_pos = torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)  # [Q_len]
    loc_start = (q_pos - cover.local_window + 1).clamp_min(s_len)

    lse_ex = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    lse_ex_low = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    rem_max_hi = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)

    # 1. Exact sink tokens [0, min(S, T))
    sink_lim = min(s_len, t_len)
    if sink_lim > 0 and q_len > 0:
        ks = k_dt[:, :, :sink_lim, :]
        ksa = k_abs[:, :, :sink_lim, :]
        if g_rep > 1:
            ks = ks.repeat_interleave(g_rep, dim=1)
            ksa = ksa.repeat_interleave(g_rep, dim=1)
        # 5D matmul prevents any 4D (B, H, T, T) shape when T <= S!
        sc_s = torch.matmul(q_dt.unsqueeze(2), ks.unsqueeze(2).transpose(-1, -2)).squeeze(2).to(torch.float64)
        err_s = (gamma_d * torch.matmul(q_abs.unsqueeze(2), ksa.unsqueeze(2).transpose(-1, -2)).squeeze(2)).to(
            torch.float64
        )
        k_pos_s = torch.arange(sink_lim, device=dev, dtype=torch.int64)
        m_s = (k_pos_s.reshape(1, 1, 1, sink_lim) <= q_pos.reshape(1, 1, q_len, 1))
        has_s = m_s.any(dim=-1)
        sc_sm = torch.where(m_s, sc_s, torch.full_like(sc_s, -float("inf")))
        mx_s = torch.where(has_s, sc_sm.amax(dim=-1), torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.float64))
        sum_s = torch.where(m_s, torch.exp((sc_sm - mx_s.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
        lse_s = torch.where(has_s, mx_s + torch.log(sum_s.clamp_min(1.0e-300)), torch.full_like(mx_s, -float("inf")))

        sc_sl = torch.where(m_s, sc_s - err_s, torch.full_like(sc_s, -float("inf")))
        mx_sl = torch.where(has_s, sc_sl.amax(dim=-1), torch.zeros_like(mx_s))
        sum_sl = torch.where(m_s, torch.exp((sc_sl - mx_sl.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
        lse_sl = torch.where(
            has_s, mx_sl + torch.log(sum_sl.clamp_min(1.0e-300)), torch.full_like(mx_sl, -float("inf"))
        )
        lse_ex = logaddexp_safe_v80(lse_ex, lse_s)
        lse_ex_low = logaddexp_safe_v80(lse_ex_low, lse_sl)

    # 2. Exact right-boundary + local window [S + p_hi(t)*P, t] (span <= W + P - 1, streamed per q_step!)
    loc_span = min(t_len, cover.local_window + p_sz)
    if loc_span > 0 and q_len > 0:
        win_start = torch.where(
            cover.p_hi_q > 0,
            s_len + cover.p_hi_q * p_sz,
            torch.full_like(q_pos, sink_lim),
        )
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
        q_step = min(32, max(1, t_len - 1)) if t_len > 1 else 1
        for q0 in range(0, q_len, q_step):
            q1 = min(q_len, q0 + q_step)
            ql = q1 - q0
            k_idx = win_start[q0:q1, None] + offs[None, :]  # [ql, loc_span]
            qp_s = q_pos[q0:q1, None]
            ls_s = loc_start[q0:q1, None]
            k_ok = (k_idx < t_len) & (k_idx <= qp_s)
            k_safe = k_idx.clamp(0, max(0, t_len - 1)).reshape(-1)
            kl_kv = k_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            kla_kv = k_abs.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            kl = kl_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else kl_kv
            kla = kla_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else kla_kv
            del kl_kv, kla_kv
            sc_r = torch.matmul(q_dt[:, :, q0:q1, :].unsqueeze(3), kl.transpose(-1, -2)).squeeze(3).to(torch.float64)
            err_r = (
                gamma_d * torch.matmul(q_abs[:, :, q0:q1, :].unsqueeze(3), kla.transpose(-1, -2)).squeeze(3)
            ).to(torch.float64)
            del kl, kla
            m_r = k_ok.reshape(1, 1, ql, loc_span)
            has_r = m_r.any(dim=-1)
            sc_rm = torch.where(m_r, sc_r, torch.full_like(sc_r, -float("inf")))
            mx_r = torch.where(has_r, sc_rm.amax(dim=-1), torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64))
            sum_r = torch.where(m_r, torch.exp((sc_rm - mx_r.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
            lse_r = torch.where(
                has_r, mx_r + torch.log(sum_r.clamp_min(1.0e-300)), torch.full_like(mx_r, -float("inf"))
            )

            sc_rl = torch.where(m_r, sc_r - err_r, torch.full_like(sc_r, -float("inf")))
            mx_rl = torch.where(has_r, sc_rl.amax(dim=-1), torch.zeros_like(mx_r))
            sum_rl = torch.where(m_r, torch.exp((sc_rl - mx_rl.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
            lse_rl = torch.where(
                has_r, mx_rl + torch.log(sum_rl.clamp_min(1.0e-300)), torch.full_like(mx_rl, -float("inf"))
            )
            lse_ex[:, :, q0:q1] = logaddexp_safe_v80(lse_ex[:, :, q0:q1], lse_r)
            lse_ex_low[:, :, q0:q1] = logaddexp_safe_v80(lse_ex_low[:, :, q0:q1], lse_rl)

            is_rem_r = (k_ok & (k_idx >= s_len) & (k_idx < ls_s)).reshape(1, 1, ql, loc_span)
            has_rr = is_rem_r.any(dim=-1)
            rm_hi = torch.where(
                has_rr,
                torch.where(is_rem_r, sc_r + err_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1),
                torch.full_like(mx_r, -float("inf")),
            )
            rem_max_hi[:, :, q0:q1] = torch.maximum(rem_max_hi[:, :, q0:q1], rm_hi)

    return lse_ex, lse_ex_low, rem_max_hi


@torch.no_grad()
def _dual_priority_select_v80(
    pri_smooth: Tensor,   # [B, H_q, Q_len, F]
    pri_retr: Tensor,     # [B, H_q, Q_len, F]
    eligible: Tensor,     # [B, H_q, Q_len, F] bool
    node_starts: Tensor,  # [B, H_q, Q_len, F] int64 immutable leaf page start index (`B02`)
    budget: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Collision-free, canonically tie-broken selection returning ``(sel_mask, sel_idx, sel_ok)`` (`B02/B05`).

    Pre-orders slots by immutable ``node_starts`` ascending before stable descending ``argsort`` so equal-priority
    ties NEVER depend on sequence length ``T``, tree padding, or slot layout!
    """
    f_cnt = int(eligible.size(-1))
    b_cap = min(max(0, int(budget)), f_cnt)
    dev = eligible.device
    base_shape = eligible.shape[:-1]
    if b_cap == 0:
        return (
            torch.zeros_like(eligible),
            torch.zeros((*base_shape, 0), device=dev, dtype=torch.int64),
            torch.zeros((*base_shape, 0), device=dev, dtype=torch.bool),
        )

    ninf = -float("inf")
    big_start = (1 << 60)
    k_retr = (b_cap + 1) // 2
    k_sm = b_cap - k_retr

    # Canonical pre-order by immutable node_start ascending (ineligible pushed to end)
    key0 = torch.where(eligible, node_starts, torch.full_like(node_starts, big_start))
    order0 = torch.argsort(key0, dim=-1, descending=False, stable=True)
    elig_o = torch.gather(eligible, -1, order0)
    pr64 = torch.gather(pri_retr.to(torch.float64), -1, order0)
    s_retr_o = torch.where(elig_o, torch.where(torch.isfinite(pr64), pr64, torch.full_like(pr64, -1.0e300)), ninf)
    ord_r = torch.argsort(s_retr_o, dim=-1, descending=True, stable=True)[..., :k_retr]
    idx_r = torch.gather(order0, -1, ord_r)
    ok_r = torch.gather(elig_o, -1, ord_r)

    sel_mask = torch.zeros_like(eligible)
    sel_mask.scatter_(-1, idx_r, ok_r)

    if k_sm > 0:
        rem_elig = eligible & (~sel_mask)
        rem_elig_o = torch.gather(rem_elig, -1, order0)
        ps64 = torch.gather(pri_smooth.to(torch.float64), -1, order0)
        s_sm_o = torch.where(
            rem_elig_o, torch.where(torch.isfinite(ps64), ps64, torch.full_like(ps64, -1.0e300)), ninf
        )
        ord_s = torch.argsort(s_sm_o, dim=-1, descending=True, stable=True)[..., :k_sm]
        idx_s = torch.gather(order0, -1, ord_s)
        ok_s = torch.gather(rem_elig_o, -1, ord_s)
        sel_s = torch.zeros_like(eligible)
        sel_s.scatter_(-1, idx_s, ok_s)
        sel_mask = sel_mask | sel_s
        sel_idx = torch.cat((idx_r, idx_s), dim=-1)
        sel_ok = torch.cat((ok_r, ok_s), dim=-1)
    else:
        sel_idx, sel_ok = idx_r, ok_r
    return sel_mask, sel_idx, sel_ok


def _canonicalize_closed_and_open_v80(
    q_sc: Tensor,
    tree: DyadicMomentTreeV80,
    closed_nodes: Tensor,
    closed_valid: Tensor,
    closed_lo: Tensor,
    closed_width: Tensor,
    closed_bar_x: Tensor,
    open_pages: Tensor,
    open_valid: Tensor,
    *,
    const_on_q_all: Tensor | None = None,
    nid_to_slot: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Sort valid closed cells by ``node_start`` ascending and valid open pages by page index ascending (`B02`)."""
    big_i = (1 << 60)
    c_starts = tree.node_start[closed_nodes.clamp(0, tree.n_nodes - 1)]
    c_key = torch.where(closed_valid, c_starts, torch.full_like(c_starts, big_i))
    c_ord = torch.argsort(c_key, dim=-1, descending=False, stable=True)
    cn = torch.gather(closed_nodes, -1, c_ord)
    cv = torch.gather(closed_valid, -1, c_ord)
    cl = torch.gather(closed_lo, -1, c_ord)
    cw = torch.gather(closed_width, -1, c_ord)
    cb = torch.gather(closed_bar_x, -1, c_ord)
    # Cells constant on every nonzero query coordinate have exact zero intra-cell score spread (`B09/B11/B13`)!
    b_sz, h_q, q_len, f_cnt = (int(cn.size(s)) for s in range(4))
    pre_q = int(const_on_q_all.size(2)) if (const_on_q_all is not None and nid_to_slot is not None) else 0
    if pre_q == q_len and const_on_q_all is not None and nid_to_slot is not None:
        const_c = torch.gather(const_on_q_all, -1, nid_to_slot[cn.clamp(0, tree.n_nodes - 1)])
    else:
        h_kv, d_h = int(tree.k_min.size(1)), int(tree.k_min.size(-1))
        g_rep, dt = h_q // h_kv, tree.k_min.dtype
        const_c = torch.zeros((b_sz, h_q, q_len, f_cnt), device=cn.device, dtype=torch.bool)
        if pre_q > 0 and const_on_q_all is not None and nid_to_slot is not None:
            const_c[:, :, :pre_q, :] = torch.gather(
                const_on_q_all, -1, nid_to_slot[cn[:, :, :pre_q, :].clamp(0, tree.n_nodes - 1)]
            )
        for q0 in range(pre_q, q_len, 32):
            q1 = min(q_len, q0 + 32)
            ql = q1 - q0
            q_w = q_sc[:, :, q0:q1, :].to(dt).unsqueeze(3)
            idx_d = cn[:, :, q0:q1, :].clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * ql * f_cnt).unsqueeze(-1)
            idx_d = idx_d.expand(-1, -1, -1, d_h)
            kmin_g = torch.gather(tree.k_min, 2, idx_d).reshape(b_sz, h_q, ql, f_cnt, d_h)
            kmax_g = torch.gather(tree.k_max, 2, idx_d).reshape(b_sz, h_q, ql, f_cnt, d_h)
            const_c[:, :, q0:q1, :] = ((q_w == 0.0) | (kmin_g == kmax_g)).all(dim=-1)
            del kmin_g, kmax_g, idx_d
    cl = torch.where(const_c, cb, cl)
    cw = torch.where(const_c, torch.zeros_like(cw), cw)
    if int(open_pages.size(-1)) > 1:
        o_key = torch.where(open_valid, open_pages, torch.full_like(open_pages, big_i))
        o_ord = torch.argsort(o_key, dim=-1, descending=False, stable=True)
        op = torch.gather(open_pages, -1, o_ord)
        ov = torch.gather(open_valid, -1, o_ord)
    else:
        op, ov = open_pages, open_valid
    return cn, cv, cl, cw, cb, op, ov


@torch.no_grad()
def select_adaptive_frontier_v80(
    q_sc: Tensor,               # [B, H_q, Q_len, D] scaled queries for [cover.q_start, cover.q_end)
    k: Tensor,                  # [B, H_kv, T, D] full keys
    tree: DyadicMomentTreeV80,
    cover: PerQueryCoverV80,
    *,
    b_open: int = 0,
    beam_width: int = 2,
    tau_wake: float = 0.20,
    gate_by_alarm: bool = False,
    width_escalate_thresh: float | None = None,
    exact_prefix_bounds: tuple[Tensor, Tensor, Tensor] | None = None,
    max_precompute_nodes: int = 1024,
) -> AdaptiveFrontierV80:
    """Strictly causal per-query adaptive frontier & universally sound Lean #48 wake alarm (`B02/B05/B07/B14`)."""
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    dev = q_sc.device
    dt = tree.counts.dtype

    # 1. Exact prefix bounds (always coupled: lse_ex, lse_ex_low, rem_ex_max_hi -> B07 closed!)
    if exact_prefix_bounds is None:
        _, lse_ex_low, rem_ex_max_hi = compute_exact_prefix_bounds_v80(q_sc, k, cover)
    else:
        _, lse_ex_low, rem_ex_max_hi = exact_prefix_bounds

    # 2. Initial strictly-causal disjoint cover G_0
    cur_nodes = cover.init_nodes[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()
    cur_valid = cover.init_valid[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()

    # 3. Precompute strictly-causal active node enclosures ONCE via pure 4D TC GEMMs (per-16-tile cutoff -> exact B02!)
    pre_q_len = q_len
    if q_len > 0 and int(max_precompute_nodes) >= 1:
        t0_f = (cover.q_start // 16) * 16
        for t0_chk in range(t0_f, cover.q_end, 16):
            ph_c = max(0, (t0_chk + 16 - cover.local_window - tree.sink_len) // tree.page_size)
            if compact_tree_slots_v80(ph_c) > int(max_precompute_nodes):
                pre_q_len = max(0, t0_chk - cover.q_start)
                break
    pre_cov = (
        cover
        if pre_q_len == q_len
        else PerQueryCoverV80(
            q_start=cover.q_start, q_end=cover.q_start + pre_q_len, page_size=cover.page_size,
            sink_len=cover.sink_len, local_window=cover.local_window, f_init=cover.f_init,
            p_hi_q=cover.p_hi_q[:pre_q_len], init_nodes=cover.init_nodes[:pre_q_len],
            init_valid=cover.init_valid[:pre_q_len],
        )
    )
    pre = (
        precompute_chunk_node_enclosures_v80(
            q_sc[:, :, :pre_q_len, :], tree, pre_cov, max_nodes=max_precompute_nodes
        )
        if pre_q_len > 0
        else None
    )
    const_all = pre[5] if pre is not None else None
    nid_slot = pre[6] if pre is not None else None

    def _get_enc(nids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if pre is not None and nid_slot is not None:
            ic = nid_slot[nids[:, :, :pre_q_len, :].clamp(0, tree.n_nodes - 1)]
            p_tup = (
                torch.gather(pre[0], -1, ic), torch.gather(pre[1], -1, ic), torch.gather(pre[2], -1, ic),
                torch.gather(pre[3], -1, ic), torch.gather(pre[4], -1, ic),
            )
            if pre_q_len == q_len:
                return p_tup
            f_tup = compute_cell_enclosures_v80(q_sc[:, :, pre_q_len:, :], tree, nids[:, :, pre_q_len:, :])
            return tuple(torch.cat((a, b), dim=2) for a, b in zip(p_tup, f_tup, strict=True))  # type: ignore[return-value]
        return compute_cell_enclosures_v80(q_sc, tree, nids)

    lo0, hi0, w0, bar_x0, bx_err0 = _get_enc(cur_nodes)
    idx0_kv = cur_nodes.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * cover.f_init)
    cnt0 = torch.gather(tree.counts, 2, idx0_kv).reshape(b_sz, h_q, q_len, cover.f_init).to(torch.float64)
    has_c0 = cur_valid.any(dim=-1)
    # Conservative Jensen lower bound: subtract exact Higham dot-product error `bx_err0` from `bar_x0`!
    bar_x0_low = bar_x0.to(torch.float64) - bx_err0.to(torch.float64)
    jensen_t = torch.where(
        cur_valid,
        torch.log(cnt0.clamp_min(1.0)) + bar_x0_low,
        torch.full_like(bar_x0_low, -float("inf")),
    )
    mx_j = torch.where(has_c0, jensen_t.amax(dim=-1), torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.float64))
    sum_j = torch.where(cur_valid, torch.exp((jensen_t - mx_j.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse_cl_low = torch.where(
        has_c0, mx_j + torch.log(sum_j.clamp_min(1.0e-300)), torch.full_like(mx_j, -float("inf"))
    )
    z_low_log = logaddexp_safe_v80(lse_ex_low.to(torch.float64), lse_cl_low)

    hi0_m = torch.where(cur_valid, hi0.to(torch.float64), torch.full_like(hi0, -float("inf"), dtype=torch.float64))
    max_init_u = torch.where(has_c0, hi0_m.amax(dim=-1), torch.full_like(mx_j, -float("inf")))
    # Small FP64 margin (1e-12) handles log/exp transcendental rounding at the exact boundary
    wake_thresh = math.log(max(float(tau_wake), 1.0e-12)) - math.log(8.0) - 1.0e-12
    # Fail-closed: any non-finite valid cell enclosure unconditionally fires the wake alarm (`B06/B07`)!
    nonfinite_c0 = (cur_valid & (~(torch.isfinite(lo0) & torch.isfinite(hi0) & torch.isfinite(bar_x0)))).any(dim=-1)
    alarm_closed = (has_c0 & (max_init_u >= wake_thresh + z_low_log)) | nonfinite_c0
    has_rem_ex = ~torch.isneginf(rem_ex_max_hi)
    rem_ex_nonfin = has_rem_ex & (~torch.isfinite(rem_ex_max_hi))
    z_nonfin = (has_c0 | has_rem_ex) & (~torch.isfinite(z_low_log))
    alarm_mask = alarm_closed | rem_ex_nonfin | z_nonfin | (has_rem_ex & (rem_ex_max_hi >= wake_thresh + z_low_log))

    b_op = max(0, int(b_open))
    if b_op == 0:
        empty_p = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.int64)
        empty_v = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool)
        cn, cv, cl, cw, cb, op, ov = _canonicalize_closed_and_open_v80(
            q_sc, tree, cur_nodes, cur_valid, lo0, w0, bar_x0, empty_p, empty_v,
            const_on_q_all=const_all, nid_to_slot=nid_slot,
        )
        return AdaptiveFrontierV80(
            q_start=cover.q_start,
            q_end=cover.q_end,
            closed_nodes=cn,
            closed_valid=cv,
            closed_lo=cl,
            closed_width=cw,
            closed_bar_x=cb,
            open_pages=op,
            open_valid=ov,
            alarm_mask=alarm_mask,
            alarm_closed=alarm_closed,
            z_low_log=z_low_log,
            max_init_u=max_init_u,
        )

    # Optional alarm/width-gated refinement mask (per-query strictly causal, Astra §5.1–5.3 / B14!)
    if gate_by_alarm:
        max_w0 = torch.where(cur_valid, w0, torch.zeros_like(w0)).amax(dim=-1)
        need_w = (
            (max_w0 > float(width_escalate_thresh))
            if width_escalate_thresh is not None
            else torch.zeros_like(alarm_closed)
        )
        refine_q = (alarm_closed | need_w).unsqueeze(-1)  # [B, H_q, Q_len, 1]
    else:
        refine_q = torch.ones((b_sz, h_q, q_len, 1), device=dev, dtype=torch.bool)

    del lo0, hi0, w0, bar_x0, bx_err0, cnt0, jensen_t, hi0_m

    # 4. Cover-preserving top-down wave refinement with Module #41 quota: b_beam + (B_open - 1) // 2^j (`B14`)!
    b_beam = max(1, int(beam_width))
    for lvl in range(tree.num_levels - 1, 0, -1):
        lvl_mask = cur_valid & (tree.node_level[cur_nodes] == lvl) & refine_q
        lo_c, hi_c, w_c, bx_c, _ = _get_enc(cur_nodes)
        del lo_c, bx_c
        _, gap_c = minimax_alpha_and_gap_v80(w_c)
        del w_c
        f_cur = int(cur_nodes.size(-1))
        idx_kv = cur_nodes.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_cur)
        cnt_c = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, q_len, f_cur)
        log_1m_exp = torch.log((-torch.expm1(-gap_c.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
        del gap_c
        pri_sm = torch.log(cnt_c.to(torch.float64).clamp_min(1.0)) + hi_c.to(torch.float64) + log_1m_exp
        pri_rt = hi_c.to(torch.float64)
        del cnt_c, log_1m_exp, hi_c

        # Module #41 exact internal quota: b + floor((B - 1) / 2^j), canonically tie-broken by node_start (`B02/B14`)
        q_lvl = b_beam + ((b_op - 1) >> lvl)
        k_split = min(q_lvl, f_cur)
        c_starts = tree.node_start[cur_nodes.clamp(0, tree.n_nodes - 1)]
        split_mask, sp_idx, sp_ok = _dual_priority_select_v80(pri_sm, pri_rt, lvl_mask, c_starts, k_split)
        sp_parents = torch.gather(cur_nodes, -1, sp_idx)
        right_kids = tree.right_child[sp_parents].clamp_min(0)
        cur_nodes = torch.where(split_mask, tree.left_child[cur_nodes].clamp_min(0), cur_nodes)
        cur_nodes = torch.cat((cur_nodes, right_kids), dim=-1)
        cur_valid = torch.cat((cur_valid, sp_ok), dim=-1)
        del pri_sm, pri_rt, split_mask, sp_idx, sp_ok

    # 5. Final leaf opening: single-pass collision-free selection moves up to `b_open` leaves from C to O!
    f_final = int(cur_nodes.size(-1))
    lo_f, hi_f, w_f, bar_x_f, _ = _get_enc(cur_nodes)
    _, gap_f = minimax_alpha_and_gap_v80(w_f)
    idx_f_kv = cur_nodes.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_final)
    cnt_f = torch.gather(tree.counts, 2, idx_f_kv).reshape(b_sz, h_q, q_len, f_final)
    log_1m_f = torch.log((-torch.expm1(-gap_f.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
    pri_sm_f = torch.log(cnt_f.to(torch.float64).clamp_min(1.0)) + hi_f.to(torch.float64) + log_1m_f
    pri_rt_f = hi_f.to(torch.float64)
    del gap_f, cnt_f, log_1m_f, hi_f

    is_leaf = cur_valid & (tree.node_level[cur_nodes] == 0) & refine_q
    k_open = min(b_op, f_final)
    f_starts = tree.node_start[cur_nodes.clamp(0, tree.n_nodes - 1)]
    open_mask, op_slots, open_valid = _dual_priority_select_v80(pri_sm_f, pri_rt_f, is_leaf, f_starts, k_open)
    open_node_ids = torch.gather(cur_nodes, -1, op_slots)
    open_pages = tree.leaf_page[open_node_ids].clamp_min(0)
    if k_open < b_op:
        op_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.int64)
        ov_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.bool)
        op_full[:, :, :, :k_open] = open_pages
        ov_full[:, :, :, :k_open] = open_valid
        open_pages, open_valid = op_full, ov_full

    closed_valid = cur_valid & (~open_mask)
    cn, cv, cl, cw, cb, op, ov = _canonicalize_closed_and_open_v80(
        q_sc, tree, cur_nodes, closed_valid, lo_f.to(dt), w_f.to(dt), bar_x_f.to(dt), open_pages, open_valid,
        const_on_q_all=const_all, nid_to_slot=nid_slot,
    )
    return AdaptiveFrontierV80(
        q_start=cover.q_start, q_end=cover.q_end,
        closed_nodes=cn, closed_valid=cv, closed_lo=cl, closed_width=cw, closed_bar_x=cb,
        open_pages=op, open_valid=ov, alarm_mask=alarm_mask, alarm_closed=alarm_closed,
        z_low_log=z_low_log, max_init_u=max_init_u,
    )


@torch.no_grad()
def _exact_dense_topk_and_smooth_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int,
    local_window: int,
    peak_k: int = 8,
    q_block: int = 32,
) -> dict[str, Tensor]:
    """Shift-invariant, zero-sentinel FP64 dense partition (`sink+loc`, `top-k`, `smooth`, `h1_rem`, `B09/B11`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_sel = max(1, int(peak_k))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float64)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(torch.float64)
    q_f64 = q.to(torch.float64) * scale_f

    o_sl = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=torch.float64)
    o_pk = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=torch.float64)
    m_pk = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    m_sm = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    h1_rem = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    lse_all = torch.full((b_sz, h_q, t_len), -float("inf"), device=dev, dtype=torch.float64)
    m_all_out = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    z_all_out = torch.ones((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    top_idx = torch.full((b_sz, h_q, t_len, k_sel), -1, device=dev, dtype=torch.int64)
    p_pk_out = torch.zeros((b_sz, h_q, t_len, k_sel), device=dev, dtype=torch.float64)

    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        k_pos = torch.arange(0, q1, device=dev, dtype=torch.int64)
        loc_s = (q_pos - int(local_window) + 1).clamp_min(int(sink_len))
        q_sl = q_f64[:, :, q0:q1, :].unsqueeze(2)
        k_sl = k_exp[:, :, :q1, :].unsqueeze(2).transpose(-1, -2)
        sc = torch.matmul(q_sl, k_sl).squeeze(2)
        c_2d = k_pos[None, :] <= q_pos[:, None]
        rem_2d = c_2d & (k_pos[None, :] >= int(sink_len)) & (k_pos[None, :] < loc_s[:, None])
        sl_2d = c_2d & (~rem_2d)

        m_row = torch.where(c_2d[None, None], sc, torch.full_like(sc, -float("inf"))).amax(dim=-1)
        w_all = torch.where(c_2d[None, None], torch.exp((sc - m_row.unsqueeze(-1)).clamp_max(0.0)), 0.0)
        z_row = w_all.sum(dim=-1).clamp_min(1.0e-300)
        p_all = w_all / z_row.unsqueeze(-1)

        m_all_out[:, :, q0:q1] = m_row
        z_all_out[:, :, q0:q1] = z_row
        lse_all[:, :, q0:q1] = m_row + torch.log(z_row)

        p_sl = torch.where(sl_2d[None, None], p_all, 0.0)
        o_sl[:, :, q0:q1, :] = torch.matmul(p_sl.unsqueeze(2), v_exp[:, :, :q1, :].unsqueeze(2)).squeeze(2)

        w_rem = torch.where(rem_2d[None, None], w_all, 0.0)
        z_rem = w_rem.sum(dim=-1)
        has_rem = z_rem > 0.0
        p_rem_c = torch.where(has_rem.unsqueeze(-1), w_rem / z_rem.clamp_min(1.0e-300).unsqueeze(-1), 0.0)
        ent = -torch.where(p_rem_c > 0.0, p_rem_c * torch.log(p_rem_c.clamp_min(1.0e-300)), 0.0).sum(dim=-1)
        h1_rem[:, :, q0:q1] = torch.where(has_rem, ent, 0.0)

        sc_rem = torch.where(rem_2d[None, None], sc, torch.full_like(sc, -float("inf")))
        k_eff = min(k_sel, q1)
        idxs = torch.argsort(sc_rem, dim=-1, descending=True, stable=True)[..., :k_eff]
        valid_pk = torch.gather(rem_2d[None, None].expand(b_sz, h_q, ql, q1), -1, idxs)
        p_k = torch.where(valid_pk, torch.gather(p_all, -1, idxs), 0.0)
        top_idx[:, :, q0:q1, :k_eff] = torch.where(valid_pk, idxs, torch.full_like(idxs, -1))
        p_pk_out[:, :, q0:q1, :k_eff] = p_k
        m_pk[:, :, q0:q1] = p_k.sum(dim=-1)

        safe_i = idxs.clamp(0, max(0, q1 - 1))
        v_sel = torch.gather(
            v_exp[:, :, :q1, :], 2, safe_i.reshape(b_sz, h_q, ql * k_eff).unsqueeze(-1).expand(-1, -1, -1, d_h)
        ).reshape(b_sz, h_q, ql, k_eff, d_h)
        o_pk[:, :, q0:q1, :] = torch.matmul(p_k.unsqueeze(3), v_sel).squeeze(3)

        is_pk_mask = torch.zeros((b_sz, h_q, ql, q1), device=dev, dtype=torch.bool)
        is_pk_mask.scatter_(-1, safe_i, valid_pk)
        sm_mask = rem_2d[None, None] & (~is_pk_mask)
        m_sm[:, :, q0:q1] = torch.where(sm_mask, p_all, 0.0).sum(dim=-1)

    return {
        "o_sl": o_sl, "o_pk": o_pk, "m_pk": m_pk, "m_sm": m_sm, "h1_rem": h1_rem,
        "lse_all": lse_all, "m_all": m_all_out, "z_all": z_all_out, "top_idx": top_idx, "p_pk": p_pk_out,
    }
