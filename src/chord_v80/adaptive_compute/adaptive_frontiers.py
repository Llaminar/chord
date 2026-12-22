# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-Head Budget (``UnifiedHub-HL``) & Dual-Threshold (``UnifiedHub-HLT``) Adaptive Frontiers.

Closes F02/F08/F09:
- ``select_per_head_budget_frontier_v80``: per-head level-scoped split masking so changing head j's
  budget NEVER alters head i's closed partition, open pages, or ``certified_w`` (`F09`).
- ``select_dual_threshold_frontier_v80``: honors ``b_cap == 0 -> 0`` openings strictly, supports
  deterministic hash-based ``tie_keep_frac`` for tied scores (`F08`), and certifies shared P/Q mass
  bounds via ``_compute_shared_pq_z_low`` (`F02`).
"""

from __future__ import annotations

from fractions import Fraction

import torch
from torch import Tensor

from chord_v80.adaptive_compute.peel_and_priority import (
    PRIORITY_MODES_V80,
    PeeledDyadicTreeV80,
    PriorityFrontierV80,
    _cell_fp64_rounding_margin_v80,
    _cell_mass_weighted_priority,
    _compute_shared_pq_z_low,
    _include_peeled_outliers_in_z_low,
    _row_exact_prefix_fl_slack_v80,
    compute_peeled_enclosures_v80,
    select_priority_frontier_v80,
)
from chord_v80.adaptive_compute.rate_distortion import _exact_prefix_bounds_for_indices_v80
from chord_v80.dense_bridge.adaptive_frontier import _dual_priority_select_v80
from chord_v80.dense_bridge.minimax_math import PerQueryCoverV80

__all__ = [
    "select_dual_threshold_frontier_v80",
    "select_per_head_budget_frontier_v80",
]


def _init_frontier_state_v80(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    exact_prefix_bounds: tuple[Tensor, Tensor, Tensor] | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Initialize root cover enclosures, bulk counts, and shared-P/Q ``z_low_init``."""
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    if exact_prefix_bounds is None:
        q_pos = torch.arange(cover.q_start, cover.q_end, device=q_sc.device, dtype=torch.int64)
        _, lse_ex_low, _ = _exact_prefix_bounds_for_indices_v80(
            q_sc.to(torch.float64), k.to(torch.float64), q_pos, cover
        )
    else:
        _, lse_ex_low, _ = exact_prefix_bounds
    lse_ex_low = _include_peeled_outliers_in_z_low(q_sc, k, tree, cover, lse_ex_low)
    cur_nodes = cover.init_nodes[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()
    cur_valid = cover.init_valid[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()
    lo0, hi0, w0, bx0 = compute_peeled_enclosures_v80(q_sc, tree, cur_nodes)
    idx0 = cur_nodes.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * cover.f_init)
    cnt0 = torch.gather(tree.counts, 2, idx0).reshape(b_sz, h_q, q_len, cover.f_init)
    cur_valid = cur_valid & (cnt0 > 0.0)
    fl0 = _cell_fp64_rounding_margin_v80(q_sc, tree, cur_nodes, lo0, hi0)
    z_low_init = _compute_shared_pq_z_low(lse_ex_low, cur_valid, cnt0, lo0, w0, closed_fl_margin=fl0)
    return lse_ex_low, z_low_init, cur_nodes, cur_valid, lo0, hi0, w0, bx0, cnt0


def _finalize_frontier_v80(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    priority_mode: str,
    lse_ex_low: Tensor,
    cl_n: list[Tensor],
    cl_v: list[Tensor],
    cl_lo: list[Tensor],
    cl_hi: list[Tensor],
    cl_w: list[Tensor],
    cl_bx: list[Tensor],
    cl_cnt: list[Tensor],
    open_pages_out: Tensor,
    open_valid_out: Tensor,
    open_valid: Tensor,
    open_cnt: Tensor,
    open_lo: Tensor,
    q_positions: Tensor | None = None,
) -> PriorityFrontierV80:
    """Assemble final closed partition and recompute certified shared-P/Q ``z_low_final`` & ``W``."""
    all_cn = torch.cat(cl_n, dim=-1)
    all_cv = torch.cat(cl_v, dim=-1)
    all_cl = torch.cat(cl_lo, dim=-1)
    all_chi = torch.cat(cl_hi, dim=-1)
    all_cw = torch.cat(cl_w, dim=-1)
    all_cb = torch.cat(cl_bx, dim=-1)
    all_cnt = torch.cat(cl_cnt, dim=-1)
    fl_final = _cell_fp64_rounding_margin_v80(q_sc, tree, all_cn, all_cl, all_chi)
    z_low_final = _compute_shared_pq_z_low(
        lse_ex_low, all_cv, all_cnt, all_cl, all_cw,
        open_valid=open_valid, open_cnt=open_cnt, open_lo=open_lo, closed_fl_margin=fl_final,
    )
    _, _, all_wc = _cell_mass_weighted_priority(
        all_chi, all_cw, all_cnt, z_low_final, priority_mode, fl_margin=fl_final
    )
    all_wc = torch.where(all_cv, all_wc, torch.zeros_like(all_wc))
    d_max = torch.where(all_cv, all_cw, torch.zeros_like(all_wc)).amax(dim=-1)
    v_cnt = all_cv.to(torch.float64).sum(dim=-1).clamp_min(1.0)
    d_mean = torch.where(all_cv, all_cw, torch.zeros_like(all_wc)).sum(dim=-1) / v_cnt
    row_fl = _row_exact_prefix_fl_slack_v80(q_sc, k, lse_ex_low, cover, q_positions=q_positions)
    return PriorityFrontierV80(
        q_start=cover.q_start, q_end=cover.q_end, priority_mode=priority_mode,
        closed_nodes=all_cn, closed_valid=all_cv, closed_lo=all_cl, closed_width=all_cw,
        closed_bar_x=all_cb, closed_w_contrib=all_wc, open_pages=open_pages_out, open_valid=open_valid_out,
        certified_w=all_wc.sum(dim=-1) + row_fl, d_max=d_max, d_mean=d_mean, z_low_log=z_low_final,
    )


@torch.no_grad()
def select_per_head_budget_frontier_v80(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    *,
    b_open_per_head: Tensor,
    b_cap: int,
    priority_mode: str = "P2",
    beam_width: int = 2,
    q_positions: Tensor | None = None,
    exact_prefix_bounds: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[PriorityFrontierV80, Tensor]:
    """Execute ``UnifiedHub-HL`` heterogeneous per-head budgets ``B_{l,h}`` with ZERO cross-head interference (F09)."""
    if priority_mode not in PRIORITY_MODES_V80:
        raise ValueError(f"Unsupported priority_mode={priority_mode!r}")
    b_max = max(0, int(b_cap))
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    if b_open_per_head.shape != (h_q,):
        raise ValueError(f"Expected b_open_per_head shape ({h_q},); got {tuple(b_open_per_head.shape)}")
    dev = q_sc.device
    if b_max == 0:
        fr0 = select_priority_frontier_v80(
            q_sc, k, tree, cover, b_open=0, priority_mode=priority_mode,
            q_positions=q_positions, exact_prefix_bounds=exact_prefix_bounds,
        )
        return fr0, torch.zeros(fr0.certified_w.shape, device=dev, dtype=torch.float64)

    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    bh = b_open_per_head.to(device=dev, dtype=torch.int64).clamp(0, b_max)
    b_beam = max(1, int(beam_width))
    lse_ex_low, z_low_init, cur_nodes, cur_valid, lo0, hi0, w0, bx0, _ = _init_frontier_state_v80(
        q_sc, k, tree, cover, exact_prefix_bounds
    )

    cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt = [], [], [], [], [], [], []
    carry_n = carry_v = carry_lo = carry_hi = carry_w = carry_bx = None
    for lv in range(tree.num_levels - 1, 0, -1):
        in_n, in_v = cur_nodes[..., lv : lv + 1], cur_valid[..., lv : lv + 1]
        in_lo, in_hi = lo0[..., lv : lv + 1], hi0[..., lv : lv + 1]
        in_w, in_bx = w0[..., lv : lv + 1], bx0[..., lv : lv + 1]
        if carry_n is None:
            cn, cv, clo, chi, cw, cbx = in_n, in_v, in_lo, in_hi, in_w, in_bx
        else:
            cn = torch.cat((in_n, carry_n), dim=-1)
            cv = torch.cat((in_v, carry_v), dim=-1)  # type: ignore[arg-type]
            clo = torch.cat((in_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
            chi = torch.cat((in_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
            cw = torch.cat((in_w, carry_w), dim=-1)  # type: ignore[arg-type]
            cbx = torch.cat((in_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

        c_cnt = int(cn.size(-1))
        idx_c = cn.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_cnt)
        cnt_c = torch.gather(tree.counts, 2, idx_c).reshape(b_sz, h_q, q_len, c_cnt)
        cv = cv & (cnt_c > 0.0)
        lvl_m = cv & (tree.node_level[cn.clamp(0, tree.n_nodes - 1)] == lv)
        pri_sm, pri_rt, _ = _cell_mass_weighted_priority(chi, cw, cnt_c, z_low_init, priority_mode)

        k_sp_max = min(b_beam + ((b_max - 1) >> lv), c_cnt)
        k_sp_h = torch.where(bh > 0, (b_beam + ((bh - 1).clamp_min(0) >> lv)).clamp_max(c_cnt), torch.zeros_like(bh))
        if priority_mode == "P0":
            c_st = tree.node_start[cn.clamp(0, tree.n_nodes - 1)]
            _, sp_idx, sp_ok_raw = _dual_priority_select_v80(pri_sm, pri_rt, lvl_m, c_st, k_sp_max)
        else:
            pri_ord = torch.where(lvl_m, pri_sm, torch.full_like(pri_sm, -float("inf")))
            sp_idx = torch.argsort(pri_ord, dim=-1, descending=True, stable=True)[..., :k_sp_max]
            sp_ok_raw = torch.gather(lvl_m, -1, sp_idx)
        slot_k = torch.arange(k_sp_max, device=dev, dtype=torch.int64).reshape(1, 1, 1, k_sp_max)
        sp_ok = sp_ok_raw & (slot_k < k_sp_h.reshape(1, h_q, 1, 1))
        sp_mask = torch.zeros_like(lvl_m)
        sp_mask.scatter_(-1, sp_idx, sp_ok)

        cl_n.append(cn)
        cl_v.append(cv & (~sp_mask))
        cl_lo.append(clo)
        cl_hi.append(chi)
        cl_w.append(cw)
        cl_bx.append(cbx)
        cl_cnt.append(cnt_c)

        sp_par = torch.gather(cn, -1, sp_idx)
        kids = torch.cat((tree.left_child[sp_par].clamp_min(0), tree.right_child[sp_par].clamp_min(0)), dim=-1)
        k_lo, k_hi, k_w, k_bx = compute_peeled_enclosures_v80(q_sc, tree, kids)
        carry_n, carry_v = kids, torch.cat((sp_ok, sp_ok), dim=-1)
        carry_lo, carry_hi, carry_w, carry_bx = k_lo, k_hi, k_w, k_bx

    in0_n, in0_v = cur_nodes[..., 0:1], cur_valid[..., 0:1]
    in0_lo, in0_hi, in0_w, in0_bx = lo0[..., 0:1], hi0[..., 0:1], w0[..., 0:1], bx0[..., 0:1]
    if carry_n is None:
        ln, lv_m, llo, lhi, lw, lbx = in0_n, in0_v, in0_lo, in0_hi, in0_w, in0_bx
    else:
        ln = torch.cat((in0_n, carry_n), dim=-1)
        lv_m = torch.cat((in0_v, carry_v), dim=-1)  # type: ignore[arg-type]
        llo = torch.cat((in0_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
        lhi = torch.cat((in0_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
        lw = torch.cat((in0_w, carry_w), dim=-1)  # type: ignore[arg-type]
        lbx = torch.cat((in0_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

    c_leaf = int(ln.size(-1))
    idx_f = ln.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_leaf)
    cnt_f = torch.gather(tree.counts, 2, idx_f).reshape(b_sz, h_q, q_len, c_leaf)
    lv_m = lv_m & (cnt_f > 0.0)
    pri_sm_f, pri_rt_f, _ = _cell_mass_weighted_priority(lhi, lw, cnt_f, z_low_init, priority_mode)

    is_leaf = lv_m & (tree.node_level[ln.clamp(0, tree.n_nodes - 1)] == 0)
    k_open = min(b_max, c_leaf)
    if priority_mode == "P0":
        f_st = tree.node_start[ln.clamp(0, tree.n_nodes - 1)]
        _, op_slots, op_ok_raw = _dual_priority_select_v80(pri_sm_f, pri_rt_f, is_leaf, f_st, k_open)
    else:
        pri_f = torch.where(is_leaf, pri_sm_f, torch.full_like(pri_sm_f, -float("inf")))
        op_slots = torch.argsort(pri_f, dim=-1, descending=True, stable=True)[..., :k_open]
        op_ok_raw = torch.gather(is_leaf, -1, op_slots)
    slot_o = torch.arange(k_open, device=dev, dtype=torch.int64).reshape(1, 1, 1, k_open)
    open_valid = op_ok_raw & (slot_o < bh.reshape(1, h_q, 1, 1))
    open_mask = torch.zeros_like(is_leaf)
    open_mask.scatter_(-1, op_slots, open_valid)

    open_pages = tree.leaf_page[torch.gather(ln, -1, op_slots)].clamp_min(0)
    open_lo = torch.gather(llo, -1, op_slots)
    open_cnt = torch.gather(cnt_f, -1, op_slots)
    if k_open < b_max:
        op_full = torch.zeros((b_sz, h_q, q_len, b_max), device=dev, dtype=torch.int64)
        ov_full = torch.zeros((b_sz, h_q, q_len, b_max), device=dev, dtype=torch.bool)
        op_full[:, :, :, :k_open] = open_pages
        ov_full[:, :, :, :k_open] = open_valid
        open_pages_out, open_valid_out = op_full, ov_full
    else:
        open_pages_out, open_valid_out = open_pages, open_valid

    cl_n.append(ln)
    cl_v.append(lv_m & (~open_mask))
    cl_lo.append(llo)
    cl_hi.append(lhi)
    cl_w.append(lw)
    cl_bx.append(lbx)
    cl_cnt.append(cnt_f)
    out_fr = _finalize_frontier_v80(
        q_sc, k, tree, cover, priority_mode, lse_ex_low, cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt,
        open_pages_out, open_valid_out, open_valid, open_cnt, open_lo, q_positions=q_positions,
    )
    return out_fr, open_valid_out.to(torch.float64).sum(dim=-1)


@torch.no_grad()
def select_dual_threshold_frontier_v80(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    *,
    lambda_h: Tensor,
    mu_threshold: Tensor,
    b_cap: int = 128,
    priority_mode: str = "P2",
    beam_width: int = 2,
    tie_keep_frac: float | Tensor = 0.0,
    tie_ratio: tuple[Tensor, Tensor] | None = None,
    tie_rank_offset: int | Tensor = 0,
    q_positions: Tensor | None = None,
    exact_prefix_bounds: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[PriorityFrontierV80, Tensor, Tensor]:
    """Execute ``UnifiedHub-HLT``: open leaf iff ``lambda*w > mu`` (or tie frac), strictly honoring ``b_cap=0``."""
    if priority_mode not in PRIORITY_MODES_V80:
        raise ValueError(f"Unsupported priority_mode={priority_mode!r}")
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    dev = q_sc.device
    b_c = max(0, int(b_cap))
    if b_c == 0:
        fr0 = select_priority_frontier_v80(
            q_sc, k, tree, cover, b_open=0, priority_mode=priority_mode,
            q_positions=q_positions, exact_prefix_bounds=exact_prefix_bounds,
        )
        return (
            fr0,
            torch.zeros(fr0.certified_w.shape, device=dev, dtype=torch.float64),
            torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.float64),
        )

    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    lse_ex_low, z_low_init, cur_nodes, cur_valid, lo0, hi0, w0, bx0, _ = _init_frontier_state_v80(
        q_sc, k, tree, cover, exact_prefix_bounds
    )

    b_beam = max(1, int(beam_width))
    lam_4d = lambda_h.to(device=dev, dtype=torch.float64).clamp_min(0.0).reshape(1, h_q, 1, 1)
    mu_t = mu_threshold.to(device=dev, dtype=torch.float64)
    tie_f = (
        tie_keep_frac.to(device=dev, dtype=torch.float64)
        if isinstance(tie_keep_frac, Tensor)
        else torch.full((), float(tie_keep_frac), device=dev, dtype=torch.float64)
    )

    cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt = [], [], [], [], [], [], []
    carry_n = carry_v = carry_lo = carry_hi = carry_w = carry_bx = None
    for lv in range(tree.num_levels - 1, 0, -1):
        in_n, in_v = cur_nodes[..., lv : lv + 1], cur_valid[..., lv : lv + 1]
        in_lo, in_hi = lo0[..., lv : lv + 1], hi0[..., lv : lv + 1]
        in_w, in_bx = w0[..., lv : lv + 1], bx0[..., lv : lv + 1]
        if carry_n is None:
            cn, cv, clo, chi, cw, cbx = in_n, in_v, in_lo, in_hi, in_w, in_bx
        else:
            cn = torch.cat((in_n, carry_n), dim=-1)
            cv = torch.cat((in_v, carry_v), dim=-1)  # type: ignore[arg-type]
            clo = torch.cat((in_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
            chi = torch.cat((in_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
            cw = torch.cat((in_w, carry_w), dim=-1)  # type: ignore[arg-type]
            cbx = torch.cat((in_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

        c_cnt = int(cn.size(-1))
        idx_c = cn.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_cnt)
        cnt_c = torch.gather(tree.counts, 2, idx_c).reshape(b_sz, h_q, q_len, c_cnt)
        cv = cv & (cnt_c > 0.0)
        lvl_m = cv & (tree.node_level[cn.clamp(0, tree.n_nodes - 1)] == lv)
        pri_sm, pri_rt, _ = _cell_mass_weighted_priority(chi, cw, cnt_c, z_low_init, priority_mode)
        k_sp = min(b_beam + ((b_c - 1) >> lv), c_cnt)
        c_st = tree.node_start[cn.clamp(0, tree.n_nodes - 1)]
        sp_mask, sp_idx, sp_ok = _dual_priority_select_v80(pri_sm, pri_rt, lvl_m, c_st, k_sp)

        cl_n.append(cn)
        cl_v.append(cv & (~sp_mask))
        cl_lo.append(clo)
        cl_hi.append(chi)
        cl_w.append(cw)
        cl_bx.append(cbx)
        cl_cnt.append(cnt_c)

        sp_par = torch.gather(cn, -1, sp_idx)
        kids = torch.cat((tree.left_child[sp_par].clamp_min(0), tree.right_child[sp_par].clamp_min(0)), dim=-1)
        k_lo, k_hi, k_w, k_bx = compute_peeled_enclosures_v80(q_sc, tree, kids)
        carry_n, carry_v = kids, torch.cat((sp_ok, sp_ok), dim=-1)
        carry_lo, carry_hi, carry_w, carry_bx = k_lo, k_hi, k_w, k_bx

    in0_n, in0_v = cur_nodes[..., 0:1], cur_valid[..., 0:1]
    in0_lo, in0_hi, in0_w, in0_bx = lo0[..., 0:1], hi0[..., 0:1], w0[..., 0:1], bx0[..., 0:1]
    if carry_n is None:
        ln, lv_m, llo, lhi, lw, lbx = in0_n, in0_v, in0_lo, in0_hi, in0_w, in0_bx
    else:
        ln = torch.cat((in0_n, carry_n), dim=-1)
        lv_m = torch.cat((in0_v, carry_v), dim=-1)  # type: ignore[arg-type]
        llo = torch.cat((in0_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
        lhi = torch.cat((in0_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
        lw = torch.cat((in0_w, carry_w), dim=-1)  # type: ignore[arg-type]
        lbx = torch.cat((in0_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

    c_leaf = int(ln.size(-1))
    idx_f = ln.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_leaf)
    cnt_f = torch.gather(tree.counts, 2, idx_f).reshape(b_sz, h_q, q_len, c_leaf)
    lv_m = lv_m & (cnt_f > 0.0)
    _, _, wc_f = _cell_mass_weighted_priority(lhi, lw, cnt_f, z_low_init, priority_mode)
    is_leaf = lv_m & (tree.node_level[ln.clamp(0, tree.n_nodes - 1)] == 0)
    # Valid leaves carry >= 0.0 scores (including exact zero-width leaves!); non-leaf/invalid slots carry -1.0 (F08!)
    weighted_scores = torch.where(is_leaf, lam_4d * wc_f, torch.full_like(wc_f, -1.0))
    f_starts = tree.node_start[ln.clamp(0, tree.n_nodes - 1)]
    # Exact cap-consistent global canonical tie selection across (B, H_q, C_leaf) per q (F08!)
    q_abs = (
        q_positions.to(device=dev, dtype=torch.int64)
        if q_positions is not None
        else torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)
    )
    is_gt = is_leaf & (weighted_scores > mu_t)
    is_tie_raw = is_leaf & (weighted_scores == mu_t)
    # Match calibration's per-head max_per_row=b_cap: only top rem_cap_h tied leaves per head are eligible!
    rem_cap_h = (b_c - is_gt.to(torch.int64).sum(dim=-1)).clamp_min(0)
    ord_h = torch.argsort(f_starts, dim=-1, descending=False, stable=True)
    tie_h_ord = torch.gather(is_tie_raw, -1, ord_h)
    rank_h = torch.cumsum(tie_h_ord.to(torch.int64), dim=-1) - 1
    cap_h_ord = tie_h_ord & (rank_h < rem_cap_h.unsqueeze(-1))
    is_tie = torch.zeros_like(is_tie_raw)
    is_tie.scatter_(-1, ord_h, cap_h_ord)

    # Strictly-causal, chunk-invariant exact prefix Bresenham (supports scalar OR per-query [Q_len] rank offset; F08!)
    off_t = (
        tie_rank_offset.to(device=dev, dtype=torch.int64)
        if isinstance(tie_rank_offset, Tensor)
        else torch.full((), int(tie_rank_offset), device=dev, dtype=torch.int64)
    )
    b_ar = torch.arange(b_sz, device=dev, dtype=torch.int64).reshape(b_sz, 1, 1, 1)
    h_ar = torch.arange(h_q, device=dev, dtype=torch.int64).reshape(1, h_q, 1, 1)
    stride_h = tree.n_leaves_pow2 + 1
    if off_t.ndim == 1:
        canon_q = ((b_ar * h_q + h_ar) * stride_h + f_starts).permute(2, 0, 1, 3).reshape(q_len, b_sz * h_q * c_leaf)
        tie_q = is_tie.permute(2, 0, 1, 3).reshape(q_len, b_sz * h_q * c_leaf)
        ord_c = torch.argsort(canon_q, dim=-1, descending=False, stable=True)
        tie_ord = torch.gather(tie_q, -1, ord_c)
        r_ord = off_t.unsqueeze(-1) + torch.cumsum(tie_ord.to(torch.int64), dim=-1) - 1
    else:
        q_ar = q_abs.reshape(1, 1, q_len, 1)
        canon_key = (((q_ar * b_sz + b_ar) * h_q + h_ar) * stride_h + f_starts).reshape(-1)
        tie_flat = is_tie.reshape(-1)
        ord_c = torch.argsort(canon_key, dim=0, descending=False, stable=True)
        tie_ord = tie_flat[ord_c]
        r_ord = off_t + torch.cumsum(tie_ord.to(torch.int64), dim=0) - 1

    if tie_ratio is not None:
        t_num = tie_ratio[0].to(device=dev, dtype=torch.int64).clamp_min(0)
        t_den = tie_ratio[1].to(device=dev, dtype=torch.int64).clamp_min(1)
        keep_ord = tie_ord & ((((r_ord + 1) * t_num) // t_den) > ((r_ord * t_num) // t_den))
    elif not isinstance(tie_keep_frac, Tensor):
        frac_q = Fraction(max(0.0, min(1.0, float(tie_keep_frac)))).limit_denominator(10**7)
        t_num_i, t_den_i = int(frac_q.numerator), max(1, int(frac_q.denominator))
        keep_ord = tie_ord & ((((r_ord + 1) * t_num_i) // t_den_i) > ((r_ord * t_num_i) // t_den_i))
    else:
        rf = r_ord.to(torch.float64)
        eps_r = 64.0 * float(torch.finfo(torch.float64).eps) * (rf + 1.0)
        keep_ord = tie_ord & (torch.floor((rf + 1.0) * tie_f + eps_r) > torch.floor(rf * tie_f + eps_r))

    if off_t.ndim == 1:
        tk_q = torch.zeros_like(tie_q)
        tk_q.scatter_(-1, ord_c, keep_ord)
        tie_keep = tk_q.reshape(q_len, b_sz, h_q, c_leaf).permute(1, 2, 0, 3)
    else:
        tie_keep_flat = torch.zeros_like(tie_flat)
        tie_keep_flat.scatter_(0, ord_c, keep_ord)
        tie_keep = tie_keep_flat.reshape(b_sz, h_q, q_len, c_leaf)
    elig_open = is_gt | tie_keep

    k_open = min(b_c, c_leaf)
    open_mask, op_slots, open_valid = _dual_priority_select_v80(
        weighted_scores, weighted_scores, elig_open, f_starts, k_open
    )
    open_pages = tree.leaf_page[torch.gather(ln, -1, op_slots)].clamp_min(0)
    open_lo = torch.gather(llo, -1, op_slots)
    open_cnt = torch.gather(cnt_f, -1, op_slots)
    if k_open < b_c:
        op_full = torch.zeros((b_sz, h_q, q_len, b_c), device=dev, dtype=torch.int64)
        ov_full = torch.zeros((b_sz, h_q, q_len, b_c), device=dev, dtype=torch.bool)
        op_full[:, :, :, :k_open] = open_pages
        ov_full[:, :, :, :k_open] = open_valid
        open_pages_out, open_valid_out = op_full, ov_full
    else:
        open_pages_out, open_valid_out = open_pages, open_valid

    cl_n.append(ln)
    cl_v.append(lv_m & (~open_mask))
    cl_lo.append(llo)
    cl_hi.append(lhi)
    cl_w.append(lw)
    cl_bx.append(lbx)
    cl_cnt.append(cnt_f)
    fr_out = _finalize_frontier_v80(
        q_sc, k, tree, cover, priority_mode, lse_ex_low, cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt,
        open_pages_out, open_valid_out, open_valid, open_cnt, open_lo, q_positions=q_positions,
    )
    return fr_out, open_valid_out.to(torch.float64).sum(dim=-1), weighted_scores
