# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #49 Coupled Mass-Weighted Priority Frontier & Vectorized Peeled Bridge Attention.

Closes F02/F03/F14:
- Shared P & Q lower log-partition ``z_low_pq`` (subtracting ``0.5 * gap(D_g)`` on closed cells!) so
  ``p_g^+ = min(1, |g| * exp(hi_g - z_low_pq)) >= max(P(g), Q(g))`` unconditionally (`massCap`, `rowLaw`).
- Fully vectorized Phase 2A (all opened pages in ONE batched gather+dot) and Phase 3 (all closed cells
  in ONE batched gather+einsum+logsumexp) in FP64 -> ~70x fewer ATen dispatches & exact FP64 certificates.
- Explicit ``row_law_output_certified = use_cross_moment`` honesty flag (`F03`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.adaptive_compute.peel_tree import (
    _CROSS_MOMENT_MAX_BYTES,
    PeeledDyadicTreeV80,
    _cell_fp64_rounding_margin_v80,
    _device_vec_f64,
    _project_and_gather_cross_moment_v80,
    _safe_l2_norm,
    build_peeled_cover_v80,
    build_peeled_dyadic_tree_v80,
    compute_peeled_enclosures_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import (
    _dual_priority_select_v80,
    compute_exact_prefix_bounds_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    PerQueryCoverV80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
)

__all__ = [
    "PRIORITY_MODES_V80",
    "PeeledDyadicTreeV80",
    "PriorityFrontierV80",
    "_cell_fp64_rounding_margin_v80",
    "_cell_mass_weighted_priority",
    "_compute_shared_pq_z_low",
    "_device_vec_f64",
    "_include_peeled_outliers_in_z_low",
    "_row_exact_prefix_fl_slack_v80",
    "_safe_l2_norm",
    "build_peeled_cover_v80",
    "build_peeled_dyadic_tree_v80",
    "compute_peeled_enclosures_v80",
    "eval_peeled_bridge_attention_v80",
    "select_priority_frontier_v80",
]

PRIORITY_MODES_V80: tuple[str, ...] = ("P0", "P1", "P2")
_FP64_ULP_SLACK: float = 16.0 * float(torch.finfo(torch.float64).eps)
_FP64_MIN_POS: float = float(torch.finfo(torch.float64).tiny)


def _row_exact_prefix_fl_slack_v80(
    q_sc: Tensor, k: Tensor, lse_ex_low: Tensor, cover: PerQueryCoverV80, q_positions: Tensor | None = None
) -> Tensor:
    """Strictly-causal whole-row FP64 cancellation & opened-page dot-product rounding slack (F03)."""
    dev, dt = q_sc.device, torch.float64
    _, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    lse_mag = torch.where(torch.isfinite(lse_ex_low), lse_ex_low.abs(), torch.zeros_like(lse_ex_low))
    if t_len > 0 and q_len > 0:
        qp = (
            q_positions.to(device=dev, dtype=torch.int64)
            if q_positions is not None
            else torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)
        )
        k_cm = k.to(dt).abs().cummax(dim=2).values.index_select(2, qp.clamp(0, t_len - 1))
        dot_cm = (q_sc.to(dt).abs() * (k_cm.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k_cm)).sum(dim=-1)
    else:
        dot_cm = torch.zeros_like(lse_mag)
    return higham_gamma_v80(d_h + 32, dt) * (1.0 + lse_mag + dot_cm)


@dataclass
class PriorityFrontierV80:
    """Per-query adaptive frontier & Lean #49 certified shared-P/Q mass-weighted error ledger."""

    q_start: int
    q_end: int
    priority_mode: str
    closed_nodes: Tensor     # [B, H_q, Q_len, F_c] int64
    closed_valid: Tensor     # [B, H_q, Q_len, F_c] bool
    closed_lo: Tensor        # [B, H_q, Q_len, F_c] float64
    closed_width: Tensor     # [B, H_q, Q_len, F_c] float64
    closed_bar_x: Tensor     # [B, H_q, Q_len, F_c] float64
    closed_w_contrib: Tensor # [B, H_q, Q_len, F_c] float64 certified p_g^+ * gap(D_g)/2
    open_pages: Tensor       # [B, H_q, Q_len, B_open] int64
    open_valid: Tensor       # [B, H_q, Q_len, B_open] bool
    certified_w: Tensor      # [B, H_q, Q_len] float64 W = sum_{g closed} p_g^+ * gap(D_g)/2
    d_max: Tensor            # [B, H_q, Q_len] float64 max closed cell width
    d_mean: Tensor           # [B, H_q, Q_len] float64 mean valid closed cell width
    z_low_log: Tensor        # [B, H_q, Q_len] float64 certified lower bound on BOTH log Z_P & log Z_Q


def _compute_shared_pq_z_low(
    lse_ex_low: Tensor,
    closed_valid: Tensor,
    closed_cnt: Tensor,
    closed_lo: Tensor,
    closed_w: Tensor,
    open_valid: Tensor | None = None,
    open_cnt: Tensor | None = None,
    open_lo: Tensor | None = None,
    closed_fl_margin: Tensor | None = None,
) -> Tensor:
    """Compute certified lower bound ``z_low <= min(log Z_P, log Z_Q)`` (F02/F03 fix).

    On closed cells ``fitted(lo, D, x) >= lo - 0.5 * gap(D) - fl_margin``; on opened pages ``y_i = x_i >= lo``.
    """
    _, gap_c = minimax_alpha_and_gap_v80(closed_w.to(torch.float64).clamp_min(0.0))
    fl_m = closed_fl_margin.to(torch.float64) if closed_fl_margin is not None else torch.zeros_like(gap_c)
    has_c = closed_valid.any(dim=-1)
    log_cq = torch.where(
        closed_valid,
        torch.log(closed_cnt.to(torch.float64).clamp_min(1.0)) + closed_lo.to(torch.float64) - 0.5 * gap_c - fl_m,
        -float("inf"),
    )
    mx_c = torch.where(has_c, log_cq.amax(dim=-1), torch.zeros_like(lse_ex_low))
    sum_c = torch.where(closed_valid, torch.exp((log_cq - mx_c.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse_c = torch.where(has_c, mx_c + torch.log(sum_c.clamp_min(1.0e-300)), torch.full_like(mx_c, -float("inf")))
    z_low = logaddexp_safe_v80(lse_ex_low, lse_c)
    if open_valid is not None and open_cnt is not None and open_lo is not None and int(open_valid.size(-1)) > 0:
        ov_pos = open_valid & (open_cnt > 0.0)
        has_o = ov_pos.any(dim=-1)
        log_o = torch.where(
            ov_pos, torch.log(open_cnt.to(torch.float64).clamp_min(1.0)) + open_lo.to(torch.float64), -float("inf")
        )
        mx_o = torch.where(has_o, log_o.amax(dim=-1), torch.zeros_like(z_low))
        sum_o = torch.where(ov_pos, torch.exp((log_o - mx_o.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
        lse_o = torch.where(has_o, mx_o + torch.log(sum_o.clamp_min(1.0e-300)), torch.full_like(mx_o, -float("inf")))
        z_low = logaddexp_safe_v80(z_low, lse_o)
    # Outward FP64 ULP slack guarantees strict z_low <= min(log Z_P, log Z_Q) (F02!)
    return torch.where(torch.isfinite(z_low), z_low - _FP64_ULP_SLACK * (1.0 + z_low.abs()), z_low)


def _cell_mass_weighted_priority(
    hi_t: Tensor,
    w_t: Tensor,
    cnt_t: Tensor,
    z_low_log: Tensor,
    mode: str,
    fl_margin: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ``(pri_smooth, pri_retr, w_contrib)`` using certified shared P/Q upper mass cap ``p_g^+``."""
    _, gap64 = minimax_alpha_and_gap_v80(w_t.to(torch.float64).clamp_min(0.0))
    fl_m = fl_margin.to(torch.float64) if fl_margin is not None else torch.zeros_like(gap64)
    hi64 = hi_t.to(torch.float64)
    cnt64 = cnt_t.to(torch.float64).clamp_min(1.0)
    log_p_raw = torch.log(cnt64) + hi64 - z_low_log.unsqueeze(-1)
    log_p_cap = (log_p_raw + _FP64_ULP_SLACK * (1.0 + hi64.abs())).clamp_max(0.0)
    p_cap = torch.where(
        cnt_t > 0.0,
        (torch.exp(log_p_cap) * (1.0 + _FP64_ULP_SLACK)).clamp(_FP64_MIN_POS, 1.0),
        torch.zeros_like(log_p_cap),
    )
    w_contrib = p_cap * (0.5 * gap64 + fl_m)
    if mode == "P0":
        log_1m = torch.log((-torch.expm1(-gap64.clamp_min(0.0))).clamp_min(1.0e-300))
        pri_sm = torch.log(cnt64) + hi64 + log_1m
        pri_rt = hi64
    else:
        log_w = log_p_cap + torch.log((0.5 * gap64).clamp_min(1.0e-300))
        pri_sm = log_w
        pri_rt = log_w
    return pri_sm, pri_rt, w_contrib


def _include_peeled_outliers_in_z_low(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    lse_ex_low: Tensor,
) -> Tensor:
    """Fold strictly-causal peeled outlier register into certified FP64 ``lse_ex_low``."""
    h_q, q_len, d_h = int(q_sc.size(1)), int(q_sc.size(2)), int(q_sc.size(3))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    if tree.m_out <= 0 or q_len <= 0:
        return lse_ex_low
    idx_o = tree.outlier_idx.clamp(0, max(0, tree.t_len - 1)).unsqueeze(-1).expand(-1, -1, -1, d_h)
    k_o_kv = torch.gather(k.to(torch.float64), 2, idx_o)
    k_o = k_o_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k_o_kv
    ov_q = (tree.outlier_valid.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.outlier_valid).unsqueeze(2)
    op_q = (tree.outlier_page.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.outlier_page).unsqueeze(2)
    o_ok = ov_q & (op_q >= 0) & (op_q < cover.p_hi_q.reshape(1, 1, q_len, 1))
    q64 = q_sc.to(torch.float64)
    sc_o = (q64.unsqueeze(3) * k_o.unsqueeze(2)).sum(dim=-1)
    gamma_d = higham_gamma_v80(d_h, torch.float64)
    err_o = gamma_d * (q64.abs().unsqueeze(3) * k_o.abs().unsqueeze(2)).sum(dim=-1)
    sc_ol = torch.where(o_ok, sc_o - err_o, torch.full_like(sc_o, -float("inf")))
    has_o = o_ok.any(dim=-1)
    mx_o = torch.where(has_o, sc_ol.amax(dim=-1), torch.zeros_like(lse_ex_low))
    sum_o = torch.where(o_ok, torch.exp((sc_ol - mx_o.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse_o = torch.where(
        has_o, mx_o + torch.log(sum_o.clamp_min(1.0e-300)), torch.full_like(mx_o, -float("inf"))
    )
    return logaddexp_safe_v80(lse_ex_low, lse_o)


@torch.no_grad()
def select_priority_frontier_v80(
    q_sc: Tensor,
    k: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    *,
    b_open: int = 32,
    priority_mode: str = "P1",
    beam_width: int = 2,
    q_positions: Tensor | None = None,
    exact_prefix_bounds: tuple[Tensor, Tensor, Tensor] | None = None,
) -> PriorityFrontierV80:
    """Strictly O(log T + B_open) level-scoped frontier with shared-P/Q certified ``W`` (`F02`)."""
    if priority_mode not in PRIORITY_MODES_V80:
        raise ValueError(f"Unsupported priority_mode={priority_mode!r}; expected one of {PRIORITY_MODES_V80}")
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    dev = q_sc.device

    if exact_prefix_bounds is None:
        _, lse_ex_low, _ = compute_exact_prefix_bounds_v80(q_sc.to(torch.float64), k.to(torch.float64), cover)
    else:
        _, lse_ex_low, _ = exact_prefix_bounds
    lse_ex_low = _include_peeled_outliers_in_z_low(q_sc, k, tree, cover, lse_ex_low)

    cur_nodes = cover.init_nodes[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()
    cur_valid = cover.init_valid[None, None, :, :].expand(b_sz, h_q, q_len, cover.f_init).clone()
    lo0, hi0, w0, bx0 = compute_peeled_enclosures_v80(q_sc, tree, cur_nodes)
    idx0_kv = cur_nodes.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * cover.f_init)
    cnt0 = torch.gather(tree.counts, 2, idx0_kv).reshape(b_sz, h_q, q_len, cover.f_init)
    cur_valid = cur_valid & (cnt0 > 0.0)
    fl0 = _cell_fp64_rounding_margin_v80(q_sc, tree, cur_nodes, lo0, hi0)
    z_low_init = _compute_shared_pq_z_low(lse_ex_low, cur_valid, cnt0, lo0, w0, closed_fl_margin=fl0)

    b_op = max(0, int(b_open))
    if b_op == 0:
        _, _, wc0 = _cell_mass_weighted_priority(hi0, w0, cnt0, z_low_init, priority_mode, fl_margin=fl0)
        wc0 = torch.where(cur_valid, wc0, torch.zeros_like(wc0))
        d_max = torch.where(cur_valid, w0, torch.zeros_like(wc0)).amax(dim=-1)
        v_cnt = cur_valid.to(torch.float64).sum(dim=-1).clamp_min(1.0)
        d_mean = torch.where(cur_valid, w0, torch.zeros_like(wc0)).sum(dim=-1) / v_cnt
        return PriorityFrontierV80(
            q_start=cover.q_start, q_end=cover.q_end, priority_mode=priority_mode,
            closed_nodes=cur_nodes, closed_valid=cur_valid, closed_lo=lo0, closed_width=w0,
            closed_bar_x=bx0, closed_w_contrib=wc0,
            open_pages=torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.int64),
            open_valid=torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool),
            certified_w=wc0.sum(dim=-1) + _row_exact_prefix_fl_slack_v80(q_sc, k, lse_ex_low, cover, q_positions),
            d_max=d_max, d_mean=d_mean, z_low_log=z_low_init,
        )

    b_beam = max(1, int(beam_width))
    cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt = [], [], [], [], [], [], []
    carry_n = carry_v = carry_lo = carry_hi = carry_w = carry_bx = None

    for lv in range(tree.num_levels - 1, 0, -1):
        in_n, in_v = cur_nodes[..., lv : lv + 1], cur_valid[..., lv : lv + 1]
        in_lo, in_hi = lo0[..., lv : lv + 1], hi0[..., lv : lv + 1]
        in_w, in_bx = w0[..., lv : lv + 1], bx0[..., lv : lv + 1]
        if carry_n is None:
            cand_n, cand_v, cand_lo, cand_hi, cand_w, cand_bx = in_n, in_v, in_lo, in_hi, in_w, in_bx
        else:
            cand_n = torch.cat((in_n, carry_n), dim=-1)
            cand_v = torch.cat((in_v, carry_v), dim=-1)  # type: ignore[arg-type]
            cand_lo = torch.cat((in_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
            cand_hi = torch.cat((in_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
            cand_w = torch.cat((in_w, carry_w), dim=-1)  # type: ignore[arg-type]
            cand_bx = torch.cat((in_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

        c_cnt = int(cand_n.size(-1))
        idx_c = cand_n.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_cnt)
        cnt_c = torch.gather(tree.counts, 2, idx_c).reshape(b_sz, h_q, q_len, c_cnt)
        cand_v = cand_v & (cnt_c > 0.0)
        lvl_mask = cand_v & (tree.node_level[cand_n.clamp(0, tree.n_nodes - 1)] == lv)
        pri_sm, pri_rt, _ = _cell_mass_weighted_priority(cand_hi, cand_w, cnt_c, z_low_init, priority_mode)

        k_split = min(b_beam + ((b_op - 1) >> lv), c_cnt)
        c_starts = tree.node_start[cand_n.clamp(0, tree.n_nodes - 1)]
        sp_mask, sp_idx, sp_ok = _dual_priority_select_v80(pri_sm, pri_rt, lvl_mask, c_starts, k_split)

        keep_c = cand_v & (~sp_mask)
        cl_n.append(cand_n)
        cl_v.append(keep_c)
        cl_lo.append(cand_lo)
        cl_hi.append(cand_hi)
        cl_w.append(cand_w)
        cl_bx.append(cand_bx)
        cl_cnt.append(cnt_c)

        sp_par = torch.gather(cand_n, -1, sp_idx)
        kids_both = torch.cat((tree.left_child[sp_par].clamp_min(0), tree.right_child[sp_par].clamp_min(0)), dim=-1)
        k_lo, k_hi, k_w, k_bx = compute_peeled_enclosures_v80(q_sc, tree, kids_both)
        carry_n, carry_v = kids_both, torch.cat((sp_ok, sp_ok), dim=-1)
        carry_lo, carry_hi, carry_w, carry_bx = k_lo, k_hi, k_w, k_bx

    in0_n, in0_v = cur_nodes[..., 0:1], cur_valid[..., 0:1]
    in0_lo, in0_hi, in0_w, in0_bx = lo0[..., 0:1], hi0[..., 0:1], w0[..., 0:1], bx0[..., 0:1]
    if carry_n is None:
        leaf_n, leaf_v, leaf_lo, leaf_hi, leaf_w, leaf_bx = in0_n, in0_v, in0_lo, in0_hi, in0_w, in0_bx
    else:
        leaf_n = torch.cat((in0_n, carry_n), dim=-1)
        leaf_v = torch.cat((in0_v, carry_v), dim=-1)  # type: ignore[arg-type]
        leaf_lo = torch.cat((in0_lo, carry_lo), dim=-1)  # type: ignore[arg-type]
        leaf_hi = torch.cat((in0_hi, carry_hi), dim=-1)  # type: ignore[arg-type]
        leaf_w = torch.cat((in0_w, carry_w), dim=-1)  # type: ignore[arg-type]
        leaf_bx = torch.cat((in0_bx, carry_bx), dim=-1)  # type: ignore[arg-type]

    c_leaf = int(leaf_n.size(-1))
    idx_f = leaf_n.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_leaf)
    cnt_f = torch.gather(tree.counts, 2, idx_f).reshape(b_sz, h_q, q_len, c_leaf)
    leaf_v = leaf_v & (cnt_f > 0.0)
    pri_sm_f, pri_rt_f, _ = _cell_mass_weighted_priority(leaf_hi, leaf_w, cnt_f, z_low_init, priority_mode)

    is_leaf = leaf_v & (tree.node_level[leaf_n.clamp(0, tree.n_nodes - 1)] == 0)
    k_open = min(b_op, c_leaf)
    f_starts = tree.node_start[leaf_n.clamp(0, tree.n_nodes - 1)]
    open_mask, op_slots, open_valid = _dual_priority_select_v80(pri_sm_f, pri_rt_f, is_leaf, f_starts, k_open)
    open_pages = tree.leaf_page[torch.gather(leaf_n, -1, op_slots)].clamp_min(0)
    open_lo = torch.gather(leaf_lo, -1, op_slots)
    open_cnt = torch.gather(cnt_f, -1, op_slots)
    if k_open < b_op:
        op_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.int64)
        ov_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.bool)
        op_full[:, :, :, :k_open] = open_pages
        ov_full[:, :, :, :k_open] = open_valid
        open_pages, open_valid_out = op_full, ov_full
    else:
        open_valid_out = open_valid

    for lst, val in zip(
        (cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt),
        (leaf_n, leaf_v & (~open_mask), leaf_lo, leaf_hi, leaf_w, leaf_bx, cnt_f),
        strict=True,
    ):
        lst.append(val)
    all_cn, all_cv, all_cl, all_chi, all_cw, all_cb, all_cnt = (
        torch.cat(lst, dim=-1) for lst in (cl_n, cl_v, cl_lo, cl_hi, cl_w, cl_bx, cl_cnt)
    )

    # Certified shared P & Q lower logZ over the FINAL partition E_exact ∪ O_t ∪ C_t!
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
    return PriorityFrontierV80(
        q_start=cover.q_start, q_end=cover.q_end, priority_mode=priority_mode,
        closed_nodes=all_cn, closed_valid=all_cv, closed_lo=all_cl, closed_width=all_cw,
        closed_bar_x=all_cb, closed_w_contrib=all_wc, open_pages=open_pages, open_valid=open_valid_out,
        certified_w=all_wc.sum(dim=-1) + _row_exact_prefix_fl_slack_v80(q_sc, k, lse_ex_low, cover, q_positions),
        d_max=d_max, d_mean=d_mean, z_low_log=z_low_final,
    )


@torch.no_grad()
def _eval_peeled_chunk_v80(
    q_slice: Tensor,
    k: Tensor,
    v: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    frontier: PriorityFrontierV80,
    *,
    use_cross_moment: bool,
) -> tuple[Tensor, Tensor]:
    """Core vectorized FP64 disjoint peeled bridge evaluation on a sub-quadratic chunk ``q_len < t_len``."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev, dt = q_slice.device, torch.float64
    scale_f = 1.0 / math.sqrt(float(d_h))
    p_sz, s_len, t_len = tree.page_size, tree.sink_len, tree.t_len

    q_sc = q_slice.to(dt) * scale_f
    k64 = k.to(dt)
    v64 = v.to(dt)
    q_pos = torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)
    has_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.bool)
    m_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    l_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    o_acc = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)

    def _merge(sc_t: Tensor, v_t: Tensor, mask_t: Tensor) -> None:
        nonlocal has_acc, m_acc, l_acc, o_acc
        bh = mask_t.any(dim=-1)
        bm = torch.where(bh, torch.where(mask_t, sc_t, torch.full_like(sc_t, -float("inf"))).amax(dim=-1), 0.0)
        nm = torch.where(has_acc & bh, torch.maximum(m_acc, bm), torch.where(bh, bm, m_acc))
        so = torch.where(has_acc, torch.exp((m_acc - nm).clamp_max(0.0)), torch.zeros_like(m_acc))
        pt = torch.where(mask_t, torch.exp((sc_t - nm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc_t))
        # Mask future/invalid v_t BEFORE matmul so 0.0 * inf/NaN NEVER leaks causally (F01!)
        v_safe = torch.where(mask_t.unsqueeze(-1), v_t, torch.zeros_like(v_t))
        l_acc = l_acc * so + pt.sum(dim=-1)
        o_acc = o_acc * so.unsqueeze(-1) + torch.matmul(pt.unsqueeze(-2), v_safe).squeeze(-2)
        m_acc = nm
        has_acc = has_acc | bh

    # Phase 1A: Exact sink [0, min(S, T))
    s_eff = min(s_len, t_len)
    if s_eff > 0 and q_len > 0:
        ks, vs = k64[:, :, :s_eff, :], v64[:, :, :s_eff, :]
        if g_rep > 1:
            ks, vs = ks.repeat_interleave(g_rep, dim=1), vs.repeat_interleave(g_rep, dim=1)
        sc_s = torch.matmul(q_sc, ks.transpose(-1, -2))
        kp_s = torch.arange(s_eff, device=dev, dtype=torch.int64)
        ms = (kp_s[None, :] <= q_pos[:, None]).reshape(1, 1, q_len, s_eff).expand(b_sz, h_q, q_len, s_eff)
        _merge(sc_s, vs.unsqueeze(2).expand(b_sz, h_q, q_len, s_eff, d_h), ms)

    # Phase 1B: Exact local + boundary window [S + p_hi*P, q_pos]
    loc_span = min(cover.local_window + p_sz, max(0, t_len - s_eff))
    if loc_span > 0 and q_len > 0 and t_len > 0:
        win_s = torch.where(cover.p_hi_q > 0, s_len + cover.p_hi_q * p_sz, torch.full_like(q_pos, s_eff))
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
        k_idx = win_s[:, None] + offs[None, :]
        k_ok = (k_idx >= s_eff) & (k_idx < t_len) & (k_idx <= q_pos[:, None])
        k_safe = k_idx.clamp(0, t_len - 1).reshape(-1)
        kl = k64.index_select(2, k_safe).reshape(b_sz, h_kv, q_len, loc_span, d_h)
        vl = v64.index_select(2, k_safe).reshape(b_sz, h_kv, q_len, loc_span, d_h)
        if g_rep > 1:
            kl, vl = kl.repeat_interleave(g_rep, dim=1), vl.repeat_interleave(g_rep, dim=1)
        m_loc = k_ok.reshape(1, 1, q_len, loc_span).expand(b_sz, h_q, q_len, loc_span)
        _merge((q_sc.unsqueeze(3) * kl).sum(dim=-1), vl, m_loc)

    # Phase 2A: Memory-bounded (<= 64 MiB) vectorized opened remote pages O_t
    b_op = int(frontier.open_pages.size(-1))
    if b_op > 0 and q_len > 0 and t_len > 0:
        p_offs = torch.arange(p_sz, device=dev, dtype=torch.int64).reshape(1, 1, 1, 1, p_sz)
        bytes_per_pg = max(1, b_sz * h_q * q_len * p_sz * d_h * 8)
        b_step = max(1, _CROSS_MOMENT_MAX_BYTES // bytes_per_pg)
        for p0 in range(0, b_op, b_step):
            p1 = min(b_op, p0 + b_step)
            bp = p1 - p0
            pg = frontier.open_pages[:, :, :, p0:p1]
            ov = frontier.open_valid[:, :, :, p0:p1] & (pg >= 0) & (pg < tree.n_leaves_valid)
            pg_s = pg.clamp(0, max(0, tree.n_leaves_valid - 1))
            t_idx = s_len + pg_s.unsqueeze(-1) * p_sz + p_offs
            t_ok = (
                ov.unsqueeze(-1) & (t_idx < t_len) & (t_idx <= q_pos.reshape(1, 1, q_len, 1, 1))
            ).reshape(b_sz, h_q, q_len, bp * p_sz)
            idx_kv = t_idx.clamp(0, t_len - 1).reshape(b_sz, h_kv, g_rep * q_len * bp * p_sz)
            idx_d = idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)
            kp_all = torch.gather(k64, 2, idx_d).reshape(b_sz, h_q, q_len, bp * p_sz, d_h)
            vp_all = torch.gather(v64, 2, idx_d).reshape(b_sz, h_q, q_len, bp * p_sz, d_h)
            sc_p = torch.matmul(q_sc.unsqueeze(-2), kp_all.transpose(-1, -2)).squeeze(-2)
            _merge(sc_p, vp_all, t_ok)

    # Phase 2B: Exact peeled outlier register O on CLOSED pages ONLY
    if tree.m_out > 0 and q_len > 0 and t_len > 0:
        o_idx_s = tree.outlier_idx.clamp(0, t_len - 1).unsqueeze(-1).expand(-1, -1, -1, d_h)
        ko, vo = torch.gather(k64, 2, o_idx_s), torch.gather(v64, 2, o_idx_s)
        ov, op = tree.outlier_valid, tree.outlier_page
        if g_rep > 1:
            ko, vo = ko.repeat_interleave(g_rep, dim=1), vo.repeat_interleave(g_rep, dim=1)
            ov, op = ov.repeat_interleave(g_rep, dim=1), op.repeat_interleave(g_rep, dim=1)
        op_4d = op.unsqueeze(2)
        in_remote = ov.unsqueeze(2) & (op_4d >= 0) & (op_4d < cover.p_hi_q.reshape(1, 1, q_len, 1))
        if b_op > 0:
            eq_op = frontier.open_pages.unsqueeze(-1) == op_4d.unsqueeze(3)
            o_ok = in_remote & (~(frontier.open_valid.unsqueeze(-1) & eq_op).any(dim=3))
        else:
            o_ok = in_remote
        sc_o = (q_sc.unsqueeze(3) * ko.unsqueeze(2)).sum(dim=-1)
        _merge(sc_o, vo.unsqueeze(2).expand(b_sz, h_q, q_len, tree.m_out, d_h), o_ok)

    # Phase 3: Memory-bounded scale-normalized closed bulk cells C_t (F01 NaN-safe + F13 <= 64 MiB!)
    f_cnt = int(frontier.closed_nodes.size(-1))
    if f_cnt > 0 and q_len > 0:
        nid = frontier.closed_nodes
        cv = frontier.closed_valid & (nid >= 0) & (nid < tree.n_nodes)
        nid_s = nid.clamp(0, tree.n_nodes - 1)
        idx_kv = nid_s.reshape(b_sz, h_kv, g_rep * q_len * f_cnt)
        n_g = torch.where(cv, torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, q_len, f_cnt), 0.0)
        v_raw = torch.gather(tree.v_sum, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(
            b_sz, h_q, q_len, f_cnt, d_h
        )
        v_g = torch.where(cv.unsqueeze(-1), v_raw, torch.zeros_like(v_raw))
        lo64 = torch.where(cv, frontier.closed_lo.to(dt), torch.zeros_like(n_g))
        d64 = torch.where(cv, frontier.closed_width.to(dt).clamp_min(0.0), torch.zeros_like(n_g))
        bx64 = torch.where(cv, frontier.closed_bar_x.to(dt), torch.zeros_like(n_g))
        fin_c = cv & torch.isfinite(lo64) & torch.isfinite(d64) & torch.isfinite(bx64)
        a64, g64 = minimax_alpha_and_gap_v80(torch.where(fin_c, d64, torch.zeros_like(d64)))
        m_g = torch.where(fin_c, (lo64 + d64) - 0.5 * g64, torch.zeros_like(lo64))
        base_w = torch.where(fin_c, torch.exp(-d64) + a64 * (bx64 - lo64).clamp_min(0.0), torch.zeros_like(n_g))
        wz_g = torch.where(fin_c, n_g * base_w, torch.zeros_like(n_g))
        wv_g = torch.where(fin_c.unsqueeze(-1), base_w.unsqueeze(-1) * v_g, torch.zeros_like(v_g))

        if use_cross_moment:
            qc = _project_and_gather_cross_moment_v80(q_sc, tree, nid_s, fin_c)
            wv_g = torch.where(fin_c.unsqueeze(-1), wv_g + a64.unsqueeze(-1) * qc, torch.zeros_like(wv_g))

        bh_c = fin_c.any(dim=-1)
        m_blk = torch.where(bh_c, torch.where(fin_c, m_g, torch.full_like(m_g, -float("inf"))).amax(dim=-1), 0.0)
        nm = torch.where(has_acc & bh_c, torch.maximum(m_acc, m_blk), torch.where(bh_c, m_blk, m_acc))
        so = torch.where(has_acc, torch.exp((m_acc - nm).clamp_max(0.0)), torch.zeros_like(m_acc))
        sc_c = torch.where(fin_c, torch.exp((m_g - nm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(m_g))
        l_acc = l_acc * so + torch.where(fin_c, wz_g * sc_c, torch.zeros_like(wz_g)).sum(dim=-1)
        wv_term = torch.where(fin_c.unsqueeze(-1), wv_g * sc_c.unsqueeze(-1), torch.zeros_like(wv_g))
        o_acc = o_acc * so.unsqueeze(-1) + wv_term.sum(dim=-2)
        m_acc = nm
        has_acc = has_acc | bh_c

    l_safe = l_acc.clamp_min(1.0e-300)
    o_final = torch.where(has_acc.unsqueeze(-1), o_acc / l_safe.unsqueeze(-1), torch.zeros_like(o_acc))
    ninf64 = torch.full(m_acc.shape, -float("inf"), device=dev, dtype=dt)
    lse_out = torch.where(has_acc, m_acc + torch.log(l_safe), ninf64)
    return o_final, lse_out


@torch.no_grad()
def eval_peeled_bridge_attention_v80(
    q_slice: Tensor,
    k: Tensor,
    v: Tensor,
    tree: PeeledDyadicTreeV80,
    cover: PerQueryCoverV80,
    frontier: PriorityFrontierV80,
    *,
    use_cross_moment: bool = True,
    check_finite_cert: bool = True,
) -> dict[str, Tensor | bool]:
    """Memory-bounded (<= 64 MiB) FP64 disjoint peeled bridge attention (ZERO [B,H,T,T] & ZERO 250GB gather!)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    t_len = tree.t_len
    f_cnt = int(frontier.closed_nodes.size(-1))
    loc_span = min(cover.local_window + tree.page_size, max(0, t_len - min(tree.sink_len, t_len)))
    bytes_per_q = max(1, b_sz * h_q * max(1, f_cnt, loc_span) * d_h * 8)
    q_step = max(1, _CROSS_MOMENT_MAX_BYTES // bytes_per_q)
    if t_len > 1:
        q_step = min(q_step, max(1, t_len - 1))
    if q_len > q_step:
        o_parts: list[Tensor] = []
        lse_parts: list[Tensor] = []
        for s0 in range(0, q_len, q_step):
            s1 = min(q_len, s0 + q_step)
            sub_cov = PerQueryCoverV80(
                q_start=cover.q_start + s0, q_end=cover.q_start + s1, page_size=cover.page_size,
                sink_len=cover.sink_len, local_window=cover.local_window, f_init=cover.f_init,
                p_hi_q=cover.p_hi_q[s0:s1], init_nodes=cover.init_nodes[s0:s1], init_valid=cover.init_valid[s0:s1],
            )
            sub_fr = PriorityFrontierV80(
                q_start=cover.q_start + s0, q_end=cover.q_start + s1, priority_mode=frontier.priority_mode,
                closed_nodes=frontier.closed_nodes[:, :, s0:s1], closed_valid=frontier.closed_valid[:, :, s0:s1],
                closed_lo=frontier.closed_lo[:, :, s0:s1], closed_width=frontier.closed_width[:, :, s0:s1],
                closed_bar_x=frontier.closed_bar_x[:, :, s0:s1],
                closed_w_contrib=frontier.closed_w_contrib[:, :, s0:s1],
                open_pages=frontier.open_pages[:, :, s0:s1], open_valid=frontier.open_valid[:, :, s0:s1],
                certified_w=frontier.certified_w[:, :, s0:s1], d_max=frontier.d_max[:, :, s0:s1],
                d_mean=frontier.d_mean[:, :, s0:s1], z_low_log=frontier.z_low_log[:, :, s0:s1],
            )
            o_p, lse_p = _eval_peeled_chunk_v80(
                q_slice[:, :, s0:s1, :], k, v, tree, sub_cov, sub_fr, use_cross_moment=use_cross_moment
            )
            o_parts.append(o_p)
            lse_parts.append(lse_p)
        o_final = torch.cat(o_parts, dim=2)
        lse_out = torch.cat(lse_parts, dim=2)
    else:
        o_final, lse_out = _eval_peeled_chunk_v80(
            q_slice, k, v, tree, cover, frontier, use_cross_moment=use_cross_moment
        )
    is_cert = bool(use_cross_moment)
    if is_cert and check_finite_cert and not is_fake(o_final):
        is_cert = bool(
            torch.isfinite(o_final).all().item()
            and torch.isfinite(lse_out).all().item()
            and torch.isfinite(frontier.certified_w).all().item()
        )
    return {
        "o_out": o_final, "lse_out": lse_out, "certified_w": frontier.certified_w,
        "d_max": frontier.d_max, "d_mean": frontier.d_mean, "row_law_output_certified": is_cert,
    }
