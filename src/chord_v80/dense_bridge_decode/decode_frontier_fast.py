# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strictly ``O(log T + W + B_open)`` static-shape decode & prefill frontier selection (ZERO ``O(T)`` casts!)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.minimax_math import (
    PerQueryCoverV80,
    _safe_l2_norm_v80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
)
from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import dual_priority_select_per_head_v80
from chord_v80.dense_bridge_decode.triton_frontier_ops import triton_select_frontier_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import tau_wake_to_thresh_lo_f32_v80

__all__ = [
    "compute_cell_enclosures_sparse_v80",
    "compute_exact_prefix_bounds_batched_step1_v80",
    "compute_exact_prefix_bounds_local_v80",
    "select_decode_frontier_ologt_v80",
    "select_decode_frontier_step1_batched_v80",
]


def _masked_lse_pair_v80(
    sc: Tensor,
    err: Tensor,
    mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """FP64 exact masked ``(lse(sc), lse(sc - err))`` with zero NaN on empty rows."""
    ninf = -float("inf")
    has = mask.any(dim=-1)
    sc_m = torch.where(mask, sc, torch.full_like(sc, ninf))
    mx = torch.where(has, sc_m.amax(dim=-1), torch.zeros_like(sc[..., 0]))
    sm = torch.where(mask, torch.exp((sc_m - mx.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse = torch.where(has, mx + torch.log(sm.clamp_min(1.0e-300)), torch.full_like(mx, ninf))

    sc_l = torch.where(mask, sc - err, torch.full_like(sc, ninf))
    mx_l = torch.where(has, sc_l.amax(dim=-1), torch.zeros_like(mx))
    sm_l = torch.where(mask, torch.exp((sc_l - mx_l.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse_l = torch.where(has, mx_l + torch.log(sm_l.clamp_min(1.0e-300)), torch.full_like(mx_l, ninf))
    return lse, lse_l


@torch.no_grad()
def compute_exact_prefix_bounds_local_v80(
    q_sc: Tensor, k_buf: Tensor, cover: PerQueryCoverV80, cur_tlen: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact ``(lse_ex, lse_ex_low, rem_max_hi)`` reading ONLY ``<= S + Q_len + W + P`` keys (ZERO ``O(T)`` cast!)."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv = int(k_buf.size(1))
    g_rep = h_q // h_kv
    dev = q_sc.device
    dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    gamma_d = higham_gamma_v80(d_h, dt)
    s_len, p_sz, t_len = cover.sink_len, cover.page_size, int(cur_tlen)

    q_dt = q_sc.to(dt)
    q_abs = q_dt.abs()
    q_pos = torch.arange(cover.q_start, cover.q_end, device=dev, dtype=torch.int64)
    loc_start = (q_pos - cover.local_window + 1).clamp_min(s_len)

    lse_ex = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    lse_ex_low = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    rem_max_hi = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)

    # 1. Exact sink tokens [0, min(S, cur_tlen)) via elementwise (q * k).sum(-1) (bit-identical to batched step-1!)
    sink_lim = min(s_len, t_len)
    if sink_lim > 0 and q_len > 0:
        ks = k_buf[:, :, :sink_lim, :].to(dt)
        ksa = ks.abs()
        q_g = q_dt.reshape(b_sz, h_kv, g_rep, q_len, 1, d_h)
        qa_g = q_abs.reshape(b_sz, h_kv, g_rep, q_len, 1, d_h)
        ks_6 = ks.reshape(b_sz, h_kv, 1, 1, sink_lim, d_h)
        ksa_6 = ksa.reshape(b_sz, h_kv, 1, 1, sink_lim, d_h)
        sc_s = (q_g * ks_6).sum(dim=-1).reshape(b_sz, h_q, q_len, sink_lim).to(torch.float64)
        err_s = (gamma_d * (qa_g * ksa_6).sum(dim=-1).reshape(b_sz, h_q, q_len, sink_lim)).to(torch.float64)
        k_pos_s = torch.arange(sink_lim, device=dev, dtype=torch.int64)
        m_s = (k_pos_s.reshape(1, 1, 1, sink_lim) <= q_pos.reshape(1, 1, q_len, 1)).expand(b_sz, h_q, q_len, sink_lim)
        lse_s, lse_sl = _masked_lse_pair_v80(sc_s, err_s, m_s)
        lse_ex = logaddexp_safe_v80(lse_ex, lse_s)
        lse_ex_low = logaddexp_safe_v80(lse_ex_low, lse_sl)

    # 2. Exact right-boundary + local window [S + p_hi(t)*P, t] via elementwise (q * k).sum(-1)
    loc_span = min(t_len, cover.local_window + p_sz)
    if loc_span > 0 and q_len > 0:
        win_start = torch.where(
            cover.p_hi_q > 0,
            s_len + cover.p_hi_q * p_sz,
            torch.full_like(q_pos, sink_lim),
        )
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
        q_step = min(8, max(1, t_len - 1)) if t_len > 1 else 1
        for q0 in range(0, q_len, q_step):
            q1 = min(q_len, q0 + q_step)
            ql = q1 - q0
            k_idx = win_start[q0:q1, None] + offs[None, :]
            qp_s = q_pos[q0:q1, None]
            ls_s = loc_start[q0:q1, None]
            k_ok = (k_idx < t_len) & (k_idx <= qp_s)
            k_safe = k_idx.clamp(0, max(0, t_len - 1)).reshape(-1)
            kl_kv = k_buf.index_select(2, k_safe).to(dt).reshape(b_sz, h_kv, 1, ql, loc_span, d_h)
            kla_kv = kl_kv.abs()
            qg_r = q_dt[:, :, q0:q1, :].reshape(b_sz, h_kv, g_rep, ql, 1, d_h)
            qag_r = q_abs[:, :, q0:q1, :].reshape(b_sz, h_kv, g_rep, ql, 1, d_h)
            sc_r = (qg_r * kl_kv).sum(dim=-1).reshape(b_sz, h_q, ql, loc_span).to(torch.float64)
            err_r = (gamma_d * (qag_r * kla_kv).sum(dim=-1).reshape(b_sz, h_q, ql, loc_span)).to(torch.float64)
            m_r = k_ok.reshape(1, 1, ql, loc_span).expand(b_sz, h_q, ql, loc_span)
            lse_r, lse_rl = _masked_lse_pair_v80(sc_r, err_r, m_r)
            lse_ex[:, :, q0:q1] = logaddexp_safe_v80(lse_ex[:, :, q0:q1], lse_r)
            lse_ex_low[:, :, q0:q1] = logaddexp_safe_v80(lse_ex_low[:, :, q0:q1], lse_rl)
            is_rem_r = (k_ok & (k_idx >= s_len) & (k_idx < ls_s)).reshape(1, 1, ql, loc_span)
            has_rr = is_rem_r.any(dim=-1)
            rm_hi = torch.where(
                has_rr,
                torch.where(is_rem_r, sc_r + err_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1),
                torch.full((b_sz, h_q, ql), -float("inf"), device=dev, dtype=torch.float64),
            )
            rem_max_hi[:, :, q0:q1] = torch.maximum(rem_max_hi[:, :, q0:q1], rm_hi)

    return lse_ex, lse_ex_low, rem_max_hi


@torch.no_grad()
def compute_exact_prefix_bounds_batched_step1_v80(
    q_sc: Tensor, k_buf: Tensor, q_pos_safe: Tensor, p_hi_q: Tensor, row_lens_t: Tensor,
    *, sink_len: int, local_window: int, page_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Static-shape batched single-step prefix bounds (ZERO ``for b`` loop, 100% CUDAGraph-capturable!)."""
    b_sz, h_q, _, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, max_t = int(k_buf.size(1)), int(k_buf.size(2))
    g_rep = h_q // h_kv
    dev = q_sc.device
    dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    gamma_d = higham_gamma_v80(d_h, dt)
    s_len, p_sz = int(sink_len), int(page_size)

    q_dt = q_sc.to(dt)
    q_abs = q_dt.abs()
    q_g = q_dt.reshape(b_sz, h_kv, g_rep, 1, 1, d_h)
    qa_g = q_abs.reshape(b_sz, h_kv, g_rep, 1, 1, d_h)
    loc_start = (q_pos_safe - int(local_window) + 1).clamp_min(s_len)  # [B, 1]

    lse_ex = torch.full((b_sz, h_q, 1), -float("inf"), device=dev, dtype=torch.float64)
    lse_ex_low = torch.full((b_sz, h_q, 1), -float("inf"), device=dev, dtype=torch.float64)
    rem_max_hi = torch.full((b_sz, h_q, 1), -float("inf"), device=dev, dtype=torch.float64)

    # 1. Exact sink tokens [0, min(S, max_T)) via elementwise (q * k).sum(-1) (bit-identical to local prefix!)
    sink_lim = min(s_len, max_t)
    if sink_lim > 0:
        ks = k_buf[:, :, :sink_lim, :].to(dt).reshape(b_sz, h_kv, 1, 1, sink_lim, d_h)
        ksa = ks.abs()
        sc_s = (q_g * ks).sum(dim=-1).reshape(b_sz, h_q, 1, sink_lim).to(torch.float64)
        err_s = (gamma_d * (qa_g * ksa).sum(dim=-1).reshape(b_sz, h_q, 1, sink_lim)).to(torch.float64)
        k_pos_s = torch.arange(sink_lim, device=dev, dtype=torch.int64).reshape(1, sink_lim)
        m_s = (
            (k_pos_s < row_lens_t.unsqueeze(1)) & (k_pos_s <= q_pos_safe)
        ).reshape(b_sz, 1, 1, sink_lim).expand(b_sz, h_q, 1, sink_lim)
        lse_s, lse_sl = _masked_lse_pair_v80(sc_s, err_s, m_s)
        lse_ex = logaddexp_safe_v80(lse_ex, lse_s)
        lse_ex_low = logaddexp_safe_v80(lse_ex_low, lse_sl)

    # 2. Exact right-boundary + local window [S + p_hi*P, q_pos] via elementwise (q * k).sum(-1)
    loc_span = min(max_t, int(local_window) + p_sz)
    if loc_span > 0:
        row_sink_lim = torch.minimum(row_lens_t.unsqueeze(1), torch.full_like(q_pos_safe, sink_lim))
        win_start = torch.where(p_hi_q > 0, s_len + p_hi_q * p_sz, row_sink_lim)  # [B, 1]
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64).reshape(1, loc_span)
        k_idx = win_start + offs  # [B, loc_span]
        k_ok = (k_idx < row_lens_t.unsqueeze(1)) & (k_idx <= q_pos_safe)
        k_safe = k_idx.clamp(0, max(0, max_t - 1)).reshape(b_sz, 1, loc_span, 1).expand(b_sz, h_kv, loc_span, d_h)
        kl_kv = torch.gather(k_buf, 2, k_safe).to(dt).reshape(b_sz, h_kv, 1, 1, loc_span, d_h)
        kla_kv = kl_kv.abs()
        sc_r = (q_g * kl_kv).sum(dim=-1).reshape(b_sz, h_q, 1, loc_span).to(torch.float64)
        err_r = (gamma_d * (qa_g * kla_kv).sum(dim=-1).reshape(b_sz, h_q, 1, loc_span)).to(torch.float64)
        m_r = k_ok.reshape(b_sz, 1, 1, loc_span).expand(b_sz, h_q, 1, loc_span)
        lse_r, lse_rl = _masked_lse_pair_v80(sc_r, err_r, m_r)
        lse_ex = logaddexp_safe_v80(lse_ex, lse_r)
        lse_ex_low = logaddexp_safe_v80(lse_ex_low, lse_rl)
        is_rem_r = (k_ok & (k_idx >= s_len) & (k_idx < loc_start)).reshape(b_sz, 1, 1, loc_span)
        has_rr = is_rem_r.any(dim=-1)
        rm_hi = torch.where(
            has_rr,
            torch.where(is_rem_r, sc_r + err_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1),
            torch.full((b_sz, h_q, 1), -float("inf"), device=dev, dtype=torch.float64),
        )
        rem_max_hi = torch.maximum(rem_max_hi, rm_hi)

    return lse_ex, lse_ex_low, rem_max_hi


@torch.no_grad()
def _compute_cell_enclosures_with_const_v80(
    q_sc: Tensor, state: IncrementalLayerTreeStateV80, node_ids: Tensor, *, row_slice: slice = slice(None),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Higham-sound ``Box ∩ Ball`` + Lean #64 slow-band ``u_low`` enclosures."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, f_cnt, dt = state.num_kv_heads, int(node_ids.size(-1)), state.acc_dtype
    g_rep, gamma_d = h_q // h_kv, higham_gamma_v80(d_h, dt)

    k_min_s = state.k_min[row_slice]
    k_max_s = state.k_max[row_slice]
    k_mean_s = state.k_mean[row_slice]
    rad_s = state.radius[row_slice]
    const_s = state.is_exact_const[row_slice]

    q_w = q_sc.to(dt)
    q_pos, q_neg, q_abs = F.relu(q_w), -F.relu(-q_w), q_w.abs()
    is_zero_q = q_abs.amax(dim=-1, keepdim=True) == 0.0
    q_norm = _safe_l2_norm_v80(q_w, dim=-1, keepdim=True)

    idx_kv = node_ids.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_cnt)
    idx_kv_d = idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)
    kmin_g = torch.gather(k_min_s, 2, idx_kv_d).to(dt).reshape(b_sz, h_q, q_len, f_cnt, d_h)
    kmax_g = torch.gather(k_max_s, 2, idx_kv_d).to(dt).reshape(b_sz, h_q, q_len, f_cnt, d_h)
    u_coords = q_pos.unsqueeze(3) * kmax_g + q_neg.unsqueeze(3) * kmin_g
    u_box = u_coords.to(torch.float64).sum(dim=-1).to(dt)
    l_box = (q_pos.unsqueeze(3) * kmin_g + q_neg.unsqueeze(3) * kmax_g).to(torch.float64).sum(dim=-1).to(dt)
    k_abs_max = torch.maximum(kmin_g.abs(), kmax_g.abs())
    nnz_any = ((q_w.unsqueeze(3) != 0.0) & (k_abs_max != 0.0)).sum(dim=-1)
    const_on_q = ((q_w.unsqueeze(3) == 0.0) | (kmin_g == kmax_g)).all(dim=-1)
    tiny_f = float(torch.finfo(dt).tiny)
    err_floor = torch.where(nnz_any > 0, torch.full_like(u_box, tiny_f), torch.zeros_like(u_box))
    box_err = (gamma_d * (q_abs.unsqueeze(3) * k_abs_max).to(torch.float64).sum(dim=-1)).to(dt) + err_floor
    nlvl_n = state.node_level[node_ids.clamp(0, state.n_nodes - 1)]
    slow_m = state.level_slow_mask_bool[nlvl_n]
    has_slow_n = state.level_slow_active_bool[nlvl_n]
    u_slow_box = torch.where(slow_m, u_coords, torch.zeros_like(u_coords)).to(torch.float64).sum(dim=-1).to(dt)
    slow_err = (
        gamma_d * torch.where(slow_m, q_abs.unsqueeze(3) * k_abs_max, torch.zeros_like(k_abs_max))
        .to(torch.float64).sum(dim=-1)
    ).to(dt) + err_floor

    kmean_g = torch.gather(k_mean_s, 2, idx_kv_d).reshape(b_sz, h_q, q_len, f_cnt, d_h)
    bar_x = (q_w.unsqueeze(3) * kmean_g).to(torch.float64).sum(dim=-1).to(dt)
    bx_err = (gamma_d * (q_abs.unsqueeze(3) * kmean_g.abs()).to(torch.float64).sum(dim=-1)).to(dt) + err_floor
    rad_g = torch.gather(rad_s, 2, idx_kv).reshape(b_sz, h_q, q_len, f_cnt)
    node_bad = (
        (~torch.isfinite(q_w).all(dim=-1, keepdim=True))
        | (~torch.isfinite(kmin_g).all(dim=-1))
        | (~torch.isfinite(kmax_g).all(dim=-1))
        | (~torch.isfinite(kmean_g).all(dim=-1))
        | (~torch.isfinite(rad_g))
    )
    const_on_q = const_on_q & (~node_bad)
    const_g = (torch.gather(const_s, 2, idx_kv).reshape(b_sz, h_q, q_len, f_cnt) | const_on_q) & (~node_bad)

    q_n_fin = torch.isfinite(q_norm)
    q_ns = torch.where(q_n_fin, q_norm, torch.zeros_like(q_norm))
    ball_half = q_ns * rad_g * (1.0 + gamma_d) + bx_err
    ball_ok = q_n_fin & torch.isfinite(ball_half)
    lo_b, hi_b = l_box - box_err, u_box + box_err
    exact_zero = (is_zero_q | (nnz_any == 0)) & (~node_bad)
    lo_gen = torch.minimum(torch.where(ball_ok, torch.maximum(lo_b, bar_x - ball_half), lo_b), bar_x)
    hi_gen = torch.maximum(torch.where(ball_ok, torch.minimum(hi_b, bar_x + ball_half), hi_b), bar_x)
    nan_t = torch.full_like(bar_x, float("nan"))
    lo_out = torch.where(node_bad, nan_t, torch.where(exact_zero, bar_x, torch.where(const_g, bar_x - bx_err, lo_gen)))
    hi_out = torch.where(node_bad, nan_t, torch.where(exact_zero, bar_x, torch.where(const_g, bar_x + bx_err, hi_gen)))
    w_raw = (hi_out - lo_out).clamp_min(0.0)
    # Outward-rounded positive width matching K1 so lo + width >= hi ALWAYS holds (P1-4).
    w_up = torch.where(
        torch.isfinite(w_raw) & (w_raw > 0.0), torch.nextafter(w_raw, torch.full_like(w_raw, float("inf"))), w_raw
    )
    w_out = torch.where(node_bad, nan_t, torch.where(exact_zero, torch.zeros_like(lo_out), w_up))
    bar_x_out = torch.where(node_bad, nan_t, bar_x)
    bx_err_out = torch.where(node_bad, nan_t, torch.where(exact_zero, torch.zeros_like(bx_err), bx_err))
    u_low_raw = torch.where(has_slow_n, u_slow_box + slow_err, hi_out)
    u_low_out = torch.where(node_bad, nan_t, torch.where(exact_zero, bar_x, u_low_raw))
    return lo_out, hi_out, w_out, bar_x_out, bx_err_out, u_low_out, const_on_q


@torch.no_grad()
def compute_cell_enclosures_sparse_v80(
    q_sc: Tensor,
    state: IncrementalLayerTreeStateV80,
    node_ids: Tensor,
    *,
    row_slice: slice = slice(None),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Higham-sound ``Box ∩ Ball`` enclosures casting ONLY the gathered ``O(log T)`` ``k_min/k_max`` nodes!"""
    lo, hi, w, bx, bx_err, _, _ = _compute_cell_enclosures_with_const_v80(q_sc, state, node_ids, row_slice=row_slice)
    return lo, hi, w, bx, bx_err


def _canonicalize_sparse_frontier_v80(
    state: IncrementalLayerTreeStateV80,
    closed_nodes: Tensor,
    closed_valid: Tensor,
    closed_lo: Tensor,
    closed_width: Tensor,
    closed_bar_x: Tensor,
    closed_const: Tensor,
    open_pages: Tensor,
    open_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Canonicalize closed cells & open pages using carried ``closed_const`` (0 duplicate ``k_min/k_max`` gather!)."""
    big_i = 1 << 60
    c_starts = state.node_start[closed_nodes.clamp(0, state.n_nodes - 1)]
    c_key = torch.where(closed_valid, c_starts, torch.full_like(c_starts, big_i))
    c_ord = torch.argsort(c_key, dim=-1, descending=False, stable=True)
    cn = torch.gather(closed_nodes, -1, c_ord)
    cv = torch.gather(closed_valid, -1, c_ord)
    cl = torch.gather(closed_lo, -1, c_ord)
    cw = torch.gather(closed_width, -1, c_ord)
    cb = torch.gather(closed_bar_x, -1, c_ord)
    const_c = torch.gather(closed_const, -1, c_ord)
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
def _select_frontier_core_v80(
    q_sc: Tensor, state: IncrementalLayerTreeStateV80, sl: Any, cur_nodes: Tensor, cur_valid: Tensor,
    lse_ex_low: Tensor, rem_ex_max_hi: Tensor, *, q_start: int, q_end: int, lvl_top: int, b_open: int,
    beam_width: int, tau_wake: float, gate_by_alarm: bool, width_escalate_thresh: float | None,
    head_b_open: Tensor | None = None,
) -> AdaptiveFrontierV80:
    """Shared level-scoped ``O(log T + B_open)`` refinement engine (100% static shape for CUDAGraph!)."""
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    h_kv, dt, dev = state.num_kv_heads, state.acc_dtype, q_sc.device
    g_rep = h_q // h_kv
    counts_s = state.counts[sl]
    f_init = int(cur_nodes.size(-1))

    lo0, hi0, w0, bar_x0, bx_err0, ulow0, cst0 = _compute_cell_enclosures_with_const_v80(
        q_sc, state, cur_nodes, row_slice=sl
    )
    idx0_kv = cur_nodes.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_init)
    cnt0 = torch.gather(counts_s, 2, idx0_kv).reshape(b_sz, h_q, q_len, f_init).to(torch.float64)
    has_c0 = cur_valid.any(dim=-1)
    bar_x0_low = bar_x0.to(torch.float64) - bx_err0.to(torch.float64)
    jensen_t = torch.where(
        cur_valid, torch.log(cnt0.clamp_min(1.0)) + bar_x0_low, torch.full_like(bar_x0_low, -float("inf"))
    )
    mx_j = torch.where(has_c0, jensen_t.amax(dim=-1), torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.float64))
    sum_j = torch.where(cur_valid, torch.exp((jensen_t - mx_j.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    lse_cl_low = torch.where(
        has_c0, mx_j + torch.log(sum_j.clamp_min(1.0e-300)), torch.full_like(mx_j, -float("inf"))
    )
    z_low_log = logaddexp_safe_v80(lse_ex_low.to(torch.float64), lse_cl_low)

    hi0_m = torch.where(cur_valid, hi0.to(torch.float64), torch.full_like(hi0, -float("inf"), dtype=torch.float64))
    max_init_u = torch.where(has_c0, hi0_m.amax(dim=-1), torch.full_like(mx_j, -float("inf")))
    # Unclamped downward wake threshold matching K1 (drops stale 1e-12 floor, P1-5).
    wake_thresh = (
        tau_wake_to_thresh_lo_f32_v80(tau_wake)
        if dt != torch.float64
        else math.nextafter(math.log(float(tau_wake)) - math.log(8.0), -float("inf"))
    )
    nonfinite_c0 = (cur_valid & (~(torch.isfinite(lo0) & torch.isfinite(hi0) & torch.isfinite(bar_x0)))).any(dim=-1)
    thr_tot = torch.full_like(z_low_log, -float("inf")) if math.isinf(wake_thresh) else (wake_thresh + z_low_log)
    alarm_closed = (has_c0 & (max_init_u >= thr_tot)) | nonfinite_c0
    has_rem_ex = ~torch.isneginf(rem_ex_max_hi)
    rem_ex_nonfin = has_rem_ex & (~torch.isfinite(rem_ex_max_hi))
    z_nonfin = (has_c0 | has_rem_ex) & (~torch.isfinite(z_low_log))
    alarm_mask = alarm_closed | rem_ex_nonfin | z_nonfin | (has_rem_ex & (rem_ex_max_hi >= thr_tot))

    b_op = max(0, int(b_open))
    hb_i64: Tensor | None = None
    if head_b_open is not None:
        if head_b_open.ndim != 1 or int(head_b_open.size(0)) != h_q:
            raise ValueError(f"head_b_open must be 1D [H_q={h_q}], got {tuple(head_b_open.shape)}")
        hb_i64 = head_b_open.to(device=dev, dtype=torch.int64).clamp(0, b_op)
    if b_op == 0:
        empty_p = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.int64)
        empty_v = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool)
        cn, cv, cl, cw, cb, op, ov = _canonicalize_sparse_frontier_v80(
            state, cur_nodes, cur_valid, lo0, w0, bar_x0, cst0, empty_p, empty_v
        )
        return AdaptiveFrontierV80(
            q_start=q_start, q_end=q_end,
            closed_nodes=cn, closed_valid=cv, closed_lo=cl, closed_width=cw, closed_bar_x=cb,
            open_pages=op, open_valid=ov, alarm_mask=alarm_mask, alarm_closed=alarm_closed,
            z_low_log=z_low_log, max_init_u=max_init_u,
        )

    if gate_by_alarm:
        max_w0 = torch.where(cur_valid, w0, torch.zeros_like(w0)).amax(dim=-1)
        need_w = (
            (max_w0 > float(width_escalate_thresh))
            if width_escalate_thresh is not None
            else torch.zeros_like(alarm_closed)
        )
        refine_q = (alarm_closed | need_w).unsqueeze(-1)
    else:
        refine_q = torch.ones((b_sz, h_q, q_len, 1), device=dev, dtype=torch.bool)

    b_beam = max(1, int(beam_width))
    closed_nodes_l: list[Tensor] = []
    closed_valid_l: list[Tensor] = []
    closed_lo_l: list[Tensor] = []
    closed_w_l: list[Tensor] = []
    closed_bx_l: list[Tensor] = []
    closed_cst_l: list[Tensor] = []
    carry: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
    desc_nonfin = torch.zeros_like(alarm_closed)

    for lvl in range(lvl_top - 1, 0, -1):
        in_t = (
            cur_nodes[..., lvl : lvl + 1], cur_valid[..., lvl : lvl + 1], lo0[..., lvl : lvl + 1],
            hi0[..., lvl : lvl + 1], w0[..., lvl : lvl + 1], bar_x0[..., lvl : lvl + 1],
            ulow0[..., lvl : lvl + 1], cst0[..., lvl : lvl + 1],
        )
        if carry is None:
            cand_n, cand_v, cand_lo, cand_hi, cand_w, cand_bx, cand_ulow, cand_cst = in_t
        else:
            cand_n, cand_v, cand_lo, cand_hi, cand_w, cand_bx, cand_ulow, cand_cst = (
                torch.cat((a, b), dim=-1) for a, b in zip(in_t, carry, strict=True)
            )

        c_cnt = int(cand_n.size(-1))
        lvl_mask = cand_v & (state.node_level[cand_n] == lvl) & refine_q
        _, gap_c = minimax_alpha_and_gap_v80(cand_w)
        idx_kv = cand_n.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_cnt)
        cnt_c = torch.gather(counts_s, 2, idx_kv).reshape(b_sz, h_q, q_len, c_cnt)
        log_1m_exp = torch.log((-torch.expm1(-gap_c.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
        pri_sm = torch.log(cnt_c.to(torch.float64).clamp_min(1.0)) + cand_hi.to(torch.float64) + log_1m_exp
        pri_rt = cand_hi.to(torch.float64)

        k_split = min(b_beam + ((b_op - 1) >> lvl), c_cnt)
        c_starts = state.node_start[cand_n.clamp(0, state.n_nodes - 1)]
        k_split_h = (
            torch.where(hb_i64 > 0, b_beam + ((hb_i64 - 1).clamp_min(0) >> lvl), torch.zeros_like(hb_i64))
            if hb_i64 is not None
            else torch.full((h_q,), k_split, device=dev, dtype=torch.int64)
        )
        split_mask, sp_idx, sp_ok = dual_priority_select_per_head_v80(
            pri_sm, pri_rt, lvl_mask, c_starts, k_split, k_split_h,
            pri_slow=cand_ulow.to(torch.float64), slow_active=state.level_slow_active_bool[lvl],
        )

        closed_nodes_l.append(cand_n)
        closed_valid_l.append(cand_v & (~split_mask))
        closed_lo_l.append(cand_lo)
        closed_w_l.append(cand_w)
        closed_bx_l.append(cand_bx)
        closed_cst_l.append(cand_cst)

        sp_parents = torch.gather(cand_n, -1, sp_idx)
        kids_both = torch.cat(
            (state.left_child[sp_parents].clamp_min(0), state.right_child[sp_parents].clamp_min(0)), dim=-1
        )
        k_lo, k_hi, k_w, k_bx, _, k_ulow, k_cst = _compute_cell_enclosures_with_const_v80(
            q_sc, state, kids_both, row_slice=sl
        )
        k_act = torch.cat((sp_ok, sp_ok), dim=-1)
        k_fin = torch.isfinite(k_lo) & torch.isfinite(k_hi) & torch.isfinite(k_bx)
        desc_nonfin = desc_nonfin | (k_act & (~k_fin)).any(dim=-1)
        carry = (kids_both, k_act, k_lo, k_hi, k_w, k_bx, k_ulow, k_cst)

    in0_t = (
        cur_nodes[..., 0:1], cur_valid[..., 0:1], lo0[..., 0:1], hi0[..., 0:1],
        w0[..., 0:1], bar_x0[..., 0:1], ulow0[..., 0:1], cst0[..., 0:1],
    )
    if carry is None:
        leaf_n, leaf_v, leaf_lo, leaf_hi, leaf_w, leaf_bx, leaf_ulow, leaf_cst = in0_t
    else:
        leaf_n, leaf_v, leaf_lo, leaf_hi, leaf_w, leaf_bx, leaf_ulow, leaf_cst = (
            torch.cat((a, b), dim=-1) for a, b in zip(in0_t, carry, strict=True)
        )

    c_leaf = int(leaf_n.size(-1))
    _, gap_f = minimax_alpha_and_gap_v80(leaf_w)
    idx_f_kv = leaf_n.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_leaf)
    cnt_f = torch.gather(counts_s, 2, idx_f_kv).reshape(b_sz, h_q, q_len, c_leaf)
    log_1m_f = torch.log((-torch.expm1(-gap_f.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
    pri_sm_f = torch.log(cnt_f.to(torch.float64).clamp_min(1.0)) + leaf_hi.to(torch.float64) + log_1m_f
    pri_rt_f = leaf_hi.to(torch.float64)

    is_leaf = leaf_v & (state.node_level[leaf_n] == 0) & refine_q
    k_open = min(b_op, c_leaf)
    f_starts = state.node_start[leaf_n.clamp(0, state.n_nodes - 1)]
    k_open_h = hb_i64 if hb_i64 is not None else torch.full((h_q,), k_open, device=dev, dtype=torch.int64)
    open_mask, op_slots, open_valid = dual_priority_select_per_head_v80(
        pri_sm_f, pri_rt_f, is_leaf, f_starts, k_open, k_open_h,
        pri_slow=leaf_ulow.to(torch.float64), slow_active=state.level_slow_active_bool[0], additive_slow=False,
    )
    open_node_ids = torch.gather(leaf_n, -1, op_slots)
    open_pages = state.leaf_page[open_node_ids].clamp_min(0)
    if k_open < b_op:
        op_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.int64)
        ov_full = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.bool)
        op_full[:, :, :, :k_open], ov_full[:, :, :, :k_open] = open_pages, open_valid
        open_pages, open_valid = op_full, ov_full

    closed_nodes_l.append(leaf_n)
    closed_valid_l.append(leaf_v & (~open_mask))
    closed_lo_l.append(leaf_lo)
    closed_w_l.append(leaf_w)
    closed_bx_l.append(leaf_bx)
    closed_cst_l.append(leaf_cst)
    cn, cv, cl, cw, cb, op, ov = _canonicalize_sparse_frontier_v80(
        state, torch.cat(closed_nodes_l, dim=-1), torch.cat(closed_valid_l, dim=-1),
        torch.cat(closed_lo_l, dim=-1).to(dt), torch.cat(closed_w_l, dim=-1).to(dt),
        torch.cat(closed_bx_l, dim=-1).to(dt), torch.cat(closed_cst_l, dim=-1), open_pages, open_valid,
    )
    alarm_closed, alarm_mask = alarm_closed | desc_nonfin, alarm_mask | desc_nonfin
    return AdaptiveFrontierV80(
        q_start=q_start, q_end=q_end,
        closed_nodes=cn, closed_valid=cv, closed_lo=cl, closed_width=cw, closed_bar_x=cb,
        open_pages=op, open_valid=ov, alarm_mask=alarm_mask, alarm_closed=alarm_closed,
        z_low_log=z_low_log, max_init_u=max_init_u,
    )


@torch.no_grad()
def select_decode_frontier_ologt_v80(
    q_sc: Tensor, state: IncrementalLayerTreeStateV80, cover: PerQueryCoverV80, *,
    cur_tlen: int, b_open: int, beam_width: int = 4, tau_wake: float = 0.20,
    gate_by_alarm: bool = False, width_escalate_thresh: float | None = None,
    row_idx: int | None = None, active_levels: int | None = None,
    head_b_open: Tensor | None = None,
) -> AdaptiveFrontierV80:
    """Strictly ``O(log T + W + B_open)`` frontier matching ``select_adaptive_frontier_v80`` bit-for-bit!"""
    sl: Any = slice(None) if row_idx is None else slice(int(row_idx), int(row_idx) + 1)
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    lvl_top = state.num_levels if active_levels is None else min(state.num_levels, max(1, int(active_levels)))
    _, lse_ex_low, rem_ex_max_hi = compute_exact_prefix_bounds_local_v80(q_sc, state.k_buf[sl], cover, cur_tlen)
    cur_nodes = cover.init_nodes[None, None, :, :lvl_top].expand(b_sz, h_q, q_len, lvl_top).clone()
    cur_valid = cover.init_valid[None, None, :, :lvl_top].expand(b_sz, h_q, q_len, lvl_top).clone()
    return _select_frontier_core_v80(
        q_sc, state, sl, cur_nodes, cur_valid, lse_ex_low, rem_ex_max_hi,
        q_start=cover.q_start, q_end=cover.q_end, lvl_top=lvl_top, b_open=b_open,
        beam_width=beam_width, tau_wake=tau_wake, gate_by_alarm=gate_by_alarm,
        width_escalate_thresh=width_escalate_thresh, head_b_open=head_b_open,
    )


@torch.no_grad()
def select_decode_frontier_step1_batched_v80(
    q_sc: Tensor, state: IncrementalLayerTreeStateV80, q_pos: Tensor, *,
    local_window: int, b_open: int, beam_width: int = 4, tau_wake: float = 0.20,
    gate_by_alarm: bool = False, width_escalate_thresh: float | None = None,
    head_b_open: Tensor | None = None, compute_alarm: bool | None = None,
) -> tuple[Tensor, AdaptiveFrontierV80]:
    """Batched static-shape single-step cover + ``O(log T)`` frontier (ZERO ``for b`` loop, CUDAGraph-safe!)."""
    tri_res = triton_select_frontier_v80(
        q_sc, state, q_pos, q_start=0, q_end=1, local_window=local_window,
        lvl_top=state.num_levels, b_open=b_open, head_b_open=head_b_open, beam_width=beam_width,
        tau_wake=tau_wake, compute_alarm=gate_by_alarm if compute_alarm is None else compute_alarm,
        gate_by_alarm=gate_by_alarm, width_escalate_thresh=width_escalate_thresh,
    )
    if tri_res is not None:
        return tri_res
    b_sz, h_q = int(q_sc.size(0)), int(q_sc.size(1))
    p_sz, s_len = state.page_size, state.sink_len
    q_pos_safe = q_pos.clamp_min(0)
    rem_len = (q_pos_safe - int(local_window) + 1 - s_len).clamp_min(0)
    p_hi_q = torch.minimum(rem_len // p_sz, state.row_leaves_t.unsqueeze(1))

    r_cur = p_hi_q.clone()
    node_cols: list[Tensor] = []
    valid_cols: list[Tensor] = []
    for lvl in range(state.num_levels):
        off_l = state.level_offsets[lvl]
        emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        node_cols.append(torch.where(emit_r, off_l + r_dec, torch.zeros_like(r_cur)))
        valid_cols.append(emit_r)
        r_cur = torch.where(emit_r, r_dec, r_cur) >> 1

    init_nodes = torch.stack(node_cols, dim=-1)  # [B, 1, num_levels]
    init_valid = torch.stack(valid_cols, dim=-1)  # [B, 1, num_levels]
    _, lse_ex_low, rem_ex_max_hi = compute_exact_prefix_bounds_batched_step1_v80(
        q_sc, state.k_buf, q_pos_safe, p_hi_q, state.row_lens_t,
        sink_len=s_len, local_window=local_window, page_size=p_sz,
    )
    cur_nodes = init_nodes.unsqueeze(1).expand(b_sz, h_q, 1, state.num_levels).clone()
    cur_valid = init_valid.unsqueeze(1).expand(b_sz, h_q, 1, state.num_levels).clone()
    fr = _select_frontier_core_v80(
        q_sc, state, slice(None), cur_nodes, cur_valid, lse_ex_low, rem_ex_max_hi,
        q_start=0, q_end=1, lvl_top=state.num_levels, b_open=b_open,
        beam_width=beam_width, tau_wake=tau_wake, gate_by_alarm=gate_by_alarm,
        width_escalate_thresh=width_escalate_thresh, head_b_open=head_b_open,
    )
    return p_hi_q, fr
