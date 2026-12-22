# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""UnifiedHub Global Adaptive Compute Allocators (``UnifiedHub-HL`` & ``UnifiedHub-HLT``).

Pure-PyTorch GPU-native, FakeCUDA-pure allocators (closes F02, F07, F08, F09):
- Exact ``O(K^2)`` lower convex envelope (fixes PAV ``[3,3,3,0] -> [1,1,1]``).
- Exact pure-PyTorch 1D Knapsack DP in ``solve_head_layer_allocation_v80`` when
  ``N * (R + 1) * (S + 1) <= 12_000_000`` (exact global optimum on BOTH convex & non-convex curves!),
  falling back to globally-sorted-segment ``scatter_add_`` greedy on the exact lower convex envelope,
  returning true continuous ``kkt_mu = exp(k_hi)`` AND ``discrete_dual_mu``.
- Exact order-statistic ``calibrate_dual_threshold_v80`` / ``calibrate_dual_threshold_mu_v80`` with
  ``max_per_row`` cap & deterministic ``tie_keep_frac``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.adaptive_compute.adaptive_frontiers import (
    select_dual_threshold_frontier_v80,
    select_per_head_budget_frontier_v80,
)
from chord_v80.adaptive_compute.peel_and_priority import _device_vec_f64
from chord_v80.adaptive_compute.rate_distortion import fit_rate_distortion_laws_v80

__all__ = [
    "GlobalAllocationPlanV80",
    "calibrate_dual_threshold_exact_v80",
    "calibrate_dual_threshold_mu_v80",
    "calibrate_dual_threshold_v80",
    "eval_piecewise_curve_v80",
    "select_dual_threshold_frontier_v80",
    "select_per_head_budget_frontier_v80",
    "solve_head_layer_allocation_v80",
]

_EXACT_DP_WORK_LIMIT: int = 12_000_000


@dataclass
class GlobalAllocationPlanV80:
    """Exact global head-layer budget allocation plan and KKT dual summary."""

    budgets_lh: Tensor          # [L, H_q] int64 exact integer per-(layer, head) budgets
    continuous_b_lh: Tensor     # [L, H_q] float64 continuous KKT power-law allocation
    kkt_mu: Tensor              # scalar float64 true continuous KKT dual multiplier exp(k_hi)
    discrete_dual_mu: Tensor    # scalar float64 discrete lower-convex-envelope marginal cutoff
    total_budget: Tensor        # scalar int64 sum(budgets_lh)
    avg_budget: Tensor          # scalar float64 sum(budgets_lh) / (L * H_q)
    expected_weighted_w: Tensor # scalar float64 sum_{l,h} lambda_{l,h} * W_{l,h}(B_{l,h})
    uniform_weighted_w: Tensor  # scalar float64 sum_{l,h} lambda_{l,h} * W_{l,h}(B_bar)
    gain_ratio: Tensor          # scalar float64 uniform_weighted_w / max(expected_weighted_w, 1e-15)
    exact_dp_used: bool = True  # True iff exact 1D Knapsack DP ran (vs convex-relaxation fallback)


@torch.no_grad()
def eval_piecewise_curve_v80(budgets: Sequence[int], curves: Tensor, b_query: Tensor) -> Tensor:
    """Evaluate piecewise-linear interpolation of ``curves [..., K]`` at ``b_query [...]`` on GPU."""
    dev = curves.device
    b_t = _device_vec_f64(budgets, dev)
    k_n = int(b_t.numel())
    y = curves.to(torch.float64)
    bq = b_query.to(device=dev, dtype=torch.float64).clamp(b_t[0], b_t[-1])
    idx = (bq.unsqueeze(-1) >= b_t[:-1]).to(torch.int64).sum(dim=-1).sub(1).clamp(0, max(0, k_n - 2))
    idx1 = (idx + 1).clamp_max(k_n - 1)
    b0 = b_t[idx]
    b1 = b_t[idx1]
    y0 = torch.gather(y, -1, idx.unsqueeze(-1)).squeeze(-1)
    y1 = torch.gather(y, -1, idx1.unsqueeze(-1)).squeeze(-1)
    t = torch.where((b1 - b0) > 1.0e-12, (bq - b0) / (b1 - b0).clamp_min(1.0e-12), torch.zeros_like(bq))
    interp = (1.0 - t) * y0 + t * y1
    return torch.where(t <= 0.0, y0, torch.where(t >= 1.0, y1, interp))


def _lower_convex_envelope_slopes(b_t: Tensor, f_mat: Tensor) -> Tensor:
    """Exact ``O(K^2)`` lower-convex-envelope marginal gains ``g [N, K-1]`` on GPU (F07 fix)."""
    k_n = int(f_mat.size(1))
    f_mono = f_mat.clone()
    for j in range(1, k_n):
        f_mono[:, j] = torch.minimum(f_mono[:, j - 1], f_mono[:, j])
    f_conv = f_mono.clone()
    for j in range(1, k_n - 1):
        bj = b_t[j]
        best_j = f_conv[:, j]
        for a in range(0, j):
            ba = b_t[a]
            fa = f_mono[:, a]
            for c in range(j + 1, k_n):
                bc = b_t[c]
                chord = ((bc - bj) * fa + (bj - ba) * f_mono[:, c]) / (bc - ba).clamp_min(1.0e-12)
                best_j = torch.minimum(best_j, chord)
        f_conv[:, j] = best_j
    db = (b_t[1:] - b_t[:-1]).clamp_min(1.0)
    return ((f_conv[:, :-1] - f_conv[:, 1:]) / db.unsqueeze(0)).clamp_min(0.0)


def _two_sum_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact Knuth TwoSum error-free transform: ``a + b == s + e`` with ``|e| <= 0.5 ulp(s)``."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _exact_knapsack_dp_alloc(
    b_list: Sequence[int],
    f_mat: Tensor,  # [N, K] float64 UNMODIFIED original weighted curves!
    b_lo_cap: int,
    b_reach_max: int,
    rem_cap: int,
) -> Tensor:
    """Exact 106-bit double-double (Knuth TwoSum) vectorized 1D Knapsack DP on pre-interpolated integer grid (F07)."""
    n_slots, k_n = int(f_mat.size(0)), int(f_mat.size(1))
    dev = f_mat.device
    span = b_reach_max - b_lo_cap
    if rem_cap <= 0 or span <= 0:
        return torch.full((n_slots,), b_lo_cap, device=dev, dtype=torch.int64)

    # Interpolate UNMODIFIED (b_list, f_mat) onto exact reachable integer grid FIRST, preserving 106-bit TwoSum shift!
    s_vals = torch.arange(span + 1, device=dev, dtype=torch.float64) + float(b_lo_cap)
    cost_raw = eval_piecewise_curve_v80(
        b_list, f_mat.unsqueeze(1).expand(n_slots, span + 1, k_n), s_vals.unsqueeze(0).expand(n_slots, span + 1)
    )
    c_hi, c_lo = _two_sum_f64(cost_raw, -cost_raw.amin(dim=-1, keepdim=True))

    c_ar = torch.arange(rem_cap + 1, device=dev, dtype=torch.int64).unsqueeze(1)
    s_ar = torch.arange(span + 1, device=dev, dtype=torch.int64).unsqueeze(0)
    prev_c = (c_ar - s_ar).clamp_min(0)
    valid_cs = s_ar <= c_ar
    inf_t = torch.full((rem_cap + 1, span + 1), float("inf"), device=dev, dtype=torch.float64)
    z_t = torch.zeros_like(inf_t)

    dp_hi = torch.zeros((rem_cap + 1,), device=dev, dtype=torch.float64)
    dp_lo = torch.zeros((rem_cap + 1,), device=dev, dtype=torch.float64)
    choices: list[Tensor] = []
    for i in range(n_slots):
        ah = torch.where(valid_cs, dp_hi[prev_c], z_t)
        al = torch.where(valid_cs, dp_lo[prev_c], z_t)
        sh, sl = _two_sum_f64(ah, c_hi[i].unsqueeze(0))
        rh, rl = _two_sum_f64(sh, (sl + al) + c_lo[i].unsqueeze(0))
        cand_hi = torch.where(valid_cs, rh, inf_t)
        cand_lo = torch.where(valid_cs, rl, inf_t)
        hi_min = cand_hi.amin(dim=-1, keepdim=True)
        best_s = torch.where(cand_hi == hi_min, cand_lo, inf_t).argmin(dim=-1)
        dp_hi = torch.gather(cand_hi, -1, best_s.unsqueeze(-1)).squeeze(-1)
        dp_lo = torch.gather(cand_lo, -1, best_s.unsqueeze(-1)).squeeze(-1)
        choices.append(best_s)

    b_add = torch.zeros((n_slots,), device=dev, dtype=torch.int64)
    fin_min = dp_hi.amin()
    cur_c = torch.where(dp_hi == fin_min, dp_lo, torch.full_like(dp_lo, float("inf"))).argmin().reshape(1)
    for i in range(n_slots - 1, -1, -1):
        s_i = torch.gather(choices[i], 0, cur_c)
        b_add[i : i + 1] = s_i
        cur_c = (cur_c - s_i).clamp_min(0)
    return (b_lo_cap + b_add).clamp(b_lo_cap, b_reach_max)


@torch.no_grad()
def solve_head_layer_allocation_v80(
    w_curves: Tensor,
    lambdas: Tensor,
    budgets: Sequence[int],
    *,
    target_avg_b: float,
    min_b: int | None = None,
    max_b: int | None = None,
) -> GlobalAllocationPlanV80:
    """Solve ``UnifiedHub-HL`` via exact Knapsack DP (or globally-sorted lower-convex-envelope greedy) + KKT."""
    if w_curves.ndim != 3:
        raise ValueError(f"Expected 3D w_curves [L, H, K]; got {tuple(w_curves.shape)}")
    n_l, n_h, k_n = (int(w_curves.size(s)) for s in range(3))
    b_list = [int(b) for b in budgets]
    if k_n != len(b_list) or k_n < 2 or any(b_list[i] >= b_list[i + 1] for i in range(k_n - 1)):
        raise ValueError(f"budgets must be strictly increasing of length K={k_n} >= 2; got {b_list}")
    if lambdas.shape != (n_l, n_h):
        raise ValueError(f"lambdas shape {tuple(lambdas.shape)} != {(n_l, n_h)}")

    dev = w_curves.device
    b_lo_cap = b_list[0] if min_b is None else max(b_list[0], int(min_b))
    b_hi_cap = b_list[-1] if max_b is None else min(b_list[-1], int(max_b))
    if b_lo_cap > b_hi_cap:
        raise ValueError(f"Invalid budget bounds [{b_lo_cap}, {b_hi_cap}]")

    n_slots = n_l * n_h
    total_cap = int(round(float(target_avg_b) * float(n_slots)))
    total_cap = max(n_slots * b_lo_cap, min(n_slots * b_hi_cap, total_cap))
    rem_cap = total_cap - n_slots * b_lo_cap

    lam_flat = lambdas.to(device=dev, dtype=torch.float64).clamp_min(0.0).reshape(n_slots)
    w_flat = w_curves.to(device=dev, dtype=torch.float64).clamp_min(0.0).reshape(n_slots, k_n)
    f_mat = lam_flat.unsqueeze(-1) * w_flat
    b_reach_max = min(b_hi_cap, b_lo_cap + rem_cap)
    # Build exact clamped knot grid on UNMODIFIED (b_list, f_mat) for envelope & fallback (ZERO knot distortion!)
    b_clamped_list = sorted({b_lo_cap, b_reach_max, *(b for b in b_list if b_lo_cap < b < b_reach_max)})
    if len(b_clamped_list) >= 2:
        b_ct = _device_vec_f64(b_clamped_list, dev)
        k_c = len(b_clamped_list)
        f_c_raw = eval_piecewise_curve_v80(
            b_list, f_mat.unsqueeze(1).expand(n_slots, k_c, k_n), b_ct.unsqueeze(0).expand(n_slots, k_c)
        )
        f_c_shift = (f_c_raw - f_c_raw.amin(dim=-1, keepdim=True)).clamp_min(0.0)
        seg_len_int = (b_ct[1:] - b_ct[:-1]).round().to(torch.int64).clamp_min(0)
        gains = _lower_convex_envelope_slopes(b_ct, f_c_shift)
        flat_g = gains.reshape(-1)
        flat_len = seg_len_int.unsqueeze(0).expand(n_slots, k_c - 1).reshape(-1)
        flat_len_eff = torch.where(flat_g > 0.0, flat_len, torch.zeros_like(flat_len))
        flat_g_eff = torch.where(flat_len_eff > 0, flat_g, torch.full_like(flat_g, -1.0))
        order = torch.argsort(flat_g_eff, dim=0, descending=True, stable=True)
        len_ord = flat_len_eff[order]
        cum_len = torch.cumsum(len_ord, dim=0)
        prev_len = cum_len - len_ord
        rem_t = torch.full((), rem_cap, device=dev, dtype=torch.int64)
        take_ord = torch.minimum(len_ord, (rem_t - prev_len).clamp_min(0))
        taken_mask = take_ord > 0
        g_ord = flat_g[order]
        disc_mu = torch.where(
            taken_mask.any(),
            torch.where(taken_mask, g_ord, torch.full_like(g_ord, float("inf"))).amin(),
            torch.zeros((), device=dev, dtype=torch.float64),
        )
    else:
        k_c = 1
        f_c_shift = torch.zeros((n_slots, 1), device=dev, dtype=torch.float64)
        order = torch.zeros((0,), device=dev, dtype=torch.int64)
        take_ord = torch.zeros((0,), device=dev, dtype=torch.int64)
        disc_mu = torch.zeros((), device=dev, dtype=torch.float64)

    span_reach = b_reach_max - b_lo_cap
    use_exact_dp = n_slots * (rem_cap + 1) * (span_reach + 1) <= _EXACT_DP_WORK_LIMIT
    if use_exact_dp:
        b_final = _exact_knapsack_dp_alloc(b_list, f_mat, b_lo_cap, b_reach_max, rem_cap)
    else:
        head_ids = (
            torch.arange(n_slots, device=dev, dtype=torch.int64).unsqueeze(1).expand(n_slots, k_c - 1).reshape(-1)
        )
        b_add = torch.zeros((n_slots,), device=dev, dtype=torch.int64)
        b_add.scatter_add_(0, head_ids[order], take_ord)
        b_gr = (b_lo_cap + b_add).clamp(b_lo_cap, b_reach_max)
        # Never underperform integer uniform OR minimum-budget baseline; compare per-head diffs (zero 2**80 loss!)
        q_u, r_u = divmod(total_cap, max(1, n_slots))
        b_u_int = torch.full((n_slots,), q_u, device=dev, dtype=torch.int64)
        if r_u > 0:
            b_u_int[:r_u] = b_u_int[:r_u] + 1
        b_u_int = b_u_int.clamp(b_lo_cap, b_reach_max)
        b_lo_all = torch.full((n_slots,), b_lo_cap, device=dev, dtype=torch.int64)
        c_gr = eval_piecewise_curve_v80(b_clamped_list, f_c_shift, b_gr.to(torch.float64))
        c_ui = eval_piecewise_curve_v80(b_clamped_list, f_c_shift, b_u_int.to(torch.float64))
        c_lo = eval_piecewise_curve_v80(b_clamped_list, f_c_shift, b_lo_all.to(torch.float64))
        ui_wins = (c_ui - c_gr).sum() < 0.0
        b_best = torch.where(ui_wins, b_u_int, b_gr)
        c_best = torch.where(ui_wins, c_ui, c_gr)
        b_final = torch.where((c_lo - c_best).sum() < 0.0, b_lo_all, b_best)

    laws = fit_rate_distortion_laws_v80(b_list, w_flat)
    c_i = laws["single_c"].clamp_min(1.0e-250)
    a_i = laws["single_alpha"].clamp(0.05, 8.0)
    coeff = (lam_flat * c_i * a_i).clamp_min(1.0e-300)
    inv_exp = 1.0 / (a_i + 1.0)
    log_c = torch.log(coeff)
    # Dynamic data-driven KKT log-mu bracket (never saturates at W=1e20/B or 1e-20/B; F07-B!)
    k_lo = (log_c - (a_i + 1.0) * math.log(float(max(1, b_hi_cap)))).amin() - 4.0
    k_hi = (log_c - (a_i + 1.0) * math.log(float(max(1, b_lo_cap)))).amax() + 4.0
    for _ in range(64):
        k_mid = 0.5 * (k_lo + k_hi)
        b_cont = torch.exp(((log_c - k_mid) * inv_exp).clamp(-60.0, 60.0)).clamp(float(b_lo_cap), float(b_hi_cap))
        too_high = b_cont.sum() > float(total_cap)
        k_lo = torch.where(too_high, k_mid, k_lo)
        k_hi = torch.where(too_high, k_hi, k_mid)
    b_cont_final = torch.exp(((log_c - k_hi) * inv_exp).clamp(-60.0, 60.0)).clamp(float(b_lo_cap), float(b_hi_cap))
    kkt_mu_true = torch.exp(k_hi)

    b_unif = torch.full((n_slots,), float(total_cap) / float(max(1, n_slots)), device=dev, dtype=torch.float64)
    w_alloc = (lam_flat * eval_piecewise_curve_v80(b_list, w_flat, b_final.to(torch.float64))).sum()
    w_unif = (lam_flat * eval_piecewise_curve_v80(b_list, w_flat, b_unif)).sum()
    # Relative-scale floor preserves exact gain_ratio at 1e-20 while staying finite for RFC-8259 JSON (F07!)
    den_w = torch.maximum(w_alloc, w_unif * 1.0e-15).clamp_min(1.0e-300)
    gain_ratio = torch.where(w_unif > 0.0, (w_unif / den_w).clamp_max(1.0e15), torch.ones_like(w_unif))

    return GlobalAllocationPlanV80(
        budgets_lh=b_final.reshape(n_l, n_h),
        continuous_b_lh=b_cont_final.reshape(n_l, n_h),
        kkt_mu=kkt_mu_true,
        discrete_dual_mu=disc_mu,
        total_budget=b_final.sum(),
        avg_budget=b_final.to(torch.float64).mean(),
        expected_weighted_w=w_alloc,
        uniform_weighted_w=w_unif,
        gain_ratio=gain_ratio,
        exact_dp_used=use_exact_dp,
    )


@torch.no_grad()
def calibrate_dual_threshold_exact_v80(
    weighted_cell_scores: Tensor,
    *,
    target_avg_b: float,
    valid_mask: Tensor | None = None,
    max_per_row: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact order-statistic HLT calibration returning ``(mu, tie_keep_frac, tie_num, tie_den)`` on GPU (F08)."""
    raw_sc = weighted_cell_scores.to(torch.float64)
    dev = raw_sc.device
    z_i64 = torch.zeros((), device=dev, dtype=torch.int64)
    o_i64 = torch.ones((), device=dev, dtype=torch.int64)
    f_cnt = max(1, int(raw_sc.size(-1)))
    n_rows = max(1, int(raw_sc.numel()) // f_cnt)
    sc_2d = raw_sc.clamp_min(0.0).reshape(n_rows, f_cnt)
    vm_2d = (
        (raw_sc >= 0.0).reshape(n_rows, f_cnt)
        if valid_mask is None
        else valid_mask.to(device=dev, dtype=torch.bool).reshape(n_rows, f_cnt)
    )
    sc_v = torch.where(vm_2d, sc_2d, torch.full_like(sc_2d, -1.0))

    if max_per_row is not None:
        cap = max(0, int(max_per_row))
        if cap == 0:
            return sc_v.amax().clamp_min(0.0) + 1.0, torch.zeros((), device=dev, dtype=torch.float64), z_i64, o_i64
        if cap < f_cnt:
            sc_v, _ = torch.topk(sc_v, k=cap, dim=-1, largest=True, sorted=False)

    flat = sc_v.reshape(-1)
    m_tot = int(flat.numel())
    k_tot = int(round(max(0.0, float(target_avg_b)) * float(n_rows)))
    s_desc, _ = torch.sort(flat, dim=0, descending=True)

    if k_tot <= 0 or m_tot == 0:
        mu_hi = (s_desc[0].clamp_min(0.0) + 1.0) if m_tot > 0 else torch.ones((), device=dev, dtype=torch.float64)
        return mu_hi, torch.zeros((), device=dev, dtype=torch.float64), z_i64, o_i64

    k_clamped = min(k_tot, m_tot)
    v_k = s_desc[k_clamped - 1]
    v_next = s_desc[k_clamped] if k_clamped < m_tot else torch.full((), -1.0, device=dev, dtype=torch.float64)

    no_tie = (v_k >= 0.0) & (v_k > v_next)
    mid_gap = torch.where(v_next >= 0.0, 0.5 * (v_k + v_next), 0.5 * v_k)
    mu_out = torch.where(no_tie, mid_gap, v_k.clamp_min(0.0))

    valid_flat = flat >= 0.0
    n_gt = (valid_flat & (flat > mu_out)).to(torch.int64).sum()
    n_eq = (valid_flat & (flat == mu_out)).to(torch.int64).sum()
    rem_eq = (torch.full((), k_tot, device=dev, dtype=torch.int64) - n_gt).clamp_min(0)
    tie_num = torch.where(n_eq > 0, torch.minimum(rem_eq, n_eq), z_i64)
    tie_den = torch.where(n_eq > 0, n_eq, o_i64)
    tie_frac = torch.where(
        n_eq > 0,
        (tie_num.to(torch.float64) / tie_den.to(torch.float64)).clamp(0.0, 1.0),
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    return mu_out, tie_frac, tie_num, tie_den


@torch.no_grad()
def calibrate_dual_threshold_v80(
    weighted_cell_scores: Tensor,
    *,
    target_avg_b: float,
    valid_mask: Tensor | None = None,
    max_per_row: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact order-statistic HLT calibration returning ``(mu_threshold, tie_keep_frac)`` on GPU (F08)."""
    mu_out, tie_frac, _, _ = calibrate_dual_threshold_exact_v80(
        weighted_cell_scores, target_avg_b=target_avg_b, valid_mask=valid_mask, max_per_row=max_per_row
    )
    return mu_out, tie_frac


@torch.no_grad()
def calibrate_dual_threshold_mu_v80(
    weighted_cell_scores: Tensor,
    *,
    target_avg_b: float,
    valid_mask: Tensor | None = None,
    max_per_row: int | None = None,
) -> Tensor:
    """Calibrate global ``UnifiedHub-HLT`` dual threshold ``mu >= 0`` via exact order statistics (F08)."""
    mu_out, _ = calibrate_dual_threshold_v80(
        weighted_cell_scores, target_avg_b=target_avg_b, valid_mask=valid_mask, max_per_row=max_per_row
    )
    return mu_out
