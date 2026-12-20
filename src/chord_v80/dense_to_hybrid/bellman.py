# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Joint Layer/KV-Group Bellman DP with outward-rounded optimality certificate (§2.7–§2.8)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_float_strict,
    _validate_int_strict,
)


@dataclass
class BellmanCertificateV80:
    """Primal path + dual potential Bellman optimality witness (§2.8, Lean ``bellman``, ``#666`` pure)."""

    feasible: Tensor              # [] bool
    selected_actions: Tensor      # [N_stages] int64
    selected_bins: Tensor         # [N_stages + 1] int64
    selected_scalar_cost: Tensor  # [] FP64
    selected_kl: Tensor           # [] FP64
    selected_retrieval: Tensor    # [] FP64
    selected_bytes: Tensor        # [] int64
    dual_potential_p: Tensor      # [] FP64
    eps_slack: Tensor             # [] FP64
    delta_slack: Tensor           # [] FP64
    certified_gap: Tensor         # [] FP64
    discretization_exact: bool
    unit_bytes: int
    max_bin_rounding_bytes: int
    budget_bins: int


def compute_exact_gcd_byte_bins_v80(
    stage_bytes: Sequence[Sequence[int]],
    max_bytes: int,
    *,
    max_dp_bins: int = 32768,
) -> tuple[list[list[int]], int, int, bool, int]:
    """Compute exact baseline-reduced GCD integer byte bins (or outward-rounded conservative bins, §2.7)."""
    mb = _validate_int_strict(max_bytes, "max_bytes", min_val=0)
    cap_bins = _validate_int_strict(max_dp_bins, "max_dp_bins", min_val=1)
    if not stage_bytes or not stage_bytes[0]:
        raise ValueError("stage_bytes must be a nonempty 2D integer table")
    n_act = len(stage_bytes[0])
    clean: list[list[int]] = []
    min_sum = 0
    deltas: list[list[int]] = []
    for row in stage_bytes:
        if len(row) != n_act:
            raise ValueError("stage_bytes rows must have equal action count")
        c_row = [_validate_int_strict(b, "action_bytes", min_val=0) for b in row]
        clean.append(c_row)
        r_min = min(c_row)
        min_sum += r_min
        deltas.append([b - r_min for b in c_row])

    rem_mb = mb - min_sum
    if rem_mb < 0:
        return [[1 for _ in range(n_act)] for _ in clean], 0, 1, True, 0

    all_deltas: list[int] = [rem_mb]
    for d_row in deltas:
        for d in d_row:
            if d > 0:
                all_deltas.append(d)

    g = 0
    for v in all_deltas:
        g = math.gcd(g, v)
    unit = max(1, g)
    budget_bins = rem_mb // unit
    if budget_bins <= cap_bins:
        bins = [[d // unit for d in d_row] for d_row in deltas]
        return bins, budget_bins, unit, True, 0

    step = max(1, (rem_mb + cap_bins - 1) // cap_bins)
    budget_bins = rem_mb // step
    bins = [[(d + step - 1) // step for d in d_row] for d_row in deltas]
    return bins, budget_bins, step, False, step - 1


def gpu_joint_bellman_dp_certified_v80(
    stage_kl: Tensor,
    stage_ret: Tensor,
    stage_bytes: Tensor,
    stage_byte_bins: Tensor,
    stage_valid: Tensor,
    budget_bins: int,
    *,
    price_kl: float = 1.0,
    price_ret: float = 4.0,
    price_bytes: float = 1e-9,
    unit_bytes: int = 1,
    discretization_exact: bool = True,
    max_bin_rounding_bytes: int = 0,
    exact_budget_bin: bool = False,
) -> BellmanCertificateV80:
    """Pure-GPU static-shape joint layer/group Bellman DP with exact primal/dual certificate (§2.7–§2.8)."""
    if (
        stage_kl.ndim != 2
        or stage_ret.ndim != 2
        or stage_bytes.ndim != 2
        or stage_byte_bins.ndim != 2
        or stage_valid.ndim != 2
    ):
        raise ValueError("All Bellman stage inputs must be 2D [N_stages, A]")
    n_stages, n_act = int(stage_kl.size(0)), int(stage_kl.size(1))
    if (
        tuple(stage_ret.shape) != (n_stages, n_act)
        or tuple(stage_bytes.shape) != (n_stages, n_act)
        or tuple(stage_byte_bins.shape) != (n_stages, n_act)
        or tuple(stage_valid.shape) != (n_stages, n_act)
    ):
        raise ValueError("Shape mismatch among Bellman DP stage tensors")
    if n_stages == 0 or n_act == 0:
        raise ValueError("Bellman DP requires N_stages >= 1 and A >= 1")
    b_max = _validate_int_strict(budget_bins, "budget_bins", min_val=0)
    pk = _validate_float_strict(price_kl, "price_kl", min_val=1e-15)
    pr = _validate_float_strict(price_ret, "price_ret", min_val=1e-15)
    pb = _validate_float_strict(price_bytes, "price_bytes", min_val=1e-18)
    b_cap = b_max + 1
    dev = stage_kl.device
    eps_f64 = float(torch.finfo(torch.float64).eps)

    with _no_autocast_ctx(dev):
        kl_w = stage_kl.to(dtype=torch.float64)
        ret_w = stage_ret.to(dtype=torch.float64)
        byt_i = stage_bytes.to(dtype=torch.int64)
        bin_i = stage_byte_bins.to(dtype=torch.int64)
        val_b = (
            stage_valid.to(dtype=torch.bool)
            & torch.isfinite(kl_w)
            & torch.isfinite(ret_w)
            & (bin_i >= 0)
            & (byt_i >= 0)
        )

        byt_f = byt_i.to(dtype=torch.float64)
        edge_cost = pk * kl_w + pr * ret_w + pb * byt_f
        edge_scalar_err = 4.0 * eps_f64 * (abs(pk) * kl_w.abs() + abs(pr) * ret_w.abs() + abs(pb) * byt_f.abs())
        pos_inf = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        edge_cost_safe = torch.where(val_b & torch.isfinite(edge_cost), edge_cost, pos_inf)
        edge_scalar_err_safe = torch.where(
            val_b & torch.isfinite(edge_cost), edge_scalar_err, torch.zeros_like(edge_scalar_err)
        )
        val_b = val_b & torch.isfinite(edge_cost_safe)

        dp_val = torch.full((n_stages + 1, b_cap), float("inf"), device=dev, dtype=torch.float64)
        dp_ok = torch.zeros((n_stages + 1, b_cap), device=dev, dtype=torch.bool)
        dp_val[0, 0] = 0.0
        dp_ok[0, 0] = True

        back_act = torch.zeros((n_stages, b_cap), device=dev, dtype=torch.int64)
        back_src = torch.zeros((n_stages, b_cap), device=dev, dtype=torch.int64)
        b_ar = torch.arange(b_cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(n_act, b_cap)
        a_ar = torch.arange(n_act, device=dev, dtype=torch.int64).unsqueeze(1).expand(n_act, b_cap)
        inf_grid = torch.full((n_act, b_cap), float("inf"), device=dev, dtype=torch.float64)
        big_a = torch.full((n_act, b_cap), n_act, device=dev, dtype=torch.int64)

        for i in range(n_stages):
            cost_i = bin_i[i].unsqueeze(1)
            src_b = b_ar - cost_i
            in_rng = (src_b >= 0) & (src_b < b_cap) & val_b[i].unsqueeze(1)
            src_safe = src_b.clamp(min=0, max=b_cap - 1)
            prev_v = dp_val[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            prev_ok = dp_ok[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            e_ok = in_rng & prev_ok
            prop = torch.where(e_ok, prev_v + edge_cost_safe[i].unsqueeze(1), inf_grid)

            best_v = prop.amin(dim=0)
            has_any = e_ok.any(dim=0)
            is_min = e_ok & (prop == best_v.unsqueeze(0))
            best_a = torch.where(is_min, a_ar, big_a).amin(dim=0).clamp(max=n_act - 1)
            best_s = (torch.arange(b_cap, device=dev, dtype=torch.int64) - bin_i[i].gather(0, best_a)).clamp(
                min=0, max=b_cap - 1
            )

            dp_val[i + 1] = torch.where(has_any, best_v, torch.full_like(best_v, float("inf")))
            dp_ok[i + 1] = has_any
            back_act[i] = best_a
            back_src[i] = best_s

        b_idx_ar = torch.arange(b_cap, device=dev, dtype=torch.int64)
        term_mask = (b_idx_ar == b_max) if exact_budget_bin else torch.ones((b_cap,), device=dev, dtype=torch.bool)
        term_ok = dp_ok[n_stages] & term_mask
        feasible = term_ok.any()
        term_vals = torch.where(
            term_ok, dp_val[n_stages], torch.full((b_cap,), float("inf"), device=dev, dtype=torch.float64)
        )
        p_opt = term_vals.amin()
        is_t_min = term_ok & (term_vals == p_opt)
        end_bin = torch.where(is_t_min, b_idx_ar, torch.full_like(b_idx_ar, b_cap)).amin().clamp(max=b_cap - 1)

        sel_acts = torch.zeros((n_stages,), device=dev, dtype=torch.int64)
        sel_bins = torch.zeros((n_stages + 1,), device=dev, dtype=torch.int64)
        cur_b = end_bin
        sel_bins[n_stages] = cur_b
        for i in range(n_stages - 1, -1, -1):
            a_i = back_act[i].gather(0, cur_b.unsqueeze(0)).squeeze(0)
            s_i = back_src[i].gather(0, cur_b.unsqueeze(0)).squeeze(0)
            sel_acts[i] = a_i
            sel_bins[i] = s_i
            cur_b = s_i

        stage_ar = torch.arange(n_stages, device=dev, dtype=torch.int64)
        sel_kl = kl_w[stage_ar, sel_acts].sum()
        sel_ret = ret_w[stage_ar, sel_acts].sum()
        sel_byt = byt_i[stage_ar, sel_acts].sum()
        sel_cost = edge_cost_safe[stage_ar, sel_acts].sum()

        eps_max = torch.zeros((), device=dev, dtype=torch.float64)
        zero_f = torch.zeros((), device=dev, dtype=torch.float64)
        for i in range(n_stages):
            cost_i = bin_i[i].unsqueeze(1)
            src_b = b_ar - cost_i
            in_rng = (src_b >= 0) & (src_b < b_cap) & val_b[i].unsqueeze(1)
            src_safe = src_b.clamp(min=0, max=b_cap - 1)
            v_src = dp_val[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            src_ok = dp_ok[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            if i + 1 < n_stages:
                v_dst = dp_val[i + 1].unsqueeze(0).expand(n_act, b_cap)
                dst_ok = dp_ok[i + 1].unsqueeze(0).expand(n_act, b_cap)
            else:
                v_dst = p_opt.view(1, 1).expand(n_act, b_cap)
                dst_ok = term_ok.unsqueeze(0).expand(n_act, b_cap)
            e_ok = in_rng & src_ok & dst_ok & feasible
            v_src_s = torch.where(e_ok, v_src, torch.zeros_like(v_src))
            v_dst_s = torch.where(e_ok, v_dst, torch.zeros_like(v_src))
            c_s = torch.where(e_ok, edge_cost_safe[i].unsqueeze(1), torch.zeros_like(v_src))
            sc_err_s = torch.where(e_ok, edge_scalar_err_safe[i].unsqueeze(1), torch.zeros_like(v_src))
            mag = v_dst_s.abs() + v_src_s.abs() + c_s.abs()
            viol = torch.where(
                e_ok,
                ((v_dst_s - v_src_s) - c_s + 4.0 * eps_f64 * mag + sc_err_s).clamp_min(0.0),
                torch.zeros_like(v_src),
            )
            eps_max = torch.maximum(eps_max, viol.amax())

        delta_max = torch.zeros((), device=dev, dtype=torch.float64)
        for i in range(n_stages):
            s_i = sel_bins[i].unsqueeze(0)
            d_i = sel_bins[i + 1].unsqueeze(0)
            v_s = dp_val[i].gather(0, s_i).squeeze(0)
            v_d = dp_val[i + 1].gather(0, d_i).squeeze(0) if i + 1 < n_stages else p_opt
            c_i = edge_cost_safe[i].gather(0, sel_acts[i].unsqueeze(0)).squeeze(0)
            sc_err_i = edge_scalar_err_safe[i].gather(0, sel_acts[i].unsqueeze(0)).squeeze(0)
            ok_i = feasible & torch.isfinite(v_s) & torch.isfinite(v_d) & torch.isfinite(c_i)
            v_s_s = torch.where(ok_i, v_s, zero_f)
            v_d_s = torch.where(ok_i, v_d, zero_f)
            c_i_s = torch.where(ok_i, c_i, zero_f)
            mag_i = v_d_s.abs() + v_s_s.abs() + c_i_s.abs()
            d_viol = torch.where(
                ok_i, (c_i_s - (v_d_s - v_s_s) + 4.0 * eps_f64 * mag_i + sc_err_i).clamp_min(0.0), zero_f
            )
            delta_max = torch.maximum(delta_max, d_viol)

        inf_s = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        cert_gap = torch.where(feasible, float(n_stages) * (eps_max + delta_max), inf_s)
        return BellmanCertificateV80(
            feasible=feasible,
            selected_actions=sel_acts,
            selected_bins=sel_bins,
            selected_scalar_cost=torch.where(feasible, sel_cost, inf_s),
            selected_kl=torch.where(feasible, sel_kl, inf_s),
            selected_retrieval=torch.where(feasible, sel_ret, inf_s),
            selected_bytes=torch.where(feasible, sel_byt, torch.zeros((), device=dev, dtype=torch.int64)),
            dual_potential_p=torch.where(feasible, p_opt, inf_s),
            eps_slack=torch.where(feasible, eps_max, inf_s),
            delta_slack=torch.where(feasible, delta_max, inf_s),
            certified_gap=cert_gap,
            discretization_exact=discretization_exact,
            unit_bytes=unit_bytes,
            max_bin_rounding_bytes=max_bin_rounding_bytes,
            budget_bins=b_max,
        )


def gpu_pairwise_interaction_bellman_dp_v80(
    stage_cost: Tensor,
    stage_bins: Tensor,
    stage_valid: Tensor,
    budget_bins: int,
    risk_site_indices: Sequence[int],
    interaction_matrix: Tensor,
    *,
    exact_budget_bin: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact pure-GPU ``2^w`` (``w <= 8``) pairwise-interaction-aware Bellman DP (§2.7, ``#666`` pure)."""
    if stage_cost.ndim != 2 or int(stage_cost.size(1)) != 2:
        raise ValueError("stage_cost must have shape [N_stages, 2]")
    n_stages = int(stage_cost.size(0))
    b_max = _validate_int_strict(budget_bins, "budget_bins", min_val=0)
    b_cap = b_max + 1
    w = len(risk_site_indices)
    if w > 8:
        raise ValueError(f"Exact pairwise interaction DP supports w <= 8 risk sites (got {w})")
    risk_list = [
        _validate_int_strict(idx, "risk_site_index", min_val=0, max_val=n_stages - 1) for idx in risk_site_indices
    ]
    if len(set(risk_list)) != w:
        raise ValueError("risk_site_indices must contain distinct stage indices")
    if tuple(interaction_matrix.shape) != (w, w):
        raise ValueError(f"Expected interaction_matrix ({w}, {w}), got {tuple(interaction_matrix.shape)}")

    stage_to_bit = {st: bit for bit, st in enumerate(risk_list)}
    n_masks = 1 << w
    dev = stage_cost.device

    with _no_autocast_ctx(dev):
        cost_w = stage_cost.to(dtype=torch.float64)
        bin_i = stage_bins.to(dtype=torch.int64)
        no_neg_bins = (bin_i >= 0).all()
        val_b = stage_valid.to(dtype=torch.bool) & torch.isfinite(cost_w) & (bin_i >= 0)
        cost_safe = torch.where(val_b, cost_w, torch.zeros_like(cost_w))
        i_raw = interaction_matrix.to(dtype=torch.float64)
        i_fin = torch.isfinite(i_raw).all()
        i_sym = 0.5 * (i_raw + i_raw.t())
        i_sym = torch.where(torch.isfinite(i_sym), i_sym, torch.zeros_like(i_sym))
        if w > 0:
            i_sym = torch.where(torch.eye(w, device=dev, dtype=torch.bool), torch.zeros_like(i_sym), i_sym)

        m_ar = torch.arange(n_masks, device=dev, dtype=torch.int64)
        bit_ar = torch.arange(w, device=dev, dtype=torch.int64)
        bit_mat = (
            ((m_ar.unsqueeze(1) >> bit_ar.unsqueeze(0)) & 1).to(dtype=torch.float64)
            if w > 0
            else torch.zeros((1, 0), device=dev, dtype=torch.float64)
        )

        dp_val = torch.full((n_stages + 1, n_masks, b_cap), float("inf"), device=dev, dtype=torch.float64)
        dp_ok = torch.zeros((n_stages + 1, n_masks, b_cap), device=dev, dtype=torch.bool)
        dp_val[0, 0, 0] = 0.0
        dp_ok[0, 0, 0] = True

        back_act = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)
        back_pmask = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)
        back_pbin = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)

        b_ar = torch.arange(b_cap, device=dev, dtype=torch.int64)
        inf_mb = torch.full((n_masks, b_cap), float("inf"), device=dev, dtype=torch.float64)

        for i in range(n_stages):
            bit = stage_to_bit.get(i, -1)
            b0_cost = bin_i[i, 0]
            b1_cost = bin_i[i, 1]
            c0_cost = cost_safe[i, 0]
            c1_cost = cost_safe[i, 1]
            v0_ok = val_b[i, 0]
            v1_ok = val_b[i, 1]

            src_b0 = b_ar - b0_cost
            in_b0 = (src_b0 >= 0) & (src_b0 < b_cap) & v0_ok
            s0_safe = src_b0.clamp(min=0, max=b_cap - 1)

            src_b1 = b_ar - b1_cost
            in_b1 = (src_b1 >= 0) & (src_b1 < b_cap) & v1_ok
            s1_safe = src_b1.clamp(min=0, max=b_cap - 1)

            if bit < 0:
                prev0_v = dp_val[i].index_select(1, s0_safe)
                prev0_ok = dp_ok[i].index_select(1, s0_safe) & in_b0.unsqueeze(0)
                cand0 = torch.where(prev0_ok, prev0_v + c0_cost, inf_mb)

                prev1_v = dp_val[i].index_select(1, s1_safe)
                prev1_ok = dp_ok[i].index_select(1, s1_safe) & in_b1.unsqueeze(0)
                cand1 = torch.where(prev1_ok, prev1_v + c1_cost, inf_mb)

                pmask0 = m_ar.unsqueeze(1).expand(n_masks, b_cap)
                pmask1 = pmask0
            else:
                bit_flag = 1 << bit
                has_bit = (m_ar & bit_flag) != 0
                prev_m_unset = m_ar & (~bit_flag)
                inter_row = i_sym[bit]
                inter_delta = (bit_mat[prev_m_unset] * inter_row.unsqueeze(0)).sum(dim=-1)
                prev0_v = dp_val[i].index_select(0, prev_m_unset).index_select(1, s0_safe)
                prev0_ok = (
                    dp_ok[i].index_select(0, prev_m_unset).index_select(1, s0_safe)
                    & has_bit.unsqueeze(1)
                    & in_b0.unsqueeze(0)
                )
                cand0 = torch.where(prev0_ok, prev0_v + c0_cost + inter_delta.unsqueeze(1), inf_mb)
                pmask0 = prev_m_unset.unsqueeze(1).expand(n_masks, b_cap)

                prev1_v = dp_val[i].index_select(1, s1_safe)
                prev1_ok = dp_ok[i].index_select(1, s1_safe) & (~has_bit).unsqueeze(1) & in_b1.unsqueeze(0)
                cand1 = torch.where(prev1_ok, prev1_v + c1_cost, inf_mb)
                pmask1 = m_ar.unsqueeze(1).expand(n_masks, b_cap)

            choose0 = prev0_ok & ((~prev1_ok) | (cand0 <= cand1))
            any_ok = prev0_ok | prev1_ok
            dp_val[i + 1] = torch.where(any_ok, torch.where(choose0, cand0, cand1), inf_mb)
            dp_ok[i + 1] = any_ok
            back_act[i] = torch.where(choose0, torch.zeros_like(pmask0), torch.ones_like(pmask0))
            back_pmask[i] = torch.where(choose0, pmask0, pmask1)
            back_pbin[i] = torch.where(
                choose0, s0_safe.unsqueeze(0).expand(n_masks, b_cap), s1_safe.unsqueeze(0).expand(n_masks, b_cap)
            )

        term_bmask = (b_ar == b_max) if exact_budget_bin else torch.ones((b_cap,), device=dev, dtype=torch.bool)
        term_ok = dp_ok[n_stages] & term_bmask.unsqueeze(0)
        flat_ok = term_ok.reshape(-1)
        flat_v = torch.where(
            flat_ok,
            dp_val[n_stages].reshape(-1),
            torch.full((n_masks * b_cap,), float("inf"), device=dev, dtype=torch.float64),
        )
        opt_cost = flat_v.amin()
        feasible = term_ok.any() & no_neg_bins & i_fin & torch.isfinite(opt_cost)
        flat_ar = torch.arange(n_masks * b_cap, device=dev, dtype=torch.int64)
        best_flat = (
            torch.where(flat_ok & (flat_v == opt_cost), flat_ar, torch.full_like(flat_ar, n_masks * b_cap))
            .amin()
            .clamp(max=n_masks * b_cap - 1)
        )
        cur_m = best_flat // b_cap
        cur_b = best_flat % b_cap

        sel_acts = torch.zeros((n_stages,), device=dev, dtype=torch.int64)
        for i in range(n_stages - 1, -1, -1):
            idx = (cur_m * b_cap + cur_b).unsqueeze(0)
            a_i = back_act[i].reshape(-1).gather(0, idx).squeeze(0)
            pm_i = back_pmask[i].reshape(-1).gather(0, idx).squeeze(0)
            pb_i = back_pbin[i].reshape(-1).gather(0, idx).squeeze(0)
            sel_acts[i] = a_i
            cur_m = pm_i
            cur_b = pb_i

        return (
            feasible,
            sel_acts,
            torch.where(feasible, opt_cost, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
        )
