# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Iteration-2 pure-GPU wired pairwise DP (`DHI07`) and heterogeneous affine window DP (`DHI01`–`DHI02`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.bellman import (
    BellmanCertificateV80,
    gpu_joint_bellman_dp_certified_v80,
    gpu_pairwise_interaction_bellman_dp_v80,
)
from chord_v80.dense_to_hybrid.iter2_ledgers import (
    Iter2TrackSpecV80,
    design_d_group_bytes_iter2_v80,
    iter2_track_exact_bytes_v80,
)
from chord_v80.dense_to_hybrid.ledgers import (
    QWEN25_0P5B_HEAD_DIM,
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    adaptive_bounded_group_bytes_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_bool_strict,
    _validate_int_strict,
)


def solve_wired_pairwise_retained_selection_gpu_v80(
    single_group_kl: Tensor,
    single_group_ret: Tensor,
    risk_site_indices: Sequence[int],
    interaction_matrix: Tensor,
    *,
    n_retained_groups: int,
    price_kl: float = 1.0,
    price_ret: float = 4.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """100% pure-GPU wired pairwise-interaction DP retained-group selector (``DHI07``, ``B01`` fail-closed).

    Rejects nonfinite inputs upfront (``feasible=False``, ``inf`` costs) and verifies
    ``quadratic_cost_pairwise <= quadratic_cost_linear`` directly on device with ZERO host syncs.
    """
    if (
        single_group_kl.ndim != 2
        or single_group_ret.ndim != 2
        or tuple(single_group_kl.shape) != tuple(single_group_ret.shape)
    ):
        raise ValueError("single_group_kl and single_group_ret must be matching 2D [L, G] tensors")
    n_layers, n_kv = int(single_group_kl.size(0)), int(single_group_kl.size(1))
    n_sites = n_layers * n_kv
    n_ret = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0, max_val=n_sites)
    dev = single_group_kl.device
    w = len(risk_site_indices)
    risk_list = [
        _validate_int_strict(idx, "risk_site_index", min_val=0, max_val=n_sites - 1) for idx in risk_site_indices
    ]

    with _no_autocast_ctx(dev):
        kl_f = single_group_kl.reshape(n_sites).to(dtype=torch.float64)
        ret_f = single_group_ret.reshape(n_sites).to(dtype=torch.float64)
        i_mat_f = interaction_matrix.to(device=dev, dtype=torch.float64)
        all_inputs_fin = torch.isfinite(kl_f).all() & torch.isfinite(ret_f).all() & torch.isfinite(i_mat_f).all()

        c_vec = float(price_kl) * kl_f + float(price_ret) * ret_f
        all_inputs_fin = all_inputs_fin & torch.isfinite(c_vec).all()
        c_safe = torch.where(torch.isfinite(c_vec), c_vec, torch.zeros_like(c_vec))
        zeros_s = torch.zeros((n_sites,), device=dev, dtype=torch.float64)
        cost_2 = torch.stack((c_safe, zeros_s), dim=1)
        bins_2 = torch.stack(
            (
                torch.zeros((n_sites,), device=dev, dtype=torch.int64),
                torch.ones((n_sites,), device=dev, dtype=torch.int64),
            ),
            dim=1,
        )
        valid_2 = torch.ones((n_sites, 2), device=dev, dtype=torch.bool)
        i_safe = torch.where(torch.isfinite(i_mat_f), i_mat_f, torch.zeros_like(i_mat_f))

        feas_pi, acts_pi, opt_pi = gpu_pairwise_interaction_bellman_dp_v80(
            cost_2, bins_2, valid_2, n_ret, risk_list, i_safe, exact_budget_bin=True
        )
        zero_i = torch.zeros((w, w), device=dev, dtype=torch.float64)
        feas_lin, acts_lin, _ = gpu_pairwise_interaction_bellman_dp_v80(
            cost_2, bins_2, valid_2, n_ret, risk_list, zero_i, exact_budget_bin=True
        )

        conv_lin = (acts_lin == 0).to(dtype=torch.float64)
        lin_quad = (c_safe * conv_lin).sum()
        if w > 0:
            i_sym = 0.5 * (i_safe + i_safe.t())
            i_sym = torch.where(torch.eye(w, device=dev, dtype=torch.bool), torch.zeros_like(i_sym), i_sym)
            risk_conv = torch.stack([conv_lin[idx] for idx in risk_list], dim=0)
            lin_quad = lin_quad + 0.5 * (risk_conv.unsqueeze(1) * i_sym * risk_conv.unsqueeze(0)).sum()

        final_feas = feas_pi & feas_lin & all_inputs_fin & torch.isfinite(opt_pi) & torch.isfinite(lin_quad)
        inf_s = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        n_swaps = torch.where(
            final_feas,
            ((acts_pi != acts_lin).to(dtype=torch.int64).sum()) // 2,
            torch.zeros((), device=dev, dtype=torch.int64),
        )
        ret_mask = torch.where(final_feas, acts_pi == 1, torch.zeros((n_sites,), device=dev, dtype=torch.bool))
        return (
            final_feas,
            ret_mask.view(n_layers, n_kv),
            torch.where(final_feas, opt_pi, inf_s),
            torch.where(final_feas, lin_quad, inf_s),
            n_swaps,
        )


def solve_heterogeneous_window_dp_gpu_v80(
    conv_window_kl: Tensor,
    conv_window_ret: Tensor,
    candidate_windows: Sequence[int],
    window_sum_budget: int,
    *,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    include_trace_cumulant: bool = True,
    exact_window_sum: bool = True,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
) -> tuple[BellmanCertificateV80, Tensor, Tensor]:
    """100% pure-GPU affine-conserving heterogeneous window Bellman DP (``DHI01``–``DHI02``, ZERO host syncs)."""
    if conv_window_kl.ndim != 2 or conv_window_ret.ndim != 2:
        raise ValueError("conv_window_kl and conv_window_ret must be 2D [N_conv, K_w] tensors")
    if tuple(conv_window_kl.shape) != tuple(conv_window_ret.shape):
        raise ValueError("Shape mismatch between conv_window_kl and conv_window_ret")
    n_conv, n_win = int(conv_window_kl.size(0)), int(conv_window_kl.size(1))
    if n_conv == 0 or n_win == 0:
        raise ValueError("Heterogeneous window DP requires N_conv >= 1 and K_w >= 1")
    cand_w = [_validate_int_strict(w, "candidate_window", min_val=0) for w in candidate_windows]
    if len(cand_w) != n_win:
        raise ValueError(f"candidate_windows len ({len(cand_w)}) != K_w ({n_win})")
    if any(cand_w[i + 1] <= cand_w[i] for i in range(n_win - 1)):
        raise ValueError(f"candidate_windows must be strictly increasing, got {cand_w}")

    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    w_budget = _validate_int_strict(window_sum_budget, "window_sum_budget", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    inc_tau = _validate_bool_strict(include_trace_cumulant, "include_trace_cumulant")
    exact_sum = _validate_bool_strict(exact_window_sum, "exact_window_sum")
    dev = conv_window_kl.device

    w_min = cand_w[0]
    rem_w = w_budget - n_conv * w_min
    deltas = [w - w_min for w in cand_w]
    per_w_bytes = [
        design_d_group_bytes_iter2_v80(w, sink_tokens=s_tok, head_dim=d, include_trace_cumulant=inc_tau)
        for w in cand_w
    ]
    per_tok_bytes = 2 * d * 2

    if rem_w < 0:
        bin_vals = [1 for _ in cand_w]
        budget_bins = 0
        g_step = 1
    else:
        g_step = rem_w
        for dw in deltas:
            if dw > 0:
                g_step = math.gcd(g_step, dw)
        g_step = max(1, g_step)
        bin_vals = [dw // g_step for dw in deltas]
        budget_bins = rem_w // g_step

    with _no_autocast_ctx(dev):
        kl_w = conv_window_kl.to(dtype=torch.float64)
        ret_w = conv_window_ret.to(dtype=torch.float64)
        all_fin = torch.isfinite(kl_w).all() & torch.isfinite(ret_w).all()
        w_row = torch.zeros((n_win,), device=dev, dtype=torch.int64)
        byt_row = torch.zeros((n_win,), device=dev, dtype=torch.int64)
        bin_row = torch.zeros((n_win,), device=dev, dtype=torch.int64)
        for k_idx in range(n_win):
            w_row[k_idx] = cand_w[k_idx]
            byt_row[k_idx] = per_w_bytes[k_idx]
            bin_row[k_idx] = bin_vals[k_idx]
        byt_mat = byt_row.unsqueeze(0).expand(n_conv, n_win).contiguous()
        bin_mat = bin_row.unsqueeze(0).expand(n_conv, n_win).contiguous()
        val_mat = torch.ones((n_conv, n_win), device=dev, dtype=torch.bool) & all_fin

        cert = gpu_joint_bellman_dp_certified_v80(
            kl_w,
            ret_w,
            byt_mat,
            bin_mat,
            val_mat,
            budget_bins,
            price_kl=r_cfg.price_kl,
            price_ret=r_cfg.price_retrieval,
            price_bytes=r_cfg.price_bytes,
            unit_bytes=g_step * per_tok_bytes,
            discretization_exact=True,
            max_bin_rounding_bytes=0,
            exact_budget_bin=exact_sum,
        )
        sel_w = w_row.gather(0, cert.selected_actions)
        tot_w = sel_w.sum()
        return cert, sel_w, tot_w


def plan_iter2_track_gpu_v80(
    window_kl_table: Tensor,
    window_ret_table: Tensor,
    candidate_windows: Sequence[int],
    track: Iter2TrackSpecV80,
    *,
    risk_site_indices: Sequence[int] = (),
    interaction_matrix: Tensor | None = None,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_window_sum: bool = True,
) -> dict[str, Tensor]:
    """100% pure-device Iteration-2 track planner (``B01``/``B02``/``B03``/``B12``, ZERO host syncs/``lift_fresh``).

    Combines wired pairwise DP (``DHI07``), pure-device ``AB(1024)``/``AB(512)`` capacity assignment,
    and a static-shape ``(K_w + 1)``-action Bellman DP over all ``N_sites`` stages (action ``K_w`` = retained).
    """
    if window_kl_table.ndim != 3 or window_ret_table.ndim != 3:
        raise ValueError("window_kl_table and window_ret_table must be 3D [L, G, K_w] tensors")
    if tuple(window_kl_table.shape) != tuple(window_ret_table.shape):
        raise ValueError("Shape mismatch between window_kl_table and window_ret_table")
    n_layers, n_kv, n_win = (
        int(window_kl_table.size(0)),
        int(window_kl_table.size(1)),
        int(window_kl_table.size(2)),
    )
    n_sites = n_layers * n_kv
    cand_w = tuple(_validate_int_strict(w, "candidate_window", min_val=0) for w in candidate_windows)
    if len(cand_w) != n_win:
        raise ValueError(f"candidate_windows len ({len(cand_w)}) != K_w ({n_win})")
    if any(cand_w[i + 1] <= cand_w[i] for i in range(n_win - 1)):
        raise ValueError(f"candidate_windows must be strictly increasing, got {cand_w}")
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    exact_sum = _validate_bool_strict(exact_window_sum, "exact_window_sum")
    n_ret = track.n_ab1024 + track.n_ab512
    if n_ret > n_sites:
        raise ValueError(f"Track {track.name!r}: n_ret={n_ret} exceeds n_sites={n_sites}")
    n_conv = n_sites - n_ret
    dev = window_kl_table.device

    with _no_autocast_ctx(dev):
        kl_3d = window_kl_table.to(dtype=torch.float64)
        ret_3d = window_ret_table.to(dtype=torch.float64)
        all_tab_fin = torch.isfinite(kl_3d).all() & torch.isfinite(ret_3d).all()

        ref_w_idx = min(n_win - 1, max(0, (n_win - 1) // 2))
        ref_kl = kl_3d[:, :, ref_w_idx]
        ref_ret = ret_3d[:, :, ref_w_idx]
        w_risk = len(risk_site_indices)
        i_mat = (
            torch.zeros((w_risk, w_risk), device=dev, dtype=torch.float64)
            if interaction_matrix is None
            else interaction_matrix.to(device=dev, dtype=torch.float64)
        )
        pi_feas, ret_mask, pi_quad, lin_quad, n_swaps = solve_wired_pairwise_retained_selection_gpu_v80(
            ref_kl,
            ref_ret,
            risk_site_indices,
            i_mat,
            n_retained_groups=n_ret,
            price_kl=r_cfg.price_kl,
            price_ret=r_cfg.price_retrieval,
        )

        # Split retained mask into AB(1024) (top n_ab1024 by importance) and AB(512) purely on device.
        ret_flat = ret_mask.reshape(n_sites)
        imp_flat = (r_cfg.price_kl * ref_kl + r_cfg.price_retrieval * ref_ret).reshape(n_sites)
        imp_safe = torch.where(torch.isfinite(imp_flat), imp_flat, torch.zeros_like(imp_flat))
        # Deterministic tie-break favoring smaller site index when importance ties.
        site_ar = torch.arange(n_sites, device=dev, dtype=torch.float64)
        tie_score = torch.where(ret_flat, imp_safe - 1e-12 * site_ar, torch.full_like(imp_safe, float("-inf")))
        ab1024_flat = torch.zeros((n_sites,), device=dev, dtype=torch.bool)
        if track.n_ab1024 > 0:
            _, top_1024 = torch.topk(tie_score, k=track.n_ab1024, largest=True, sorted=True)
            ab1024_flat = ab1024_flat.scatter(0, top_1024, torch.ones((track.n_ab1024,), device=dev, dtype=torch.bool))
            ab1024_flat = ab1024_flat & ret_flat
        ab512_flat = ret_flat & (~ab1024_flat)

        # Static-shape (K_w + 1)-action Bellman DP over all N_sites (action K_w = retained site).
        w_min = cand_w[0]
        rem_w = track.window_sum_budget - n_conv * w_min
        if n_conv == 0:
            budget_ok_all_ret = (not exact_sum) or (track.window_sum_budget == 0)
            w_feas = torch.full((), budget_ok_all_ret, device=dev, dtype=torch.bool) & all_tab_fin
            sel_w_flat = torch.zeros((n_sites,), device=dev, dtype=torch.int64)
            win_gap = torch.zeros((), device=dev, dtype=torch.float64)
            conv_bytes = torch.zeros((), device=dev, dtype=torch.int64)
        else:
            deltas = [w - w_min for w in cand_w]
            per_w_bytes = [
                design_d_group_bytes_iter2_v80(
                    w,
                    sink_tokens=track.sink_tokens,
                    head_dim=head_dim,
                    include_trace_cumulant=track.include_trace_cumulant,
                )
                for w in cand_w
            ]
            if rem_w < 0:
                bin_vals = [1 for _ in cand_w]
                budget_bins = 0
                g_step = 1
            else:
                g_step = rem_w
                for dw in deltas:
                    if dw > 0:
                        g_step = math.gcd(g_step, dw)
                g_step = max(1, g_step)
                bin_vals = [dw // g_step for dw in deltas]
                budget_bins = rem_w // g_step

            w_row = torch.zeros((n_win + 1,), device=dev, dtype=torch.int64)
            byt_row = torch.zeros((n_win + 1,), device=dev, dtype=torch.int64)
            bin_row = torch.zeros((n_win + 1,), device=dev, dtype=torch.int64)
            for k_i in range(n_win):
                w_row[k_i] = cand_w[k_i]
                byt_row[k_i] = per_w_bytes[k_i]
                bin_row[k_i] = bin_vals[k_i]
            # Action K_w (retained): 0 window delta, 0 window bytes (AB bytes accounted separately).
            zero_col = torch.zeros((n_sites, 1), device=dev, dtype=torch.float64)
            kl_ext = torch.cat((kl_3d.reshape(n_sites, n_win), zero_col), dim=1)
            ret_ext = torch.cat((ret_3d.reshape(n_sites, n_win), zero_col), dim=1)
            byt_ext = byt_row.unsqueeze(0).expand(n_sites, n_win + 1).contiguous()
            bin_ext = bin_row.unsqueeze(0).expand(n_sites, n_win + 1).contiguous()
            conv_col = (~ret_flat).unsqueeze(1).expand(n_sites, n_win)
            val_ext = torch.cat((conv_col, ret_flat.unsqueeze(1)), dim=1) & all_tab_fin

            w_cert = gpu_joint_bellman_dp_certified_v80(
                kl_ext,
                ret_ext,
                byt_ext,
                bin_ext,
                val_ext,
                budget_bins,
                price_kl=r_cfg.price_kl,
                price_ret=r_cfg.price_retrieval,
                price_bytes=r_cfg.price_bytes,
                unit_bytes=g_step * (2 * head_dim * 2),
                discretization_exact=True,
                max_bin_rounding_bytes=0,
                exact_budget_bin=exact_sum,
            )
            w_feas = w_cert.feasible
            sel_w_flat = w_row.gather(0, w_cert.selected_actions)
            win_gap = w_cert.certified_gap
            conv_bytes = w_cert.selected_bytes

        overall_feas = pi_feas & w_feas & all_tab_fin
        return {
            "feasible": overall_feas,
            "pairwise_feasible": pi_feas,
            "window_dp_feasible": w_feas,
            "retained_mask": ret_mask,
            "ab1024_mask": ab1024_flat.view(n_layers, n_kv),
            "ab512_mask": ab512_flat.view(n_layers, n_kv),
            "window_assign": sel_w_flat.view(n_layers, n_kv),
            "pairwise_quad_cost": pi_quad,
            "linear_quad_cost": lin_quad,
            "pairwise_n_swaps": n_swaps,
            "window_dp_certified_gap": win_gap,
            "converted_bytes": conv_bytes,
        }


def build_iter2_track_routing_plan_v80(
    window_kl_table: Tensor,
    window_ret_table: Tensor,
    candidate_windows: Sequence[int],
    track: Iter2TrackSpecV80,
    *,
    risk_site_indices: Sequence[int] = (),
    interaction_matrix: Tensor | None = None,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    seqlen_ref: int = 8192,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_window_sum: bool = True,
) -> dict[str, Any]:
    """Host-boundary materializer for ``plan_iter2_track_gpu_v80`` with bit-exact AB/Design-D byte checks."""
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    gpu_plan = plan_iter2_track_gpu_v80(
        window_kl_table,
        window_ret_table,
        candidate_windows,
        track,
        risk_site_indices=risk_site_indices,
        interaction_matrix=interaction_matrix,
        head_dim=head_dim,
        cfg=r_cfg,
        exact_window_sum=exact_window_sum,
    )
    if not bool(gpu_plan["feasible"].item()):
        reason = (
            "pairwise_dp_infeasible"
            if not bool(gpu_plan["pairwise_feasible"].item())
            else "heterogeneous_window_dp_infeasible"
        )
        return {"track_name": track.name, "feasible": False, "routing_grid": None, "reason": reason}

    n_layers, n_kv = int(window_kl_table.size(0)), int(window_kl_table.size(1))
    n_sites = n_layers * n_kv
    ret_mask_py = gpu_plan["retained_mask"].detach().cpu().tolist()
    ab1024_py = gpu_plan["ab1024_mask"].detach().cpu().tolist()
    ab512_py = gpu_plan["ab512_mask"].detach().cpu().tolist()
    win_py = gpu_plan["window_assign"].detach().cpu().tolist()

    b_ab1024 = adaptive_bounded_group_bytes_v80(
        1024, window_size=track.ab_window_size, sink_tokens=track.sink_tokens, head_dim=head_dim
    )
    b_ab512 = adaptive_bounded_group_bytes_v80(
        512, window_size=track.ab_window_size, sink_tokens=track.sink_tokens, head_dim=head_dim
    )

    routing_grid: list[list[GroupRoutingSpecV80]] = []
    ab1024_sites: list[list[int]] = []
    ab512_sites: list[list[int]] = []
    window_hist: dict[str, int] = {}
    actual_w_sum = 0
    raw_affine_bytes = 0
    deployed_bytes = 0
    for l_i in range(n_layers):
        row: list[GroupRoutingSpecV80] = []
        for g_i in range(n_kv):
            if ab1024_py[l_i][g_i]:
                ab1024_sites.append([l_i, g_i])
                row.append(
                    GroupRoutingSpecV80(
                        op_mode="adaptive_bounded",
                        window_size=track.ab_window_size,
                        sink_tokens=track.sink_tokens,
                        page_size=r_cfg.page_size,
                        extra_page_budget=r_cfg.adaptive_extra_page_budget,
                        archive_capacity=1024,
                        rotary_dim=head_dim,
                    )
                )
                raw_affine_bytes += b_ab1024
                deployed_bytes += b_ab1024
            elif ab512_py[l_i][g_i]:
                ab512_sites.append([l_i, g_i])
                row.append(
                    GroupRoutingSpecV80(
                        op_mode="adaptive_bounded",
                        window_size=track.ab_window_size,
                        sink_tokens=track.sink_tokens,
                        page_size=r_cfg.page_size,
                        extra_page_budget=r_cfg.adaptive_extra_page_budget,
                        archive_capacity=512,
                        rotary_dim=head_dim,
                    )
                )
                raw_affine_bytes += b_ab512
                deployed_bytes += b_ab512
            else:
                w_g = int(win_py[l_i][g_i])
                row.append(
                    GroupRoutingSpecV80(
                        op_mode="design_d",
                        window_size=w_g,
                        sink_tokens=track.sink_tokens,
                        write_rank=track.write_rank,
                        page_size=r_cfg.page_size,
                        rotary_dim=head_dim,
                    )
                )
                actual_w_sum += w_g
                window_hist[str(w_g)] = window_hist.get(str(w_g), 0) + 1
                raw_affine_bytes += design_d_group_bytes_iter2_v80(
                    w_g, sink_tokens=track.sink_tokens, head_dim=head_dim, include_trace_cumulant=False
                )
                deployed_bytes += design_d_group_bytes_iter2_v80(
                    w_g,
                    sink_tokens=track.sink_tokens,
                    head_dim=head_dim,
                    include_trace_cumulant=track.include_trace_cumulant,
                )
        routing_grid.append(row)

    conv_cert_bytes = int(gpu_plan["converted_bytes"].item())
    expected_conv_bytes = deployed_bytes - len(ab1024_sites) * b_ab1024 - len(ab512_sites) * b_ab512
    if expected_conv_bytes != conv_cert_bytes:
        raise RuntimeError(f"Window DP byte mismatch: {conv_cert_bytes} != {expected_conv_bytes}")

    budget_info = iter2_track_exact_bytes_v80(track, n_sites=n_sites, head_dim=head_dim, seqlen_ref=seqlen_ref)
    dense_ref = n_sites * (2 * head_dim * 2) * seqlen_ref
    gap_f = float(gpu_plan["window_dp_certified_gap"].item())
    return {
        "track_name": track.name,
        "feasible": True,
        "routing_grid": routing_grid,
        "retained_mask": ret_mask_py,
        "ab1024_sites": ab1024_sites,
        "ab512_sites": ab512_sites,
        "window_histogram": window_hist,
        "actual_window_sum": actual_w_sum,
        "window_sum_budget": track.window_sum_budget,
        "raw_affine_bytes": raw_affine_bytes,
        "deployed_total_bytes": deployed_bytes,
        "budget_deployed_bytes": budget_info["deployed_total_bytes"],
        "trace_cumulant_overhead_bytes": deployed_bytes - raw_affine_bytes,
        "compression_ratio_ref": dense_ref / float(deployed_bytes),
        "pairwise_quad_cost": float(gpu_plan["pairwise_quad_cost"].item()),
        "linear_quad_cost": float(gpu_plan["linear_quad_cost"].item()),
        "pairwise_n_swaps": int(gpu_plan["pairwise_n_swaps"].item()),
        "window_dp_certified_gap": gap_f if math.isfinite(gap_f) else None,
    }


__all__ = [
    "build_iter2_track_routing_plan_v80",
    "plan_iter2_track_gpu_v80",
    "solve_heterogeneous_window_dp_gpu_v80",
    "solve_wired_pairwise_retained_selection_gpu_v80",
]
