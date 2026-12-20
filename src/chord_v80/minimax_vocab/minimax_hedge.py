# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Sharp Hoeffding Hedge + exact integer-budget Bellman DP minimax vocabulary compiler."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from chord_v80.minimax_vocab.compiler import compile_stratified_vocab_from_plan_v80
from chord_v80.minimax_vocab.config import (
    MinimaxVocabConfigV80,
    _assert_strict_rfc8259_json,
    _check_int,
)
from chord_v80.minimax_vocab.dp_hedge import (
    _check_deployed_tail_embed_finite_v80,
    hedge_update_log_weights_v80,
    reduce_exact_integer_budget_v80,
    solve_exact_bellman_dp_device_v80,
)
from chord_v80.minimax_vocab.ledger import StratifiedVocabPlanV80, cluster_storage_params_v80
from chord_v80.minimax_vocab.stats_svd import (
    StreamedMultiDomainStatsV80,
    device_spd_metric_factors_f64,
    fit_cluster_semitied_residuals_v80,
    fit_cluster_weighted_svd_v80,
)
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80


@torch.no_grad()
def _score_cluster_catalog_domain_surrogate_f64(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    f_in_dv: torch.Tensor,
    f_out_dv: torch.Tensor,
    a_ref_mix: torch.Tensor,
    a_out_ref_mix: torch.Tensor,
    r_ref: torch.Tensor,
    r_ref_inv: torch.Tensor,
    r_dom_list: Sequence[torch.Tensor],
    cluster_options: Sequence[Sequence[tuple[int, int, int]]],
    cfg: MinimaxVocabConfigV80,
    *,
    deploy_dtype: torch.dtype | None = None,
    option_valid: Sequence[Sequence[bool]] | None = None,
    h_dom_list: Sequence[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate fixed, deployment-consistent per-domain weighted input+output loss ``[C, K, D]`` on device."""
    taxonomy.validate_dtypes()
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_cnt = int(f_in_dv.shape[0])
    v_size = taxonomy.vocab_size
    c_cnt = len(cluster_options)
    k_max = max(len(opts) for opts in cluster_options)
    d_hid = int(teacher_weight.shape[1])

    loss_ckd = torch.zeros((c_cnt, k_max, d_cnt), device=dev, dtype=torch.float64)
    all_ok = torch.ones((), device=dev, dtype=torch.bool)
    tile = _check_int(cfg.vocab_chunk_size, "vocab_chunk_size", min_val=1)
    prior_val = float(cfg.lambda_prior) / float(v_size)

    def _dom_quad(delta: torch.Tensor, d_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if h_dom_list is not None:
            q = ((delta @ h_dom_list[d_idx]) * delta).sum(dim=-1)
            return q.clamp_min(0.0), (q >= -1e-9).all()
        return (delta @ r_dom_list[d_idx]).square().sum(dim=-1), torch.ones((), device=dev, dtype=torch.bool)

    for c in range(c_cnt):
        c_ids = taxonomy.cluster_token_ids[c].to(device=dev, dtype=torch.int64)
        n_c = int(c_ids.numel())
        if n_c == 0:
            continue
        scores_c = a_ref_mix.index_select(0, c_ids)
        order_c = torch.argsort(scores_c, descending=True, stable=True)
        sorted_ids = c_ids.index_select(0, order_c)

        valid_opts_c: list[tuple[int, int, int, int]] = []
        for j, (h_c, r_c, u_c) in enumerate(cluster_options[c]):
            if option_valid is not None and (j >= len(option_valid[c]) or not option_valid[c][j]):
                continue
            valid_opts_c.append((j, h_c, r_c, u_c))

        unique_heads: list[int] = []
        for _, h_c, _, _ in valid_opts_c:
            if h_c not in unique_heads:
                unique_heads.append(h_c)

        svd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        head_err_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for h_c in unique_heads:
            h_dom_err = torch.zeros((d_cnt,), device=dev, dtype=torch.float64)
            h_ok = torch.ones((), device=dev, dtype=torch.bool)
            if h_c > 0:
                h_ids_all = sorted_ids[:h_c]
                same_dep_dt = dep_dt == teacher_weight.dtype
                for lo in range(0, h_c, tile):
                    hi = min(lo + tile, h_c)
                    ids_t = h_ids_all[lo:hi]
                    e_t_raw = teacher_weight.index_select(0, ids_t)
                    if same_dep_dt:
                        h_ok = h_ok & torch.isfinite(e_t_raw).all()
                        continue
                    e_t_dep = e_t_raw.to(dtype=dep_dt)
                    h_ok = h_ok & torch.isfinite(e_t_dep).all()
                    delta_h = e_t_raw.to(dtype=torch.float64) - e_t_dep.to(dtype=torch.float64)
                    w_tot_t = (
                        float(cfg.lambda_in) * f_in_dv.index_select(1, ids_t)
                        + float(cfg.lambda_out) * f_out_dv.index_select(1, ids_t)
                        + prior_val
                    )
                    for d_idx in range(d_cnt):
                        sq_h, q_ok = _dom_quad(delta_h, d_idx)
                        h_ok = h_ok & q_ok
                        h_dom_err[d_idx] = h_dom_err[d_idx] + (w_tot_t[d_idx] * sq_h).sum()
            head_err_cache[h_c] = (h_dom_err, h_ok)
            all_ok = all_ok & h_ok

            t_c = n_c - h_c
            if t_c <= 0:
                svd_cache[h_c] = (
                    torch.zeros((0, 0), device=dev, dtype=torch.float64),
                    torch.zeros((d_hid, 0), device=dev, dtype=torch.float64),
                    torch.zeros((0,), device=dev, dtype=torch.int64),
                    torch.ones((), device=dev, dtype=torch.bool),
                )
                continue
            t_ids = sorted_ids[h_c:]
            e_tail = teacher_weight.index_select(0, t_ids)
            w_tail = a_ref_mix.index_select(0, t_ids)
            max_r_tied = max(min(d_hid, r_c) for _, hh, r_c, _ in valid_opts_c if hh == h_c)
            svd_res = fit_cluster_weighted_svd_v80(
                e_tail,
                w_tail,
                r_ref,
                r_ref_inv,
                max_r_tied,
                row_tile_size=tile,
                n_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            all_ok = all_ok & svd_res["ok"]
            svd_cache[h_c] = (svd_res["u"], svd_res["b"], t_ids, svd_res["ok"])

        for j, h_c, r_c, u_c in valid_opts_c:
            h_dom_err, _ = head_err_cache[h_c]
            u_full, b_full, t_ids, _ = svd_cache[h_c]
            t_c = int(t_ids.numel())
            dom_err = h_dom_err.clone()
            if t_c == 0:
                loss_ckd[c, j] = dom_err
                continue
            u_tied_dep = u_full[:, :r_c].to(dtype=dep_dt)
            b_tied_dep = b_full[:, :r_c].to(dtype=dep_dt)
            all_ok = all_ok & _check_deployed_tail_embed_finite_v80(u_tied_dep, b_tied_dep, tile)
            u_tied = u_tied_dep.to(dtype=torch.float64)
            b_tied = b_tied_dep.to(dtype=torch.float64)

            if u_c > 0:
                e_tail = teacher_weight.index_select(0, t_ids)
                w_out_tail = a_out_ref_mix.index_select(0, t_ids)
                res_fit = fit_cluster_semitied_residuals_v80(
                    e_tail,
                    u_tied_dep,
                    b_tied_dep,
                    w_out_tail,
                    r_ref,
                    r_ref_inv,
                    u_c,
                    row_tile_size=tile,
                    n_sweeps=cfg.jacobi_sweeps,
                    residual_tol=cfg.eig_residual_tol,
                    orth_tol=cfg.eig_orth_tol,
                )
                a_res_dep = res_fit["a"].to(dtype=dep_dt)
                d_res_dep = res_fit["d"].to(dtype=dep_dt)
                all_ok = all_ok & res_fit["ok"] & torch.isfinite(a_res_dep).all() & torch.isfinite(d_res_dep).all()
                a_res = a_res_dep.to(dtype=torch.float64)
                d_res = d_res_dep.to(dtype=torch.float64)
            else:
                a_res = None
                d_res = None

            b_tied_dep_t = b_tied_dep.transpose(0, 1)
            b_tied_t = b_tied.transpose(0, 1)
            d_res_t = None if d_res is None else d_res.transpose(0, 1)
            for lo in range(0, t_c, tile):
                hi = min(lo + tile, t_c)
                ids_tile = t_ids[lo:hi]
                e_tile = teacher_weight.index_select(0, ids_tile).to(dtype=torch.float64)
                if r_c > 0:
                    rec_in_dep = u_tied_dep[lo:hi] @ b_tied_dep_t
                    all_ok = all_ok & torch.isfinite(rec_in_dep).all()
                    delta_in = e_tile - rec_in_dep.to(dtype=torch.float64)
                    delta_out_base = e_tile - (u_tied[lo:hi] @ b_tied_t)
                else:
                    delta_in = e_tile
                    delta_out_base = e_tile
                delta_out = (
                    delta_out_base - (a_res[lo:hi] @ d_res_t)
                    if (a_res is not None and d_res_t is not None)
                    else delta_out_base
                )

                w_in_tile = float(cfg.lambda_in) * f_in_dv.index_select(1, ids_tile)
                w_out_tile = float(cfg.lambda_out) * f_out_dv.index_select(1, ids_tile) + prior_val
                for d_idx in range(d_cnt):
                    in_sq, q_in_ok = _dom_quad(delta_in, d_idx)
                    out_sq, q_out_ok = _dom_quad(delta_out, d_idx)
                    all_ok = all_ok & q_in_ok & q_out_ok
                    dom_err[d_idx] = dom_err[d_idx] + (w_in_tile[d_idx] * in_sq + w_out_tile[d_idx] * out_sq).sum()
            loss_ckd[c, j] = dom_err

    return loss_ckd, all_ok & torch.isfinite(loss_ckd).all()


@torch.no_grad()
def run_minimax_hedge_compiler_v80(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    stats: StreamedMultiDomainStatsV80,
    cluster_options: Sequence[Sequence[tuple[int, int, int]]],
    max_vocab_params: int,
    cfg: MinimaxVocabConfigV80,
    *,
    plan_name: str = "M3_minimax_hedge",
    min_head_floors: Sequence[int] | None = None,
    tail_bias: bool = True,
    fixed_core_params: int = 0,
    max_total_params: int | None = None,
    deploy_dtype: torch.dtype | None = None,
    sync_report: bool = True,
) -> dict[str, Any]:
    """Pure-GPU Sharp Hoeffding Hedge + Exact Integer-Budget Bellman DP Minimax Compiler."""
    cfg.validate(vocab_size=taxonomy.vocab_size)
    taxonomy.validate_dtypes()
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_hid = int(teacher_weight.shape[1])
    d_cnt = stats.n_domains
    c_cnt = taxonomy.n_clusters
    v_size = taxonomy.vocab_size
    if len(cluster_options) != c_cnt:
        raise ValueError(f"cluster_options length {len(cluster_options)} != n_clusters {c_cnt}")
    eff_max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    core_p = _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    if max_total_params is not None:
        max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
        if core_p >= max_tp:
            raise ValueError(f"fixed_core_params ({core_p}) >= max_total_params ({max_tp})")
        eff_max_vp = min(eff_max_vp, max_tp - core_p)

    floors_list = [0] * c_cnt
    if min_head_floors is not None:
        if len(min_head_floors) != c_cnt:
            raise ValueError(f"min_head_floors length {len(min_head_floors)} != n_clusters {c_cnt}")
        floors_list = [
            _check_int(x, f"min_head_floors[{i}]", min_val=0, max_val=taxonomy.cluster_sizes[i])
            for i, x in enumerate(min_head_floors)
        ]

    raw_costs: list[list[int]] = []
    valid_flags: list[list[bool]] = []
    for c in range(c_cnt):
        n_c = taxonomy.cluster_sizes[c]
        c_row: list[int] = []
        v_row: list[bool] = []
        for h_c, r_c, u_c in cluster_options[c]:
            try:
                if h_c < floors_list[c]:
                    raise ValueError("Below protected exact-head floor")
                if v_size > 1 and (r_c >= v_size or u_c >= v_size):
                    raise ValueError("Rank must be strictly < vocab_size")
                p_c = cluster_storage_params_v80(n_c, h_c, d_hid, r_c, residual_rank=u_c, tail_bias=tail_bias)
                c_row.append(p_c)
                v_row.append(True)
            except ValueError:
                c_row.append(0)
                v_row.append(False)
        raw_costs.append(c_row)
        valid_flags.append(v_row)

    red = reduce_exact_integer_budget_v80(raw_costs, valid_flags, eff_max_vp, max_bins=cfg.exact_dp_max_bins)
    bin_costs_t = torch.empty((red.n_clusters, red.max_options), device=dev, dtype=torch.int64)
    valid_t = torch.empty((red.n_clusters, red.max_options), device=dev, dtype=torch.bool)
    for c_i in range(red.n_clusters):
        for j_i in range(red.max_options):
            bin_costs_t[c_i, j_i].fill_(int(red.option_bin_costs[c_i][j_i]))
            valid_t[c_i, j_i].fill_(bool(red.option_valid[c_i][j_i]))

    rw = stats.domain_row_weights_f64(
        lambda_out=cfg.lambda_out,
        lambda_in=cfg.lambda_in,
        lambda_prior=cfg.lambda_prior,
        output_fisher_mode=cfg.output_fisher_mode,
    )
    a_dv = rw["row_weights"]
    f_in_dv = rw["f_in"]
    f_out_dv = rw["f_upper"] if cfg.output_fisher_mode == "upper" else rw["f_diag"]
    h_grams = stats.domain_hidden_second_moments_f64()

    w_ref = torch.full((d_cnt,), 1.0 / float(d_cnt), device=dev, dtype=torch.float64)
    a_ref_mix = (w_ref.unsqueeze(0) @ a_dv).squeeze(0)
    out_prior = torch.full((1, v_size), 1.0 / float(v_size), device=dev, dtype=torch.float64)
    a_out_ref_mix = (
        w_ref.unsqueeze(0) @ (float(cfg.lambda_out) * f_out_dv + float(cfg.lambda_prior) * out_prior)
    ).squeeze(0)
    h_ref = torch.einsum("d,dij->ij", w_ref, h_grams)
    r_ref, r_ref_inv, ok_r_ref = device_spd_metric_factors_f64(
        h_ref,
        reg=cfg.hidden_metric_reg,
        n_sweeps=cfg.jacobi_sweeps,
        residual_tol=cfg.eig_residual_tol,
        orth_tol=cfg.eig_orth_tol,
    )
    eye_d = torch.eye(d_hid, device=dev, dtype=torch.float64)
    h_dom_list: list[torch.Tensor] = []
    ok_r_dom = ok_r_ref
    for d_idx in range(d_cnt):
        gd = 0.5 * (h_grams[d_idx] + h_grams[d_idx].transpose(0, 1)) + float(cfg.hidden_metric_reg) * eye_d
        ok_r_dom = ok_r_dom & torch.isfinite(gd).all() & (gd.diagonal() > 0.0).all()
        h_dom_list.append(gd)

    loss_ckd, ok_s = _score_cluster_catalog_domain_surrogate_f64(
        teacher_weight,
        taxonomy,
        f_in_dv,
        f_out_dv,
        a_ref_mix,
        a_out_ref_mix,
        r_ref,
        r_ref_inv,
        h_dom_list,
        cluster_options,
        cfg,
        deploy_dtype=dep_dt,
        option_valid=red.option_valid,
        h_dom_list=h_dom_list,
    )

    rounds = cfg.hedge_rounds
    valid_loss_mask = valid_t.unsqueeze(-1).expand_as(loss_ckd)
    max_cat_loss_t = torch.where(
        valid_loss_mask & torch.isfinite(loss_ckd), loss_ckd, torch.zeros_like(loss_ckd)
    ).amax()
    m_bound_t = (max_cat_loss_t * float(c_cnt)).clamp_min(1e-12)
    if cfg.hedge_eta is not None:
        eta_t = torch.full((), float(cfg.hedge_eta), device=dev, dtype=torch.float64)
    else:
        eta_t = torch.sqrt(
            torch.full((), 8.0 * math.log(max(2, d_cnt)) / float(rounds), device=dev, dtype=torch.float64)
        ) / m_bound_t

    log_w = torch.full((d_cnt,), -math.log(float(d_cnt)), device=dev, dtype=torch.float64)
    c_arange = torch.arange(c_cnt, device=dev, dtype=torch.int64)

    round_losses = torch.zeros((rounds, d_cnt), device=dev, dtype=torch.float64)
    round_weights = torch.zeros((rounds, d_cnt), device=dev, dtype=torch.float64)
    round_choices = torch.zeros((rounds, c_cnt), device=dev, dtype=torch.int64)
    round_slacks = torch.zeros((rounds,), device=dev, dtype=torch.float64)
    all_ok = rw["ok"] & ok_r_dom & ok_s

    for t in range(rounds):
        w_t = torch.exp(log_w)
        round_weights[t] = w_t
        weighted_ck = torch.einsum("ckd,d->ck", loss_ckd, w_t)
        dp_res = solve_exact_bellman_dp_device_v80(weighted_ck, bin_costs_t, valid_t, red.cap_bins)
        chosen_t = dp_res["chosen_idx"]
        l_vec_t = loss_ckd[c_arange, chosen_t].sum(dim=0)

        round_losses[t] = l_vec_t
        round_choices[t] = chosen_t
        round_slacks[t] = dp_res["bellman_slack"]
        log_w, ok_h = hedge_update_log_weights_v80(log_w, l_vec_t, eta_t, loss_cap=None)
        all_ok = all_ok & dp_res["ok"] & ok_h

    worst_per_round = round_losses.amax(dim=1)
    best_round_t = worst_per_round.argmin()
    best_worst_t = worst_per_round.index_select(0, best_round_t.reshape(1))[0]
    best_choice_t = round_choices.index_select(0, best_round_t.reshape(1))[0]
    best_weights_t = round_weights.index_select(0, best_round_t.reshape(1))[0]
    avg_domain_losses_t = round_losses.mean(dim=0)
    avg_worst_t = avg_domain_losses_t.amax()
    dual_lb_t = (round_weights * round_losses).sum(dim=1).mean()
    max_slack_t = round_slacks.amax()
    loss_span_t = (round_losses.amax() - round_losses.amin()).clamp_min(0.0)
    hedge_bound_t = (
        torch.full((), math.log(float(d_cnt)) / float(rounds), device=dev, dtype=torch.float64)
        / eta_t.clamp_min(1e-300)
        + (eta_t * loss_span_t.square() / 8.0)
    )
    raw_gap_t = best_worst_t - dual_lb_t
    cert_tol_t = 1e-9 * best_worst_t.abs().clamp_min(1.0) + max_slack_t
    dual_ok_t = (dual_lb_t <= best_worst_t + cert_tol_t) & torch.isfinite(dual_lb_t) & torch.isfinite(best_worst_t)
    regret_ok_t = (avg_worst_t <= dual_lb_t + hedge_bound_t + cert_tol_t) & torch.isfinite(hedge_bound_t)
    all_ok = all_ok & dual_ok_t & regret_ok_t
    det_gap_t = torch.where(dual_ok_t, raw_gap_t.clamp_min(0.0), raw_gap_t)

    device_summary = {
        "best_round": best_round_t,
        "best_choice": best_choice_t,
        "best_domain_weights": best_weights_t,
        "reference_domain_weights": w_ref,
        "eta": eta_t,
        "best_worst_loss": best_worst_t,
        "avg_worst_loss": avg_worst_t,
        "dual_lower_bound": dual_lb_t,
        "deterministic_gap_bound": det_gap_t,
        "hedge_hoeffding_regret_bound": hedge_bound_t,
        "max_bellman_slack": max_slack_t,
        "round_losses": round_losses,
        "round_weights": round_weights,
        "dual_certificate_ok": dual_ok_t & all_ok,
        "regret_certificate_ok": regret_ok_t & all_ok,
        "ok": all_ok,
    }
    if not sync_report:
        return {"device_summary": device_summary, "reduction": red}

    best_idx_list = [int(x) for x in best_choice_t.detach().to("cpu").tolist()]
    sel_heads: list[int] = []
    sel_ranks: list[int] = []
    sel_res: list[int] = []
    for c in range(c_cnt):
        h_c, r_c, u_c = cluster_options[c][best_idx_list[c]]
        sel_heads.append(h_c)
        sel_ranks.append(r_c)
        sel_res.append(u_c)

    win_plan = StratifiedVocabPlanV80(
        name=plan_name,
        vocab_size=taxonomy.vocab_size,
        hidden_size=d_hid,
        cluster_names=taxonomy.cluster_names,
        cluster_sizes=taxonomy.cluster_sizes,
        head_sizes=tuple(sel_heads),
        tied_ranks=tuple(sel_ranks),
        residual_ranks=tuple(sel_res),
        tail_bias=tail_bias,
        tail_scale=False,
        input_mean=False,
        fixed_core_params=core_p,
        max_total_params=max_total_params,
    )
    win_plan.validate()
    if win_plan.vocab_params > eff_max_vp:
        raise RuntimeError(f"Winning Bellman plan exceeded budget: {win_plan.vocab_params} > {eff_max_vp}")

    compiled = compile_stratified_vocab_from_plan_v80(
        teacher_weight,
        taxonomy,
        stats,
        win_plan,
        cfg,
        domain_weights=w_ref,
        deploy_dtype=dep_dt,
    )
    final_ok_t = all_ok & compiled["ok"]
    device_summary["ok"] = final_ok_t
    device_summary["dual_certificate_ok"] = dual_ok_t & final_ok_t
    device_summary["regret_certificate_ok"] = regret_ok_t & final_ok_t
    voc = compiled["vocab"]
    for c in range(c_cnt):
        voc.head_weights[c].copy_(
            torch.where(final_ok_t, voc.head_weights[c].detach(), torch.zeros_like(voc.head_weights[c]))
        )
        voc.tail_u[c].copy_(torch.where(final_ok_t, voc.tail_u[c].detach(), torch.zeros_like(voc.tail_u[c])))
        voc.tail_b[c].copy_(torch.where(final_ok_t, voc.tail_b[c].detach(), torch.zeros_like(voc.tail_b[c])))
        voc.res_a[c].copy_(torch.where(final_ok_t, voc.res_a[c].detach(), torch.zeros_like(voc.res_a[c])))
        voc.res_d[c].copy_(torch.where(final_ok_t, voc.res_d[c].detach(), torch.zeros_like(voc.res_d[c])))

    final_ok_b = bool(final_ok_t.detach().to("cpu").item())

    def _opt_fin(t: torch.Tensor) -> float | None:
        if not final_ok_b:
            return None
        v = float(t.detach().to("cpu").item())
        return v if math.isfinite(v) else None

    bw_raw = [float(x) for x in best_weights_t.detach().to("cpu").tolist()]
    bw_clean: list[float] | None = bw_raw if all(math.isfinite(x) for x in bw_raw) else None
    opt_report = {
        "rounds": rounds,
        "eta": _opt_fin(eta_t),
        "objective": "fixed_catalog_worst_domain_input_output_surrogate",
        "exact_integer_quantum": red.gcd_quantum,
        "cap_bins": red.cap_bins,
        "bellman_slack": _opt_fin(max_slack_t),
        "best_round": int(best_round_t.detach().to("cpu").item()) if final_ok_b else None,
        "best_worst_surrogate_loss": _opt_fin(best_worst_t),
        "averaged_worst_surrogate_loss": _opt_fin(avg_worst_t),
        "dual_lower_bound": _opt_fin(dual_lb_t),
        "deterministic_gap_bound": _opt_fin(det_gap_t),
        "hedge_hoeffding_regret_bound": _opt_fin(hedge_bound_t),
        "best_domain_weights": bw_clean,
        "dual_certificate_ok": bool((dual_ok_t & final_ok_t).detach().to("cpu").item()),
        "regret_certificate_ok": bool((regret_ok_t & final_ok_t).detach().to("cpu").item()),
        "all_ok": final_ok_b,
    }
    _assert_strict_rfc8259_json(opt_report)
    return {
        "vocab": voc,
        "plan": win_plan,
        "cluster_q_bases": compiled["cluster_q_bases"],
        "cluster_evals": compiled["cluster_evals"],
        "optimization": opt_report,
        "device_summary": device_summary,
        "reduction": red,
        "ok": final_ok_t,
    }
