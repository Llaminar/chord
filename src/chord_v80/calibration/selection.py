# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU D-optimal greedy selection, shared-scale Hedge weighting, and exposure-floor selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationAxisSpec
from chord_v80.calibration.constants import (
    _build_1d_float64_on_device,
    _canonicalize_device_v80,
    _check_float,
    _check_int,
)
from chord_v80.calibration.meter import MahalanobisSaturationMeterGPU
from chord_v80.calibration.triton_selection import (
    _HAS_TRITON,
    triton_dopt_downdate_argmax_f64,
    triton_dopt_downdate_f64,
)
from chord_v80.calibration.types import CalibrationTokenBatchV80
from chord_v80.numerics.triton_eigh import can_use_cuda_triton


@torch.no_grad()
def greedy_d_optimal_select_gpu_v80(
    meters: Sequence[MahalanobisSaturationMeterGPU],
    stage_candidates: Sequence[Tensor],
    *,
    budget_k: int,
    eligible_mask: Tensor | None = None,
    stage_weights: Sequence[float] | None = None,
    stop_on_saturation: bool = True,
    candidate_chunk_size: int = 256,
    _force_triton_interpreter: bool = False,
) -> dict[str, Tensor]:
    """Exact pure-GPU greedy D-optimal selection (`§4.9.2–§4.9.3`, `greedyOptimal`).

    - For 1 stage: maximizes exact `log(1 + lev(M, x_i))`, achieving the proven `(1 - 1/e) OPT`
      cardinality guarantee (`Chord.V80.CalibrationCoverage.greedyOptimal`).
    - For `S > 1` stages: maximizes the monotone submodular weighted sum
      `sum_j alpha_j log(1 + lev(M_j, x_{j,i}))` (exact extension per §4.9.3).
    - Fixed-shape GPU loop (`0` host syncs!), deterministic tie-breaking by catalogue index.
    """
    if not meters or len(meters) != len(stage_candidates):
        raise ValueError("meters and stage_candidates must be non-empty and have matching lengths")
    k_bud = _check_int(budget_k, "budget_k", min_val=0)
    c_sz = _check_int(candidate_chunk_size, "candidate_chunk_size", min_val=1)
    n_stages = len(meters)
    dev = meters[0].device
    n_cand = int(stage_candidates[0].shape[0])
    for s_idx, (m_j, c_j) in enumerate(zip(meters, stage_candidates, strict=True)):
        if m_j.device != dev or c_j.device != dev or int(c_j.shape[0]) != n_cand:
            raise ValueError(f"Stage {s_idx} device/count mismatch")

    if stage_weights is None:
        alphas = [1.0] * n_stages
    else:
        if len(stage_weights) != n_stages:
            raise ValueError("len(stage_weights) must equal len(meters)")
        alphas = [_check_float(a, f"stage_weights[{i}]", min_val=0.0) for i, a in enumerate(stage_weights)]

    if eligible_mask is None:
        eligible = torch.ones((n_cand,), device=dev, dtype=torch.bool)
    else:
        eligible = eligible_mask.to(device=dev, dtype=torch.bool).reshape(n_cand)

    selected = torch.zeros((n_cand,), device=dev, dtype=torch.bool)
    selected_indices = torch.full((k_bud,), -1, device=dev, dtype=torch.int64)
    selected_valid = torch.zeros((k_bud,), device=dev, dtype=torch.bool)
    round_gains = torch.zeros((k_bud,), device=dev, dtype=torch.float64)
    active = torch.ones((), device=dev, dtype=torch.bool)
    use_triton = _HAS_TRITON and (_force_triton_interpreter or can_use_cuda_triton(stage_candidates[0]))

    def _compute_all_leverages(avail_mask: Tensor) -> tuple[list[Tensor], Tensor]:
        levs_out: list[Tensor] = [torch.zeros((n_cand,), device=dev, dtype=torch.float64) for _ in range(n_stages)]
        fin_all = torch.ones((n_cand,), device=dev, dtype=torch.bool)
        for lo in range(0, n_cand, c_sz):
            hi = min(lo + c_sz, n_cand)
            av_blk = avail_mask[lo:hi]
            blk_fin = torch.ones((hi - lo,), device=dev, dtype=torch.bool)
            for s_idx, m_j in enumerate(meters):
                c_blk = stage_candidates[s_idx][lo:hi]
                lv_raw = m_j.probe_batch(c_blk)
                c_fin = torch.isfinite(c_blk).all(dim=-1) & torch.isfinite(lv_raw) & (lv_raw >= -1e-12)
                # Propagate NaN/Inf on ANY available eligible candidate directly to meter.numerical_ok (`B04`)!
                m_j.numerical_ok.logical_and_(((~av_blk) | c_fin).all())
                blk_fin = blk_fin & c_fin
                levs_out[s_idx][lo:hi] = torch.where(c_fin, lv_raw.clamp_min(0.0), torch.zeros_like(lv_raw))
            fin_all[lo:hi] = blk_fin
        return levs_out, fin_all

    def _chunked_mv_f64(mat: Tensor, vec: Tensor) -> Tensor:
        if mat.dtype == torch.float64:
            return mat @ vec
        out = torch.empty((n_cand,), device=dev, dtype=torch.float64)
        proj_blk = max(c_sz, 2048)
        for lo in range(0, n_cand, proj_blk):
            hi = min(lo + proj_blk, n_cand)
            out[lo:hi] = mat[lo:hi].to(dtype=torch.float64) @ vec
        return out

    lev_cache: list[Tensor] = []
    cand_fin_all = torch.ones((n_cand,), device=dev, dtype=torch.bool)
    prev_y: list[Tensor] = [torch.zeros((m_j.d,), device=dev, dtype=torch.float64) for m_j in meters]
    prev_inv_d: list[Tensor] = [torch.zeros((), device=dev, dtype=torch.float64) for _ in meters]
    zero_proj = torch.zeros((n_cand,), device=dev, dtype=torch.float64)
    gids_all = torch.arange(n_cand, device=dev, dtype=torch.int64)
    if k_bud > 0 and n_cand > 0:
        lev_cache, cand_fin_all = _compute_all_leverages(eligible)

    for step_idx in range(k_bud):
        if n_cand == 0:
            break
        avail = eligible & (~selected)
        need_refresh = step_idx > 0 and any((m_j._attempt_counter % m_j.refresh_every) == 0 for m_j in meters)
        if need_refresh:
            lev_cache, cand_fin_all = _compute_all_leverages(avail)
            for s_idx in range(n_stages):
                prev_inv_d[s_idx] = torch.zeros((), device=dev, dtype=torch.float64)

        all_valid = avail & cand_fin_all
        if n_stages == 1 and use_triton:
            proj_0 = zero_proj if (step_idx == 0 or need_refresh) else _chunked_mv_f64(stage_candidates[0], prev_y[0])
            best_gain, best_idx, any_stage_above_delta = triton_dopt_downdate_argmax_f64(
                lev_cache[0],
                proj_0,
                all_valid,
                prev_inv_d[0],
                alpha=float(alphas[0]),
                delta=float(meters[0].delta),
                use_cuda_graph=not _force_triton_interpreter,
                use_interpreter=_force_triton_interpreter,
            )
        else:
            if step_idx > 0 and not need_refresh:
                for s_idx in range(n_stages):
                    proj_s = _chunked_mv_f64(stage_candidates[s_idx], prev_y[s_idx])
                    if use_triton:
                        triton_dopt_downdate_f64(
                            lev_cache[s_idx],
                            proj_s,
                            prev_inv_d[s_idx],
                            use_cuda_graph=not _force_triton_interpreter,
                            use_interpreter=_force_triton_interpreter,
                        )
                    else:
                        lev_cache[s_idx] = (lev_cache[s_idx] - proj_s.square() * prev_inv_d[s_idx]).clamp_min(0.0)
            gain_all = torch.zeros((n_cand,), device=dev, dtype=torch.float64)
            any_stage_above_delta = torch.zeros((), device=dev, dtype=torch.bool)
            for s_idx, m_j in enumerate(meters):
                lv_s = lev_cache[s_idx]
                gain_all = gain_all + float(alphas[s_idx]) * torch.log1p(lv_s)
                any_stage_above_delta = any_stage_above_delta | (all_valid & (lv_s >= m_j.delta)).any()
            sc_all = torch.where(all_valid, gain_all, torch.full_like(gain_all, -torch.inf))
            best_gain = sc_all.amax()
            best_idx = torch.where(
                torch.isfinite(best_gain),
                torch.where(sc_all == best_gain, gids_all, torch.full_like(gids_all, n_cand)).amin(),
                torch.zeros((), device=dev, dtype=torch.int64),
            )

        has_cand = torch.isfinite(best_gain)
        if stop_on_saturation:
            # Saturated ONLY when EVERY available candidate on EVERY stage has leverage < stage.delta (`B04`)!
            active = active & any_stage_above_delta
        want_commit = active & has_cand
        idx_1 = best_idx.clamp(0, max(0, n_cand - 1)).reshape(1)

        # Pre-validate winning candidate across ALL stages so `n_committed == m_j.n_selected` ALWAYS (`B04`)!
        all_stages_ok = torch.ones((), device=dev, dtype=torch.bool)
        sel_rows: list[Tensor] = []
        sel_x64: list[Tensor] = []
        for s_idx, m_j in enumerate(meters):
            x_sel = stage_candidates[s_idx].index_select(0, idx_1)[0]
            sel_rows.append(x_sel)
            x64 = x_sel.to(dtype=torch.float64)
            sel_x64.append(x64)
            st_ok = (
                torch.isfinite(x64).all()
                & (x64.square().sum() <= (m_j.norm_bound * m_j.norm_bound) * (1.0 + 1e-12))
                & m_j.numerical_ok
            )
            # If we intended to commit an invalid/over-norm candidate, flag that stage's `numerical_ok = False`!
            m_j.numerical_ok.logical_and_((~want_commit) | st_ok)
            all_stages_ok = all_stages_ok & st_ok

        commit = want_commit & all_stages_ok
        for s_idx, m_j in enumerate(meters):
            x64_safe = torch.where(commit, sel_x64[s_idx], torch.zeros_like(sel_x64[s_idx]))
            y_cur = m_j.C @ x64_safe
            lv_cur = torch.dot(x64_safe, y_cur).clamp_min(0.0)
            prev_y[s_idx] = torch.where(commit, y_cur, torch.zeros_like(y_cur))
            prev_inv_d[s_idx] = torch.where(commit, 1.0 / (1.0 + lv_cur), torch.zeros_like(lv_cur))
            m_j.update(sel_rows[s_idx], accept=commit)

        # Mark chosen candidate selected via device scatter_ (masked by ACTUAL commit!)
        prev_sel = selected.index_select(0, idx_1)[0]
        selected.scatter_(0, idx_1, (prev_sel | commit).reshape(1))
        step_t = torch.full((1,), step_idx, device=dev, dtype=torch.int64)
        selected_indices.scatter_(0, step_t, torch.where(commit, best_idx, torch.full_like(best_idx, -1)).reshape(1))
        selected_valid.scatter_(0, step_t, commit.reshape(1))
        round_gains.scatter_(0, step_t, torch.where(commit, best_gain, torch.zeros_like(best_gain)).reshape(1))

    # Refresh all meters at end of active selection
    for m_j in meters:
        m_j.refresh()

    return {
        "selected_mask": selected,
        "selected_indices": selected_indices,
        "selected_valid": selected_valid,
        "round_gains": round_gains,
        "n_committed": selected_valid.to(dtype=torch.int64).sum(),
    }


# =============================================================================
# 6. GPU Hedge Minimax Reweighting (§4.12) & Local Execution Certificate (§4.13)
# =============================================================================


@torch.no_grad()
def hedge_catalog_v80(
    loss_ad: Tensor,
    *,
    rounds: int,
    eta: float | Tensor | None = None,
    loss_bound: float | None = None,
) -> dict[str, Tensor]:
    """Pure-GPU fixed-catalogue Hedge minimax solver (`§4.12.3`, `hedgeTransfer`, `MV29`, `MV42`).

    Uses unclipped `mv80.hedge_update_log_weights_v80(..., loss_cap=None)` so the Hoeffding
    regret bound `log(D)/(eta*T) + eta*M^2/8` and deterministic dual-gap certificate hold
    with zero approximation and zero host syncs!"""
    if loss_ad.ndim != 2 or int(loss_ad.shape[0]) < 1 or int(loss_ad.shape[1]) < 1:
        raise ValueError(f"loss_ad must be 2D [A>=1, D>=1], got {tuple(loss_ad.shape)}")
    t_rounds = _check_int(rounds, "rounds", min_val=1)
    dev = loss_ad.device
    loss = loss_ad.to(dtype=torch.float64)
    _, n_domains = int(loss.shape[0]), int(loss.shape[1])

    if loss_bound is None:
        m_bound_t = loss.amax().clamp_min(1e-12)
    else:
        m_b = _check_float(loss_bound, "loss_bound", min_val=0.0, strict_min=True)
        m_bound_t = torch.full((), m_b, device=dev, dtype=torch.float64)

    if eta is None:
        if n_domains > 1:
            eta_t = math.sqrt(8.0 * math.log(float(n_domains)) / float(t_rounds)) / m_bound_t.clamp_min(1e-12)
        else:
            eta_t = torch.ones((), device=dev, dtype=torch.float64)
    elif isinstance(eta, Tensor):
        eta_t = eta.to(device=dev, dtype=torch.float64).reshape(())
    else:
        eta_t = torch.full((), _check_float(eta, "eta", min_val=0.0, strict_min=True), device=dev, dtype=torch.float64)

    table_ok = (
        torch.isfinite(loss).all()
        & (loss >= 0.0).all()
        & (loss <= m_bound_t + 1e-12).all()
        & torch.isfinite(eta_t)
        & (eta_t > 0.0)
        & torch.isfinite(m_bound_t)
        & (m_bound_t > 0.0)
    )
    loss_safe = torch.where(table_ok, loss, torch.zeros_like(loss))
    eta_safe = torch.where(table_ok, eta_t, torch.ones_like(eta_t))

    log_w = torch.full((n_domains,), -math.log(float(n_domains)), dtype=torch.float64, device=dev)
    losses = torch.empty((t_rounds, n_domains), dtype=torch.float64, device=dev)
    actions = torch.empty((t_rounds,), dtype=torch.int64, device=dev)
    bills = torch.empty((t_rounds,), dtype=torch.float64, device=dev)
    weights = torch.empty_like(losses)
    ok = table_ok.clone()

    for t in range(t_rounds):
        w = log_w.exp()
        weighted = loss_safe @ w
        action = weighted.argmin().reshape(1)
        current = loss_safe.index_select(0, action)[0]

        losses[t].copy_(current)
        weights[t].copy_(w)
        actions[t].copy_(action[0])
        bills[t].copy_(torch.dot(w, current))

        log_w, step_ok = mv80.hedge_update_log_weights_v80(log_w, current, eta_safe, loss_cap=None)
        ok.logical_and_(step_ok)

    worst = losses.amax(dim=1)
    best_round = worst.argmin().reshape(1)
    best_action = actions.index_select(0, best_round)[0]
    best_worst = worst.index_select(0, best_round)[0]
    best_weights = weights.index_select(0, best_round)[0]
    avg_weights = weights.mean(dim=0)

    avg_worst = losses.mean(dim=0).amax()
    dual_lower = bills.mean()
    regret = math.log(float(n_domains)) / (eta_safe * float(t_rounds)) + eta_safe * m_bound_t.square() / 8.0

    tol = 1e-9 * torch.maximum(torch.ones_like(best_worst), best_worst.abs() + dual_lower.abs() + regret.abs())
    dual_cert_ok = ok & (dual_lower <= best_worst + tol)
    regret_cert_ok = ok & (avg_worst <= dual_lower + regret + tol)
    cert_ok = dual_cert_ok & regret_cert_ok

    return {
        "best_action": best_action,
        "best_round": best_round[0],
        "best_worst": best_worst,
        "best_domain_weights": best_weights,
        "average_domain_weights": avg_weights,
        "average_worst": avg_worst,
        "dual_lower_bound": dual_lower,
        "deterministic_gap": best_worst - dual_lower,
        "regret_bound": regret,
        "eta": eta_safe,
        "round_losses": losses,
        "round_weights": weights,
        "dual_certificate_ok": dual_cert_ok,
        "regret_certificate_ok": regret_cert_ok,
        "ok": cert_ok,
    }


@torch.no_grad()
def _select_exposure_floor_records_gpu_v80(
    cal_raw_batch: CalibrationTokenBatchV80,
    taxonomy: mv80.VocabTaxonomyV80,
    exposure_floors: Sequence[float],
    *,
    device: torch.device,
) -> Tensor:
    """100% pure-GPU greedy exposure-floor subset selector (`§4.6.4`, `B18`):
    ZERO `.to('cpu').tolist()`, ZERO `_local_scalar_dense`, validates exact cluster-count length,
    greedily minimizes total floor deficit, and NEVER appends floor-breaking extra records once
    a feasible subset is found! Returns `[N_rec] bool` keep-mask on `device`."""
    dev = _canonicalize_device_v80(device)
    n_cl = int(taxonomy.n_clusters)
    if len(exposure_floors) != n_cl:
        raise ValueError(f"len(exposure_floors)={len(exposure_floors)} must equal taxonomy.n_clusters={n_cl}")
    v_size = int(taxonomy.vocab_size)
    _INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    for t_nm, t_val in (
        ("taxonomy.cluster_id", taxonomy.cluster_id),
        ("taxonomy.script_id", taxonomy.script_id),
        ("taxonomy.frequency_bin", taxonomy.frequency_bin),
        ("taxonomy.joint_group_id", taxonomy.joint_group_id),
    ):
        if t_val.dtype not in _INT_DTYPES:
            raise ValueError(f"{t_nm} must have integer dtype, got {t_val.dtype}")
    cl_map = taxonomy.cluster_id.to(device=dev, dtype=torch.int64)
    ids = cal_raw_batch.input_ids.to(device=dev, dtype=torch.int64)  # [N_rec, T]
    mask = cal_raw_batch.attention_mask.to(device=dev, dtype=torch.bool)  # [N_rec, T]
    n_rec, t_len = int(ids.shape[0]), int(ids.shape[1])

    # Per-record cluster token counts [N_rec, n_cl] & total valid tokens [N_rec] on device
    rec_cl = torch.zeros((n_rec, n_cl), device=dev, dtype=torch.float64)
    tok_cl = cl_map.index_select(0, ids.clamp(0, v_size - 1).reshape(-1)).clamp(0, n_cl - 1).reshape(n_rec, t_len)
    rec_cl.scatter_add_(1, tok_cl, mask.to(dtype=torch.float64))
    rec_tok = mask.to(dtype=torch.float64).sum(dim=1)  # [N_rec]

    gamma = _build_1d_float64_on_device(exposure_floors, dev)  # [n_cl]
    chosen = torch.zeros((n_rec,), device=dev, dtype=torch.bool)
    cur_cnt = torch.zeros((n_cl,), device=dev, dtype=torch.float64)
    cur_tot = torch.zeros((), device=dev, dtype=torch.float64)
    rec_ar = torch.arange(n_rec, device=dev, dtype=torch.int64)

    for _ in range(n_rec):
        avail = ~chosen
        cur_prop = torch.where(cur_tot > 0.0, cur_cnt / cur_tot.clamp_min(1.0), torch.zeros_like(cur_cnt))
        cur_def = (gamma - cur_prop).clamp_min(0.0).sum()
        already_ok = (cur_tot > 0.0) & (cur_def <= 1e-12)

        new_tot = cur_tot + rec_tok  # [N_rec]
        new_cnt = cur_cnt.unsqueeze(0) + rec_cl  # [N_rec, n_cl]
        new_prop = torch.where(
            new_tot.unsqueeze(-1) > 0.0,
            new_cnt / new_tot.clamp_min(1.0).unsqueeze(-1),
            torch.zeros_like(new_cnt),
        )
        new_def = (gamma.unsqueeze(0) - new_prop).clamp_min(0.0).sum(dim=-1)  # [N_rec]

        # Phase 1 (not yet feasible): pick available record minimizing total floor deficit.
        # Phase 2 (already feasible): ONLY consider records that preserve `new_def <= 1e-12` (NEVER break floors!).
        cand_ok = torch.where(already_ok, avail & (new_def <= 1e-12), avail)
        score = torch.where(cand_ok, new_def, torch.full_like(new_def, torch.inf))
        best_def = score.amin()
        has_choice = torch.isfinite(best_def)
        # Deterministic smallest-index tie breaking
        best_i = torch.where(score == best_def, rec_ar, torch.full_like(rec_ar, n_rec)).amin()
        best_i_safe = best_i.clamp(0, max(0, n_rec - 1)).reshape(1)

        # Phase 1 (not yet feasible): always commit the deficit-minimizing record (handles multi-step feasibility!).
        # Phase 2 (already feasible): `cand_ok` already restricts to floor-preserving records (`new_def <= 1e-12`).
        do_commit = has_choice
        prev_ch = chosen.index_select(0, best_i_safe)[0]
        chosen.scatter_(0, best_i_safe, (prev_ch | do_commit).reshape(1))
        add_c = rec_cl.index_select(0, best_i_safe)[0]
        add_t = rec_tok.index_select(0, best_i_safe)[0]
        cur_cnt = torch.where(do_commit, cur_cnt + add_c, cur_cnt)
        cur_tot = torch.where(do_commit, cur_tot + add_t, cur_tot)

    # Fallback safety: if 0 records selected (should never happen for n_rec >= 1), select index 0
    any_ch = chosen.any()
    chosen_0 = chosen[0:1] | (~any_ch).reshape(1)
    chosen.scatter_(0, torch.zeros((1,), device=dev, dtype=torch.int64), chosen_0)
    return chosen


def _seed_mandatory_cell_rows_gpu_v80(
    meters: Sequence[MahalanobisSaturationMeterGPU],
    stage_candidates: Sequence[Tensor],
    flat_cell_ids: Tensor,
    flat_regime_ok: Tensor,
    axes: tuple[CalibrationAxisSpec, ...],
    *,
    eligible_mask: Tensor,
    budget_k: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU vectorized deterministic mandatory per-cell quota seeding (`§2.14`, `B05`) via Block-Woodbury.

    Selects up to ``ax.min_feature_rows`` smallest-index regime-valid rows per required cell within
    ``budget_k`` using ``torch.topk`` + batched ``meter.update_batch`` (zero per-row rank-1 Python loops).
    """
    dev = meters[0].device
    n_cand = int(flat_cell_ids.numel())
    seeded_cnt = torch.zeros((n_cand,), device=dev, dtype=torch.int64)
    if n_cand == 0 or budget_k <= 0:
        return (
            torch.zeros((n_cand,), device=dev, dtype=torch.bool),
            torch.empty((0,), device=dev, dtype=torch.int64),
            torch.zeros((), device=dev, dtype=torch.int64),
        )

    all_rows_ok = torch.ones((n_cand,), device=dev, dtype=torch.bool)
    for s_idx, m_j in enumerate(meters):
        b_lim = (m_j.norm_bound * m_j.norm_bound) * (1.0 + 1e-12)
        c_s = stage_candidates[s_idx]
        for lo in range(0, n_cand, 2048):
            hi = min(lo + 2048, n_cand)
            x64 = c_s[lo:hi].to(dtype=torch.float64)
            st_ok = torch.isfinite(x64).all(dim=-1) & (x64.square().sum(dim=-1) <= b_lim) & m_j.numerical_ok
            all_rows_ok[lo:hi] = all_rows_ok[lo:hi] & st_ok

    cand_ar = torch.arange(n_cand, device=dev, dtype=torch.int64)
    n_cand_fill = torch.full((n_cand,), n_cand, device=dev, dtype=torch.int64)
    seed_idx_chunks: list[Tensor] = []
    seed_ok_chunks: list[Tensor] = []
    used = 0

    for ax in axes:
        if not ax.required or used >= budget_k:
            continue
        need = min(ax.min_feature_rows, budget_k - used)
        if need <= 0:
            continue
        avail_c = eligible_mask & flat_regime_ok & (flat_cell_ids == ax.cell_id) & (seeded_cnt == 0)
        k_take = min(need, n_cand)
        picks, _ = torch.topk(torch.where(avail_c, cand_ar, n_cand_fill), k=k_take, largest=False, sorted=True)
        if k_take < need:
            picks = torch.cat([picks, torch.full((need - k_take,), n_cand, device=dev, dtype=torch.int64)], dim=0)
        has_pick = picks < n_cand
        safe_p = picks.clamp(0, n_cand - 1)
        row_ok = all_rows_ok.index_select(0, safe_p)
        # Sequential parity: if a cell's earliest eligible row is invalid, subsequent picks in that cell stall
        bad_pick = has_pick & (~row_ok)
        prior_clean = bad_pick.to(dtype=torch.int64).cumsum(dim=0) == 0
        valid_p = has_pick & row_ok & prior_clean
        seeded_cnt.scatter_add_(0, safe_p, valid_p.to(dtype=torch.int64))
        seed_idx_chunks.append(torch.where(valid_p, picks, torch.full_like(picks, -1)))
        seed_ok_chunks.append(valid_p)
        used += need

    seeded = seeded_cnt > 0
    if not seed_idx_chunks:
        return seeded, torch.empty((0,), device=dev, dtype=torch.int64), torch.zeros((), device=dev, dtype=torch.int64)

    seed_idx_t = torch.cat(seed_idx_chunks, dim=0)
    seed_ok_t = torch.cat(seed_ok_chunks, dim=0)
    safe_all = seed_idx_t.clamp(0, n_cand - 1)
    for s_idx, m_j in enumerate(meters):
        m_j.update_batch(stage_candidates[s_idx].index_select(0, safe_all), accept=seed_ok_t)
    n_seeded_t = seeded.to(dtype=torch.int64).sum()
    return seeded, seed_idx_t, n_seeded_t
