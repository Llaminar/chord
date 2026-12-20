# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU 4-level calibration coverage audit core shared across build and public re-audit."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationAxisSpec
from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    _build_1d_bool_on_device,
    _build_1d_float64_on_device,
    _build_1d_int64_on_device,
    _strict_bool_scalar_tensor_v80,
    _symmetrize_safe_v80,
)
from chord_v80.calibration.execution_cert import evaluate_local_execution_certificate_v80
from chord_v80.calibration.histograms import accumulate_masked_histograms_gpu_v80, relative_mass_ratio_v80
from chord_v80.calibration.meter import MahalanobisSaturationMeterGPU
from chord_v80.calibration.packing import _accumulate_normalized_gram_gpu_v80, _extract_feature_rows_v80
from chord_v80.calibration.types import (
    CalibrationCoverageAuditV80,
    CalibrationTokenBatchV80,
    StageCoverageV80,
    StageFeatureProviderV80,
    UniversalCalibrationConfigV80,
)


@torch.no_grad()
def _audit_parts_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    axes: tuple[CalibrationAxisSpec, ...],
    taxonomy: mv80.VocabTaxonomyV80,
    cal_batches_flat: Sequence[CalibrationTokenBatchV80],
    target_batches_flat: Sequence[CalibrationTokenBatchV80],
    feature_provider: StageFeatureProviderV80,
    split_disjoint: bool,
    split_disjoint_ok: Tensor | None = None,
    meters_by_stage: Mapping[int, MahalanobisSaturationMeterGPU] | None = None,
    precomputed_stage_reports: Sequence[StageCoverageV80] | None = None,
    residual_candidates_by_stage: Mapping[int, tuple[Tensor, Tensor | None]] | None = None,
    selected_feature_mask: Tensor | None = None,
    selected_feature_indices: Tensor | None = None,
    selected_feature_masks_by_stage: Mapping[int, Tensor] | None = None,
    selected_feature_indices_by_stage: Mapping[int, Tensor] | None = None,
    selection_numerical_ok_by_stage: Mapping[int, Tensor] | None = None,
    local_witnesses: Mapping[str, Any] | None = None,
    student_probability_probe: Callable[..., Any] | None = None,
    hedge_certificate_ok: Tensor | None = None,
    extra_cal_behavior_counts: Tensor | None = None,
    extra_tgt_behavior_counts: Tensor | None = None,
    extra_cal_transition_counts: Tensor | None = None,
    extra_tgt_transition_counts: Tensor | None = None,
    rollout_valid_ok: Tensor | None = None,
    phase: Literal["design", "validation", "frozen_eval"] = "design",
) -> CalibrationCoverageAuditV80:
    """Shared pure-GPU 4-level coverage audit core reused by BOTH `build_universal_calibration_v80`
    and `audit_calibration_coverage_v80` (`§4.4.3`, `B02`, `B05`, `B06`, `B08`, `B10`, `B19`)."""
    dev = cfg.resolved_device()
    n_cells = len(axes)
    n_beh = len(CANONICAL_BEHAVIOR_STATES_V80)
    n_trans = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
    stage_ids = cfg.resolved_stage_ids()
    rank_cap = cfg.resolved_spectral_rank_cap()

    if cfg.workspace_cap_bytes is not None and 32 * cfg.hidden_size * cfg.hidden_size > cfg.workspace_cap_bytes:
        raise ValueError(
            f"Single-stage FP64 4-matrix workspace ({32 * cfg.hidden_size * cfg.hidden_size} B) exceeds "
            f"workspace_cap_bytes ({cfg.workspace_cap_bytes} B)"
        )

    cal_hist = accumulate_masked_histograms_gpu_v80(
        cal_batches_flat, taxonomy, n_cells=n_cells, n_behaviors=n_beh, device=dev
    )
    tgt_hist = accumulate_masked_histograms_gpu_v80(
        target_batches_flat, taxonomy, n_cells=n_cells, n_behaviors=n_beh, device=dev
    )

    vocab_cal_mass = cal_hist["cluster_mass"]
    vocab_target_mass = tgt_hist["cluster_mass"]
    vocab_ratio = relative_mass_ratio_v80(vocab_target_mass, vocab_cal_mass)

    # Combine token-level behavioral state & transition counts with optional on-policy rollout evidence (`B10`)
    cal_beh_cnt = cal_hist["behavior_counts"]
    tgt_beh_cnt = tgt_hist["behavior_counts"]
    if extra_cal_behavior_counts is not None:
        cal_beh_cnt = cal_beh_cnt + extra_cal_behavior_counts.to(device=dev, dtype=torch.int64)
    if extra_tgt_behavior_counts is not None:
        tgt_beh_cnt = tgt_beh_cnt + extra_tgt_behavior_counts.to(device=dev, dtype=torch.int64)
    cal_beh_den = cal_beh_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tgt_beh_den = tgt_beh_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    beh_cal_mass = torch.where(
        cal_beh_cnt.sum() > 0,
        cal_beh_cnt.to(dtype=torch.float64) / cal_beh_den,
        torch.zeros((n_beh,), device=dev, dtype=torch.float64),
    )
    beh_target_mass = torch.where(
        tgt_beh_cnt.sum() > 0,
        tgt_beh_cnt.to(dtype=torch.float64) / tgt_beh_den,
        torch.zeros((n_beh,), device=dev, dtype=torch.float64),
    )
    beh_ratio = relative_mass_ratio_v80(beh_target_mass, beh_cal_mass)

    cal_tr_cnt = cal_hist["transition_counts"]
    tgt_tr_cnt = tgt_hist["transition_counts"]
    if extra_cal_transition_counts is not None:
        cal_tr_cnt = cal_tr_cnt + extra_cal_transition_counts.to(device=dev, dtype=torch.int64)
    if extra_tgt_transition_counts is not None:
        tgt_tr_cnt = tgt_tr_cnt + extra_tgt_transition_counts.to(device=dev, dtype=torch.int64)
    cal_tr_den = cal_tr_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tgt_tr_den = tgt_tr_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tr_cal_mass = torch.where(
        cal_tr_cnt.sum() > 0,
        cal_tr_cnt.to(dtype=torch.float64) / cal_tr_den,
        torch.zeros((n_trans,), device=dev, dtype=torch.float64),
    )
    tr_tgt_mass = torch.where(
        tgt_tr_cnt.sum() > 0,
        tgt_tr_cnt.to(dtype=torch.float64) / tgt_tr_den,
        torch.zeros((n_trans,), device=dev, dtype=torch.float64),
    )
    tr_ratio = relative_mass_ratio_v80(tr_tgt_mass, tr_cal_mass)

    # Vocabulary exposure floors (`v_j >= gamma_j`, §4.6.3; 100% pure-device, zero CPU `lift_fresh`!)
    if cfg.exposure_floors:
        n_ef = len(cfg.exposure_floors)
        if n_ef == int(vocab_cal_mass.numel()):
            gamma_t = _build_1d_float64_on_device(cfg.exposure_floors, dev)
            exposure_floor_ok = (vocab_cal_mass >= gamma_t - 1e-12).all()
        else:
            exposure_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        exposure_floor_ok = cal_hist["total_tokens"] > 0

    # Per-cell mandatory quota (`min_feature_rows`) & post-tokenization length regime enforcement (`B05`, 0 lift_fresh!)
    cell_counts = cal_hist["cell_counts"]
    min_tok_t = _build_1d_int64_on_device([ax.min_tokens for ax in axes], dev)
    max_tok_t = _build_1d_int64_on_device([ax.max_tokens for ax in axes], dev)
    min_rows_t = _build_1d_int64_on_device([ax.min_feature_rows for ax in axes], dev)
    req_cell_mask = _build_1d_bool_on_device([ax.required for ax in axes], dev)

    regime_cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
    all_cal_c_ids: list[Tensor] = []
    all_cal_regime_ok: list[Tensor] = []
    for b in cal_batches_flat:
        b_mask = b.attention_mask.to(device=dev, dtype=torch.bool)
        b_lens = b_mask.to(dtype=torch.int64).sum(dim=1)  # [B]
        b_c = b.cell_ids.to(device=dev, dtype=torch.int64).clamp(0, n_cells - 1)  # [B, T]
        lo_c = min_tok_t.index_select(0, b_c.reshape(-1)).reshape_as(b_c)
        hi_c = max_tok_t.index_select(0, b_c.reshape(-1)).reshape_as(b_c)
        len_exp = b_lens.unsqueeze(1).expand_as(b_c)
        reg_ok_tok = b_mask & (len_exp >= lo_c) & (len_exp <= hi_c)
        regime_cell_counts.scatter_add_(0, b_c.reshape(-1), reg_ok_tok.to(dtype=torch.int64).reshape(-1))
        all_cal_c_ids.append(b_c.reshape(-1))
        all_cal_regime_ok.append(reg_ok_tok.reshape(-1))

    flat_cal_c = torch.cat(all_cal_c_ids, dim=0) if all_cal_c_ids else torch.zeros((0,), device=dev, dtype=torch.int64)
    flat_cal_reg = (
        torch.cat(all_cal_regime_ok, dim=0) if all_cal_regime_ok else torch.zeros((0,), device=dev, dtype=torch.bool)
    )

    # Track selected regime-valid rows per cell if an active selection mask is available (`B05` / `B06`)!
    eff_sel_mask = selected_feature_mask
    if eff_sel_mask is None and selected_feature_masks_by_stage:
        # Intersection of per-stage selected masks (conservative minimum cell coverage across all stages)
        stage_masks_list = [
            selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool)
            for sid in stage_ids
            if sid in selected_feature_masks_by_stage
        ]
        if stage_masks_list:
            eff_sel_mask = stage_masks_list[0].clone()
            for sm_i in stage_masks_list[1:]:
                eff_sel_mask = eff_sel_mask & sm_i
    if eff_sel_mask is not None and int(eff_sel_mask.numel()) == int(flat_cal_c.numel()):
        sel_m_dev = eff_sel_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        selected_cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
        selected_cell_counts.scatter_add_(0, flat_cal_c, (flat_cal_reg & sel_m_dev).to(dtype=torch.int64))
    else:
        selected_cell_counts = regime_cell_counts

    if not cfg.require_all_cells:
        req_cells_ok = torch.ones((), device=dev, dtype=torch.bool)
    else:
        req_cells_ok = (
            (~req_cell_mask) | ((regime_cell_counts >= min_rows_t) & (selected_cell_counts >= min_rows_t))
        ).all()

    vocab_mult_ok = torch.isfinite(vocab_ratio).all() & (vocab_ratio <= float(cfg.vocab_multiplier_max) + 1e-12).all()

    # Optional student tokenwise probability-floor probe (`§4.6.5`, `floorKL`, strict bool & bound check `B08`!)
    prob_floor_ok: Tensor | None = None
    prob_floor_bound: Tensor | None = None
    direct_bregman_kl: Tensor | None = None
    probe_num_ok = torch.ones((), device=dev, dtype=torch.bool)
    if student_probability_probe is not None:
        p_res = student_probability_probe(target_batches_flat, taxonomy, cfg)
        if isinstance(p_res, Mapping) and "probability_floor_ok" in p_res:
            pf_v, pf_type_ok = _strict_bool_scalar_tensor_v80(p_res["probability_floor_ok"], dev)
            prob_floor_ok = pf_v & pf_type_ok
            probe_num_ok = probe_num_ok & pf_type_ok
            if "numerical_ok" in p_res:
                pn_v, pn_type_ok = _strict_bool_scalar_tensor_v80(p_res["numerical_ok"], dev)
                probe_num_ok = probe_num_ok & pn_v & pn_type_ok
                prob_floor_ok = prob_floor_ok & pn_v & pn_type_ok
            if "mean_direct_bregman_kl" in p_res and p_res["mean_direct_bregman_kl"] is not None:
                d_raw = p_res["mean_direct_bregman_kl"]
                if isinstance(d_raw, Tensor) and d_raw.ndim == 0 and d_raw.is_floating_point():
                    direct_bregman_kl = d_raw.to(device=dev, dtype=torch.float64)
                    d_ok = torch.isfinite(direct_bregman_kl) & (direct_bregman_kl >= -1e-12)
                elif isinstance(d_raw, (int, float)) and not isinstance(d_raw, bool):
                    direct_bregman_kl = torch.full((), float(d_raw), device=dev, dtype=torch.float64)
                    d_ok = torch.isfinite(direct_bregman_kl) & (direct_bregman_kl >= -1e-12)
                else:
                    direct_bregman_kl = torch.full((), float("nan"), device=dev, dtype=torch.float64)
                    d_ok = torch.zeros((), device=dev, dtype=torch.bool)
                probe_num_ok = probe_num_ok & d_ok
                prob_floor_ok = prob_floor_ok & d_ok
            if "mean_floor_kl_bound" in p_res and p_res["mean_floor_kl_bound"] is not None:
                b_raw = p_res["mean_floor_kl_bound"]
                if isinstance(b_raw, Tensor) and b_raw.ndim == 0 and b_raw.is_floating_point():
                    prob_floor_bound = b_raw.to(device=dev, dtype=torch.float64)
                    b_shape_ok = torch.ones((), device=dev, dtype=torch.bool)
                elif isinstance(b_raw, (int, float)) and not isinstance(b_raw, bool):
                    prob_floor_bound = torch.full((), float(b_raw), device=dev, dtype=torch.float64)
                    b_shape_ok = torch.ones((), device=dev, dtype=torch.bool)
                else:
                    prob_floor_bound = torch.full((), float("nan"), device=dev, dtype=torch.float64)
                    b_shape_ok = torch.zeros((), device=dev, dtype=torch.bool)
            # B08: Reject NaN/neg bounds; when prob_floor_ok, require finite bound >= direct KL
                b_not_nan_neg = b_shape_ok & (~torch.isnan(prob_floor_bound)) & (prob_floor_bound >= 0.0)
                b_cert_ok = b_not_nan_neg & torch.isfinite(prob_floor_bound)
                if direct_bregman_kl is not None:
                    b_cert_ok = b_cert_ok & (prob_floor_bound + 1e-12 >= direct_bregman_kl)
                probe_num_ok = probe_num_ok & b_not_nan_neg & ((~prob_floor_ok) | b_cert_ok)
                prob_floor_ok = prob_floor_ok & b_cert_ok
            elif cfg.require_probability_floors:
                # B08 completeness: when probability floors are required, require finite bound AND direct KL evidence!
                probe_num_ok = probe_num_ok & (~prob_floor_ok)
                prob_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
            if cfg.require_probability_floors and direct_bregman_kl is None:
                probe_num_ok = probe_num_ok & (~prob_floor_ok)
                prob_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            raise ValueError("student_probability_probe must return a Mapping with 'probability_floor_ok'")

    vocabulary_ok = (
        cal_hist["ids_ok"] & tgt_hist["ids_ok"] & exposure_floor_ok & vocab_mult_ok & req_cells_ok & probe_num_ok
    )
    if cfg.require_probability_floors:
        if prob_floor_ok is None:
            vocabulary_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            vocabulary_ok = vocabulary_ok & prob_floor_ok

    # Behavioral coverage check: marginal states AND actual `(prev, next)` transitions + rollout validity (`B10`)!
    beh_mult_ok = torch.isfinite(beh_ratio).all() & (beh_ratio <= float(cfg.behavior_multiplier_max) + 1e-12).all()
    tr_mult_ok = torch.isfinite(tr_ratio).all() & (tr_ratio <= float(cfg.behavior_multiplier_max) + 1e-12).all()
    if cfg.required_behavior_ids:
        req_b_mask = _build_1d_bool_on_device([i in set(cfg.required_behavior_ids) for i in range(n_beh)], dev)
        req_b_ok = ((~req_b_mask) | (cal_beh_cnt > 0)).all()
    else:
        req_b_ok = torch.ones((), device=dev, dtype=torch.bool)
    if cfg.required_transition_ids:
        req_tr_mask = _build_1d_bool_on_device([i in set(cfg.required_transition_ids) for i in range(n_trans)], dev)
        req_tr_ok = ((~req_tr_mask) | (cal_tr_cnt > 0)).all()
    else:
        req_tr_ok = torch.ones((), device=dev, dtype=torch.bool)
    ro_ok = (
        rollout_valid_ok.to(device=dev, dtype=torch.bool).reshape(())
        if rollout_valid_ok is not None
        else torch.ones((), device=dev, dtype=torch.bool)
    )
    behavioral_ok = beh_mult_ok & tr_mult_ok & req_b_ok & req_tr_ok & ro_ok

    # Per-stage Mahalanobis + Ky Fan + generalized spectral audit across all configured stages (streamed 1-by-1!)
    stage_reports: list[StageCoverageV80] = []
    all_spectral_ok = torch.ones((), device=dev, dtype=torch.bool)
    all_num_ok = cal_hist["ids_ok"] & tgt_hist["ids_ok"] & probe_num_ok & ro_ok
    prechecked_witness_gram_ok = torch.ones((), device=dev, dtype=torch.bool)
    precomputed_audited_energy_cal: dict[int, Tensor] = {}

    if precomputed_stage_reports is not None:
        stage_reports = list(precomputed_stage_reports)
        for s_r in stage_reports:
            all_spectral_ok = all_spectral_ok & s_r.coverage_ok
            all_num_ok = all_num_ok & s_r.numerical_ok
    else:
        for sid in stage_ids:
            owns_meter = False
            if meters_by_stage is not None and sid in meters_by_stage:
                meter = meters_by_stage[sid]
                meter.refresh()
            else:
                owns_meter = True
                meter = MahalanobisSaturationMeterGPU(
                    cfg.hidden_size,
                    device=dev,
                    mu=cfg.ridge_mu,
                    delta=cfg.innovation_delta,
                    norm_bound=cfg.feature_norm_bound,
                    refresh_every=cfg.refresh_every,
                    inverse_residual_tol=cfg.inverse_residual_tol,
                    max_condition_bound=cfg.max_condition_bound,
                    self_test_only=cfg.self_test_only,
                )
                # Replay exact committed selection order when persisted (`B06`)
                st_idx_seq: Tensor | None = None
                if selected_feature_indices_by_stage is not None and sid in selected_feature_indices_by_stage:
                    st_idx_seq = selected_feature_indices_by_stage[sid].to(device=dev, dtype=torch.int64).reshape(-1)
                elif selected_feature_indices is not None:
                    st_idx_seq = selected_feature_indices.to(device=dev, dtype=torch.int64).reshape(-1)

                st_sel_mask: Tensor | None = None
                if selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage:
                    st_sel_mask = selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(-1)
                elif selected_feature_mask is not None:
                    st_sel_mask = selected_feature_mask.to(device=dev, dtype=torch.bool).reshape(-1)

                if st_idx_seq is not None and int(st_idx_seq.numel()) > 0:
                    r_parts: list[Tensor] = []
                    m_parts: list[Tensor] = []
                    for b in cal_batches_flat:
                        rows, vmask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                        r_parts.append(rows)
                        m_parts.append(vmask)
                    all_rows = torch.cat(r_parts, dim=0)
                    all_vmask = torch.cat(m_parts, dim=0)
                    n_tot_r = int(all_rows.shape[0])
                    if n_tot_r > 0:
                        for k_i in range(int(st_idx_seq.numel())):
                            idx_k = st_idx_seq[k_i]
                            valid_k = (idx_k >= 0) & (idx_k < n_tot_r)
                            safe_idx = idx_k.clamp(0, n_tot_r - 1).reshape(1)
                            row_k = all_rows.index_select(0, safe_idx)[0]
                            vm_k = all_vmask.index_select(0, safe_idx)[0]
                            meter.update(row_k, accept=valid_k & vm_k)
                    del all_rows, all_vmask, r_parts, m_parts
                else:
                    row_offset = 0
                    added = 0
                    for b in cal_batches_flat:
                        rows, vmask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                        n_b = int(rows.shape[0])
                        if st_sel_mask is not None and row_offset + n_b <= int(st_sel_mask.numel()):
                            use_mask = vmask & st_sel_mask[row_offset : row_offset + n_b]
                            for r_i in range(n_b):
                                meter.update(rows[r_i], accept=use_mask[r_i])
                        else:
                            if added < cfg.max_selected_feature_rows:
                                n_r = min(n_b, cfg.max_selected_feature_rows - added)
                                for r_i in range(n_r):
                                    meter.update(rows[r_i], accept=vmask[r_i])
                                added += n_r
                        row_offset += n_b
                meter.refresh()
                # Preserve any selection-time numerical failure (e.g. rejected over-norm / NaN candidate, `B06`)!
                if selection_numerical_ok_by_stage is not None and sid in selection_numerical_ok_by_stage:
                    meter.numerical_ok.logical_and_(
                        selection_numerical_ok_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(())
                    )

            # Scan residual candidate leverage if supplied, else scan unselected cal rows (design) or target rows
            if residual_candidates_by_stage is not None and sid in residual_candidates_by_stage:
                rc_feats, rc_mask = residual_candidates_by_stage[sid]
                raw_max_lev = meter.scan_max_leverage(rc_feats, valid_mask=rc_mask, chunk_size=cfg.candidate_chunk_size)
            elif phase == "design" and (
                selected_feature_mask is not None
                or (selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage)
            ):
                st_sel_mask_r = (
                    selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(-1)
                    if (selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage)
                    else selected_feature_mask.to(device=dev, dtype=torch.bool).reshape(-1)  # type: ignore[union-attr]
                )
                best_lv = torch.zeros((), device=dev, dtype=torch.float64)
                any_t = torch.zeros((), device=dev, dtype=torch.bool)
                r_off = 0
                for b in cal_batches_flat:
                    c_rows, c_mask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                    n_b = int(c_rows.shape[0])
                    rem_m = c_mask & (~st_sel_mask_r[r_off : r_off + n_b])
                    lv_b = meter.scan_max_leverage(c_rows, valid_mask=rem_m, chunk_size=cfg.candidate_chunk_size)
                    best_lv = torch.maximum(best_lv, lv_b)
                    any_t.logical_or_(~meter.last_pool_exhausted)
                    r_off += n_b
                meter.last_pool_exhausted = ~any_t
                raw_max_lev = best_lv
            else:
                best_lv = torch.zeros((), device=dev, dtype=torch.float64)
                any_t = torch.zeros((), device=dev, dtype=torch.bool)
                for b in target_batches_flat:
                    t_rows, t_mask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                    lv_b = meter.scan_max_leverage(t_rows, valid_mask=t_mask, chunk_size=cfg.candidate_chunk_size)
                    best_lv = torch.maximum(best_lv, lv_b)
                    any_t.logical_or_(~meter.last_pool_exhausted)
                meter.last_pool_exhausted = ~any_t
                raw_max_lev = best_lv

            q_gram, _, q_ok = _accumulate_normalized_gram_gpu_v80(
                target_batches_flat, sid, feature_provider, hidden_size=cfg.hidden_size, device=dev
            )
            sp = meter.spectral_audit(
                q_gram,
                rank_cap=rank_cap,
                jacobi_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            # B01: Exact elementwise Gram match & audited energy (`B19`-safe: 8 B/stage)
            if local_witnesses is not None:
                p_norm_live, _, _ = meter.normalized_gram_and_mu()
                w_cal_map = local_witnesses.get("stage_cal_grams", {})
                w_feat_map = local_witnesses.get("stage_features", {})
                w_probe_map = local_witnesses.get("stage_probes", {})
                w_wts = local_witnesses.get("weights")
                if sid in w_cal_map and sid in w_feat_map and sid in w_probe_map and isinstance(w_wts, Tensor):
                    p_sup = w_cal_map[sid].to(device=dev, dtype=torch.float64)
                    f_sup = w_feat_map[sid].to(device=dev, dtype=torch.float64)
                    d_sup = w_probe_map[sid].to(device=dev, dtype=torch.float64)
                    wt_sup = w_wts.to(device=dev, dtype=torch.float64).reshape(-1)
                    if (
                        p_sup.shape == p_norm_live.shape
                        and f_sup.ndim == 2
                        and int(f_sup.shape[1]) == cfg.hidden_size
                        and int(f_sup.shape[0]) == int(wt_sup.numel())
                        and d_sup.ndim == 2
                        and int(d_sup.shape[1]) == cfg.hidden_size
                    ):
                        p_sup_s = _symmetrize_safe_v80(
                            torch.where(torch.isfinite(p_sup), p_sup, torch.zeros_like(p_sup))
                        )
                        p_err_l = (p_sup_s - p_norm_live).abs().amax()
                        p_tol = 1e-9 * p_norm_live.abs().amax() + 1e-30
                        f_ok_l = torch.isfinite(f_sup).all() & torch.isfinite(wt_sup).all() & (wt_sup >= 0.0).all()
                        f_s = torch.where(f_ok_l, f_sup, torch.zeros_like(f_sup))
                        wt_s = torch.where(f_ok_l, wt_sup, torch.zeros_like(wt_sup))
                        q_wit = _symmetrize_safe_v80((f_s * wt_s.unsqueeze(-1)).transpose(0, 1) @ f_s)
                        q_err_l = (q_wit - q_gram).abs().amax()
                        q_tol = 1e-9 * q_gram.abs().amax() + 1e-30
                        d_ok_l = torch.isfinite(d_sup).all()
                        d_s = torch.where(d_ok_l, d_sup, torch.zeros_like(d_sup))
                        precomputed_audited_energy_cal[sid] = ((d_s @ p_norm_live) * d_s).sum() + float(
                            cfg.hidden_size
                        ) * p_err_l * d_s.square().sum()
                        prechecked_witness_gram_ok = (
                            prechecked_witness_gram_ok
                            & torch.isfinite(p_sup).all()
                            & f_ok_l
                            & d_ok_l
                            & (p_err_l <= p_tol)
                            & (q_err_l <= q_tol)
                        )
                    else:
                        prechecked_witness_gram_ok = torch.zeros((), device=dev, dtype=torch.bool)
                else:
                    prechecked_witness_gram_ok = torch.zeros((), device=dev, dtype=torch.bool)
                del p_norm_live

            ms = meter.summary()
            norm_max_lev = ms["weight_sum"] * raw_max_lev
            st_num_ok = ms["numerical_ok"] & q_ok & sp["numerical_ok"]
            st_cov_ok = (
                st_num_ok
                & (ms["n_selected"] > 0)
                & (raw_max_lev <= float(cfg.innovation_delta) + 1e-12)
                & (sp["tail_fraction"] <= float(cfg.max_tail_fraction) + 1e-12)
            )
            if cfg.spectral_multiplier_max is not None:
                st_cov_ok = st_cov_ok & (sp["kappa_upper"] <= float(cfg.spectral_multiplier_max) + 1e-12)
            if cfg.spectral_additive_max is not None:
                st_cov_ok = st_cov_ok & (sp["additive_allowance"] <= float(cfg.spectral_additive_max) + 1e-12)

            all_spectral_ok = all_spectral_ok & st_cov_ok
            all_num_ok = all_num_ok & st_num_ok

            stage_reports.append(
                StageCoverageV80(
                    stage_id=sid,
                    n_selected=ms["n_selected"],
                    weight_sum=ms["weight_sum"],
                    log_det=ms["log_det"],
                    log_gain=ms["log_gain"],
                    potential_upper=ms["potential_upper"],
                    max_lev=raw_max_lev,
                    high_innovation_count=ms["high_innovation_count"],
                    inverse_residual=ms["inverse_residual"],
                    condition_bound=ms["condition_bound"],
                    kappa_est=sp["kappa_est"],
                    spectral_95_rank=sp["spectral_95_rank"],
                    retained_rank=sp["retained_rank"],
                    trace_total=sp["trace_total"],
                    tail_trace=sp["tail_trace"],
                    tail_fraction=sp["tail_fraction"],
                    additive_allowance=sp["additive_allowance"],
                    eig_residual=sp["eig_residual"],
                    eig_orth_error=sp["eig_orth_error"],
                    numerical_ok=st_num_ok,
                    coverage_ok=st_cov_ok,
                    raw_information_mu=ms["raw_information_mu"],
                    normalized_mu=sp["normalized_mu"],
                    normalized_max_lev=norm_max_lev,
                    candidate_pool_exhausted=ms["last_pool_exhausted"],
                    kappa_upper=sp["kappa_upper"],
                    spectral_slack_allowance=sp["slack_allowance"],
                    dom_verified=sp["dom_verified"],
                    audited_cal_gram_trace=sp["audited_cal_gram_trace"],
                    audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
                    audited_cal_gram_proj=sp["audited_cal_gram_proj"],
                    audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
                    audited_target_gram_proj=sp["audited_target_gram_proj"],
                )
            )
            del q_gram, sp, ms
            if owns_meter:
                del meter

    split_ok_t = torch.full((), bool(split_disjoint), device=dev, dtype=torch.bool)
    if split_disjoint_ok is not None:
        split_ok_t = split_ok_t & split_disjoint_ok.to(device=dev, dtype=torch.bool)
    coverage_ok = vocabulary_ok & behavioral_ok & all_spectral_ok & all_num_ok & split_ok_t

    # Level 3: Optional execution-level local envelope & terminal KL certificate (`hubTransfer`)
    local_ok: Tensor | None = None
    diameter_ok: Tensor | None = None
    source_budget: Tensor | None = None
    terminal_kl_upper: Tensor | None = None
    exec_cert_ok: Tensor | None = None
    if local_witnesses is not None:
        ex_res = evaluate_local_execution_certificate_v80(
            local_witnesses,
            stage_reports,
            vocab_cal_mass=vocab_cal_mass,
            vocab_ratio=vocab_ratio,
            behavior_cal_mass=beh_cal_mass,
            behavior_ratio=beh_ratio,
            cfg=cfg,
            coverage_ok=coverage_ok,
            vocab_target_mass=vocab_target_mass,
            behavior_target_mass=beh_target_mass,
            prechecked_witness_gram_ok=prechecked_witness_gram_ok if precomputed_stage_reports is None else None,
            precomputed_audited_energy_cal=precomputed_audited_energy_cal
            if precomputed_stage_reports is None
            else None,
        )
        local_ok = ex_res["local_ok"]
        diameter_ok = ex_res["diameter_ok"]
        source_budget = ex_res["source_budget"]
        terminal_kl_upper = ex_res["terminal_kl_upper"]
        exec_cert_ok = ex_res["execution_certificate_ok"]
    elif cfg.require_local_certificate:
        exec_cert_ok = torch.zeros((), device=dev, dtype=torch.bool)

    return CalibrationCoverageAuditV80(
        vocab_cal_mass=vocab_cal_mass,
        vocab_target_mass=vocab_target_mass,
        behavior_cal_mass=beh_cal_mass,
        behavior_target_mass=beh_target_mass,
        vocab_ratio=vocab_ratio,
        behavior_ratio=beh_ratio,
        cell_counts=cell_counts,
        exposure_floor_ok=exposure_floor_ok,
        probability_floor_ok=prob_floor_ok,
        vocabulary_ok=vocabulary_ok,
        behavioral_ok=behavioral_ok,
        spectral_ok=all_spectral_ok,
        numerical_ok=all_num_ok,
        stage_reports=tuple(stage_reports),
        local_ok=local_ok,
        diameter_ok=diameter_ok,
        source_budget=source_budget,
        terminal_kl_upper=terminal_kl_upper,
        hedge_certificate_ok=hedge_certificate_ok,
        split_disjoint=bool(split_disjoint),
        coverage_ok=coverage_ok,
        execution_certificate_ok=exec_cert_ok,
        phase=phase,
        student_prob_floor_bound=prob_floor_bound,
        student_direct_bregman_kl=direct_bregman_kl,
        regime_cell_counts=regime_cell_counts,
        selected_cell_counts=selected_cell_counts,
        required_cells_ok=req_cells_ok,
        behavior_cal_transition_counts=cal_tr_cnt,
        behavior_target_transition_counts=tgt_tr_cnt,
        behavior_transition_ratio=tr_ratio,
        split_disjoint_ok=split_ok_t,
    )
