# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Factored orchestration phases for `build_universal_calibration_v80`:
on-policy rollout collection, bounded-workspace active spectral selection, and Hedge weighting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationAxisSpec, CalibrationRecordV80
from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    _build_1d_float64_on_device,
    _build_1d_int64_on_device,
    _check_int,
    _is_fake_tensor_v80,
)
from chord_v80.calibration.fingerprints import (
    _batch_row_fp_host_v80,
    _fp_sets_disjoint_gpu_v80,
    _tensor_rows_fp_gpu_v80,
)
from chord_v80.calibration.meter import MahalanobisSaturationMeterGPU
from chord_v80.calibration.packing import (
    _accumulate_normalized_gram_gpu_v80,
    _extract_feature_rows_v80,
    _tokenize_text_strict_v80,
)
from chord_v80.calibration.selection import (
    _seed_mandatory_cell_rows_gpu_v80,
    greedy_d_optimal_select_gpu_v80,
    hedge_catalog_v80,
)
from chord_v80.calibration.splits import canonical_text_v80
from chord_v80.calibration.types import (
    CalibrationTokenBatchV80,
    StageCoverageV80,
    StageFeatureProviderV80,
    TeacherRolloutProviderV80,
    UniversalCalibrationConfigV80,
)


@torch.no_grad()
def _collect_on_policy_rollouts_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    dev: torch.device,
    tokenizer: Any,
    cal_flat: Sequence[CalibrationTokenBatchV80],
    val_recs: Sequence[CalibrationRecordV80],
    eval_recs: Sequence[CalibrationRecordV80],
    tok_seqs: Mapping[str, Sequence[int]],
    prompt_tok_seqs: Mapping[str, Sequence[int]],
    ext_eval_tok_seqs: Sequence[Sequence[int]],
    probe_device_tensors: Sequence[Tensor],
    rollout_provider: TeacherRolloutProviderV80 | None,
    extra_disjoint_ok_t: Tensor,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, bool, Tensor]:
    """Collect and validate on-policy teacher rollouts with pure-GPU trajectory & leakage checks."""
    extra_cal_beh: Tensor | None = None
    extra_cal_trans: Tensor | None = None
    rollout_valid_ok: Tensor | None = None
    rollout_token_disjoint = True
    rollout_token_disjoint = True
    if rollout_provider is not None:
        n_beh = len(CANONICAL_BEHAVIOR_STATES_V80)
        n_tr = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
        extra_cal_beh = torch.zeros((n_beh,), device=dev, dtype=torch.int64)
        extra_cal_trans = torch.zeros((n_tr,), device=dev, dtype=torch.int64)
        rollout_valid_ok = torch.ones((), device=dev, dtype=torch.bool)
        gen = torch.Generator(device=dev) if (dev.type == "cpu" or torch.cuda.is_available()) else torch.Generator()
        gen.manual_seed(cfg.seed)

        # Pure-device transition LUT for independent `(prev_state, next_state)` transition verification (`B10`)!
        state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
        ro_trans_lut = torch.full((n_beh * n_beh,), -1, device=dev, dtype=torch.int64)
        for t_i, (s_nm, d_nm) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
            pos = state_to_idx[s_nm] * n_beh + state_to_idx[d_nm]
            ro_trans_lut[pos : pos + 1].fill_(t_i)

        # Build HELD-OUT (`val` + `eval` text AND separate `prompt` metadata + external eval!) pure-GPU
        # 93-bit algebraic fingerprint table (`B11`, `B18`: ZERO `.to("cpu")`, ZERO `_is_fake_tensor_v80` bypass!)
        heldout_fp_rows: list[tuple[int, int, int, int]] = []
        for hr in val_recs + eval_recs:
            heldout_fp_rows.append(_batch_row_fp_host_v80(tok_seqs[hr.record_id][: cfg.max_context_tokens]))
            if hr.record_id in prompt_tok_seqs:
                heldout_fp_rows.append(_batch_row_fp_host_v80(prompt_tok_seqs[hr.record_id][: cfg.max_context_tokens]))
            if hr.prompt is not None and hr.prompt.strip():
                p_norm_s = canonical_text_v80(hr.prompt)
                if p_norm_s:
                    p_n_ids = _tokenize_text_strict_v80(
                        tokenizer, p_norm_s, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
                    )
                    heldout_fp_rows.append(_batch_row_fp_host_v80(p_n_ids))
        for ext_seq in ext_eval_tok_seqs:
            if ext_seq:
                heldout_fp_rows.append(_batch_row_fp_host_v80(ext_seq[: cfg.max_context_tokens]))
        heldout_fp_gpu = (
            torch.tensor(heldout_fp_rows, device=dev, dtype=torch.int64)
            if heldout_fp_rows
            else torch.empty((0, 4), device=dev, dtype=torch.int64)
        )
        if probe_device_tensors:
            p_fps = [
                _tensor_rows_fp_gpu_v80(pt, max_len=cfg.max_context_tokens, device=dev) for pt in probe_device_tensors
            ]
            heldout_fp_gpu = torch.cat([heldout_fp_gpu] + p_fps, dim=0)

        for b in cal_flat:
            ro = rollout_provider(
                b,
                max_new_tokens=cfg.rollout_max_new_tokens,
                mode=cfg.rollout_mode,
                temperature=cfg.rollout_temperature,
                generator=gen,
            )
            for req_k in ("token_ids", "valid_mask", "prefix_state_ids", "transition_ids", "teacher_log_prob"):
                if req_k not in ro:
                    raise ValueError(f"rollout_provider missing required key {req_k!r}")
            r_toks = ro["token_ids"].to(device=dev, dtype=torch.int64)
            v_mask_b = ro["valid_mask"].to(device=dev, dtype=torch.bool)
            p_st = ro["prefix_state_ids"].to(device=dev, dtype=torch.int64)
            tr_ids = ro["transition_ids"].to(device=dev, dtype=torch.int64)
            t_lp = ro["teacher_log_prob"].to(device=dev, dtype=torch.float64)

            v_flat = v_mask_b.reshape(-1)
            tok_flat = r_toks.reshape(-1)
            st_flat = p_st.reshape(-1)
            tr_flat = tr_ids.reshape(-1)
            lp_flat = t_lp.reshape(-1)
            if not (
                int(v_flat.numel())
                == int(tok_flat.numel())
                == int(st_flat.numel())
                == int(tr_flat.numel())
                == int(lp_flat.numel())
            ):
                raise ValueError("rollout_provider tensors must have identical element counts")

            # B10: Independently verify EVERY supplied `transition_ids` against actual `(prev_state, next_state)`
            # trajectory AND require `tr == -1` whenever a valid position has an INVALID predecessor (`orphan_valid`),
            # AND gate `t >= 1` transition accumulation strictly on `pair_valid`!
            p2d = p_st if p_st.ndim == 2 else p_st.reshape(1, -1)
            tr2d = tr_ids if tr_ids.ndim == 2 else tr_ids.reshape(1, -1)
            vm2d = v_mask_b if v_mask_b.ndim == 2 else v_mask_b.reshape(1, -1)
            tr_consist_ok = torch.ones((), device=dev, dtype=torch.bool)
            tr_acc_2d = torch.zeros_like(vm2d, dtype=torch.bool)
            if int(p2d.shape[1]) >= 1:
                st0 = p2d[:, 0].clamp(0, n_beh - 1)
                exp_tr0_prompt = ro_trans_lut.index_select(0, st0)  # 0 * n_beh + st0
                if int(p2d.shape[0]) == int(b.behavior_ids.shape[0]):
                    b_att = b.attention_mask.to(device=dev, dtype=torch.int64)
                    last_pos = (b_att.sum(dim=1) - 1).clamp(0, int(b.behavior_ids.shape[1]) - 1)
                    b_end = (
                        b.behavior_ids.to(device=dev, dtype=torch.int64)
                        .gather(1, last_pos.unsqueeze(1))
                        .squeeze(1)
                        .clamp(0, n_beh - 1)
                    )
                    exp_tr0_batch = ro_trans_lut.index_select(0, b_end * n_beh + st0)
                else:
                    exp_tr0_batch = exp_tr0_prompt
                tr0_match = (tr2d[:, 0] == exp_tr0_prompt) | (tr2d[:, 0] == exp_tr0_batch) | (tr2d[:, 0] == -1)
                tr_consist_ok = tr_consist_ok & ((~vm2d[:, 0]) | tr0_match).all()
                tr_acc_2d[:, 0] = vm2d[:, 0]
            if int(p2d.shape[1]) >= 2:
                prev_s = p2d[:, :-1].clamp(0, n_beh - 1)
                next_s = p2d[:, 1:].clamp(0, n_beh - 1)
                exp_rest = ro_trans_lut.index_select(0, (prev_s * n_beh + next_s).reshape(-1)).reshape_as(prev_s)
                pair_valid = vm2d[:, :-1] & vm2d[:, 1:]
                orphan_valid = (~vm2d[:, :-1]) & vm2d[:, 1:]
                rest_ok = torch.where(
                    pair_valid,
                    tr2d[:, 1:] == exp_rest,
                    torch.where(orphan_valid, tr2d[:, 1:] == -1, torch.ones_like(pair_valid)),
                )
                tr_consist_ok = tr_consist_ok & rest_ok.all()
                tr_acc_2d[:, 1:] = pair_valid

            ro_step_ok = (
                tr_consist_ok
                & ((~v_flat) | (torch.isfinite(lp_flat) & (lp_flat <= 1e-6))).all()
                & ((~v_flat) | ((tok_flat >= 0) & (tok_flat < cfg.vocab_size))).all()
                & ((~v_flat) | ((st_flat >= 0) & (st_flat < n_beh))).all()
                & ((~v_flat) | ((tr_flat >= -1) & (tr_flat < n_tr))).all()
            )
            rollout_valid_ok = rollout_valid_ok & ro_step_ok

            v_int = v_flat.to(dtype=torch.int64)
            extra_cal_beh.scatter_add_(0, st_flat.clamp(0, n_beh - 1), v_int)
            # Only accumulate transitions verified consistent with valid state pairs (`B10`)!
            tr_valid = tr_acc_2d.reshape(-1) & tr_consist_ok & (tr_flat >= 0) & (tr_flat < n_tr)
            extra_cal_trans.scatter_add_(0, tr_flat.clamp(0, n_tr - 1), tr_valid.to(dtype=torch.int64))

            # Fail-closed pure-GPU check: generated rollout token sequences MUST NOT match val/eval text,
            # separate prompt metadata, or external eval (`B10`, `B11`, `B18`: ZERO `.to("cpu")`!)
            ro_fp = _tensor_rows_fp_gpu_v80(r_toks, valid_mask=v_mask_b, max_len=cfg.max_context_tokens, device=dev)
            ro_disj_t = _fp_sets_disjoint_gpu_v80(ro_fp, heldout_fp_gpu, ignore_zero_len=True)
            extra_disjoint_ok_t = extra_disjoint_ok_t & ro_disj_t
            if dev.type == "cpu" and not _is_fake_tensor_v80(ro_disj_t) and not bool(ro_disj_t.item()):
                rollout_token_disjoint = False
                raise ValueError(
                    "On-policy rollout generated token sequence matches held-out val/eval split "
                    "(leakage rejected fail-closed!)"
                )

    return extra_cal_beh, extra_cal_trans, rollout_valid_ok, rollout_token_disjoint, extra_disjoint_ok_t


@torch.no_grad()
def _run_active_spectral_selection_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    ax_tup: tuple[CalibrationAxisSpec, ...],
    dev: torch.device,
    cal_flat: Sequence[CalibrationTokenBatchV80],
    ref_flat: Sequence[CalibrationTokenBatchV80],
    feature_provider: StageFeatureProviderV80,
    active_selection_budget: int | None,
) -> dict[str, Any]:
    """Execute bounded-workspace joint or 1-meter streamed Mahalanobis D-optimal active selection."""
    # Active Mahalanobis spectral selection with bounded workspace & stage streaming (`§2.15.5`, `B05`/`B06`/`B19`)
    stage_ids = cfg.resolved_stage_ids()
    n_stages = len(stage_ids)
    n_cand_rows = sum(int(b.input_ids.numel()) for b in cal_flat)
    eff_budget = (
        min(cfg.max_selected_feature_rows, n_cand_rows)
        if active_selection_budget is None
        else min(
            _check_int(active_selection_budget, "active_selection_budget", min_val=0),
            cfg.max_selected_feature_rows,
            n_cand_rows,
        )
    )

    # Workspace budget check (`B19`): verify single-stage workspace fits inside `workspace_cap_bytes`!
    effective_cap = cfg.workspace_cap_bytes if cfg.workspace_cap_bytes is not None else cfg.matrix_ledger_cap_bytes
    single_stage_min_ws = 32 * cfg.hidden_size * cfg.hidden_size
    if cfg.workspace_cap_bytes is not None and single_stage_min_ws > cfg.workspace_cap_bytes:
        raise ValueError(
            f"Single-stage FP64 4-matrix workspace ({single_stage_min_ws} B) exceeds "
            f"workspace_cap_bytes ({cfg.workspace_cap_bytes} B)"
        )
    joint_est_bytes = n_stages * (single_stage_min_ws + 8 * n_cand_rows * cfg.hidden_size)
    use_stage_streaming = (joint_est_bytes > effective_cap) and (n_stages > 1)

    # Precompute flat cell IDs & regime validity flags on device for mandatory per-cell quota seeding (`B05`)!
    min_tok_t = _build_1d_int64_on_device([ax.min_tokens for ax in ax_tup], dev)
    max_tok_t = _build_1d_int64_on_device([ax.max_tokens for ax in ax_tup], dev)
    cal_c_list: list[Tensor] = []
    cal_reg_list: list[Tensor] = []
    for b in cal_flat:
        bm = b.attention_mask.to(device=dev, dtype=torch.bool)
        bl = bm.to(dtype=torch.int64).sum(dim=1)
        bc = b.cell_ids.to(device=dev, dtype=torch.int64).clamp(0, len(ax_tup) - 1)
        lo_c = min_tok_t.index_select(0, bc.reshape(-1)).reshape_as(bc)
        hi_c = max_tok_t.index_select(0, bc.reshape(-1)).reshape_as(bc)
        le_c = bl.unsqueeze(1).expand_as(bc)
        cal_c_list.append(bc.reshape(-1))
        cal_reg_list.append((bm & (le_c >= lo_c) & (le_c <= hi_c)).reshape(-1))
    flat_cal_c = torch.cat(cal_c_list, dim=0)
    flat_cal_reg = torch.cat(cal_reg_list, dim=0)

    selected_feature_mask_shared: Tensor | None = None
    selected_feature_indices_shared: Tensor | None = None
    selected_masks_by_stage: dict[int, Tensor] | None = None
    selected_indices_by_stage: dict[int, Tensor] | None = None
    selection_num_ok_by_stage: dict[int, Tensor] = {}
    precomputed_stage_reports: list[StageCoverageV80] | None = None
    meters_by_stage_for_audit: dict[int, MahalanobisSaturationMeterGPU] | None = None
    residual_by_stage_for_audit: dict[int, tuple[Tensor, Tensor | None]] | None = None

    if use_stage_streaming:
        # True 1-stage-at-a-time streaming (`B19`): AT MOST 1 FP64 meter (`<= 32 d^2`) resident at any instant!
        selected_masks_by_stage = {}
        selected_indices_by_stage = {}
        precomputed_stage_reports = []
        rank_cap = cfg.resolved_spectral_rank_cap()
        for sid in stage_ids:
            meter_s = MahalanobisSaturationMeterGPU(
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
            r_list: list[Tensor] = []
            m_list: list[Tensor] = []
            for b in cal_flat:
                rt, mt = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                r_list.append(rt)
                m_list.append(mt)
            feats_s = torch.cat(r_list, dim=0)
            elig_s = torch.cat(m_list, dim=0)
            del r_list, m_list

            seed_m, seed_idx_s, _ = _seed_mandatory_cell_rows_gpu_v80(
                [meter_s],
                [feats_s],
                flat_cal_c,
                flat_cal_reg,
                ax_tup,
                eligible_mask=elig_s,
                budget_k=eff_budget if cfg.require_all_cells else 0,
            )
            rem_bud = max(0, eff_budget - int(seed_idx_s.numel()))
            sel_s = greedy_d_optimal_select_gpu_v80(
                [meter_s],
                [feats_s],
                budget_k=rem_bud,
                eligible_mask=elig_s & (~seed_m),
                stop_on_saturation=False,
                candidate_chunk_size=cfg.candidate_chunk_size,
            )
            full_sel_s = seed_m | sel_s["selected_mask"]
            selected_masks_by_stage[sid] = full_sel_s
            selected_indices_by_stage[sid] = (
                torch.cat([seed_idx_s, sel_s["selected_indices"]], dim=0)
                if int(seed_idx_s.numel()) > 0
                else sel_s["selected_indices"]
            )
            selection_num_ok_by_stage[sid] = meter_s.numerical_ok.clone()

            raw_max_lev = meter_s.scan_max_leverage(
                feats_s, valid_mask=elig_s & (~full_sel_s), chunk_size=cfg.candidate_chunk_size
            )
            q_gram, _, q_ok = _accumulate_normalized_gram_gpu_v80(
                ref_flat, sid, feature_provider, hidden_size=cfg.hidden_size, device=dev
            )
            sp = meter_s.spectral_audit(
                q_gram,
                rank_cap=rank_cap,
                jacobi_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            ms = meter_s.summary()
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
            precomputed_stage_reports.append(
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
            del meter_s, feats_s, elig_s, q_gram, sp, ms
    else:
        meters_by_stage: dict[int, MahalanobisSaturationMeterGPU] = {}
        stage_cand_feats: list[Tensor] = []
        stage_cand_masks: list[Tensor] = []
        for sid in stage_ids:
            meters_by_stage[sid] = MahalanobisSaturationMeterGPU(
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
            rows_list: list[Tensor] = []
            masks_list: list[Tensor] = []
            for b in cal_flat:
                r_t, m_t = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                rows_list.append(r_t)
                masks_list.append(m_t)
            stage_cand_feats.append(torch.cat(rows_list, dim=0))
            stage_cand_masks.append(torch.cat(masks_list, dim=0))

        common_eligible = stage_cand_masks[0]
        for m_s in stage_cand_masks[1:]:
            common_eligible = common_eligible & m_s

        meter_list = [meters_by_stage[sid] for sid in stage_ids]
        seed_cap = eff_budget if cfg.require_all_cells else 0
        seed_m, seed_idx_t, _ = _seed_mandatory_cell_rows_gpu_v80(
            meter_list,
            stage_cand_feats,
            flat_cal_c,
            flat_cal_reg,
            ax_tup,
            eligible_mask=common_eligible,
            budget_k=seed_cap,
        )
        n_seed_slots = int(seed_idx_t.numel())
        rem_bud = max(0, eff_budget - n_seed_slots)
        sel_out = greedy_d_optimal_select_gpu_v80(
            meter_list,
            stage_cand_feats,
            budget_k=rem_bud,
            eligible_mask=common_eligible & (~seed_m),
            stop_on_saturation=False,
            candidate_chunk_size=cfg.candidate_chunk_size,
        )
        selected_feature_mask_shared = seed_m | sel_out["selected_mask"]
        selected_feature_indices_shared = (
            torch.cat([seed_idx_t, sel_out["selected_indices"]], dim=0)
            if n_seed_slots > 0
            else sel_out["selected_indices"]
        )
        for sid in stage_ids:
            selection_num_ok_by_stage[sid] = meters_by_stage[sid].numerical_ok.clone()
        meters_by_stage_for_audit = meters_by_stage
        residual_by_stage_for_audit = {
            sid: (stage_cand_feats[i], common_eligible & (~selected_feature_mask_shared))
            for i, sid in enumerate(stage_ids)
        }

    return {
        "use_stage_streaming": use_stage_streaming,
        "selected_feature_mask_shared": selected_feature_mask_shared,
        "selected_feature_indices_shared": selected_feature_indices_shared,
        "selected_masks_by_stage": selected_masks_by_stage,
        "selected_indices_by_stage": selected_indices_by_stage,
        "selection_num_ok_by_stage": selection_num_ok_by_stage,
        "meters_by_stage_for_audit": meters_by_stage_for_audit,
        "precomputed_stage_reports": precomputed_stage_reports,
        "residual_by_stage_for_audit": residual_by_stage_for_audit,
    }


@torch.no_grad()
def _compute_hedge_domain_and_cell_weights_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    ax_tup: tuple[CalibrationAxisSpec, ...],
    domain_names: tuple[str, ...],
    cal_batches: Mapping[str, tuple[CalibrationTokenBatchV80, ...]],
    dev: torch.device,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Compute shared-scale fixed-catalogue Hedge equilibrium domain weights and 111 cell weights."""
    # Fixed-catalogue GPU Hedge minimax weighting over canonical domains (`§4.12`, `B07`, shared global scale!)
    dom_counts_list: list[Tensor] = []
    for d in domain_names:
        c_d = torch.zeros((), device=dev, dtype=torch.float64)
        for b in cal_batches[d]:
            c_d = c_d + b.attention_mask.to(device=dev, dtype=torch.float64).sum()
        dom_counts_list.append(c_d)
    dom_counts_cal = torch.stack(dom_counts_list, dim=0)
    n_dom = len(domain_names)
    dom_prop = dom_counts_cal / dom_counts_cal.sum().clamp_min(1.0)
    # Build `D + 1` candidate allocation actions on a SINGLE SHARED SCALE (never per-row max-normalized!):
    #   action 0: empirical allocation `dom_prop` -> domain loss `1 / sqrt(p_d)`
    #   action k (1..D): domain-k focused mix `0.5 * dom_prop + 0.5 * e_{k-1}` -> shifts capacity toward domain k-1
    base_loss = 1.0 / torch.sqrt(dom_prop.clamp_min(1e-4))
    raw_rows: list[Tensor] = [base_loss]
    eye_dom = torch.eye(n_dom, device=dev, dtype=torch.float64)
    for k in range(n_dom):
        p_k = 0.5 * dom_prop + 0.5 * eye_dom[k]
        raw_rows.append(1.0 / torch.sqrt(p_k.clamp_min(1e-4)))
    loss_raw = torch.stack(raw_rows, dim=0)  # [D+1, D]
    global_scale = loss_raw.amax().clamp_min(1e-12)
    loss_ad = loss_raw / global_scale  # Single shared scale in (0, 1]!
    hedge_res = hedge_catalog_v80(
        loss_ad,
        rounds=cfg.hedge_rounds,
        eta=cfg.hedge_eta,
        loss_bound=1.0 if cfg.hedge_loss_bound is None else cfg.hedge_loss_bound,
    )
    # Use Hedge-learned equilibrium domain weights `average_domain_weights` (NOT round-0 uniform, `B07`!)
    avg_dw = hedge_res["average_domain_weights"]
    domain_weights = avg_dw / avg_dw.sum().clamp_min(1e-12)

    # Map domain weights to 111 cell weights normalized to sum to 1 (0 lift_fresh!)
    dom_idx_map = {d: i for i, d in enumerate(domain_names)}
    cell_dom_idx = _build_1d_int64_on_device([dom_idx_map[ax.canonical_domain] for ax in ax_tup], dev)
    cell_target_t = _build_1d_float64_on_device([ax.target_mass for ax in ax_tup], dev)
    cell_w_raw = domain_weights.index_select(0, cell_dom_idx) * cell_target_t
    cell_weights = cell_w_raw / cell_w_raw.sum().clamp_min(1e-12)

    return hedge_res, domain_weights, cell_weights
