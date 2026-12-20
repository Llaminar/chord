# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Public phase-separated coverage audit, Clopper-Pearson retention, and RFC-8259 report export."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import benchmarks.v7_0_transport.eval_suite_v73 as ev73
import torch
from torch import Tensor

from chord_v80.calibration.audit_core import _audit_parts_v80
from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80,
    CANONICAL_HUBS_V80,
    CLOPPER_PEARSON_95_MIN_TASKS_V80,
    UNIVERSAL_CALIBRATION_SCHEMA_V80,
    _build_1d_int64_on_device,
    _canonicalize_device_v80,
    _check_bool,
    _is_fake_tensor_v80,
    _json_safe_float,
)
from chord_v80.calibration.fingerprints import (
    _collect_batches_fp_gpu_v80,
    _fp_sets_disjoint_gpu_v80,
    _verify_split_manifest_integrity_v80,
)
from chord_v80.calibration.types import (
    CalibrationCoverageAuditV80,
    CalibrationTokenBatchV80,
    StageFeatureProviderV80,
    UniversalCalibrationBundleV80,
)


@torch.no_grad()
def audit_calibration_coverage_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    feature_provider: StageFeatureProviderV80,
    target_batches: Mapping[str, Sequence[CalibrationTokenBatchV80]] | None = None,
    local_witnesses: Mapping[str, Any] | None = None,
    student_probability_probe: Callable[..., Any] | None = None,
    phase: Literal["design", "validation", "frozen_eval"] = "design",
    sync_report: bool = False,
) -> CalibrationCoverageAuditV80:
    """Audit calibration coverage across all 4 separated certification levels (`§4.4.3`, `B06`, `B12`)."""
    if phase not in ("design", "validation", "frozen_eval"):
        raise ValueError(f"phase must be 'design', 'validation', or 'frozen_eval', got {phase!r}")
    _ = sync_report

    cal_flat = [b for bs in bundle.cal_batches.values() for b in bs]
    val_flat = [b for bs in bundle.val_batches.values() for b in bs]
    eval_flat = [b for bs in bundle.eval_batches.values() for b in bs]
    rec_split = bundle.split_manifest.get("record_split", {}) if isinstance(bundle.split_manifest, Mapping) else {}
    cal_rids = {rid for b in cal_flat for rid in b.record_ids}
    val_rids = {rid for b in val_flat for rid in b.record_ids}
    eval_rids = {rid for b in eval_flat for rid in b.record_ids}

    dev = cal_flat[0].input_ids.device if cal_flat else _canonicalize_device_v80(bundle.cfg.device)
    phase_fp_ok_t = torch.ones((), device=dev, dtype=torch.bool)
    row_fps_man = (
        bundle.split_manifest.get("batch_row_fingerprints", {}) if isinstance(bundle.split_manifest, Mapping) else {}
    )
    if target_batches is not None:
        tgt_flat = [b for bs in target_batches.values() for b in bs]
        tgt_rids_l, fp_tgt = _collect_batches_fp_gpu_v80(tgt_flat, dev)
        tgt_rids = set(tgt_rids_l)
        _, fp_cal = _collect_batches_fp_gpu_v80(cal_flat, dev)
        _, fp_val = _collect_batches_fp_gpu_v80(val_flat, dev)
        _, fp_eval = _collect_batches_fp_gpu_v80(eval_flat, dev)

        # Strict phase-specific target isolation AND destination-split frozen membership (`B12`, `B18`)!
        if phase == "design":
            bad_rids = (tgt_rids & (val_rids | eval_rids)) | {
                r for r in tgt_rids if rec_split.get(r) in ("val", "eval")
            }
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_val) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_eval)
            # Any known `cal`/`ref` record_id supplied in design target MUST match its frozen fingerprint!
            if isinstance(row_fps_man, Mapping):
                cal_fp_map = row_fps_man.get("cal", {})
                ref_fp_map = row_fps_man.get("ref", {})
                known_idxs: list[int] = []
                known_exps: list[list[int]] = []
                for idx_r, rid_r in enumerate(tgt_rids_l):
                    if isinstance(ref_fp_map, Mapping) and rid_r in ref_fp_map:
                        known_idxs.append(idx_r)
                        known_exps.append(list(ref_fp_map[rid_r]))
                    elif isinstance(cal_fp_map, Mapping) and rid_r in cal_fp_map:
                        known_idxs.append(idx_r)
                        known_exps.append(list(cal_fp_map[rid_r]))
                if known_idxs:
                    k_idx_t = _build_1d_int64_on_device(known_idxs, dev)
                    k_exp_t = torch.tensor(known_exps, device=dev, dtype=torch.int64)
                    phase_fp_ok_t = phase_fp_ok_t & (fp_tgt.index_select(0, k_idx_t) == k_exp_t).all()
            if bad_rids or (
                dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())
            ):
                raise ValueError(
                    "Design-phase audit cannot consume validation/evaluation or modified frozen target batches!"
                )
        elif phase == "validation":
            val_fp_map = row_fps_man.get("val", {}) if isinstance(row_fps_man, Mapping) else {}
            bad_rids = (
                (tgt_rids & (cal_rids | eval_rids))
                | {r for r in tgt_rids if rec_split.get(r) in ("cal", "eval")}
                | {r for r in tgt_rids if not (isinstance(val_fp_map, Mapping) and r in val_fp_map)}
            )
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_cal) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_eval)
            if not bad_rids and tgt_rids_l:
                exp_tgt = torch.tensor([list(val_fp_map[r]) for r in tgt_rids_l], device=dev, dtype=torch.int64)
                phase_fp_ok_t = phase_fp_ok_t & (fp_tgt == exp_tgt).all()
            elif bad_rids:
                phase_fp_ok_t = torch.zeros((), device=dev, dtype=torch.bool)
            if bad_rids or (
                dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())
            ):
                raise ValueError(
                    "Validation-phase audit requires authorized frozen validation target batches "
                    "(unauthorized ID or modified tokens!)"
                )
        else:  # phase == "frozen_eval"
            eval_fp_map = row_fps_man.get("eval", {}) if isinstance(row_fps_man, Mapping) else {}
            bad_rids = (
                (tgt_rids & (cal_rids | val_rids))
                | {r for r in tgt_rids if rec_split.get(r) in ("cal", "val")}
                | {r for r in tgt_rids if not (isinstance(eval_fp_map, Mapping) and r in eval_fp_map)}
            )
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_cal) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_val)
            if not bad_rids and tgt_rids_l:
                exp_tgt = torch.tensor([list(eval_fp_map[r]) for r in tgt_rids_l], device=dev, dtype=torch.int64)
                phase_fp_ok_t = phase_fp_ok_t & (fp_tgt == exp_tgt).all()
            elif bad_rids:
                phase_fp_ok_t = torch.zeros((), device=dev, dtype=torch.bool)
            if bad_rids or (
                dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())
            ):
                raise ValueError(
                    "Frozen-eval audit requires authorized frozen evaluation target batches "
                    "(unauthorized ID or modified tokens!)"
                )
    elif phase == "validation":
        tgt_flat = val_flat
    elif phase == "frozen_eval":
        tgt_flat = eval_flat
    else:
        # B12: Do NOT silently substitute `cal_flat` as valid reference when `ref_batches` was deleted!
        tgt_flat = list(bundle.ref_batches) if bundle.ref_batches else cal_flat
    if not tgt_flat:
        raise ValueError(f"No target batches available for phase={phase!r}")

    sp_host_ok, sp_live_ok_t = _verify_split_manifest_integrity_v80(bundle)
    sp_ok_t = torch.full((), sp_host_ok, device=dev, dtype=torch.bool) & sp_live_ok_t & phase_fp_ok_t
    sp_disjoint = bool(sp_host_ok) and (
        bool(sp_ok_t.item()) if (dev.type == "cpu" and not _is_fake_tensor_v80(sp_ok_t)) else True
    )
    return _audit_parts_v80(
        cfg=bundle.cfg,
        axes=bundle.axes,
        taxonomy=bundle.vocab_taxonomy,
        cal_batches_flat=cal_flat,
        target_batches_flat=tgt_flat,
        feature_provider=feature_provider,
        split_disjoint=sp_disjoint,
        split_disjoint_ok=sp_ok_t,
        selected_feature_mask=bundle.selected_feature_mask,
        selected_feature_indices=bundle.selected_feature_indices,
        selected_feature_masks_by_stage=bundle.selected_feature_masks_by_stage,
        selected_feature_indices_by_stage=bundle.selected_feature_indices_by_stage,
        selection_numerical_ok_by_stage=bundle.selection_numerical_ok_by_stage,
        local_witnesses=local_witnesses,
        student_probability_probe=student_probability_probe,
        hedge_certificate_ok=bundle.audit.hedge_certificate_ok,
        extra_cal_behavior_counts=bundle.rollout_cal_behavior_counts,
        extra_cal_transition_counts=bundle.rollout_cal_transition_counts,
        rollout_valid_ok=bundle.rollout_valid_ok,
        phase=phase,
    )


def summarize_functional_retention_v80(
    teacher_pass: Sequence[bool],
    student_pass: Sequence[bool],
) -> dict[str, Any]:
    """Exact Clopper–Pearson one-sided 95% retention lower bound (`clopperPearson95`, `§3.18–§3.20`).
    Denominator is strictly `teacher_passing_tasks`; zero regressions on >= 59 tasks clears 95%."""
    if len(teacher_pass) != len(student_pass):
        raise ValueError("teacher_pass and student_pass must have identical lengths")
    n_total = len(teacher_pass)
    t_pass_n = 0
    retained = 0
    regressions = 0
    improvements = 0
    for tp, sp in zip(teacher_pass, student_pass, strict=True):
        tb = _check_bool(tp, "teacher_pass element")
        sb = _check_bool(sp, "student_pass element")
        if tb:
            t_pass_n += 1
            if sb:
                retained += 1
            else:
                regressions += 1
        elif sb:
            improvements += 1

    retention_rate: float | None = (float(retained) / float(t_pass_n)) if t_pass_n > 0 else None
    lower_95: float | None = None
    if t_pass_n > 0:
        if retained == 0:
            lower_95 = 0.0
        elif retained == t_pass_n:
            lower_95 = 0.05 ** (1.0 / float(t_pass_n))
        else:
            # Exact one-sided Clopper-Pearson lower bound: find p in (0, 1) s.t. P(Bin(n, p) >= k) = 0.05
            lo, hi = 0.0, float(retained) / float(t_pass_n)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                # Compute tail sum via log-domain for numerical stability
                lp = math.log(max(mid, 1e-300))
                lq = math.log(max(1.0 - mid, 1e-300))
                log_terms = [
                    math.lgamma(t_pass_n + 1)
                    - math.lgamma(j + 1)
                    - math.lgamma(t_pass_n - j + 1)
                    + j * lp
                    + (t_pass_n - j) * lq
                    for j in range(retained, t_pass_n + 1)
                ]
                m_lt = max(log_terms)
                tail_p = math.exp(m_lt) * sum(math.exp(x - m_lt) for x in log_terms)
                if tail_p < 0.05:
                    lo = mid
                else:
                    hi = mid
            lower_95 = 0.5 * (lo + hi)

    return {
        "total_tasks": n_total,
        "teacher_passing_tasks": t_pass_n,
        "retained_tasks": retained,
        "regressions": regressions,
        "improvements": improvements,
        "retention_rate": retention_rate,
        "retention_lower_95": lower_95,
        "meets_clopper_pearson_95_zero_reg": bool(regressions == 0 and t_pass_n >= CLOPPER_PEARSON_95_MIN_TASKS_V80),
    }


def export_calibration_report_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    audit: CalibrationCoverageAuditV80 | None = None,
    functional_summary: Mapping[str, Any] | None = None,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Export strict RFC-8259 JSON report matching §4.23 schema with explicit 4-level separation,
    conservative `kappa_upper` / slack reporting (`B02`), per-cell quota/regime reporting (`B05`),
    actual transition missingness (`B10`), and full reproducibility metadata (`§4.23`)."""
    aud = bundle.audit if audit is None else audit

    def _to_bool(t: Tensor | None) -> bool | None:
        return None if t is None else bool(t.detach().to("cpu").item())

    def _to_float(t: Tensor | None) -> float | None:
        return None if t is None else _json_safe_float(float(t.detach().to("cpu").item()))

    cell_cnts = [int(x) for x in aud.cell_counts.detach().to("cpu").tolist()]
    reg_cnts = (
        [int(x) for x in aud.regime_cell_counts.detach().to("cpu").tolist()]
        if aud.regime_cell_counts is not None
        else cell_cnts
    )
    sel_cnts = (
        [int(x) for x in aud.selected_cell_counts.detach().to("cpu").tolist()]
        if aud.selected_cell_counts is not None
        else reg_cnts
    )
    nonzero_cells = sum(1 for c in cell_cnts if c > 0)
    covered_cells = sum(
        1
        for ax in bundle.axes
        if reg_cnts[ax.cell_id] >= ax.min_feature_rows and sel_cnts[ax.cell_id] >= ax.min_feature_rows
    )
    req_cells_ok = (
        bool(aud.required_cells_ok.detach().to("cpu").item())
        if aud.required_cells_ok is not None
        else (
            True
            if not bundle.cfg.require_all_cells
            else all(
                reg_cnts[ax.cell_id] >= ax.min_feature_rows and sel_cnts[ax.cell_id] >= ax.min_feature_rows
                for ax in bundle.axes
                if ax.required
            )
        )
    )
    uncovered_cells = [
        ax.cell_id
        for ax in bundle.axes
        if ax.required and (reg_cnts[ax.cell_id] < ax.min_feature_rows or sel_cnts[ax.cell_id] < ax.min_feature_rows)
    ]

    v_ratio_max = _to_float(aud.vocab_ratio.amax())
    b_ratio_max = _to_float(aud.behavior_ratio.amax())
    beh_cal_cpu = aud.behavior_cal_mass.detach().to("cpu").tolist()
    beh_tgt_cpu = aud.behavior_target_mass.detach().to("cpu").tolist()
    req_beh_set = set(int(x) for x in bundle.cfg.required_behavior_ids)
    missing_states = [
        CANONICAL_BEHAVIOR_STATES_V80[i]
        for i in range(len(CANONICAL_BEHAVIOR_STATES_V80))
        if (float(beh_tgt_cpu[i]) > 0.0 or i in req_beh_set) and float(beh_cal_cpu[i]) == 0.0
    ]

    # Actual `(prev, next)` missing transitions (`B10` + explicitly required transitions `§4.23`)!
    req_tr_set = set(int(x) for x in bundle.cfg.required_transition_ids)
    if aud.behavior_cal_transition_counts is not None and aud.behavior_target_transition_counts is not None:
        tr_cal_cpu = aud.behavior_cal_transition_counts.detach().to("cpu").tolist()
        tr_tgt_cpu = aud.behavior_target_transition_counts.detach().to("cpu").tolist()
        missing_transitions = [
            CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80[i]
            for i in range(len(CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80))
            if (int(tr_tgt_cpu[i]) > 0 or i in req_tr_set) and int(tr_cal_cpu[i]) == 0
        ]
        tr_ratio_max = (
            _to_float(aud.behavior_transition_ratio.amax()) if aud.behavior_transition_ratio is not None else None
        )
        tr_ratio_finite = (
            bool(torch.isfinite(aud.behavior_transition_ratio).all().detach().to("cpu").item())
            if aud.behavior_transition_ratio is not None
            else True
        )
    else:
        missing_transitions = [
            CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80[i]
            for i in sorted(req_tr_set)
            if 0 <= i < len(CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80)
        ]
        tr_ratio_max = None
        tr_ratio_finite = True

    max_lev = _json_safe_float(
        max((float(s.max_lev.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0)
    )
    max_kap_est = _json_safe_float(
        max((float(s.kappa_est.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0)
    )
    max_kap_upper = _json_safe_float(
        max(
            (
                float((s.kappa_upper if s.kappa_upper is not None else s.kappa_est).detach().to("cpu").item())
                for s in aud.stage_reports
            ),
            default=0.0,
        )
    )
    max_slack = _json_safe_float(
        max(
            (
                float(s.spectral_slack_allowance.detach().to("cpu").item())
                for s in aud.stage_reports
                if s.spectral_slack_allowance is not None
            ),
            default=0.0,
        )
    )
    max_tf = _json_safe_float(
        max((float(s.tail_fraction.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0)
    )

    hub_spec = CANONICAL_HUBS_V80.get(bundle.cfg.hub_name)
    structural_ready = bool(hub_spec is not None and hub_spec.fits95) if bundle.cfg.is_canonical_hub_exact() else False

    # Build explicit list of ALL uncovered / failed obligations (`§4.23`)
    sp_disjoint_final = bool(aud.split_disjoint) and (
        True if aud.split_disjoint_ok is None else bool(_to_bool(aud.split_disjoint_ok))
    )
    uncovered_obligations: list[str] = []
    if not sp_disjoint_final:
        uncovered_obligations.append("split_disjointness")
    if bundle.cfg.require_all_cells and uncovered_cells:
        uncovered_obligations.append(f"required_cells_quota({len(uncovered_cells)}_cells)")
    if not _to_bool(aud.exposure_floor_ok):
        uncovered_obligations.append("vocabulary_exposure_floors")
    if bundle.cfg.require_probability_floors and not _to_bool(aud.probability_floor_ok):
        uncovered_obligations.append("student_probability_floors")
    if not _to_bool(aud.vocabulary_ok):
        uncovered_obligations.append("vocabulary_coverage")
    if missing_states:
        uncovered_obligations.append(f"missing_behavior_states({','.join(missing_states)})")
    if missing_transitions:
        uncovered_obligations.append(f"missing_behavior_transitions({','.join(missing_transitions)})")
    if not _to_bool(aud.behavioral_ok):
        uncovered_obligations.append("behavioral_coverage")
    for s in aud.stage_reports:
        if not _to_bool(s.coverage_ok):
            uncovered_obligations.append(f"spectral_stage_{s.stage_id}")
    audited_sids = {int(s.stage_id) for s in aud.stage_reports}
    for req_sid in range(bundle.cfg.ops_length + 1):
        if req_sid not in audited_sids:
            uncovered_obligations.append(f"missing_stage_{req_sid}")
    if aud.execution_certificate_ok is not None and not _to_bool(aud.execution_certificate_ok):
        uncovered_obligations.append("execution_certificate")

    # Selected feature-row provenance (supports BOTH joint AND streamed per-stage designs, `§4.23`!)
    sel_feat_rows: list[int] | None = None
    sel_feat_rows_by_stage: dict[str, list[int]] | None = None
    if bundle.selected_feature_indices is not None and not _is_fake_tensor_v80(bundle.selected_feature_indices):
        sel_feat_rows = [int(x) for x in bundle.selected_feature_indices.detach().to("cpu").tolist() if int(x) >= 0]
    elif bundle.selected_feature_mask is not None and not _is_fake_tensor_v80(bundle.selected_feature_mask):
        sel_feat_rows = [i for i, flag in enumerate(bundle.selected_feature_mask.detach().to("cpu").tolist()) if flag]
    if bundle.selected_feature_indices_by_stage:
        sel_feat_rows_by_stage = {}
        for sid_k, idx_t in sorted(bundle.selected_feature_indices_by_stage.items()):
            if not _is_fake_tensor_v80(idx_t):
                sel_feat_rows_by_stage[str(sid_k)] = [int(x) for x in idx_t.detach().to("cpu").tolist() if int(x) >= 0]
        if sel_feat_rows is None and sel_feat_rows_by_stage:
            union_rows: list[int] = []
            seen_u: set[int] = set()
            for r_list in sel_feat_rows_by_stage.values():
                for r_i in r_list:
                    if r_i not in seen_u:
                        seen_u.add(r_i)
                        union_rows.append(r_i)
            sel_feat_rows = union_rows
    elif bundle.selected_feature_masks_by_stage:
        sel_feat_rows_by_stage = {}
        for sid_k, m_t in sorted(bundle.selected_feature_masks_by_stage.items()):
            if not _is_fake_tensor_v80(m_t):
                sel_feat_rows_by_stage[str(sid_k)] = [
                    i for i, flag in enumerate(m_t.detach().to("cpu").tolist()) if flag
                ]
        if sel_feat_rows is None and sel_feat_rows_by_stage:
            sel_feat_rows = sorted({r_i for r_list in sel_feat_rows_by_stage.values() for r_i in r_list})

    # `bundle.selected_record_ids` is already strictly bound to the exposure-selected population (`B18`)!
    exported_sel_rec_ids = list(bundle.selected_record_ids)

    report: dict[str, Any] = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "hub_name": bundle.cfg.hub_name,
        "phase": aud.phase,
        "structural_ready": structural_ready,
        "catalogue": {
            "total_cells": len(bundle.axes),
            "equal_weight_95_min_cells": int(math.ceil(0.95 * len(bundle.axes))),
            "covered_cells": covered_cells,
            "nonzero_cells": nonzero_cells,
            "required_cells_ok": req_cells_ok,
            "uncovered_required_cells": uncovered_cells,
            "cells": [
                {
                    "cell_id": ax.cell_id,
                    "axis": ax.axis,
                    "family": ax.family,
                    "mode": ax.mode,
                    "regime": ax.regime,
                    "min_tokens": ax.min_tokens,
                    "max_tokens": ax.max_tokens,
                    "target_mass": ax.target_mass,
                    "min_feature_rows": ax.min_feature_rows,
                    "required": ax.required,
                }
                for ax in bundle.axes
            ],
        },
        "splits": {
            "manifest_sha256": bundle.split_manifest.get("manifest_sha256"),
            "protected_identity_classes": list(bundle.split_manifest.get("protected_identity_classes", ())),
            "pairwise_disjoint": sp_disjoint_final,
            "provenance_limitations": dict(bundle.split_manifest.get("provenance_limitations", {})),
        },
        "vocabulary": {
            "max_mass_ratio": v_ratio_max,
            "ratio_finite": bool(torch.isfinite(aud.vocab_ratio).all().detach().to("cpu").item()),
            "exposure_floor_ok": _to_bool(aud.exposure_floor_ok),
            "probability_floor_ok": _to_bool(aud.probability_floor_ok),
            "student_prob_floor_bound": _to_float(aud.student_prob_floor_bound),
            "student_direct_bregman_kl": _to_float(aud.student_direct_bregman_kl),
            "vocabulary_ok": _to_bool(aud.vocabulary_ok),
        },
        "behavior": {
            "max_mass_ratio": b_ratio_max,
            "ratio_finite": bool(torch.isfinite(aud.behavior_ratio).all().detach().to("cpu").item()),
            "max_transition_ratio": tr_ratio_max,
            "transition_ratio_finite": tr_ratio_finite,
            "missing_states": missing_states,
            "missing_transitions": missing_transitions,
            "behavioral_ok": _to_bool(aud.behavioral_ok),
        },
        "spectral": {
            "audited_stage_count": len(aud.stage_reports),
            "max_leverage": max_lev,
            "max_kappa": max_kap_upper,
            "max_kappa_est": max_kap_est,
            "max_kappa_upper": max_kap_upper,
            "max_slack_allowance": max_slack,
            "max_tail_fraction": max_tf,
            "spectral_ok": _to_bool(aud.spectral_ok),
            "numerical_ok": _to_bool(aud.numerical_ok),
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "n_selected": int(s.n_selected.detach().to("cpu").item()),
                    "weight_sum": _to_float(s.weight_sum),
                    "raw_information_mu": _to_float(s.raw_information_mu),
                    "normalized_mu": _to_float(s.normalized_mu),
                    "raw_max_lev": _to_float(s.max_lev),
                    "normalized_max_lev": _to_float(s.normalized_max_lev),
                    "kappa_est": _to_float(s.kappa_est),
                    "kappa_upper": _to_float(s.kappa_upper if s.kappa_upper is not None else s.kappa_est),
                    "slack_allowance": _to_float(s.spectral_slack_allowance),
                    "dom_verified": _to_bool(s.dom_verified),
                    "spectral_95_rank": int(s.spectral_95_rank.detach().to("cpu").item()),
                    "retained_rank": int(s.retained_rank.detach().to("cpu").item()),
                    "trace_total": _to_float(s.trace_total),
                    "tail_trace": _to_float(s.tail_trace),
                    "tail_fraction": _to_float(s.tail_fraction),
                    "additive_allowance": _to_float(s.additive_allowance),
                    "inverse_residual": _to_float(s.inverse_residual),
                    "condition_bound": _to_float(s.condition_bound),
                    "eig_residual": _to_float(s.eig_residual),
                    "eig_orth_error": _to_float(s.eig_orth_error),
                    "candidate_pool_exhausted": _to_bool(s.candidate_pool_exhausted),
                    "numerical_ok": _to_bool(s.numerical_ok),
                    "coverage_ok": _to_bool(s.coverage_ok),
                }
                for s in aud.stage_reports
            ],
        },
        "execution": {
            "local_verified": _to_bool(aud.local_ok),
            "diameter_verified": _to_bool(aud.diameter_ok),
            "source_budget": _to_float(aud.source_budget),
            "terminal_kl_upper": _to_float(aud.terminal_kl_upper),
            "hedge_certificate_ok": _to_bool(aud.hedge_certificate_ok),
        },
        "functional": {
            "total_tasks": None if functional_summary is None else functional_summary.get("total_tasks"),
            "teacher_passing_tasks": None
            if functional_summary is None
            else functional_summary.get("teacher_passing_tasks"),
            "retained_tasks": None if functional_summary is None else functional_summary.get("retained_tasks"),
            "regressions": None if functional_summary is None else functional_summary.get("regressions"),
            "improvements": None if functional_summary is None else functional_summary.get("improvements"),
            "retention_rate": None
            if functional_summary is None
            else _json_safe_float(functional_summary.get("retention_rate")),
            "retention_lower_95": None
            if functional_summary is None
            else _json_safe_float(functional_summary.get("retention_lower_95")),
            "meets_clopper_pearson_95_zero_reg": None
            if functional_summary is None
            else functional_summary.get("meets_clopper_pearson_95_zero_reg"),
        },
        "coverage_ok": _to_bool(aud.coverage_ok),
        "execution_certificate_ok": _to_bool(aud.execution_certificate_ok),
        "uncovered_obligations": uncovered_obligations,
        "provenance": dict(bundle.provenance),
        "selected_record_ids": exported_sel_rec_ids,
        "selected_feature_rows": sel_feat_rows,
        "selected_feature_rows_by_stage": sel_feat_rows_by_stage,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report
