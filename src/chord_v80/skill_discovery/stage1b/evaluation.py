# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1B paired diagnostics, source/teacher eligibility, strict discovery gate & 11-row outcome classifier."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.skill_discovery.stage1b.config import (
    STAGE1B_SCHEMA_V80,
    Stage1BConfigV80,
    verify_triton_byte_gkd_digest_v80,
)
from chord_v80.skill_discovery.stats_pure import exact_mcnemar_test_pure_v80


def _first_divergence_pos(ref_text: str, cand_text: str) -> int | None:
    lim = min(len(ref_text), len(cand_text))
    for i in range(lim):
        if ref_text[i] != cand_text[i]:
            return i
    if len(ref_text) != len(cand_text):
        return lim
    return None


def compute_paired_task_diagnostics_v80(
    ref_outcomes: Sequence[bool],
    cand_outcomes: Sequence[bool],
    ref_syn_valid: Sequence[bool],
    cand_syn_valid: Sequence[bool],
    ref_texts: Sequence[str],
    cand_texts: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260902,
    device: Any = "cpu",
) -> dict[str, Any]:
    """Exact paired outcomes, newly passing/lost, syntax regressions, McNemar & divergence position."""
    n = len(ref_outcomes)
    if not (len(cand_outcomes) == len(ref_syn_valid) == len(cand_syn_valid) == len(ref_texts) == len(cand_texts) == n):
        raise ValueError("All paired task diagnostic sequences must share equal length")
    if n == 0:
        raise ValueError("Paired task diagnostic sequences must be non-empty")

    newly_passing = sum(1 for r, c in zip(ref_outcomes, cand_outcomes, strict=True) if (not r) and c)
    lost_passes = sum(1 for r, c in zip(ref_outcomes, cand_outcomes, strict=True) if r and (not c))
    newly_invalid = sum(1 for r, c in zip(ref_syn_valid, cand_syn_valid, strict=True) if r and (not c))
    div_positions = [
        _first_divergence_pos(rt, ct) for rt, ct in zip(ref_texts, cand_texts, strict=True)
    ]
    non_none_divs = sorted(p for p in div_positions if p is not None)
    med_div = (
        float(non_none_divs[len(non_none_divs) // 2])
        if non_none_divs
        else None
    )
    _ = device
    mcn = exact_mcnemar_test_pure_v80(cand_outcomes, ref_outcomes)
    diffs = [(1.0 if c else 0.0) - (1.0 if r else 0.0) for c, r in zip(cand_outcomes, ref_outcomes, strict=True)]
    rng = random.Random(int(seed))
    n_b = max(100, int(n_bootstrap))
    inv_n = 100.0 / float(n)
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) * inv_n for _ in range(n_b))
    lo_i = min(n_b - 1, max(0, int(0.025 * (n_b - 1))))
    hi_i = min(n_b - 1, max(0, int(0.975 * (n_b - 1))))
    boot = {
        "mean_pp": sum(diffs) * inv_n,
        "ci_lo_pp": samples[lo_i],
        "ci_hi_pp": samples[hi_i],
    }
    return {
        "num_tasks": n,
        "ref_passed": sum(1 for x in ref_outcomes if x),
        "cand_passed": sum(1 for x in cand_outcomes if x),
        "newly_passing": int(newly_passing),
        "lost_passes": int(lost_passes),
        "delta_pass_at_1": int(newly_passing - lost_passes),
        "newly_invalid_syntax": int(newly_invalid),
        "n_diverged_outputs": len(non_none_divs),
        "median_first_divergence_pos": med_div,
        "mcnemar": mcn,
        "paired_bootstrap_pp": {
            "mean_pp": float(boot["mean_pp"]),
            "ci95_lo_pp": float(boot["ci_lo_pp"]),
            "ci95_hi_pp": float(boot["ci_hi_pp"]),
        },
        "cand_outcomes": [bool(x) for x in cand_outcomes],
        "cand_syntax_valid": [bool(x) for x in cand_syn_valid],
    }


def evaluate_source_lora_eligibility_v80(
    *,
    max_rel_disp: float,
    max_eff_rank: float,
    source_barrier: float,
    max_tangent_err: float,
    deriv_rel_disagreement: float,
    deriv_unresolved: bool,
    base_outcomes: Sequence[bool],
    lora_outcomes: Sequence[bool],
    base_code_nll_per_byte: float,
    lora_code_nll_per_byte: float,
    source_prose_kl_sel: float,
    cfg: Stage1BConfigV80,
) -> dict[str, Any]:
    """Enforce all 9 Astra §5.2 Regime-1 source LoRA tangent & specialization gates."""
    mcn = exact_mcnemar_test_pure_v80(lora_outcomes, base_outcomes)
    base_p = sum(1 for x in base_outcomes if x)
    lora_p = sum(1 for x in lora_outcomes if x)
    delta_p = lora_p - base_p

    tangent_failures: list[str] = []
    if not math.isfinite(max_rel_disp) or max_rel_disp > float(cfg.source_max_rel_disp):
        tangent_failures.append(f"rel_disp({max_rel_disp}>{cfg.source_max_rel_disp})")
    if not math.isfinite(max_eff_rank) or max_eff_rank > float(cfg.source_max_eff_rank) + 1e-6:
        tangent_failures.append(f"eff_rank({max_eff_rank}>{cfg.source_max_eff_rank})")
    if not math.isfinite(source_barrier) or source_barrier > float(cfg.source_max_barrier):
        tangent_failures.append(f"barrier({source_barrier}>{cfg.source_max_barrier})")
    if deriv_unresolved:
        tangent_failures.append("tangent_derivative_unresolved")
    elif not math.isfinite(max_tangent_err) or max_tangent_err > float(cfg.source_max_tangent_err):
        tangent_failures.append(f"tangent_err({max_tangent_err}>{cfg.source_max_tangent_err})")
    if not math.isfinite(deriv_rel_disagreement) or deriv_rel_disagreement > float(cfg.source_max_deriv_disagree):
        tangent_failures.append(f"deriv_disagree({deriv_rel_disagreement}>{cfg.source_max_deriv_disagree})")
    if not math.isfinite(source_prose_kl_sel) or source_prose_kl_sel > float(cfg.prose_kl_val_cap):
        tangent_failures.append(f"source_prose_kl({source_prose_kl_sel}>{cfg.prose_kl_val_cap})")

    skill_failures: list[str] = []
    if delta_p < int(cfg.min_discovery_pass_gain):
        skill_failures.append(f"delta_passed({delta_p}<{cfg.min_discovery_pass_gain})")
    if float(mcn["exact_p_greater"]) > float(cfg.source_mcnemar_alpha):
        skill_failures.append(f"mcnemar_p({mcn['exact_p_greater']}>{cfg.source_mcnemar_alpha})")
    if not (math.isfinite(lora_code_nll_per_byte) and lora_code_nll_per_byte < base_code_nll_per_byte):
        skill_failures.append(f"code_nll_not_improved({lora_code_nll_per_byte}>={base_code_nll_per_byte})")

    tangent_ok = len(tangent_failures) == 0
    skill_ok = len(skill_failures) == 0
    if tangent_ok and skill_ok:
        status = "established"
    elif tangent_ok:
        status = "tangent_without_established_skill"
    else:
        status = "failed_tangent_or_preservation"
    return {
        "eligible": bool(tangent_ok and skill_ok),
        "tangent_certified": bool(tangent_ok),
        "skill_established": bool(skill_ok),
        "status": status,
        "base_passed": int(base_p),
        "lora_passed": int(lora_p),
        "delta_passed": int(delta_p),
        "mcnemar": mcn,
        "max_rel_disp": float(max_rel_disp),
        "max_eff_rank": float(max_eff_rank),
        "source_barrier": float(source_barrier),
        "max_tangent_err": float(max_tangent_err),
        "deriv_rel_disagreement": float(deriv_rel_disagreement),
        "source_prose_kl_sel": float(source_prose_kl_sel),
        "tangent_failures": tangent_failures,
        "skill_failures": skill_failures,
    }


def evaluate_strong_teacher_eligibility_v80(
    *,
    teacher_name: str,
    recip_screen_outcomes: Sequence[bool],
    teacher_screen_outcomes: Sequence[bool],
    recip_code_nll_per_byte: float,
    teacher_code_nll_per_byte: float,
    n_cal_attempted: int,
    n_cal_syntax_valid: int,
    n_cal_verified_pass: int,
    recip_cal_outcomes: Sequence[bool] | None = None,
    teacher_cal_outcomes: Sequence[bool] | None = None,
    cfg: Stage1BConfigV80,
) -> dict[str, Any]:
    """Enforce Astra §6.1 strong-teacher behavioral advantage gates (D4 / D7 vs R)."""
    mcn = exact_mcnemar_test_pure_v80(teacher_screen_outcomes, recip_screen_outcomes)
    n_att = max(1, int(n_cal_attempted))
    ver_yield = float(n_cal_verified_pass) / float(n_att)
    syn_yield = float(n_cal_syntax_valid) / float(n_att)
    novel_yield = 0.0
    if (
        recip_cal_outcomes is not None
        and teacher_cal_outcomes is not None
        and len(recip_cal_outcomes) == len(teacher_cal_outcomes)
    ):
        recip_fail = sum(1 for r in recip_cal_outcomes if not r)
        novel_pass = sum(1 for r, t in zip(recip_cal_outcomes, teacher_cal_outcomes, strict=True) if (not r) and t)
        novel_yield = float(novel_pass) / float(max(1, recip_fail))

    reasons: list[str] = []
    if float(mcn["exact_p_greater"]) > float(cfg.teacher_mcnemar_alpha):
        reasons.append(f"mcnemar_p({mcn['exact_p_greater']}>{cfg.teacher_mcnemar_alpha})")
    if ver_yield < float(cfg.teacher_min_verified_yield):
        reasons.append(f"verified_yield({ver_yield:.3f}<{cfg.teacher_min_verified_yield})")
    if syn_yield < float(cfg.teacher_min_syntax_yield):
        reasons.append(f"syntax_yield({syn_yield:.3f}<{cfg.teacher_min_syntax_yield})")
    if not (math.isfinite(teacher_code_nll_per_byte) and teacher_code_nll_per_byte < recip_code_nll_per_byte):
        reasons.append(f"nll_not_lower({teacher_code_nll_per_byte}>={recip_code_nll_per_byte})")

    return {
        "teacher": str(teacher_name),
        "eligible": len(reasons) == 0,
        "status": "established_behavioral_advantage" if not reasons else "behavioral_advantage_unestablished",
        "recip_screen_passed": sum(1 for x in recip_screen_outcomes if x),
        "teacher_screen_passed": sum(1 for x in teacher_screen_outcomes if x),
        "mcnemar": mcn,
        "verified_yield": float(ver_yield),
        "syntax_yield": float(syn_yield),
        "donor_novel_yield": float(novel_yield),
        "recip_code_nll_per_byte": float(recip_code_nll_per_byte),
        "teacher_code_nll_per_byte": float(teacher_code_nll_per_byte),
        "rejection_reasons": reasons,
    }


def evaluate_stage1b_discovery_gate_v80(
    *,
    arm_name: str,
    candidate_passed: int,
    pristine_passed: int,
    g_all_passed: int,
    g_matched_passed: int | None,
    newly_invalid_syntax: int,
    prose_kl: float,
    prose_ppl_ratio: float,
    code_ppl_ratio: float,
    kl_verified: bool,
    cfg: Stage1BConfigV80,
) -> dict[str, Any]:
    """Strict Stage 1B functional discovery gate (Astra §11.2, fail-closed on missing G_matched, B07)."""
    reasons: list[str] = []
    if int(candidate_passed) < int(pristine_passed) + int(cfg.min_discovery_pass_gain):
        reasons.append(f"gain_below_min({pristine_passed}->{candidate_passed}<+{cfg.min_discovery_pass_gain})")
    if int(candidate_passed) <= int(g_all_passed):
        reasons.append(f"does_not_beat_G_all({candidate_passed}<={g_all_passed})")
    if g_matched_passed is None:
        reasons.append("missing_matched_gold_control")
    elif int(candidate_passed) <= int(g_matched_passed):
        reasons.append(f"does_not_beat_G_matched({candidate_passed}<={g_matched_passed})")
    if int(newly_invalid_syntax) > int(cfg.max_newly_invalid_syntax):
        reasons.append(f"syntax_regression({newly_invalid_syntax}>{cfg.max_newly_invalid_syntax})")
    if not kl_verified:
        reasons.append("prose_kl_unverified")
    if not math.isfinite(prose_kl) or prose_kl > float(cfg.prose_kl_val_cap):
        reasons.append(f"prose_kl({prose_kl}>{cfg.prose_kl_val_cap})")
    if not math.isfinite(prose_ppl_ratio) or prose_ppl_ratio > float(cfg.prose_ppl_val_cap):
        reasons.append(f"prose_ppl_ratio({prose_ppl_ratio}>{cfg.prose_ppl_val_cap})")

    code_ppl_ok = math.isfinite(code_ppl_ratio) and (code_ppl_ratio <= float(cfg.code_ppl_val_cap))
    return {
        "arm": str(arm_name),
        "accepted": len(reasons) == 0,
        "strict_accepted_with_code_ppl": (len(reasons) == 0) and code_ppl_ok,
        "code_ppl_gate_ok": bool(code_ppl_ok),
        "candidate_passed": int(candidate_passed),
        "pristine_passed": int(pristine_passed),
        "delta_vs_R": int(candidate_passed - pristine_passed),
        "delta_vs_G_all": int(candidate_passed - g_all_passed),
        "delta_vs_G_matched": None if g_matched_passed is None else int(candidate_passed - int(g_matched_passed)),
        "newly_invalid_syntax": int(newly_invalid_syntax),
        "prose_kl": float(prose_kl),
        "prose_ppl_ratio": float(prose_ppl_ratio),
        "code_ppl_ratio": float(code_ppl_ratio),
        "rejection_reasons": reasons,
    }


def classify_stage1b_outcome_v80(
    *,
    source_elig: Mapping[str, Any] | None,
    source_identity_ok: bool,
    arm_gates: Mapping[str, Mapping[str, Any]],
    arm_passes: Mapping[str, int],
    synthetic_verification_only: bool,
) -> dict[str, Any]:
    """Astra §14 11-row Stage 1B empirical discovery classifier (never promotes synthetic runs to Lean!)."""
    def _acc(name: str) -> bool:
        return bool(arm_gates.get(name, {}).get("accepted", False))

    def _p(name: str) -> int:
        return int(arm_passes.get(name, -1))

    any_preserved = any(
        (int(g.get("newly_invalid_syntax", 1)) == 0 and float(g.get("prose_kl", 1.0)) <= 0.01)
        for k, g in arm_gates.items()
        if k != "R"
    )
    src_ok = bool(source_elig and source_elig.get("eligible"))
    t_wins = _acc("T") and _p("T") > _p("N") and src_ok
    w_wins = _acc("W") and _p("W") > _p("C_L") and _p("W") > _p("J") and src_ok
    c7_wins = _acc("C7_sft")
    k4_wins = _acc("K4") and _p("K4") > _p("K4_frozen")
    k4_beats_byte = _p("K4") > _p("K4_byte") and _p("K4") >= 0 and _p("K4_byte") >= 0
    g_all_matches = (
        _p("G_all") >= _p("R") + 2
        and _p("G_all") >= max((_p(k) for k in ("T", "W", "C4_sft", "C7_sft", "K4")), default=-1)
    )

    if source_elig is not None and (not source_identity_ok):
        label, action, lean_ready = "source_identity_transport_defect", "repair_transport_implementation", False
    elif t_wins:
        label = "direct_tangent_weight_transport_succeeded"
        action, lean_ready = "punt_obstruction_and_tangent_sufficiency_to_astra_lean", True
    elif w_wins:
        label = "tangent_transport_warm_start_succeeded"
        action, lean_ready = "punt_warm_start_and_obstruction_theorems_to_astra_lean", True
    elif k4_wins and c7_wins:
        label = "both_on_policy_kd_and_cross_arch_sft_succeeded"
        action, lean_ready = "punt_behavioral_and_on_policy_sufficiency_to_astra_lean", True
    elif k4_wins:
        label = "on_policy_token_gkd_succeeded"
        action, lean_ready = "punt_on_policy_mode_seeking_sufficiency_to_astra_lean", True
    elif c7_wins:
        label = "cross_arch_verified_sft_succeeded"
        action, lean_ready = "punt_verified_behavioral_transfer_sufficiency_to_astra_lean", True
    elif g_all_matches:
        label, action, lean_ready = "recipient_only_gold_matches_donors", "withhold_donor_transfer_claim", False
    elif source_elig is not None and not bool(source_elig.get("eligible")):
        label = str(source_elig.get("status", "source_ineligible"))
        action, lean_ready = "improve_tangent_donor_construction", False
    elif not any_preserved:
        label, action, lean_ready = "recipient_preservation_unresolved", "return_to_calibration_and_trust_region", False
    else:
        label = "no_donor_arm_cleared_strict_discovery_gate"
        action, lean_ready = "inspect_observable_ledger_before_lean", False

    if synthetic_verification_only:
        lean_ready = False
    return {
        "outcome_label": label,
        "next_action": action,
        "ready_for_lean_formalization": bool(lean_ready),
        "k4_beats_k4_byte": bool(k4_beats_byte),
        "k4_beats_k4_frozen": bool(_p("K4") > _p("K4_frozen") and _p("K4") >= 0 and _p("K4_frozen") >= 0),
        "synthetic_verification_only": bool(synthetic_verification_only),
    }


def assemble_stage1b_report_v80(
    *,
    cfg: Stage1BConfigV80,
    manifest_sha256: str,
    exposure_ledger: Mapping[str, Any],
    admission_plan: Mapping[str, Any],
    source_stage: Mapping[str, Any] | None,
    regime1_results: Mapping[str, Any] | None,
    regime2_results: Mapping[str, Any] | None,
    ablation_results: Mapping[str, Any] | None,
    arm_gates: Mapping[str, Mapping[str, Any]],
    arm_diagnostics: Mapping[str, Mapping[str, Any]],
    observable_ledger: Mapping[str, Any],
    diagnosis: Mapping[str, Any],
    gpu_telemetry: Mapping[str, Any],
    total_wall_sec: float,
    synthetic_verification_only: bool,
    dataset_splits: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble strict RFC-8259 Stage 1B empirical discovery report with full provenance & lock attestation."""
    if any("functional_test" in str(k).lower() for k in dataset_splits):
        raise ValueError("Forbidden functional_test split detected in Stage 1B report assembly")
    triton_pin = verify_triton_byte_gkd_digest_v80()
    diag_out = dict(diagnosis)
    if synthetic_verification_only:
        diag_out["ready_for_lean_formalization"] = False
        diag_out["synthetic_verification_only"] = True
    return {
        "schema_version": STAGE1B_SCHEMA_V80,
        "synthetic_verification_only": bool(synthetic_verification_only),
        "functional_test_locked": True,
        "functional_test_touched": False,
        "manifest_sha256": str(manifest_sha256),
        "triton_byte_gkd_digest_check": triton_pin,
        "config": cfg.to_dict(),
        "exposure_ledger": dict(exposure_ledger),
        "admission_plan": dict(admission_plan),
        "source_stage": None if source_stage is None else dict(source_stage),
        "regime1_tangent_transport": None if regime1_results is None else dict(regime1_results),
        "regime2_behavioral_gkd": None if regime2_results is None else dict(regime2_results),
        "preservation_ablation": None if ablation_results is None else dict(ablation_results),
        "arm_gates": {k: dict(v) for k, v in arm_gates.items()},
        "arm_paired_diagnostics": {k: dict(v) for k, v in arm_diagnostics.items()},
        "unified_observable_ledger": dict(observable_ledger),
        "diagnosis": diag_out,
        "gpu_telemetry": dict(gpu_telemetry),
        "total_wall_sec": float(total_wall_sec),
        "provenance": build_run_provenance_v80(
            entrypoint="chord_v80.skill_discovery.stage1b.cli:main_stage1b_v80",
            source_paths=[
                "src/chord_v80/skill_discovery",
                "benchmarks/v7_0_transport/skill_transfer_stage1b_v80.py",
            ],
            dataset_splits=dataset_splits,
            extra={
                "schema_version": STAGE1B_SCHEMA_V80,
                "synthetic_verification_only": bool(synthetic_verification_only),
                "functional_test_locked": True,
                "triton_byte_gkd_sha256": triton_pin["actual_sha256"],
            },
        ),
    }
