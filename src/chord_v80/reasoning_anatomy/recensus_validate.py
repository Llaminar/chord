# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict schema validation, score-array alignment, and invalidation primitives for offline re-census."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from chord_v80.reasoning_anatomy.gsm8k_parser import (
    normalize_eos_token_ids_v80,
    normalize_numeric_answer_v80,
    resolve_prob_initial_think_depth_v80,
)
from chord_v80.reasoning_anatomy.tail_loop_ops import _req_str_map

_SYNC_ARM_KEYS: tuple[str, ...] = (
    "strict_accuracy", "fallback_accuracy", "thinking_closure_rate", "failure_mode_census",
    "strict_outcome_counts", "strict_truncated_rate", "strict_wrong_rate", "strict_accuracy_excluding_truncated",
    "unclosed_think_count", "unclosed_think_rate", "unclosed_think_fallback_correct_count",
)
_CORE_INTER_ARMS: tuple[str, ...] = ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")
_OPT_INTER_ARMS: tuple[str, ...] = ("Swap_FFNOnly", "Swap_AttnOnly")
_INTER_SWAP_ARMS: frozenset[str] = frozenset({"Swap_VocabOnly", "Swap_BackboneOnly", "Swap_FFNOnly", "Swap_AttnOnly"})
_INTER_ARMS: frozenset[str] = frozenset(_CORE_INTER_ARMS + _OPT_INTER_ARMS)

_FLOAT_SCORE_KEYS_V80: frozenset[str] = frozenset({
    "kl_forward", "kl_reverse", "gamma_teacher", "gamma_student", "top2_mass_teacher", "entropy_teacher",
})
_PREFIX_SCORE_KEYS_V80 = _FLOAT_SCORE_KEYS_V80 | frozenset({"roles", "student_rank_of_teacher_top1", "top1_disagree"})
_MAX_INT_FOR_FLOAT_V80: int = 10**300


def _is_seq_v80(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _rec_depth_v80(r: Mapping[str, Any]) -> int | None:
    rd_v = r.get("prompt_initial_think_depth")
    if rd_v is None:
        return resolve_prob_initial_think_depth_v80(r)
    return rd_v if (isinstance(rd_v, int) and not isinstance(rd_v, bool) and rd_v >= 0) else None


def _validate_unit_prob_v80(val: Any, ctx: str) -> float:
    """Validate finite probability/accuracy in ``[0.0, 1.0]`` before float conversion (huge-int safe)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx} must be numeric in [0.0, 1.0], got {val!r}")
    if (isinstance(val, int) and (val < 0 or val > 1)) or (
        isinstance(val, float) and (not math.isfinite(val) or val < 0.0 or val > 1.0)
    ):
        raise ValueError(f"{ctx} must be finite in [0.0, 1.0], got {val!r}")
    return float(val)


def _validate_finite_real_v80(val: Any, ctx: str, *, unit_prob: bool = False) -> float:
    """Validate finite numeric scalar without huge-int ``OverflowError`` or bool coercion."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx} element must be finite real, got {val!r}")
    if isinstance(val, int) and abs(val) > _MAX_INT_FOR_FLOAT_V80:
        raise ValueError(f"{ctx} integer element exceeds finite float range: {val!r}")
    if not math.isfinite(fv := float(val)):
        raise ValueError(f"{ctx} element must be finite, got {val!r}")
    if unit_prob and (fv < 0.0 or fv > 1.0):
        raise ValueError(f"{ctx} probability element out of [0, 1]: {fv!r}")
    return fv


def _validate_score_elements_v80(key: str, seq: Sequence[Any], ctx: str) -> None:
    """Validate element types, finiteness, and bounds for canonical per-token score arrays."""
    if key == "roles":
        for x in seq:
            if not isinstance(x, str):
                raise ValueError(f"{ctx} elements must be str, got {x!r}")
    elif key == "top1_disagree":
        for x in seq:
            if not isinstance(x, bool):
                raise ValueError(f"{ctx} elements must be bool, got {x!r}")
    elif key == "student_rank_of_teacher_top1":
        for x in seq:
            if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                raise ValueError(f"{ctx} elements must be non-negative int, got {x!r}")
    elif key in _FLOAT_SCORE_KEYS_V80:
        for x in seq:
            _validate_finite_real_v80(x, ctx, unit_prob=(key == "top2_mass_teacher"))


def _validate_and_sync_token_scores_v80(
    pp_scores: Any, arm_name: str, raw_lens: Mapping[str, int], trunc_lens: Mapping[str, int] | None = None
) -> bool:
    """Validate per-token score array lengths & element types vs ``gen_ids`` and optionally truncate."""
    if not _is_seq_v80(pp_scores):
        return False
    prefix_key, any_cut = f"{arm_name}_prefix", False
    for entry in pp_scores:
        pid, pref = str(entry["problem_id"]), entry.get(prefix_key)
        if not isinstance(pref, Mapping):
            continue
        has_len = pid in raw_lens
        expected_len: int | None = int(raw_lens[pid]) if has_len else None
        new_len = None if (trunc_lens is None or not has_len) else int(trunc_lens[pid])
        for k, v in list(pref.items()):
            if v is None or (k not in _PREFIX_SCORE_KEYS_V80 and not isinstance(v, list)):
                continue
            if not _is_seq_v80(v):
                raise ValueError(f"{pid}.{prefix_key}.{k} must be a sequence, got {type(v).__name__}")
            if expected_len is None:
                expected_len = len(v)
            elif len(v) != expected_len:
                raise ValueError(f"{pid}.{prefix_key}.{k} length ({len(v)}) != expected token length ({expected_len})")
            _validate_score_elements_v80(k, v, f"{pid}.{prefix_key}.{k}")
            if new_len is not None and has_len and new_len < int(raw_lens[pid]) and isinstance(pref, dict):
                pref[k], any_cut = list(v)[:new_len], True
    return any_cut


def _validate_explicit_golds_v80(gold_answers: Any) -> dict[str, str]:
    """Validate explicit ``gold_answers`` override mapping: every value must normalize to a valid rational."""
    g_map = _req_str_map(gold_answers, "gold_answers")
    for k, v in g_map.items():
        if normalize_numeric_answer_v80(v) is None:
            raise ValueError(f"gold_answers[{k!r}] is not a valid numeric answer: {v!r}")
    return g_map


def _extract_report_defaults_v80(report: Mapping[str, Any]) -> tuple[tuple[int, ...] | None, dict[str, set[str]]]:
    """Extract optional ``resolved_eos_token_ids`` (``None`` if absent) and per-PID provenance gold sets."""
    raw_e = report.get("resolved_eos_token_ids")
    eos_ids: tuple[int, ...] | None = normalize_eos_token_ids_v80(raw_e) if raw_e is not None else None
    prov, gold_sets = report.get("run_provenance"), {}
    if isinstance(prov, Mapping):
        if eos_ids is None and isinstance(ex := prov.get("extra"), Mapping):
            if ex.get("resolved_eos_token_ids") is not None:
                eos_ids = normalize_eos_token_ids_v80(ex["resolved_eos_token_ids"])
        gsm = sp.get("gsm8k_eval_content") if isinstance(sp := prov.get("dataset_splits"), Mapping) else None
        if _is_seq_v80(gsm):
            for idx, row in enumerate(gsm):
                if not isinstance(row, Mapping):
                    raise ValueError(f"run_provenance.dataset_splits.gsm8k_eval_content[{idx}] must be a mapping")
                if "id" in row and not isinstance(row["id"], str):
                    raise ValueError(f"Provenance gsm8k_eval_content[{idx}]['id'] must be str, got {row['id']!r}")
                if "gold" in row and row["gold"] is not None and not isinstance(row["gold"], str):
                    raise ValueError(
                        f"Provenance gsm8k_eval_content[{idx}]['gold'] must be str or None, got {row['gold']!r}"
                    )
                if "id" in row and "gold" in row and row["gold"] is not None:
                    gold_sets.setdefault(row["id"], set()).add(row["gold"])
    return eos_ids, gold_sets


def _resolve_stage_eos_v80(
    stage_obj: Mapping[str, Any], fallback_eos: tuple[int, ...] | None, explicit_eos: tuple[int, ...] | None
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None, bool]:
    """Resolve ``(eff_eos, prior_eos, eos_changed)`` keeping unknown ``None`` distinct from known empty ``()``."""
    raw_eos = stage_obj.get("resolved_eos_token_ids")
    prior_eos = fallback_eos if raw_eos is None else normalize_eos_token_ids_v80(raw_eos)
    eff_eos = prior_eos if explicit_eos is None else explicit_eos
    eos_chg = (explicit_eos is not None) and (prior_eos is None or frozenset(explicit_eos) != frozenset(prior_eos))
    return eff_eos, prior_eos, eos_chg


def _req_arm_acc(macro_arms: Mapping[str, Any], key: str) -> float | None:
    arm = macro_arms[key]
    if not isinstance(arm, Mapping):
        raise ValueError(f"macro_swap_arms[{key!r}] must be a mapping")
    if arm.get("causal_evidence_invalidated_by_recensus") is True and arm.get("strict_accuracy") is None:
        return None
    if "strict_accuracy" not in arm:
        raise ValueError(f"macro_swap_arms[{key!r}] is missing 'strict_accuracy'")
    return _validate_unit_prob_v80(arm["strict_accuracy"], f"macro_swap_arms[{key!r}]['strict_accuracy']")


def _validate_macro_arms_v80(macro_arms: Mapping[str, Any], b_key: str) -> None:
    """Validate every supplied Stage 3 macro arm unconditionally (including optional & unmatched-budget arms)."""
    for mk, arm in sorted(macro_arms.items()):
        if not isinstance(arm, Mapping):
            raise ValueError(f"Budget {b_key!r} macro_swap_arms[{mk!r}] must be a mapping")
        raw_r = arm.get("records")
        if raw_r is not None and not _is_seq_v80(raw_r):
            raise ValueError(f"Budget {b_key!r} macro_swap_arms[{mk!r}]['records'] must be a sequence")
        if raw_r is not None:
            if arm.get("strict_accuracy") is not None:
                _validate_unit_prob_v80(arm["strict_accuracy"], f"macro_swap_arms[{mk!r}]['strict_accuracy']")
        else:
            _req_arm_acc(macro_arms, mk)


def _recompute_macro_interaction_v80(macro_arms: Mapping[str, Any]) -> dict[str, float] | None:
    if not all(k in macro_arms for k in _CORE_INTER_ARMS):
        return None
    acc_t, acc_s = _req_arm_acc(macro_arms, "T"), _req_arm_acc(macro_arms, "S")
    acc_v, acc_b = _req_arm_acc(macro_arms, "Swap_VocabOnly"), _req_arm_acc(macro_arms, "Swap_BackboneOnly")
    acc_f = _req_arm_acc(macro_arms, "Swap_FFNOnly") if "Swap_FFNOnly" in macro_arms else acc_t
    acc_a = _req_arm_acc(macro_arms, "Swap_AttnOnly") if "Swap_AttnOnly" in macro_arms else acc_t
    if acc_t is None or acc_s is None or acc_v is None or acc_b is None or acc_f is None or acc_a is None:
        return None
    d_s, d_v, d_b = acc_s - acc_t, acc_v - acc_t, acc_b - acc_t
    return {
        "delta_acc_full_S": d_s, "delta_acc_vocab_only": d_v, "delta_acc_backbone_only": d_b,
        "delta_acc_ffn_only": acc_f - acc_t, "delta_acc_attn_only": acc_a - acc_t,
        "reasoning_interaction_residual": d_s - (d_v + d_b),
    }


def _invalidate_stale_causal_v80(
    s1_b: dict[str, Any], s2_b: Any, s3_b: Any, *, truncated_arms: set[str]
) -> list[str]:
    """Explicitly invalidate Stage 1/2/3 causal & role evidence rendered stale by re-census."""
    inv: list[str] = []
    for k, v in (
        ("fcd_pivots", []), ("n_fcd_pivots_bracket_verified", 0), ("n_fcd_pivots_earliest_certified", 0),
        ("single_token_swap_rescue_rate", None), ("fcd_vs_benign_comparison", None),
    ):
        if k in s1_b:
            s1_b[k] = v
            inv.append(f"stage1.{k}")
    for arm_nm in sorted(truncated_arms):
        if (rk := f"role_metrics_{arm_nm}_prefix") in s1_b:
            s1_b[rk] = None
            inv.append(f"stage1.{rk}")
    for stage_obj, prefix, keys in (
        (s2_b, "stage2", ("layer_geometry", "gdn_and_full_attn_at_pivots", "logit_flip_attribution")),
        (s3_b, "stage3", ("surgical_patches", "single_layer_causal_sweep")),
    ):
        if isinstance(stage_obj, dict) and (hits := [k for k in keys if k in stage_obj]):
            for k in hits:
                stage_obj[k] = None
                inv.append(f"{prefix}.{k}")
            stage_obj["causal_evidence_invalidated_by_recensus"] = True
    return inv


def _invalidate_summary_arm_v80(arm_obj: Any) -> None:
    if isinstance(arm_obj, dict):
        for sk in _SYNC_ARM_KEYS:
            if sk in arm_obj:
                arm_obj[sk] = None
        arm_obj["causal_evidence_invalidated_by_recensus"] = True


def _apply_s3_invalidations_v80(
    s3_b: Any, macro_arms: Mapping[str, Any], inv_summary: Sequence[str], *,
    inv_ev: bool, prefix: str, inv_out: list[str],
) -> None:
    for mk in inv_summary:
        _invalidate_summary_arm_v80(macro_arms[mk])
        inv_out.append(f"{prefix}macro_swap_arms.{mk}")
    if inv_summary and isinstance(s3_b, dict):
        s3_b["causal_evidence_invalidated_by_recensus"] = True
    if inv_ev and isinstance(s3_b, dict):
        for s3k in ("surgical_patches", "single_layer_causal_sweep"):
            if s3k in s3_b:
                s3_b[s3k] = None
                inv_out.append(f"{prefix}{s3k}")
                s3_b["causal_evidence_invalidated_by_recensus"] = True


def _handle_arms_none_v80(
    s3_b: Any, explicit_eos: tuple[int, ...] | None, inv_ev: bool, prefix: str, inv_out: list[str]
) -> None:
    if isinstance(s3_b, dict):
        if explicit_eos is not None and "resolved_eos_token_ids" in s3_b:
            s3_b["resolved_eos_token_ids"] = list(explicit_eos)
        if s3_b.get("macro_swap_interaction") is not None:
            s3_b["macro_swap_interaction"] = None
            s3_b["causal_evidence_invalidated_by_recensus"] = True
            inv_out.append(f"{prefix}macro_swap_interaction")
        _apply_s3_invalidations_v80(s3_b, {}, (), inv_ev=inv_ev, prefix=prefix, inv_out=inv_out)


def _is_bad_gold_set_v80(gs: set[str]) -> bool:
    """Return True if a PID's observed gold set has conflicting values or any non-normalizable entry."""
    return len(gs) > 1 or any(normalize_numeric_answer_v80(g) is None for g in gs)


def _resolve_s1_budget_golds_v80(
    rec_golds_sets: Mapping[str, set[str]],
    s1_rec_miss_g: set[str],
    pg_golds: Mapping[str, str],
    budget_pids: set[str],
    default_gold_sets: Mapping[str, set[str]],
    s3_part_golds: Mapping[str, set[str]],
    s3_part_miss: set[str],
    explicit_golds: Mapping[str, str] | None,
) -> tuple[dict[str, set[str]], dict[str, str], bool, bool]:
    """Resolve Stage 1 per-PID gold sets, invalid/conflict flags, and cross-stage safe population golds."""
    s1_saved: dict[str, set[str]] = {p_k: set(gs) for p_k, gs in rec_golds_sets.items()}
    for p_k, g_v in pg_golds.items():
        if p_k in budget_pids:
            s1_saved.setdefault(p_k, set()).add(g_v)
    for p_k in s1_rec_miss_g:
        if p_k in default_gold_sets:
            s1_saved.setdefault(p_k, set()).update(default_gold_sets[p_k])
    cross_golds: dict[str, set[str]] = {p_k: set(gs) for p_k, gs in s1_saved.items()}
    for p_k, gs in s3_part_golds.items():
        if p_k in budget_pids:
            cross_golds.setdefault(p_k, set()).update(gs)
    for p_k in s3_part_miss:
        if p_k in budget_pids and p_k in default_gold_sets:
            cross_golds.setdefault(p_k, set()).update(default_gold_sets[p_k])
    s1_bad = {p_k for p_k, gs in s1_saved.items() if _is_bad_gold_set_v80(gs)}
    cross_bad = {p_k for p_k, gs in cross_golds.items() if _is_bad_gold_set_v80(gs)}
    s1_unres = {p_k for p_k in s1_bad if not (explicit_golds and p_k in explicit_golds)}
    block_pop = {p_k for p_k in cross_bad if not (explicit_golds and p_k in explicit_golds)}
    orig_golds = {
        p_k: next(iter(gs))
        for p_k, gs in s1_saved.items()
        if p_k not in s1_bad and p_k not in block_pop and len(gs) == 1
    }
    gold_chg = bool(s1_bad) or (
        bool(explicit_golds)
        and any(k in budget_pids and s1_saved.get(k) != {v} for k, v in explicit_golds.items())
    )
    eff_golds = {**orig_golds, **{k: v for k, v in (explicit_golds or {}).items() if k in budget_pids}}
    return s1_saved, eff_golds, gold_chg, bool(s1_unres)


def _finalize_s3_interaction_v80(
    s3_b: dict[str, Any], macro_arms: Mapping[str, Any], *, can_recompute: bool, was_inv: bool,
    basis_chg: bool, prefix: str, inv_out: list[str],
) -> None:
    if (re_inter := _recompute_macro_interaction_v80(macro_arms) if can_recompute else None) is not None:
        s3_b["macro_swap_interaction"] = re_inter
        return
    if not was_inv or basis_chg:
        inv_out.append(f"{prefix}macro_swap_interaction")
        s3_b["causal_evidence_invalidated_by_recensus"] = True
    s3_b["macro_swap_interaction"] = None
