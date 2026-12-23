# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 matched/unmatched causal synchronization, cross-arm consistency, and Holdout isolation helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from chord_v80.reasoning_anatomy.gsm8k_parser import normalize_numeric_answer_v80
from chord_v80.reasoning_anatomy.recensus_validate import (  # noqa: F401
    _CORE_INTER_ARMS,
    _INTER_ARMS,
    _INTER_SWAP_ARMS,
    _OPT_INTER_ARMS,
    _SYNC_ARM_KEYS,
    _apply_s3_invalidations_v80,
    _extract_report_defaults_v80,
    _finalize_s3_interaction_v80,
    _handle_arms_none_v80,
    _invalidate_stale_causal_v80,
    _invalidate_summary_arm_v80,
    _is_bad_gold_set_v80,
    _is_seq_v80,
    _rec_depth_v80,
    _recompute_macro_interaction_v80,
    _req_arm_acc,
    _resolve_s1_budget_golds_v80,
    _resolve_stage_eos_v80,
    _validate_and_sync_token_scores_v80,
    _validate_explicit_golds_v80,
    _validate_finite_real_v80,
    _validate_macro_arms_v80,
    _validate_score_elements_v80,
    _validate_unit_prob_v80,
)


def _scan_s3_arms_meta_v80(
    macro_arms: Mapping[str, Any], *, participating: bool
) -> tuple[dict[str, set[str]], set[str], dict[str, set[int]], set[str]]:
    golds_sets, orig_depths = {}, {}
    missing_gold_pids, all_pids = set(), set()
    for mk_g in sorted(macro_arms.keys()):
        if (mk_g in _INTER_ARMS) != participating:
            continue
        rr = macro_arms[mk_g].get("records") if isinstance(macro_arms[mk_g], Mapping) else None
        if not _is_seq_v80(rr):
            continue
        for r in rr:
            if isinstance(r, Mapping) and isinstance(r.get("problem_id"), str):
                pr = r["problem_id"]
                all_pids.add(pr)
                if isinstance(r.get("gold_answer"), str):
                    golds_sets.setdefault(pr, set()).add(r["gold_answer"])
                else:
                    missing_gold_pids.add(pr)
                if (dv := _rec_depth_v80(r)) is not None:
                    orig_depths.setdefault(pr, set()).add(dv)
    return golds_sets, missing_gold_pids, orig_depths, all_pids


def _check_inter_consistency_v80(arm_records_by_key: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
    golds_by_pid: dict[str, set[str | None]] = {}
    depths_by_pid: dict[str, set[int]] = {}
    for recs in arm_records_by_key.values():
        for r in recs:
            pid = r["problem_id"]
            g = r["gold_answer"] if isinstance(r.get("gold_answer"), str) else None
            if g is not None and normalize_numeric_answer_v80(g) is None:
                return False
            golds_by_pid.setdefault(pid, set()).add(g)
            depths_by_pid.setdefault(pid, set()).add(int(r["prompt_initial_think_depth"]))
    return all(len(gs) <= 1 for gs in golds_by_pid.values()) and all(len(ds) <= 1 for ds in depths_by_pid.values())


def _scan_all_s3_scope_v80(
    s3_out: Any,
) -> tuple[set[str], set[str], dict[str, set[str]], dict[str, Any]]:
    inter_p: set[str] = set()
    other_p: set[str] = set()
    other_g: dict[str, set[str]] = {}
    orig_eos: dict[str, Any] = {}
    if isinstance(s3_out, Mapping):
        for k_s3, v_s3 in s3_out.items():
            if not isinstance(v_s3, Mapping):
                continue
            orig_eos[str(k_s3)] = v_s3.get("resolved_eos_token_ids")
            if isinstance(ma := v_s3.get("macro_swap_arms"), Mapping):
                inter_p.update(_scan_s3_arms_meta_v80(ma, participating=True)[3])
                og_m, _, _, op_m = _scan_s3_arms_meta_v80(ma, participating=False)
                other_p.update(op_m)
                for p_o, gs_o in og_m.items():
                    other_g.setdefault(p_o, set()).update(gs_o)
    return inter_p, other_p, other_g, orig_eos


def _resolve_unm_group_golds_v80(
    g_sets: Mapping[str, set[str]], miss_g: set[str], orig_d: Mapping[str, set[int]], pids: set[str],
    *, default_gold_sets: Mapping[str, set[str]], known_orig_golds_sets: Mapping[str, set[str]],
    explicit_golds: Mapping[str, str] | None, initial_think_depths: Mapping[str, int] | None, check_partial: bool,
    ignore_empty_pids: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, str], bool, bool, bool]:
    comb_g: dict[str, set[str]] = {p: set(gs) for p, gs in g_sets.items()}
    for p in miss_g:
        if p in default_gold_sets:
            comb_g.setdefault(p, set()).update(default_gold_sets[p])
        if check_partial and p in known_orig_golds_sets and _is_bad_gold_set_v80(known_orig_golds_sets[p]):
            comb_g.setdefault(p, set()).update(known_orig_golds_sets[p])
    conflicting = {p for p, gs in comb_g.items() if _is_bad_gold_set_v80(gs)}
    unresolved_pids = {p for p in conflicting if not (explicit_golds and p in explicit_golds)}
    orig_g: dict[str, set[str]] = {
        **{p: set(gs) for p, gs in default_gold_sets.items() if p not in comb_g},
        **{p: set(gs) for p, gs in comb_g.items()},
    }
    eff_g = {
        **{
            p: g
            for p, gs in default_gold_sets.items()
            if p not in conflicting and p not in comb_g and len(gs) == 1
            and normalize_numeric_answer_v80(g := next(iter(gs))) is not None
        },
        **{
            p: g
            for p, gs in comb_g.items()
            if len(gs) == 1 and normalize_numeric_answer_v80(g := next(iter(gs))) is not None
        },
        **({p: v for p, v in explicit_golds.items() if p in pids} if (explicit_golds and pids) else {}),
    }
    partial = check_partial and any(
        p in miss_g and p not in default_gold_sets and not (explicit_golds and p in explicit_golds) for p in g_sets
    )
    exp_chg = bool(explicit_golds) and (
        any(k in pids and orig_g.get(k) != {v} for k, v in explicit_golds.items()) if pids else (
            check_partial
            and any(
                k not in ignore_empty_pids and known_orig_golds_sets.get(k) != {v}
                for k, v in explicit_golds.items()
            )
        )
    )
    depth_chg = bool(pids) and isinstance(initial_think_depths, Mapping) and any(
        (k in orig_d) and any(d != v for d in orig_d[k]) for k, v in initial_think_depths.items()
    )
    return eff_g, bool(unresolved_pids), (bool(conflicting) or partial or exp_chg), depth_chg


def _recensus_s3_arm_v80(
    arm: dict[str, Any], *, mk: str, recensus_arm_fn: Callable[..., dict[str, Any]], bud_val: int | None,
    eos_arg: tuple[int, ...] | None, prior_eos: tuple[int, ...] | None, tokenizer: Any, golds: Mapping[str, str],
    initial_think_depths: Mapping[str, int] | None, legacy_num_ids: set[int] | None, loop_kw: Mapping[str, Any],
) -> tuple[dict[str, Any], set[str], int, bool, bool, bool]:
    recs = [r for r in arm["records"] if isinstance(r, Mapping) and isinstance(r.get("problem_id"), str)]
    prev_ok = {r["problem_id"]: r["correct_strict"] for r in recs if isinstance(r.get("correct_strict"), bool)}
    prev_hit = {r["problem_id"]: r["hit_max_tokens"] for r in recs if isinstance(r.get("hit_max_tokens"), bool)}
    prev_depths = {r["problem_id"]: dv for r in recs if (dv := _rec_depth_v80(r)) is not None}
    prev_acc = arm.get("strict_accuracy")
    re_m = recensus_arm_fn(
        arm, arm_name=mk, budget=bud_val, eos_token_ids=eos_arg, prior_eos_token_ids=prior_eos, tokenizer=tokenizer,
        gold_answers=golds if (tokenizer is not None and golds) else None,
        initial_think_depths=initial_think_depths, known_numeric_ids=legacy_num_ids, **loop_kw,
    )
    rd = re_m["recensus_diff"]
    any_trunc = bool(rd.pop("_any_truncated", False))
    rd.pop("_raw_len_by_pid", None)
    rd.pop("_truncated_len_by_pid", None)
    new_ok = {r["problem_id"]: bool(r["correct_strict"]) for r in re_m["records"]}
    new_hit = {r["problem_id"]: bool(r["hit_max_tokens"]) for r in re_m["records"]}
    new_d = {r["problem_id"]: int(r["prompt_initial_think_depth"]) for r in re_m["records"]}
    d_chg = any(new_d.get(p) != d for p, d in prev_depths.items())
    ok_chg = (prev_acc is not None and prev_acc != re_m["strict_accuracy"]) or any(
        new_ok.get(p) != v for p, v in prev_ok.items()
    )
    chg = any_trunc or d_chg or ok_chg or any(new_hit.get(p) != v for p, v in prev_hit.items())
    return re_m, set(new_ok.keys()), int(rd["used_gold_reparse_count"]), chg, d_chg, ok_chg


def _sync_stage3_for_budget_v80(
    s3_b: Mapping[str, Any], s1_b: Mapping[str, Any], b_key: str, *, recensus_arm_fn: Callable[..., dict[str, Any]],
    bud_val: int | None, s1_prior_eos: tuple[int, ...] | None, explicit_eos: tuple[int, ...] | None, tokenizer: Any,
    s1_saved_golds: Mapping[str, set[str]], default_gold_sets: Mapping[str, set[str]], pg_golds: Mapping[str, str],
    eff_golds: Mapping[str, str], explicit_golds: Mapping[str, str] | None, s1_unresolved_gold_conflict: bool,
    initial_think_depths: Mapping[str, int] | None, legacy_num_ids: set[int], loop_kw: Mapping[str, Any],
    unmodified_macro_arms: list[str], scoring_basis_changed: bool, require_full_reparse: bool,
) -> list[str]:
    """Validate & sync Stage 3 macro arms using Stage 3 EOS basis, cross-arm consistency, and Holdout isolation."""
    s3_eff_eos, s3_prior_eos, s3_eos_chg = _resolve_stage_eos_v80(s3_b, s1_prior_eos, explicit_eos)
    s1_eff_eos = s1_prior_eos if explicit_eos is None else explicit_eos
    s1_s3_eos_mismatch = ((s1_eff_eos is None) != (s3_eff_eos is None)) or (
        s1_eff_eos is not None and s3_eff_eos is not None and frozenset(s1_eff_eos) != frozenset(s3_eff_eos)
    )
    raw_arms = s3_b.get("macro_swap_arms")
    if raw_arms is None:
        inv_none: list[str] = []
        _handle_arms_none_v80(s3_b, explicit_eos, s3_eos_chg and not scoring_basis_changed, "stage3.", inv_none)
        return inv_none
    if not isinstance(raw_arms, Mapping):
        raise ValueError(f"Budget {b_key!r} stage3 'macro_swap_arms' must be a mapping")
    _validate_macro_arms_v80(macro_arms := raw_arms, b_key)
    t_pids = {r["problem_id"] for r in s1_b["teacher"]["records"]} if "teacher" in s1_b else set()
    s_pids = {r["problem_id"] for r in s1_b["student"]["records"]} if "student" in s1_b else set()
    budget_pids, ref_ok = (t_pids | s_pids), bool(t_pids) and (t_pids == s_pids)
    inter_g_sets, inter_miss_g, _, inter_pids = _scan_s3_arms_meta_v80(macro_arms, participating=True)
    other_g_sets, _, _, other_pids = _scan_s3_arms_meta_v80(macro_arms, participating=False)
    s3_ts_has_recs = {
        k: (isinstance(macro_arms.get(k), Mapping) and _is_seq_v80(macro_arms[k].get("records"))) for k in ("T", "S")
    }
    comb_orig_golds: dict[str, set[str]] = {p: set(gs) for p, gs in inter_g_sets.items()}
    for p, gs in s1_saved_golds.items():
        if p in inter_pids or (not s3_ts_has_recs["T"] and p in t_pids) or (not s3_ts_has_recs["S"] and p in s_pids):
            comb_orig_golds.setdefault(p, set()).update(gs)
    for p in inter_miss_g:
        if p in default_gold_sets:
            comb_orig_golds.setdefault(p, set()).update(default_gold_sets[p])
    s1_miss_g = {
        r["problem_id"]
        for sk, fk in (("T", "teacher"), ("S", "student"))
        if sk in macro_arms and not s3_ts_has_recs[sk] and fk in s1_b
        for r in s1_b[fk]["records"] if not isinstance(r.get("gold_answer"), str)
    }
    inter_conf = {p for p, gs in comb_orig_golds.items() if _is_bad_gold_set_v80(gs)}
    inter_unres_pids = {p for p in inter_conf if not (explicit_golds and p in explicit_golds)}
    inter_unresolved = s1_unresolved_gold_conflict or bool(inter_unres_pids)
    inter_partial = any(p in (inter_miss_g | s1_miss_g) and p not in eff_golds for p in inter_g_sets)
    inter_gold_chg = inter_partial or bool(inter_conf) or (
        bool(explicit_golds)
        and any(k in inter_pids and comb_orig_golds.get(k) != {v} for k, v in explicit_golds.items())
    )
    inter_golds = {
        **{
            p: g
            for p, gs in comb_orig_golds.items()
            if len(gs) == 1 and normalize_numeric_answer_v80(g := next(iter(gs))) is not None
        },
        **{p: v for p, v in (explicit_golds or {}).items() if p in inter_pids},
    }
    other_golds = {
        **{
            p: g
            for p, gs in default_gold_sets.items()
            if p in other_pids and p not in other_g_sets and len(gs) == 1
            and normalize_numeric_answer_v80(g := next(iter(gs))) is not None
        },
        **{
            p: g
            for p, g in pg_golds.items()
            if p in other_pids and p not in other_g_sets and normalize_numeric_answer_v80(g) is not None
        },
        **{
            p: g
            for p, gs in other_g_sets.items()
            if len(gs) == 1 and normalize_numeric_answer_v80(g := next(iter(gs))) is not None
        },
        **{p: v for p, v in (explicit_golds or {}).items() if p in other_pids},
    }
    def _other_orig(k: str) -> set[str] | None:
        return other_g_sets[k] if k in other_g_sets else (
            {pg_golds[k]} if k in pg_golds else (default_gold_sets[k] if k in default_gold_sets else None)
        )
    other_gold_chg = any(len(gs) > 1 for gs in other_g_sets.values()) or (
        bool(explicit_golds) and any(
            (k in other_pids or (not other_pids and k not in budget_pids and k not in inter_pids))
            and _other_orig(k) != {v}
            for k, v in explicit_golds.items()
        )
    )
    other_d_chg = (not other_pids) and isinstance(initial_think_depths, Mapping) and any(
        k not in budget_pids and k not in inter_pids for k in initial_think_depths
    )
    arm_pids_by_key, arm_reparsed_by_key = {}, {}
    unmod_inter, unmod_other, inv_s3 = [], [], []
    any_inter_chg = any_inter_d_chg = any_inter_ok_chg = any_other_chg = s3_ts_eos_mismatch = False
    def _run_arm(mk_nm: str, obj: dict[str, Any], *, arm_golds: Mapping[str, str], is_inter: bool) -> dict[str, Any]:
        nonlocal any_inter_chg, any_inter_d_chg, any_inter_ok_chg, any_other_chg
        re_m, pids_k, rep_cnt, chg, d_chg, ok_chg = _recensus_s3_arm_v80(
            obj, mk=mk_nm, recensus_arm_fn=recensus_arm_fn, bud_val=bud_val, eos_arg=s3_eff_eos,
            prior_eos=s3_prior_eos, tokenizer=tokenizer, golds=arm_golds, initial_think_depths=initial_think_depths,
            legacy_num_ids=legacy_num_ids, loop_kw=loop_kw,
        )
        if is_inter:
            arm_pids_by_key[mk_nm], arm_reparsed_by_key[mk_nm] = pids_k, rep_cnt
            any_inter_chg, any_inter_d_chg = (any_inter_chg or chg), (any_inter_d_chg or d_chg)
            any_inter_ok_chg = any_inter_ok_chg or ok_chg
        else:
            any_other_chg = any_other_chg or chg
        return re_m
    for short_k, full_k in (("T", "teacher"), ("S", "student")):
        if short_k not in macro_arms:
            continue
        m_ts = macro_arms[short_k]
        if isinstance(m_ts, dict) and _is_seq_v80(m_ts.get("records")):
            macro_arms[short_k] = _run_arm(short_k, m_ts, arm_golds=inter_golds, is_inter=True)  # type: ignore[index]
        elif isinstance(m_ts, dict) and s1_s3_eos_mismatch:
            _invalidate_summary_arm_v80(m_ts)
            inv_s3.append(f"stage3.macro_swap_arms.{short_k}")
            s3_ts_eos_mismatch = True
        elif isinstance(m_ts, dict) and full_k in s1_b:
            for sk in _SYNC_ARM_KEYS:
                v = s1_b[full_k][sk]
                m_ts[sk] = dict(v) if isinstance(v, Mapping) else v
        elif isinstance(m_ts, dict):
            unmod_inter.append(short_k)
            unmodified_macro_arms.append(f"{b_key}:{short_k}")
    for mk in sorted(macro_arms.keys()):
        if mk in ("T", "S"):
            continue
        m_obj, is_inter = macro_arms[mk], mk in _INTER_ARMS
        if isinstance(m_obj, dict) and _is_seq_v80(m_obj.get("records")):
            arm_g = inter_golds if is_inter else other_golds
            macro_arms[mk] = _run_arm(mk, m_obj, arm_golds=arm_g, is_inter=is_inter)  # type: ignore[index]
        else:
            (unmod_inter if is_inter else unmod_other).append(mk)
            unmodified_macro_arms.append(f"{b_key}:{mk}")
    if explicit_eos is not None and isinstance(s3_b, dict) and "resolved_eos_token_ids" in s3_b:
        s3_b["resolved_eos_token_ids"] = list(explicit_eos)
    inter_basis_chg = (
        scoring_basis_changed or any_inter_chg or any_inter_d_chg or inter_gold_chg or s3_eos_chg or s3_ts_eos_mismatch
    )
    inter_req_full = require_full_reparse or any_inter_d_chg or inter_gold_chg or any_inter_ok_chg
    other_basis_chg = inter_basis_chg or any_other_chg or other_gold_chg or other_d_chg
    _apply_s3_invalidations_v80(
        s3_b, macro_arms, (unmod_inter if inter_basis_chg else []) + (unmod_other if other_basis_chg else []),
        inv_ev=(inter_basis_chg and not scoring_basis_changed), prefix="stage3.", inv_out=inv_s3,
    )
    if s3_ts_eos_mismatch and isinstance(s3_b, dict):
        s3_b["causal_evidence_invalidated_by_recensus"] = True
    if "macro_swap_interaction" in s3_b and isinstance(s3_b, dict):
        was_inv = s3_b["macro_swap_interaction"] is None
        present_inter = [k for k in (_CORE_INTER_ARMS + _OPT_INTER_ARMS) if k in macro_arms]
        pop_ok = ref_ok and all((arm_pids_by_key[k] == t_pids) for k in present_inter if k in arm_pids_by_key)
        inter_recs: dict[str, Sequence[Mapping[str, Any]]] = {}
        for k in present_inter:
            ar = macro_arms[k].get("records") if isinstance(macro_arms[k], Mapping) else None
            if _is_seq_v80(ar):
                inter_recs[k] = ar
            elif k in ("T", "S") and (fk := ("teacher" if k == "T" else "student")) in s1_b:
                inter_recs[k] = s1_b[fk]["records"]
        all_swaps_recs = all(k in arm_pids_by_key for k in present_inter if k in _INTER_SWAP_ARMS)
        rec_reparse_counts: list[tuple[int, int]] = []
        for k in present_inter:
            if k in arm_pids_by_key:
                rec_reparse_counts.append((arm_reparsed_by_key[k], len(t_pids)))
            elif k in ("T", "S") and (fk := ("teacher" if k == "T" else "student")) in s1_b:
                rec_reparse_counts.append((int(s1_b[fk]["recensus_diff"]["used_gold_reparse_count"]), len(t_pids)))
        partial_reparse = any(c > 0 for c, _ in rec_reparse_counts) and any(c < n for c, n in rec_reparse_counts)
        full_reparse_ok = all_swaps_recs and all(
            (arm_reparsed_by_key[k] == len(t_pids)) if k in arm_pids_by_key else (
                k in ("T", "S")
                and (fk := ("teacher" if k == "T" else "student")) in s1_b
                and int(s1_b[fk]["recensus_diff"]["used_gold_reparse_count"]) == len(t_pids)
            )
            for k in present_inter
        )
        can_re = (
            all(k in macro_arms for k in _CORE_INTER_ARMS) and pop_ok and not s3_ts_eos_mismatch
            and not inter_unresolved and not partial_reparse and _check_inter_consistency_v80(inter_recs)
            and (not was_inv or (inter_basis_chg and full_reparse_ok))
            and (not inter_basis_chg or (all_swaps_recs and (not inter_req_full or full_reparse_ok)))
        )
        _finalize_s3_interaction_v80(
            s3_b, macro_arms, can_recompute=can_re, was_inv=was_inv,
            basis_chg=inter_basis_chg, prefix="stage3.", inv_out=inv_s3,
        )
    return inv_s3


def _validate_and_sync_unmatched_stage3_v80(
    s3_out: Mapping[str, Any] | None, matched_budgets: set[str], *, recensus_arm_fn: Callable[..., dict[str, Any]],
    eff_global_non_eos_chg: bool, eff_global_other_chg: bool, all_s1_pids: set[str], global_other_only: set[str],
    default_eos: tuple[int, ...] | None, explicit_eos: tuple[int, ...] | None, tokenizer: Any,
    default_gold_sets: Mapping[str, set[str]], known_orig_golds_sets: Mapping[str, set[str]],
    explicit_golds: Mapping[str, str] | None, initial_think_depths: Mapping[str, int] | None,
    loop_kw: Mapping[str, Any],
) -> tuple[list[str], set[str]]:
    """Validate unmatched Stage 3 budgets with participating-arm isolation, cross-arm checks, and EOS rules."""
    if not isinstance(s3_out, Mapping):
        return [], set()
    invalidated, changed_budgets = [], set()
    for b3, s3_b in sorted(s3_out.items()):
        b3_s = str(b3)
        if b3_s in matched_budgets:
            continue
        eff_b3_eos, prior_b3_eos, unm_eos_chg = _resolve_stage_eos_v80(s3_b, default_eos, explicit_eos)
        raw_arms = s3_b.get("macro_swap_arms")
        if raw_arms is None:
            if unm_eos_chg:
                changed_budgets.add(b3_s)
            _handle_arms_none_v80(
                s3_b, explicit_eos, eff_global_non_eos_chg or unm_eos_chg, f"{b3_s}:stage3.", invalidated
            )
            continue
        if not isinstance(raw_arms, Mapping):
            raise ValueError(f"Unmatched Stage 3 budget {b3_s!r} 'macro_swap_arms' must be a mapping")
        _validate_macro_arms_v80(raw_arms, b3_s)
        bud_i = int(b3_s) if b3_s.isdigit() else None
        i_gs, i_mg, i_od, i_pids = _scan_s3_arms_meta_v80(raw_arms, participating=True)
        o_gs, o_mg, o_od, o_pids = _scan_s3_arms_meta_v80(raw_arms, participating=False)
        other_only = (o_pids | global_other_only) - all_s1_pids - i_pids
        unm_inter_golds, unm_unresolved, unm_inter_g_chg, unm_inter_d_chg = _resolve_unm_group_golds_v80(
            i_gs, i_mg, i_od, i_pids, default_gold_sets=default_gold_sets, known_orig_golds_sets=known_orig_golds_sets,
            explicit_golds=explicit_golds, initial_think_depths=initial_think_depths, check_partial=True,
            ignore_empty_pids=other_only,
        )
        unm_other_golds, _, other_g_chg, other_d_chg = _resolve_unm_group_golds_v80(
            o_gs, o_mg, o_od, o_pids, default_gold_sets=default_gold_sets, known_orig_golds_sets=known_orig_golds_sets,
            explicit_golds=explicit_golds, initial_think_depths=initial_think_depths, check_partial=False,
        )
        arm_pids, arm_reparsed = {}, {}
        summary_inter, summary_other = [], []
        any_inter_chg = any_inter_ok_chg = any_other_chg = False
        for mk, arm in sorted(raw_arms.items()):
            is_inter = mk in _INTER_ARMS
            if isinstance(arm, dict) and _is_seq_v80(arm.get("records")):
                re_m, pids_k, rep_cnt, chg, _, ok_chg = _recensus_s3_arm_v80(
                    arm, mk=mk, recensus_arm_fn=recensus_arm_fn, bud_val=bud_i,
                    eos_arg=eff_b3_eos, prior_eos=prior_b3_eos, tokenizer=tokenizer,
                    golds=unm_inter_golds if is_inter else unm_other_golds,
                    initial_think_depths=initial_think_depths, legacy_num_ids=None, loop_kw=loop_kw,
                )
                if is_inter:
                    any_inter_chg, any_inter_ok_chg = (any_inter_chg or chg), (any_inter_ok_chg or ok_chg)
                    arm_pids[mk], arm_reparsed[mk] = pids_k, rep_cnt
                else:
                    any_other_chg = any_other_chg or chg
                raw_arms[mk] = re_m  # type: ignore[index]
            else:
                (summary_inter if is_inter else summary_other).append(mk)
        if explicit_eos is not None and isinstance(s3_b, dict) and "resolved_eos_token_ids" in s3_b:
            s3_b["resolved_eos_token_ids"] = list(explicit_eos)
        unm_inter_basis_chg = (
            unm_eos_chg or unm_inter_g_chg or unm_inter_d_chg or any_inter_chg
            or ((not bool(i_pids)) and eff_global_non_eos_chg)
        )
        unm_other_basis_chg = (
            unm_inter_basis_chg or any_other_chg or other_g_chg or other_d_chg
            or ((not bool(o_pids)) and (eff_global_non_eos_chg or eff_global_other_chg))
        )
        if unm_inter_basis_chg:
            changed_budgets.add(b3_s)
        unm_req_full = unm_inter_g_chg or unm_inter_d_chg or any_inter_ok_chg
        inv_s_u = (summary_inter if unm_inter_basis_chg else []) + (summary_other if unm_other_basis_chg else [])
        _apply_s3_invalidations_v80(
            s3_b, raw_arms, inv_s_u, inv_ev=unm_inter_basis_chg, prefix=f"{b3_s}:stage3.", inv_out=invalidated,
        )
        if "macro_swap_interaction" in s3_b and isinstance(s3_b, dict):
            was_inv = s3_b["macro_swap_interaction"] is None
            present_inter = [k for k in (_CORE_INTER_ARMS + _OPT_INTER_ARMS) if k in raw_arms]
            rec_pids = [arm_pids[k] for k in present_inter if k in arm_pids]
            pop_ok = not rec_pids or (bool(rec_pids[0]) and all(p == rec_pids[0] for p in rec_pids))
            inter_recs_u = {k: raw_arms[k]["records"] for k in present_inter if k in arm_pids}
            all_inter_recs = all(k in arm_pids for k in present_inter)
            no_inter_recs = not any(k in arm_pids for k in present_inter)
            rec_reparse_u = [(arm_reparsed[k], len(arm_pids[k])) for k in present_inter if k in arm_pids]
            partial_reparse_u = any(c > 0 for c, _ in rec_reparse_u) and any(c < n for c, n in rec_reparse_u)
            full_reparse_ok = all_inter_recs and all(
                bool(arm_pids[k]) and arm_reparsed[k] == len(arm_pids[k]) for k in present_inter
            )
            can_re = (
                all(k in raw_arms for k in _CORE_INTER_ARMS) and pop_ok and (all_inter_recs or no_inter_recs)
                and not unm_unresolved and not partial_reparse_u and _check_inter_consistency_v80(inter_recs_u)
                and (not was_inv or (unm_inter_basis_chg and full_reparse_ok))
                and (not unm_inter_basis_chg or (all_inter_recs and (not unm_req_full or full_reparse_ok)))
            )
            _finalize_s3_interaction_v80(
                s3_b, raw_arms, can_recompute=can_re, was_inv=was_inv,
                basis_chg=unm_inter_basis_chg, prefix=f"{b3_s}:stage3.", inv_out=invalidated,
            )
    return invalidated, changed_budgets
