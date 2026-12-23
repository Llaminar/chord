# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Offline post-hoc re-census, strict schema validation, and derived Stage 1/2/3 synchronization."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259, loads_strict_rfc8259
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    DEFAULT_LOOP_MIN_REPEAT_V80,
    DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    DEFAULT_LOOP_NGRAM_V80,
    DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
    DEFAULT_TAIL_WINDOW_V80,
    DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    EosTokenSpecV80,
    analyze_tail_repetition_v80,
    classify_failure_mode_v80,
    extract_gsm8k_answer_v80,
    infer_numeric_flags_from_tokens_v80,
    max_ngram_repeat_v80,
    normalize_eos_token_ids_v80,
    normalize_numeric_answer_v80,
    resolve_prob_initial_think_depth_v80,
)
from chord_v80.reasoning_anatomy.recensus_sync import (
    _extract_report_defaults_v80,
    _invalidate_stale_causal_v80,
    _resolve_s1_budget_golds_v80,
    _resolve_stage_eos_v80,
    _scan_all_s3_scope_v80,
    _scan_s3_arms_meta_v80,
    _sync_stage3_for_budget_v80,
    _validate_and_sync_token_scores_v80,
    _validate_and_sync_unmatched_stage3_v80,
    _validate_explicit_golds_v80,
)
from chord_v80.reasoning_anatomy.tail_loop_ops import (
    _collect_legacy_numeric_token_ids_v80,
    _first_raw_div_v80,
    _index_roles_by_pid_v80,
    _req_bool,
    _req_bool_list,
    _req_nonneg_int,
    _req_nonneg_int_list,
    _req_str_map,
    _strip_aligned_eos_v80,
    summarize_arm_records_v80,
)


def recensus_arm_records_v80(
    arm_report: Mapping[str, Any], *, per_problem_token_scores: Sequence[Mapping[str, Any]] | None = None,
    arm_name: str = "teacher", budget: int | None = None, eos_token_ids: EosTokenSpecV80 = None,
    prior_eos_token_ids: EosTokenSpecV80 = None, tokenizer: Any = None, gold_answers: Mapping[str, str] | None = None,
    initial_think_depths: Mapping[str, int] | None = None, known_numeric_ids: set[int] | None = None,
    tail_window: int = DEFAULT_TAIL_WINDOW_V80, n: int = DEFAULT_LOOP_NGRAM_V80,
    min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80, min_tail_coverage: float = DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    max_unique_ratio: float = DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    min_window_tokens: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    terminal_block_min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    severe_coverage: float = DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    severe_max_unique: float = DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
) -> dict[str, Any]:
    """Post-hoc re-census saved arm ``records`` without regenerating any model tokens."""
    if not isinstance(arm_report, Mapping):
        raise ValueError(f"arm_report for {arm_name!r} must be a mapping")
    raw_records = arm_report.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
        raise ValueError(f"arm_report for {arm_name!r} is missing a 'records' sequence")
    gold_map = None if gold_answers is None else _validate_explicit_golds_v80(gold_answers)
    if gold_map and tokenizer is None:
        raise ValueError("gold_answers override requires tokenizer to re-parse answers")
    if initial_think_depths is not None and not isinstance(initial_think_depths, Mapping):
        raise ValueError("initial_think_depths must be a mapping")

    roles_by_pid = _index_roles_by_pid_v80(per_problem_token_scores, arm_name)
    legacy_num_ids = (
        set(known_numeric_ids) if known_numeric_ids is not None
        else _collect_legacy_numeric_token_ids_v80([(arm_name, arm_report)], per_problem_token_scores)
    )
    eos_known, eos_set = (eos_token_ids is not None), set(normalize_eos_token_ids_v80(eos_token_ids))
    prior_eos_set = None if prior_eos_token_ids is None else set(normalize_eos_token_ids_v80(prior_eos_token_ids))
    before_census: dict[str, int] = {}
    if arm_report.get("failure_mode_census") is not None:
        raw_bc = arm_report["failure_mode_census"]
        if not isinstance(raw_bc, Mapping):
            raise ValueError(f"arm_report['failure_mode_census'] for {arm_name!r} must be a mapping")
        for k_bc, v_bc in sorted(raw_bc.items()):
            if not isinstance(k_bc, str):
                raise ValueError(f"Invalid failure_mode_census key {k_bc!r}")
            before_census[k_bc] = _req_nonneg_int(v_bc, f"{arm_name}.failure_mode_census[{k_bc!r}]")

    updated_records: list[dict[str, Any]] = []
    raw_len_by_pid, truncated_len_by_pid, reclass_matrix = {}, {}, {}
    any_truncated, seen_pids = False, set()
    reclassified_cnt = roles_aligned = roles_missing = used_gold_reparse = 0

    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"arm_report['records'][{idx}] must be a mapping")
        if "problem_id" not in rec or not isinstance(rec["problem_id"], str):
            raise ValueError(f"arm_report['records'][{idx}] missing string field 'problem_id'")
        pid = rec["problem_id"]
        if pid in seen_pids:
            raise ValueError(f"Duplicate problem_id {pid!r} in {arm_name}.records")
        seen_pids.add(pid)
        ctx = f"{arm_name}.records[{pid}]"
        if "gen_ids" not in rec:
            raise ValueError(f"{ctx} missing required field 'gen_ids'")
        raw_ids = _req_nonneg_int_list(rec["gen_ids"], f"{ctx}.gen_ids")
        raw_roles = roles_by_pid.get(pid)
        raw_num = rec.get("gen_is_numeric")
        raw_is_num = None if raw_num is None else _req_bool_list(raw_num, f"{ctx}.gen_is_numeric")
        gen_c, parse_ids, _, parse_roles, num_c, parse_num, ended_eos = _strip_aligned_eos_v80(
            raw_ids, raw_roles, raw_is_num, eos_set
        )
        raw_len_by_pid[pid], truncated_len_by_pid[pid] = len(raw_ids), len(gen_c)
        discarded_non_eos = any(tid not in eos_set for tid in raw_ids[len(gen_c) :])
        roles_aligned += int(parse_roles is not None)
        roles_missing += int(parse_roles is None)

        if "hit_max_tokens" in rec:
            rec_hit = _req_bool(rec, "hit_max_tokens", ctx)
        elif budget is None or not eos_known:
            raise ValueError(f"{ctx} missing required bool field 'hit_max_tokens'")
        else:
            rec_hit = False
        hit_max = ((len(gen_c) >= int(budget)) and not ended_eos) if (budget is not None and eos_known) else rec_hit
        if prior_eos_set is not None:
            prior_parse_ids = _strip_aligned_eos_v80(raw_ids, None, None, prior_eos_set)[1]
            parse_span_changed = parse_ids != prior_parse_ids
        else:
            prior_parse_ids = []
            parse_span_changed = discarded_non_eos or bool(gen_c[len(parse_ids) :])
        any_truncated = any_truncated or (len(gen_c) < len(raw_ids)) or parse_span_changed

        eff_is_num: list[bool] | None = parse_num
        tok_texts: list[str] | None = None
        recovered_from_legacy = False
        if tokenizer is not None:
            tok_texts, eff_is_num = infer_numeric_flags_from_tokens_v80(tokenizer, parse_ids)
        elif eff_is_num is None and legacy_num_ids:
            if parse_roles is not None:
                eff_is_num = [
                    (tid in legacy_num_ids) or (rl == "digit_number")
                    for tid, rl in zip(parse_ids, parse_roles, strict=True)
                ]
                recovered_from_legacy = any(
                    e and (rl != "digit_number") for e, rl in zip(eff_is_num, parse_roles, strict=True)
                )
            else:
                eff_is_num = [tid in legacy_num_ids for tid in parse_ids]
                recovered_from_legacy = True

        tail_info = analyze_tail_repetition_v80(
            parse_ids, token_is_numeric=eff_is_num, token_texts=tok_texts,
            token_roles=None if eff_is_num is not None else parse_roles,
            tail_window=tail_window, n=n, min_repeat=min_repeat, min_tail_coverage=min_tail_coverage,
            max_unique_ratio=max_unique_ratio, min_window_tokens=min_window_tokens,
            terminal_block_min_copies=terminal_block_min_copies,
            severe_coverage=severe_coverage, severe_max_unique=severe_max_unique,
        )
        num_src = "roles_reconstructed_numeric" if recovered_from_legacy else str(tail_info["numeric_signal_source"])
        max_rep = max_ngram_repeat_v80(parse_ids, n=n)

        raw_rec_gold = rec.get("gold_answer")
        if raw_rec_gold is not None and not isinstance(raw_rec_gold, str):
            raise ValueError(f"{ctx}.gold_answer must be str or None, got {raw_rec_gold!r}")
        gold_val = gold_map[pid] if (gold_map is not None and pid in gold_map) else raw_rec_gold
        gold_norm = None if gold_val is None else normalize_numeric_answer_v80(gold_val)
        if (discarded_non_eos or parse_span_changed) and (tokenizer is None or gold_norm is None):
            if discarded_non_eos:
                reason = f"internal EOS truncated non-EOS tokens ({len(raw_ids)} -> {len(gen_c)})"
            elif prior_eos_set is None or len(parse_ids) < len(prior_parse_ids):
                reason = "terminal token(s) newly stripped by EOS override"
            else:
                reason = "removed former terminal EOS token(s) now enter parsed text"
            raise ValueError(f"{ctx}: {reason}; tokenizer and gold_answer are required to re-parse answer correctness")

        orig_d = (
            _req_nonneg_int(rec["prompt_initial_think_depth"], f"{ctx}.prompt_initial_think_depth")
            if rec.get("prompt_initial_think_depth") is not None
            else resolve_prob_initial_think_depth_v80(rec)
        )
        if initial_think_depths is not None and pid in initial_think_depths:
            init_d = _req_nonneg_int(initial_think_depths[pid], f"{ctx}.initial_think_depths[{pid!r}]")
            if init_d != orig_d and (tokenizer is None or gold_norm is None):
                raise ValueError(
                    f"{ctx}: changing prompt_initial_think_depth ({orig_d} -> {init_d}) "
                    "requires tokenizer and gold_answer to re-parse answer correctness"
                )
        else:
            init_d = orig_d

        if tokenizer is not None and gold_norm is not None:
            parsed = extract_gsm8k_answer_v80(
                str(tokenizer.decode(parse_ids)),
                gold_answer=gold_val, token_ids=None, hit_max_tokens=hit_max, initial_think_depth=init_d,
            )
            correct_strict, correct_fallback = bool(parsed["correct_strict"]), bool(parsed["correct_fallback"])
            gold_in_trace, closed_think = bool(parsed["gold_in_trace"]), bool(parsed["closed_think"])
            strict_pred, fallback_pred = parsed["strict_pred"], parsed["fallback_pred"]
            used_gold_reparse += 1
        else:
            correct_strict = _req_bool(rec, "correct_strict", ctx)
            correct_fallback = _req_bool(rec, "correct_fallback", ctx)
            closed_think = _req_bool(rec, "closed_think", ctx)
            gold_in_trace = (
                _req_bool(rec, "gold_in_trace", ctx)
                if "gold_in_trace" in rec
                else bool(correct_fallback or correct_strict)
            )
            strict_pred, fallback_pred = rec.get("strict_pred"), rec.get("fallback_pred")

        new_fm, strict_outcome = classify_failure_mode_v80(
            correct_strict=correct_strict, is_repetition_loop=bool(tail_info["is_repetition_loop"]),
            closed_think=closed_think, hit_max_tokens=hit_max,
            strict_pred=None if strict_pred is None else str(strict_pred), gold_in_trace=gold_in_trace,
        )
        old_fm = str(rec.get("failure_mode", "unknown"))
        if old_fm != new_fm:
            reclassified_cnt += 1
            reclass_matrix[f"{old_fm}->{new_fm}"] = reclass_matrix.get(f"{old_fm}->{new_fm}", 0) + 1
        persisted_is_num = (
            list(eff_is_num) + [False] * (len(gen_c) - len(eff_is_num))
            if (eff_is_num is not None and (num_c is None or tokenizer is not None))
            else num_c
        )

        new_rec = dict(rec)
        new_rec.update({
            "problem_id": pid, "gen_ids": gen_c, "gen_len": len(gen_c), "prompt_initial_think_depth": int(init_d),
            "hit_max_tokens": bool(hit_max), "correct_strict": bool(correct_strict),
            "correct_fallback": bool(correct_fallback), "gold_in_trace": bool(gold_in_trace),
            "closed_think": bool(closed_think), "max_ngram_repeat": int(max_rep), "strict_pred": strict_pred,
            "fallback_pred": fallback_pred, "previous_failure_mode": old_fm, "failure_mode": new_fm,
            "strict_outcome": strict_outcome, "is_repetition_loop": bool(tail_info["is_repetition_loop"]),
            "loop_trigger": str(tail_info["loop_trigger"]), "tail_window_len": int(tail_info["tail_window_len"]),
            "tail_repeat_coverage": float(tail_info["tail_repeat_coverage"]),
            "tail_unique_ngram_ratio": float(tail_info["tail_unique_ngram_ratio"]),
            "tail_max_ngram_repeat": int(tail_info["tail_max_ngram_repeat"]),
            "tail_nonrepeat_numeric_tokens": int(tail_info["tail_nonrepeat_numeric_tokens"]),
            "terminal_periodic_span": int(tail_info["terminal_periodic_span"]),
            "terminal_periodic_period": int(tail_info["terminal_periodic_period"]),
            "terminal_periodic_copies": int(tail_info["terminal_periodic_copies"]), "numeric_signal_source": num_src,
        })
        if persisted_is_num is not None:
            new_rec["gen_is_numeric"] = persisted_is_num
        if gold_val is not None and (gold_norm is not None or raw_rec_gold is not None):
            new_rec["gold_answer"] = gold_val
        updated_records.append(new_rec)

    _validate_and_sync_token_scores_v80(per_problem_token_scores, arm_name, raw_len_by_pid)
    summary = summarize_arm_records_v80(updated_records)
    summary["recensus_diff"] = {
        "before_failure_mode_census": before_census, "after_failure_mode_census": dict(summary["failure_mode_census"]),
        "reclassified_count": int(reclassified_cnt),
        "reclassification_matrix": {k: reclass_matrix[k] for k in sorted(reclass_matrix)},
        "roles_aligned_count": int(roles_aligned), "roles_missing_count": int(roles_missing),
        "used_tokenizer": bool(tokenizer is not None), "used_gold_reparse_count": int(used_gold_reparse),
        "_raw_len_by_pid": raw_len_by_pid, "_truncated_len_by_pid": truncated_len_by_pid,
        "_any_truncated": any_truncated,
    }
    return summary


def recensus_report_v80(
    report: Mapping[str, Any], *, tokenizer: Any = None, gold_answers: Mapping[str, str] | None = None,
    eos_token_ids: EosTokenSpecV80 = None, initial_think_depths: Mapping[str, int] | None = None,
    tail_window: int = DEFAULT_TAIL_WINDOW_V80, n: int = DEFAULT_LOOP_NGRAM_V80,
    min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80, min_tail_coverage: float = DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    max_unique_ratio: float = DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    min_window_tokens: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    terminal_block_min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    severe_coverage: float = DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    severe_max_unique: float = DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
) -> dict[str, Any]:
    """Post-hoc re-census a full or partial saved observatory JSON report without regenerating traces."""
    s1_in = report.get("stage1_dual_prefix_and_fcd")
    if not isinstance(s1_in, Mapping) or not s1_in:
        raise ValueError("Report is missing non-empty 'stage1_dual_prefix_and_fcd' mapping")
    if initial_think_depths is not None and not isinstance(initial_think_depths, Mapping):
        raise ValueError("initial_think_depths must be a mapping")
    out = copy.deepcopy(dict(report))
    default_eos, default_gold_sets = _extract_report_defaults_v80(out)
    explicit_eos = None if eos_token_ids is None else normalize_eos_token_ids_v80(eos_token_ids)
    explicit_golds = None if gold_answers is None else _validate_explicit_golds_v80(gold_answers)
    if explicit_golds and tokenizer is None:
        raise ValueError("Explicit gold_answers override requires tokenizer to re-parse answers")
    loop_kw: dict[str, Any] = {
        "tail_window": tail_window, "n": n, "min_repeat": min_repeat, "min_tail_coverage": min_tail_coverage,
        "max_unique_ratio": max_unique_ratio, "min_window_tokens": min_window_tokens,
        "terminal_block_min_copies": terminal_block_min_copies,
        "severe_coverage": severe_coverage, "severe_max_unique": severe_max_unique,
    }

    s1_out, s2_out, s3_out = (
        out["stage1_dual_prefix_and_fcd"], out.get("stage2_subspace_and_state_geometry"),
        out.get("stage3_causal_localization"),
    )
    for s_nm, s_obj in (("stage2_subspace_and_state_geometry", s2_out), ("stage3_causal_localization", s3_out)):
        if s_obj is not None:
            if not isinstance(s_obj, Mapping):
                raise ValueError(f"{s_nm!r} must be a mapping when present")
            for k_s, v_s in s_obj.items():
                if not isinstance(v_s, Mapping):
                    raise ValueError(f"Budget {k_s!r} in {s_nm} must be a mapping")
    budget_summaries, unmodified_macro_arms, matched_budgets, all_s1_pids = {}, [], set(), set()
    all_known_orig_golds_sets: dict[str, set[str]] = {}
    any_s1_non_eos_chg = False
    all_s3_inter_pids, all_s3_other_pids, all_s3_other_golds, s3_orig_eos = _scan_all_s3_scope_v80(s3_out)

    for b_key, s1_b in s1_out.items():
        if not isinstance(s1_b, Mapping):
            raise ValueError(f"Budget entry {b_key!r} in stage1_dual_prefix_and_fcd must be a mapping")
        matched_budgets.add(str(b_key))
        present_arms = [a for a in ("teacher", "student") if a in s1_b]
        if not present_arms:
            raise ValueError(f"Budget entry {b_key!r} contains neither 'teacher' nor 'student' arm")
        for a in present_arms:
            if not isinstance(s1_b[a], Mapping):
                raise ValueError(f"Budget {b_key!r} arm {a!r} must be a mapping")

        if (raw_bud := s1_b.get("budget")) is not None:
            if (bud_val := _req_nonneg_int(raw_bud, f"Budget {b_key!r}.budget")) < 1:
                raise ValueError(f"Budget {b_key!r}.budget must be >= 1, got {bud_val}")
        else:
            bud_val = int(str(b_key)) if str(b_key).isdigit() else None
        eos_arg, prior_eos, eos_chg = _resolve_stage_eos_v80(s1_b, default_eos, explicit_eos)
        pg_golds = (
            _req_str_map(s1_b["problem_gold_answers"], f"Budget {b_key!r}.problem_gold_answers")
            if s1_b.get("problem_gold_answers") is not None else {}
        )

        pp_scores = s1_b.get("per_problem_token_scores")
        if pp_scores is not None and (not isinstance(pp_scores, Sequence) or isinstance(pp_scores, (str, bytes))):
            raise ValueError(f"Budget {b_key!r} 'per_problem_token_scores' must be a sequence")
        legacy_num_ids = _collect_legacy_numeric_token_ids_v80([(a, s1_b[a]) for a in present_arms], pp_scores)

        before_ok_by_arm, rec_golds_sets, orig_depths, budget_pids, s1_rec_miss_g = {}, {}, {}, set(), set()
        for a in present_arms:
            recs_prev = s1_b[a].get("records")
            if isinstance(recs_prev, Sequence) and not isinstance(recs_prev, (str, bytes)):
                before_ok_by_arm[a] = {}
                for r in recs_prev:
                    if isinstance(r, Mapping) and isinstance(r.get("problem_id"), str):
                        p_r = r["problem_id"]
                        budget_pids.add(p_r)
                        all_s1_pids.add(p_r)
                        if isinstance(r.get("correct_strict"), bool):
                            before_ok_by_arm[a][p_r] = r["correct_strict"]
                        if isinstance(r.get("gold_answer"), str):
                            rec_golds_sets.setdefault(p_r, set()).add(r["gold_answer"])
                        else:
                            s1_rec_miss_g.add(p_r)
                        raw_d = r.get("prompt_initial_think_depth")
                        if raw_d is None:
                            orig_depths.setdefault(p_r, set()).add(resolve_prob_initial_think_depth_v80(r))
                        elif isinstance(raw_d, int) and not isinstance(raw_d, bool) and raw_d >= 0:
                            orig_depths.setdefault(p_r, set()).add(raw_d)

        s3_m_pre = s3_out.get(b_key) if isinstance(s3_out, Mapping) else None
        if isinstance(s3_m_pre, Mapping) and isinstance(ma_pre := s3_m_pre.get("macro_swap_arms"), Mapping):
            s3_p_golds, s3_p_miss, _, _ = _scan_s3_arms_meta_v80(ma_pre, participating=True)
        else:
            s3_p_golds, s3_p_miss = {}, set()
        s1_saved_golds, eff_golds, gold_chg, s1_unresolved_conflict = _resolve_s1_budget_golds_v80(
            rec_golds_sets, s1_rec_miss_g, pg_golds, budget_pids, default_gold_sets,
            s3_p_golds, s3_p_miss, explicit_golds,
        )
        for p_k, gs in s1_saved_golds.items():
            all_known_orig_golds_sets.setdefault(p_k, set()).update(gs)
        for p_k, g_v in pg_golds.items():
            if normalize_numeric_answer_v80(g_v) is None:
                all_known_orig_golds_sets.setdefault(p_k, set()).add(g_v)
        depth_chg = isinstance(initial_think_depths, Mapping) and any(
            (k in orig_depths) and any(d != v for d in orig_depths[k]) for k, v in initial_think_depths.items()
        )

        b_sum: dict[str, Any] = {}
        truncated_arms: set[str] = set()
        for arm_name in present_arms:
            re_arm = recensus_arm_records_v80(
                s1_b[arm_name], per_problem_token_scores=pp_scores, arm_name=arm_name, budget=bud_val,
                eos_token_ids=eos_arg, prior_eos_token_ids=prior_eos, tokenizer=tokenizer,
                gold_answers=eff_golds if (tokenizer is not None and eff_golds) else None,
                initial_think_depths=initial_think_depths, known_numeric_ids=legacy_num_ids, **loop_kw,
            )
            rd = re_arm["recensus_diff"]
            r_lens, t_lens = rd.pop("_raw_len_by_pid", {}), rd.pop("_truncated_len_by_pid", {})
            cut_s = _validate_and_sync_token_scores_v80(pp_scores, arm_name, r_lens, t_lens)
            any_t = bool(rd.pop("_any_truncated", False))
            if cut_s or any_t:
                truncated_arms.add(arm_name)
            s1_b[arm_name] = re_arm
            b_sum[arm_name] = {
                "n_problems": re_arm["n_problems"], "strict_accuracy": re_arm["strict_accuracy"],
                "strict_accuracy_excluding_truncated": re_arm["strict_accuracy_excluding_truncated"],
                "strict_outcome_counts": re_arm["strict_outcome_counts"],
                "strict_truncated_rate": re_arm["strict_truncated_rate"],
                "unclosed_think_rate": re_arm["unclosed_think_rate"],
                "before_failure_mode_census": rd["before_failure_mode_census"],
                "after_failure_mode_census": rd["after_failure_mode_census"],
                "reclassified_count": rd["reclassified_count"],
                "reclassification_matrix": rd["reclassification_matrix"],
            }
        for miss_a in ("teacher", "student"):
            if miss_a not in present_arms and pp_scores is not None:
                _index_roles_by_pid_v80(pp_scores, miss_a)
                _validate_and_sync_token_scores_v80(pp_scores, miss_a, {})
        if explicit_eos is not None or eos_arg:
            s1_b["resolved_eos_token_ids"] = list(eos_arg or ())
        if "problem_gold_answers" in s1_b:
            s1_b["problem_gold_answers"] = {**pg_golds, **eff_golds}
        elif eff_golds and bool(explicit_golds) and any(k in budget_pids for k in explicit_golds):
            s1_b["problem_gold_answers"] = dict(eff_golds)

        ts_ok_chg = False
        for a in present_arms:
            after_ok = {r["problem_id"]: bool(r["correct_strict"]) for r in s1_b[a]["records"]}
            if any(after_ok.get(p) != v for p, v in before_ok_by_arm.get(a, {}).items()):
                ts_ok_chg = True
                break
        ts_div_chg = False
        if "teacher" in s1_b and "student" in s1_b:
            t_ok = {r["problem_id"]: bool(r["correct_strict"]) for r in s1_b["teacher"]["records"]}
            s_ok = {r["problem_id"]: bool(r["correct_strict"]) for r in s1_b["student"]["records"]}
            t_ids = {r["problem_id"]: r["gen_ids"] for r in s1_b["teacher"]["records"]}
            s_ids = {r["problem_id"]: r["gen_ids"] for r in s1_b["student"]["records"]}
            div_pids = [p for p, tg in t_ids.items() if p in s_ids and _first_raw_div_v80(tg, s_ids[p]) is not None]
            if isinstance(pp_scores, list):
                for entry in pp_scores:
                    pe = entry["problem_id"]
                    if pe in t_ids and pe in s_ids:
                        new_t0 = _first_raw_div_v80(t_ids[pe], s_ids[pe])
                        ts_div_chg = ts_div_chg or (entry.get("t0_raw_divergence") != new_t0)
                        entry["t0_raw_divergence"] = new_t0
            if "n_diverged" in s1_b:
                raw_nd = s1_b["n_diverged"]
                prev_nd = None if raw_nd is None else _req_nonneg_int(raw_nd, f"{b_key}.n_diverged")
                ts_div_chg = ts_div_chg or (prev_nd != len(div_pids))
                s1_b["n_diverged"] = len(div_pids)
            if "n_teacher_right_student_wrong" in s1_b:
                s1_b["n_teacher_right_student_wrong"] = sum(
                    1 for p, ok_t in t_ok.items() if p in s_ok and ok_t and not s_ok[p]
                )
            if "post_divergence_recovery_rate" in s1_b:
                s1_b["post_divergence_recovery_rate"] = (
                    float(sum(1 for p in div_pids if s_ok.get(p, False)) / len(div_pids)) if div_pids else None
                )

        s2_b = s2_out.get(b_key) if isinstance(s2_out, Mapping) else None
        s3_b = s3_out.get(b_key) if isinstance(s3_out, Mapping) else None
        s2_eos_chg = False
        if isinstance(s2_b, Mapping):
            _, _, s2_eos_chg = _resolve_stage_eos_v80(s2_b, prior_eos, explicit_eos)
            if explicit_eos is not None and isinstance(s2_b, dict) and "resolved_eos_token_ids" in s2_b:
                s2_b["resolved_eos_token_ids"] = list(explicit_eos)
        basis_chg = gold_chg or eos_chg or depth_chg or ts_ok_chg or bool(truncated_arms)
        any_s1_non_eos_chg = any_s1_non_eos_chg or gold_chg or depth_chg or (
            ts_ok_chg and not eos_chg and not truncated_arms
        )
        inv_all: list[str] = []
        if s3_b is not None:
            inv_all.extend(_sync_stage3_for_budget_v80(
                s3_b, s1_b, str(b_key), recensus_arm_fn=recensus_arm_records_v80, bud_val=bud_val,
                s1_prior_eos=prior_eos, explicit_eos=explicit_eos, tokenizer=tokenizer,
                s1_saved_golds=s1_saved_golds, default_gold_sets=default_gold_sets, pg_golds=pg_golds,
                eff_golds=eff_golds, explicit_golds=explicit_golds, s1_unresolved_gold_conflict=s1_unresolved_conflict,
                initial_think_depths=initial_think_depths, legacy_num_ids=legacy_num_ids, loop_kw=loop_kw,
                unmodified_macro_arms=unmodified_macro_arms, scoring_basis_changed=basis_chg,
                require_full_reparse=(gold_chg or depth_chg or ts_ok_chg),
            ))
        if basis_chg or ts_div_chg:
            inv_all.extend(_invalidate_stale_causal_v80(s1_b, s2_b, s3_b, truncated_arms=truncated_arms))
        elif s2_eos_chg and isinstance(s2_b, dict):
            inv_all.extend(_invalidate_stale_causal_v80({}, s2_b, None, truncated_arms=set()))
        if inv_all:
            s1_b["causal_evidence_invalidated_by_recensus"] = True
            s1_b["invalidated_causal_fields"] = list(inv_all)
            b_sum["invalidated_causal_fields"] = list(inv_all)
        budget_summaries[str(b_key)] = b_sum

    for p_k, gs in default_gold_sets.items():
        all_known_orig_golds_sets.setdefault(p_k, set(gs))
    global_other_only = all_s3_other_pids - all_s1_pids - all_s3_inter_pids
    eff_global_non_eos_chg = (
        any_s1_non_eos_chg
        or (bool(explicit_golds) and any(
            k not in global_other_only and all_known_orig_golds_sets.get(k) != {v} for k, v in explicit_golds.items()
        ))
        or (isinstance(initial_think_depths, Mapping) and any(
            k not in all_s1_pids and k not in global_other_only for k in initial_think_depths
        ))
    )
    eff_global_other_chg = (
        (bool(explicit_golds) and any(
            k in global_other_only and all_s3_other_golds.get(k, all_known_orig_golds_sets.get(k)) != {v}
            for k, v in explicit_golds.items()
        ))
        or (isinstance(initial_think_depths, Mapping) and any(k in global_other_only for k in initial_think_depths))
    )
    unmatched_inv, unmatched_s3_chg = _validate_and_sync_unmatched_stage3_v80(
        s3_out, matched_budgets, recensus_arm_fn=recensus_arm_records_v80,
        eff_global_non_eos_chg=eff_global_non_eos_chg, eff_global_other_chg=eff_global_other_chg,
        all_s1_pids=all_s1_pids, global_other_only=global_other_only, default_eos=default_eos,
        explicit_eos=explicit_eos, tokenizer=tokenizer, default_gold_sets=default_gold_sets,
        known_orig_golds_sets=all_known_orig_golds_sets, explicit_golds=explicit_golds,
        initial_think_depths=initial_think_depths, loop_kw=loop_kw,
    )
    unmatched_s2_inv: list[str] = []
    if isinstance(s2_out, Mapping):
        for b2, s2_u in sorted(s2_out.items()):
            b2_s = str(b2)
            if b2_s in matched_budgets or not isinstance(s2_u, dict):
                continue
            s3_fb = s3_orig_eos.get(b2_s)
            fb_eos = default_eos if s3_fb is None else normalize_eos_token_ids_v80(s3_fb)
            _, _, s2_u_eos_chg = _resolve_stage_eos_v80(s2_u, fb_eos, explicit_eos)
            if explicit_eos is not None and "resolved_eos_token_ids" in s2_u:
                s2_u["resolved_eos_token_ids"] = list(explicit_eos)
            if not (eff_global_non_eos_chg or s2_u_eos_chg or b2_s in unmatched_s3_chg):
                continue
            hits = [k for k in ("layer_geometry", "gdn_and_full_attn_at_pivots", "logit_flip_attribution") if k in s2_u]
            for k in hits:
                s2_u[k] = None
                unmatched_s2_inv.append(f"{b2_s}:stage2.{k}")
            if hits:
                s2_u["causal_evidence_invalidated_by_recensus"] = True
    if explicit_eos is not None:
        out["resolved_eos_token_ids"] = list(explicit_eos)
        if (
            isinstance(prov_out := out.get("run_provenance"), dict)
            and isinstance(ex_out := prov_out.get("extra"), dict) and "resolved_eos_token_ids" in ex_out
        ):
            ex_out["resolved_eos_token_ids"] = list(explicit_eos)
    out["posthoc_recensus"] = {
        "schema_version": "chord.v8_0.reasoning_anatomy.recensus.v1",
        "classifier_params": {k: (int(v) if isinstance(v, int) else float(v)) for k, v in loop_kw.items()},
        "budgets_recensused": list(budget_summaries.keys()), "summaries": budget_summaries,
        "non_ts_macro_arms_without_saved_records": unmodified_macro_arms,
    }
    if unmatched_s2_inv:
        out["posthoc_recensus"]["unmatched_stage2_invalidated_fields"] = unmatched_s2_inv
    if unmatched_inv:
        out["posthoc_recensus"]["unmatched_stage3_invalidated_fields"] = unmatched_inv
    return out


def recensus_report_file_v80(
    input_json: str | Path, *, output_json: str | Path | None = None, tokenizer: Any = None,
    gold_answers: Mapping[str, str] | None = None, eos_token_ids: EosTokenSpecV80 = None,
    initial_think_depths: Mapping[str, int] | None = None, tail_window: int = DEFAULT_TAIL_WINDOW_V80,
    n: int = DEFAULT_LOOP_NGRAM_V80, min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80,
    min_tail_coverage: float = DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    max_unique_ratio: float = DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    min_window_tokens: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    terminal_block_min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    severe_coverage: float = DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    severe_max_unique: float = DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
) -> dict[str, Any]:
    """Load a saved observatory JSON file strictly, re-census offline, and optionally atomically write output."""
    in_p = Path(input_json)
    if not in_p.is_file():
        raise FileNotFoundError(f"Saved observatory report not found: {in_p}")
    if output_json is not None and in_p.resolve() == Path(output_json).resolve():
        raise ValueError(f"Refusing to overwrite input report in place: {in_p} resolves to {output_json}")
    raw_bytes = in_p.read_bytes()
    src_sha, loaded = hashlib.sha256(raw_bytes).hexdigest(), loads_strict_rfc8259(raw_bytes.decode("utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Saved observatory report must be a JSON object: {in_p}")
    updated = recensus_report_v80(
        loaded, tokenizer=tokenizer, gold_answers=gold_answers, eos_token_ids=eos_token_ids,
        initial_think_depths=initial_think_depths, tail_window=tail_window, n=n, min_repeat=min_repeat,
        min_tail_coverage=min_tail_coverage, max_unique_ratio=max_unique_ratio, min_window_tokens=min_window_tokens,
        terminal_block_min_copies=terminal_block_min_copies, severe_coverage=severe_coverage,
        severe_max_unique=severe_max_unique,
    )
    updated["posthoc_recensus"].update({"source_report_path": str(in_p), "source_report_sha256": src_sha})
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(updated, indent=2) + "\n")
    return updated
