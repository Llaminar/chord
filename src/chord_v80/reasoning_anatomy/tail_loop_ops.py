# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tail-window and exact-periodic repetition-loop classifier and 7-way -> 3-way failure-mode partition."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

DEFAULT_TAIL_WINDOW_V80: int = 128
DEFAULT_LOOP_NGRAM_V80: int = 4
DEFAULT_LOOP_MIN_REPEAT_V80: int = 3
DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80: float = 0.50
DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80: float = 0.55
DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80: int = 16
DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80: int = 3
DEFAULT_SEVERE_LOOP_COVERAGE_V80: float = 0.90
DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80: float = 0.35


def infer_numeric_flags_from_tokens_v80(tokenizer: Any, token_ids: Sequence[int]) -> tuple[list[str], list[bool]]:
    """Decode per-token pieces and infer exact O(N) digit flags across arbitrary cross-character UTF-8 splits."""
    int_ids = [int(t) for t in token_ids]
    pieces = [str(tokenizer.decode([t])) for t in int_ids]
    flags = [any(ch.isdigit() for ch in p) for p in pieces]
    n_tok = len(pieces)
    i = 0
    while i < n_tok:
        if "\ufffd" not in pieces[i]:
            i += 1
            continue
        lo = i
        while i < n_tok and "\ufffd" in pieces[i]:
            i += 1
        hi = i
        if not any(ch.isdigit() for ch in str(tokenizer.decode(int_ids[lo:hi]))):
            continue
        for k in range(lo, hi):
            if flags[k]:
                continue
            a, b = max(lo, k - 3), min(hi, k + 4)
            whole_d = sum(ch.isdigit() for ch in str(tokenizer.decode(int_ids[a:b])))
            left_d = sum(ch.isdigit() for ch in str(tokenizer.decode(int_ids[a:k]))) if k > a else 0
            right_d = sum(ch.isdigit() for ch in str(tokenizer.decode(int_ids[k + 1 : b]))) if k + 1 < b else 0
            if whole_d > left_d + right_d:
                flags[k] = True
    return pieces, flags


def _detect_terminal_periodic_block_v80(
    ids: Sequence[int],
    *,
    min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    min_span: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
) -> tuple[int, int, int]:
    """Detect exact consecutive periodic repetition ending at the final token.

    Returns ``(span, period, copies)`` for the longest terminal periodic suffix satisfying
    ``span >= max(min_span, min_copies * period)``, or ``(0, 0, 0)`` if none exists.
    """
    n_len = len(ids)
    max_p = n_len // min_copies
    if n_len < min_span or max_p < 1:
        return 0, 0, 0
    rev = list(ids)[::-1]
    z = [0] * n_len
    l_b = r_b = 0
    for i in range(1, n_len):
        zi = min(r_b - i, z[i - l_b]) if i < r_b else 0
        while i + zi < n_len and rev[zi] == rev[i + zi]:
            zi += 1
        z[i] = zi
        if i + zi > r_b:
            l_b, r_b = i, i + zi
    best_span = best_period = best_copies = 0
    for period in range(1, max_p + 1):
        need_match = max(min_span - period, (min_copies - 1) * period)
        if z[period] >= need_match:
            span = z[period] + period
            if span > best_span:
                best_span, best_period, best_copies = span, period, span // period
    return best_span, best_period, best_copies


def _count_unrepeated_numeric_runs_v80(
    tail_ids: Sequence[int],
    tail_is_num: Sequence[bool],
    covered: Sequence[bool],
    *,
    min_repeat: int,
) -> int:
    """Count maximal contiguous numeric token runs in ``tail_ids`` that are NOT genuinely repeated.

    Grouping contiguous digit tokens into maximal composite runs prevents single-digit BPE numerals
    (e.g. ``11, 12, 13, 21, 22, 23, 31, 32, 33``) from being misclassified as repeated loops when
    individual digits happen to overlap short n-grams, while exact numeric loops (``So x = 42. `` * N)
    keep ``unrepeated_runs == 0``.
    """
    win_len = len(tail_ids)
    runs: list[tuple[tuple[int, ...], int, int]] = []
    i = 0
    while i < win_len:
        if tail_is_num[i]:
            j = i + 1
            while j < win_len and tail_is_num[j]:
                j += 1
            runs.append((tuple(tail_ids[i:j]), i, j))
            i = j
        else:
            i += 1
    if not runs:
        return 0
    run_counts: dict[tuple[int, ...], int] = {}
    for tup, _, _ in runs:
        run_counts[tup] = run_counts.get(tup, 0) + 1
    unrepeated = 0
    for tup, a, b in runs:
        if not (run_counts[tup] >= min_repeat and all(covered[k] for k in range(a, b))):
            unrepeated += 1
    return unrepeated


def _validate_int_token_ids_v80(token_ids: Sequence[int]) -> list[int]:
    out: list[int] = []
    for x in token_ids:
        if isinstance(x, bool) or not isinstance(x, int):
            raise ValueError(f"token_ids elements must be ints (not bool), got {x!r}")
        out.append(int(x))
    return out


def analyze_tail_repetition_v80(
    token_ids: Sequence[int] | None, *, token_is_numeric: Sequence[bool] | None = None,
    token_texts: Sequence[str] | None = None, token_roles: Sequence[str] | None = None, text: str | None = None,
    text_numeric_counter: Callable[[str, int, int, int], int] | None = None,
    tail_window: int = DEFAULT_TAIL_WINDOW_V80, n: int = DEFAULT_LOOP_NGRAM_V80,
    min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80, min_tail_coverage: float = DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    max_unique_ratio: float = DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    min_window_tokens: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    terminal_block_min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    severe_coverage: float = DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    severe_max_unique: float = DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
) -> dict[str, Any]:
    """Classify degenerate repetition loops via exact terminal periodicity + tail n-gram + composite numeral guards."""
    for nm, iv, lo in (
        ("tail_window", tail_window, 1), ("n", n, 1), ("min_repeat", min_repeat, 2),
        ("min_window_tokens", min_window_tokens, 1), ("terminal_block_min_copies", terminal_block_min_copies, 2),
    ):
        if isinstance(iv, bool) or not isinstance(iv, int) or iv < lo:
            raise ValueError(f"{nm} must be int >= {lo}, got {iv!r}")
    for nm, fv in (
        ("min_tail_coverage", min_tail_coverage), ("max_unique_ratio", max_unique_ratio),
        ("severe_coverage", severe_coverage), ("severe_max_unique", severe_max_unique),
    ):
        if (
            isinstance(fv, bool) or not isinstance(fv, (int, float))
            or (isinstance(fv, int) and fv != 1) or not (0.0 < float(fv) <= 1.0)
        ):
            raise ValueError(f"{nm} must be float in (0, 1], got {fv!r}")

    def _no_loop(win_n: int) -> dict[str, Any]:
        return {
            "is_repetition_loop": False, "loop_trigger": "none", "tail_window_len": int(win_n),
            "tail_repeat_coverage": 0.0, "tail_unique_ngram_ratio": 1.0, "tail_max_ngram_repeat": 0,
            "tail_nonrepeat_numeric_tokens": 0, "terminal_periodic_span": 0,
            "terminal_periodic_period": 0, "terminal_periodic_copies": 0, "numeric_signal_source": "none",
        }

    if token_ids is None:
        return _no_loop(0)
    ids_all = _validate_int_token_ids_v80(token_ids)
    total_len = len(ids_all)
    if token_is_numeric is not None:
        if len(token_is_numeric) != total_len:
            raise ValueError(f"token_is_numeric ({len(token_is_numeric)}) and token_ids ({total_len}) length mismatch")
        for b_v in token_is_numeric:
            if not isinstance(b_v, bool):
                raise ValueError(f"token_is_numeric elements must be bool, got {b_v!r}")
    if token_texts is not None and len(token_texts) != total_len:
        raise ValueError(f"token_texts ({len(token_texts)}) and token_ids ({total_len}) length mismatch")
    if token_roles is not None:
        if isinstance(token_roles, (str, bytes)):
            raise ValueError("token_roles must be a sequence of role strings, not str/bytes")
        if len(token_roles) != total_len:
            raise ValueError(f"token_roles ({len(token_roles)}) and token_ids ({total_len}) length mismatch")

    win_len = min(total_len, tail_window)
    if win_len < max(n, min_window_tokens):
        return _no_loop(win_len)

    per_span, per_period, per_copies = _detect_terminal_periodic_block_v80(
        ids_all, min_copies=terminal_block_min_copies, min_span=min_window_tokens
    )

    start = total_len - win_len
    tail_ids = ids_all[start:total_len]
    n_ngrams = win_len - n + 1
    counts: dict[tuple[int, ...], int] = {}
    ngrams: list[tuple[int, ...]] = []
    for i in range(n_ngrams):
        ng = tuple(tail_ids[i : i + n])
        ngrams.append(ng)
        counts[ng] = counts.get(ng, 0) + 1
    tail_max_rep = max(counts.values())
    tail_uniq_ratio = float(len(counts) / n_ngrams)
    covered = [False] * win_len
    for i, ng in enumerate(ngrams):
        if counts[ng] >= min_repeat:
            for j in range(i, i + n):
                covered[j] = True
    tail_cov = float(sum(covered) / win_len)

    if token_is_numeric is not None:
        tail_is_num = [bool(token_is_numeric[start + i]) for i in range(win_len)]
        nonrep_num = _count_unrepeated_numeric_runs_v80(tail_ids, tail_is_num, covered, min_repeat=min_repeat)
        num_src = "token_is_numeric"
    elif token_texts is not None:
        tail_is_num = [any(ch.isdigit() for ch in str(token_texts[start + i])) for i in range(win_len)]
        nonrep_num = _count_unrepeated_numeric_runs_v80(tail_ids, tail_is_num, covered, min_repeat=min_repeat)
        num_src = "token_texts"
    elif token_roles is not None:
        tail_is_num = [str(token_roles[start + i]) == "digit_number" for i in range(win_len)]
        nonrep_num = _count_unrepeated_numeric_runs_v80(tail_ids, tail_is_num, covered, min_repeat=min_repeat)
        num_src = "token_roles"
    elif text is not None and str(text).strip() and text_numeric_counter is not None:
        nonrep_num = int(text_numeric_counter(str(text), total_len, win_len, min_repeat))
        num_src = "text_fallback"
    else:
        nonrep_num = 0
        num_src = "none"

    is_periodic = per_span > 0
    is_std_tail = (
        tail_cov >= float(min_tail_coverage) and tail_uniq_ratio <= float(max_unique_ratio) and nonrep_num == 0
    )
    is_severe_tail = (
        tail_cov >= float(severe_coverage) and tail_uniq_ratio <= float(severe_max_unique) and nonrep_num <= 1
    )
    if is_periodic:
        trigger = "terminal_periodic_block"
    elif is_std_tail:
        trigger = "tail_ngram"
    elif is_severe_tail:
        trigger = "severe_tail_ngram"
    else:
        trigger = "none"

    return {
        "is_repetition_loop": bool(is_periodic or is_std_tail or is_severe_tail), "loop_trigger": trigger,
        "tail_window_len": int(win_len), "tail_repeat_coverage": float(tail_cov),
        "tail_unique_ngram_ratio": float(tail_uniq_ratio), "tail_max_ngram_repeat": int(tail_max_rep),
        "tail_nonrepeat_numeric_tokens": int(nonrep_num), "terminal_periodic_span": int(per_span),
        "terminal_periodic_period": int(per_period), "terminal_periodic_copies": int(per_copies),
        "numeric_signal_source": num_src,
    }


def classify_failure_mode_v80(
    *,
    correct_strict: bool,
    is_repetition_loop: bool,
    closed_think: bool,
    hit_max_tokens: bool,
    strict_pred: str | None,
    gold_in_trace: bool,
) -> tuple[str, str]:
    """Return ``(failure_mode, strict_outcome)`` with exact 7-way -> 3-way partition."""
    if correct_strict:
        return "correct", "correct"
    if is_repetition_loop:
        return "repetition_loop", "wrong"
    if hit_max_tokens and strict_pred is None and gold_in_trace:
        return "pure_truncation", "truncated"
    if not closed_think:
        return ("reverify_truncation" if hit_max_tokens else "unclosed_think_truncation"), "truncated"
    if hit_max_tokens and strict_pred is None:
        return "answer_truncation", "truncated"
    return "math_semantic_error", "wrong"


_TRUNCATION_FAILURE_MODES = frozenset(
    {"pure_truncation", "reverify_truncation", "unclosed_think_truncation", "answer_truncation"}
)


def _req_bool(mapping: Mapping[str, Any], key: str, ctx: str) -> bool:
    if key not in mapping:
        raise ValueError(f"{ctx} missing required boolean field {key!r}")
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(f"{ctx} field {key!r} must be bool, got {type(val).__name__} ({val!r})")
    return val


def _req_nonneg_int_list(val: Any, ctx: str) -> list[int]:
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        raise ValueError(f"{ctx} must be a sequence of non-negative ints, got {type(val).__name__}")
    out: list[int] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{ctx} elements must be non-negative ints (not bool/float/str), got {item!r}")
        out.append(int(item))
    return out


def _req_bool_list(val: Any, ctx: str) -> list[bool]:
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        raise ValueError(f"{ctx} must be a sequence of bools, got {type(val).__name__}")
    out: list[bool] = []
    for item in val:
        if not isinstance(item, bool):
            raise ValueError(f"{ctx} elements must be bool, got {item!r}")
        out.append(item)
    return out


def _req_str_list(val: Any, ctx: str) -> list[str]:
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        raise ValueError(f"{ctx} must be a sequence of strings (not str/bytes), got {type(val).__name__}")
    out: list[str] = []
    for item in val:
        if not isinstance(item, str):
            raise ValueError(f"{ctx} elements must be str, got {item!r}")
        out.append(item)
    return out


def summarize_arm_records_v80(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate strict, fallback, thinking-closure, failure-mode, and consistent 3-way strict outcomes."""
    n_tot = len(records)
    denom = max(1, n_tot)
    strict_ok = fallback_ok = closed_cnt = unclosed_fb = 0
    failure_census: dict[str, int] = {}
    outcome_counts: dict[str, int] = {"correct": 0, "truncated": 0, "wrong": 0}
    out_records: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")
        ctx = f"records[{idx}]"
        rec_d = dict(rec)
        c_strict, c_fb, closed = (
            _req_bool(rec_d, "correct_strict", ctx),
            _req_bool(rec_d, "correct_fallback", ctx),
            _req_bool(rec_d, "closed_think", ctx),
        )
        if "failure_mode" not in rec_d or not isinstance(rec_d["failure_mode"], str):
            raise ValueError(f"{ctx} missing string field 'failure_mode'")
        fm = rec_d["failure_mode"]
        if rec_d.get("strict_outcome") is not None:
            if not isinstance(rec_d["strict_outcome"], str):
                raise ValueError(f"{ctx} field 'strict_outcome' must be str")
            so = rec_d["strict_outcome"]
        else:
            so = "correct" if c_strict else ("truncated" if fm in _TRUNCATION_FAILURE_MODES else "wrong")
        if so not in outcome_counts:
            raise ValueError(f"Unsupported strict_outcome value: {so!r}")
        if c_strict and so != "correct":
            raise ValueError(f"{ctx} contradictory correct_strict=True with strict_outcome={so!r}")
        if (not c_strict) and so == "correct":
            raise ValueError(f"{ctx} contradictory correct_strict=False with strict_outcome='correct'")
        rec_d["strict_outcome"] = so
        strict_ok += int(c_strict)
        fallback_ok += int(c_fb)
        closed_cnt += int(closed)
        unclosed_fb += int((not closed) and c_fb)
        failure_census[fm] = failure_census.get(fm, 0) + 1
        outcome_counts[so] += 1
        out_records.append(rec_d)

    n_unclosed = n_tot - closed_cnt
    n_completed = n_tot - outcome_counts["truncated"]
    return {
        "n_problems": n_tot, "strict_accuracy": float(strict_ok / denom),
        "fallback_accuracy": float(fallback_ok / denom), "thinking_closure_rate": float(closed_cnt / denom),
        "failure_mode_census": {k: failure_census[k] for k in sorted(failure_census)},
        "strict_outcome_counts": outcome_counts,
        "strict_truncated_rate": float(outcome_counts["truncated"] / denom),
        "strict_wrong_rate": float(outcome_counts["wrong"] / denom),
        "strict_accuracy_excluding_truncated": float(strict_ok / n_completed) if n_completed > 0 else None,
        "unclosed_think_count": int(n_unclosed), "unclosed_think_rate": float(n_unclosed / denom),
        "unclosed_think_fallback_correct_count": int(unclosed_fb), "records": out_records,
    }


def _strip_aligned_eos_v80(
    gen_ids: list[int], roles: list[str] | None, is_num: list[bool] | None, eos_set: set[int]
) -> tuple[list[int], list[int], list[str] | None, list[str] | None, list[bool] | None, list[bool] | None, bool]:
    """Truncate ``gen_ids`` (and aligned ``roles``/``is_num``) at first EOS and strip trailing EOS tokens."""
    if roles is not None and len(roles) != len(gen_ids):
        raise ValueError(f"Saved token_roles length ({len(roles)}) != gen_ids length ({len(gen_ids)})")
    if is_num is not None and len(is_num) != len(gen_ids):
        raise ValueError(f"Saved gen_is_numeric length ({len(is_num)}) != gen_ids length ({len(gen_ids)})")
    if not eos_set:
        r_cp, n_cp = (None if roles is None else list(roles)), (None if is_num is None else list(is_num))
        return list(gen_ids), list(gen_ids), r_cp, r_cp, n_cp, n_cp, False
    cut, ended_eos = len(gen_ids), False
    for idx, tok in enumerate(gen_ids):
        if tok in eos_set:
            cut, ended_eos = idx + 1, True
            break
    ids_c = gen_ids[:cut]
    rol_c, num_c = (None if roles is None else roles[:cut]), (None if is_num is None else is_num[:cut])
    ep = len(ids_c)
    while ep > 0 and ids_c[ep - 1] in eos_set:
        ep -= 1
    return (
        ids_c, ids_c[:ep], rol_c, None if rol_c is None else rol_c[:ep],
        num_c, None if num_c is None else num_c[:ep], ended_eos,
    )


def _index_roles_by_pid_v80(
    per_problem_token_scores: Sequence[Mapping[str, Any]] | None,
    arm_name: str,
) -> dict[str, list[str] | None]:
    roles_by_pid: dict[str, list[str] | None] = {}
    if per_problem_token_scores is None:
        return roles_by_pid
    if not isinstance(per_problem_token_scores, Sequence) or isinstance(per_problem_token_scores, (str, bytes)):
        raise ValueError("per_problem_token_scores must be a sequence of mappings")
    prefix_key = f"{arm_name}_prefix"
    seen_pids: set[str] = set()
    for idx, entry in enumerate(per_problem_token_scores):
        if not isinstance(entry, Mapping) or "problem_id" not in entry or not isinstance(entry["problem_id"], str):
            raise ValueError(f"per_problem_token_scores[{idx}] must be a mapping with string 'problem_id'")
        pid_k = entry["problem_id"]
        if pid_k in seen_pids:
            raise ValueError(f"Duplicate problem_id {pid_k!r} in per_problem_token_scores")
        seen_pids.add(pid_k)
        if "t0_raw_divergence" in entry and entry["t0_raw_divergence"] is not None:
            t0_v = entry["t0_raw_divergence"]
            if isinstance(t0_v, bool) or not isinstance(t0_v, int) or t0_v < 0:
                raise ValueError(f"{pid_k}.t0_raw_divergence must be None or non-negative int, got {t0_v!r}")
        pref = entry.get(prefix_key)
        if pref is None:
            roles_by_pid[pid_k] = None
        elif isinstance(pref, Mapping):
            raw_r = pref.get("roles")
            roles_by_pid[pid_k] = None if raw_r is None else _req_str_list(raw_r, f"{pid_k}.{prefix_key}.roles")
        else:
            raise ValueError(f"{pid_k}.{prefix_key} must be a mapping or None")
    return roles_by_pid


def _collect_legacy_numeric_token_ids_v80(
    arm_reports: Sequence[tuple[str, Mapping[str, Any]]],
    per_problem_token_scores: Sequence[Mapping[str, Any]] | None,
) -> set[int]:
    """Recover digit token IDs from non-repetition ``digit_number`` role occurrences across a budget's saved traces."""
    if per_problem_token_scores is None:
        return set()
    numeric_ids: set[int] = set()
    for arm_nm, arm_rep in arm_reports:
        raw_recs = arm_rep.get("records")
        if not isinstance(raw_recs, Sequence) or isinstance(raw_recs, (str, bytes)):
            continue
        roles_map = _index_roles_by_pid_v80(per_problem_token_scores, arm_nm)
        for rec in raw_recs:
            if not isinstance(rec, Mapping) or "problem_id" not in rec or "gen_ids" not in rec:
                continue
            roles, raw_ids = roles_map.get(str(rec["problem_id"])), rec["gen_ids"]
            if roles is None or not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
                continue
            if len(raw_ids) != len(roles):
                continue
            for tid, rl in zip(raw_ids, roles, strict=True):
                if rl == "digit_number" and isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                    numeric_ids.add(int(tid))
    return numeric_ids


def _first_raw_div_v80(seq_a: Sequence[int], seq_b: Sequence[int]) -> int | None:
    n_min = min(len(seq_a), len(seq_b))
    for i in range(n_min):
        if seq_a[i] != seq_b[i]:
            return i
    return None if len(seq_a) == len(seq_b) else n_min


def _req_nonneg_int(val: Any, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{ctx} must be a non-negative int, got {val!r}")
    return int(val)


def _req_str_map(val: Any, ctx: str) -> dict[str, str]:
    if not isinstance(val, Mapping):
        raise ValueError(f"{ctx} must be a str->str mapping")
    out: dict[str, str] = {}
    for k, v in val.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{ctx} entries must be str->str, got {k!r}: {v!r}")
        out[k] = v
    return out
