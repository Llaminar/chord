# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict & fallback GSM8K rational answer parser, 5-way failure census, and 7-role token tagger."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from chord_v80.reasoning_anatomy.numeric_scanner import (
    _extract_fallback_numbers_v80,
    _replace_bounded_fracs_v80,
    normalize_numeric_answer_v80,
)
from chord_v80.reasoning_anatomy.tail_loop_ops import (
    DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    DEFAULT_LOOP_MIN_REPEAT_V80,
    DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    DEFAULT_LOOP_NGRAM_V80,
    DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
    DEFAULT_TAIL_WINDOW_V80,
    DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    classify_failure_mode_v80,
    infer_numeric_flags_from_tokens_v80,  # noqa: F401
)
from chord_v80.reasoning_anatomy.tail_loop_ops import analyze_tail_repetition_v80 as _analyze_tail_repetition_core_v80
from chord_v80.reasoning_anatomy.types import CANONICAL_TOKEN_ROLES_V80

EosTokenSpecV80 = int | Collection[int] | None
_SPECIAL_EOS_TOKENS_V80: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
_HASH_ANS_RE = re.compile(r"####\s*([^\r\n]+)")
_EOS_SUFFIXES_V80: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_ASSISTANT_MARKER_RE = re.compile(
    r"(?:<\|im_start\|>\s*assistant\b|<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>|"
    r"\[asst\]|<\|assistant\|>|<start_of_turn>\s*model\b|\n(?:assistant|solution)\s*:)", re.IGNORECASE
)
_PLAN_WORDS = frozenset({
    "wait", "let", "lets", "let's", "first", "next", "then", "so", "therefore", "thus", "check", "verify",
    "step", "suppose", "assume", "now", "finally", "hence", "recall", "alternatively", "instead", "hmm",
    "actually", "however", "but",
})
_MATH_OPS = frozenset({"+", "-", "*", "/", "=", "<", ">", "%", "^", "×", "÷", "±", "(", ")"})


def _strip_thinking_spans(text: str, *, initial_depth: int = 0) -> tuple[str, bool]:
    """Strip balanced ``<think>...</think>`` spans while preserving strict lexical boundaries."""
    out_parts, pos, depth = [], 0, max(0, int(initial_depth))
    for m in _THINK_TAG_RE.finditer(text):
        if depth == 0:
            out_parts.append(text[pos : m.start()])
        depth, pos = (depth + 1 if m.group(0).lower() == "<think>" else max(0, depth - 1)), m.end()
    if depth == 0:
        out_parts.append(text[pos:])
    res: list[str] = []
    for p in out_parts:
        if not p:
            continue
        if res and p.strip():
            res.append("\x00")
        res.append(p)
    return "".join(res), (depth == 0)


def _unclosed_think_depth(text: str) -> int:
    """Return exact unmatched open ``<think>`` nesting depth at end of ``text`` (``>= 0``)."""
    depth = 0
    for m in _THINK_TAG_RE.finditer(text):
        depth = depth + 1 if m.group(0).lower() == "<think>" else max(0, depth - 1)
    return depth


def _find_user_text_end_v80(text: str, user_trim: str) -> int:
    """Return end index of the last match of ``user_trim`` in ``text`` (exact or whitespace-flexible), or ``-1``."""
    last_end = (idx + len(user_trim)) if (idx := text.rfind(user_trim)) >= 0 else -1
    if len(words := user_trim.split()) < 2:
        return last_end
    pat = re.compile(r"(?=(" + r"\s+".join(re.escape(w) for w in words) + r"))")
    return max((m.end(1) for m in pat.finditer(text)), default=last_end)


def prompt_initial_think_depth_v80(
    prompt_str: str, *, base_prompt_str: str | None = None, user_text: str | None = None,
) -> int:
    """Return exact unmatched open ``<think>`` depth in the assistant-generation suffix of ``prompt_str``."""
    u_trim = user_text.strip() if isinstance(user_text, str) else ""
    if base_prompt_str is not None and bool(base_prompt_str.strip()):
        if prompt_str == base_prompt_str:
            return 0
        if prompt_str.startswith(base_prompt_str) and (
            not u_trim or _find_user_text_end_v80(base_prompt_str, u_trim) >= 0
        ):
            return _unclosed_think_depth(prompt_str[len(base_prompt_str) :])
    u_end = _find_user_text_end_v80(prompt_str, u_trim) if u_trim else -1
    scan_str = prompt_str[u_end:] if u_end >= 0 else prompt_str
    matches = list(_ASSISTANT_MARKER_RE.finditer(scan_str))
    return _unclosed_think_depth(scan_str[matches[-1].end() :]) if matches else 0


def prompt_opens_think_v80(prompt_str: str, q_txt: str = "", *, base_prompt_str: str | None = None) -> bool:
    """Return True iff the assistant-generation suffix of ``prompt_str`` leaves an unclosed ``<think>`` block."""
    return prompt_initial_think_depth_v80(prompt_str, base_prompt_str=base_prompt_str, user_text=q_txt or None) > 0


def resolve_prob_initial_think_depth_v80(prob: Mapping[str, Any]) -> int:
    """Resolve non-negative integer ``initial_think_depth`` from a problem record (supports bool fallback)."""
    raw = prob.get("prompt_initial_think_depth", None)
    if raw is not None and not isinstance(raw, bool):
        return max(0, int(raw))
    return 1 if bool(prob.get("prompt_opens_think", False)) else 0


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last ``\\boxed{...}`` supporting nested braces (e.g. ``\\frac{3}{4}``)."""
    if (idx := text.rfind(r"\boxed{")) < 0:
        return None
    i, start, depth = idx + len(r"\boxed{"), idx + len(r"\boxed{"), 1
    while i < len(text) and depth > 0:
        depth, i = depth + (text[i] == "{") - (text[i] == "}"), i + 1
    return text[start : i - 1] if depth == 0 else None


def _strip_eos_markers_v80(text: str) -> str:
    """Strict O(N) stripping of trailing EOS marker sequences via integer cursor (single final slice)."""
    end, stripped = len(text), False
    while True:
        cur = end
        while cur > 0 and text[cur - 1].isspace():
            cur -= 1
        for m in _EOS_SUFFIXES_V80:
            if text.endswith(m, 0, cur):
                end, stripped = cur - len(m), True
                break
        else:
            return text[:cur] if stripped else text


def max_ngram_repeat_v80(token_ids: Sequence[int], n: int = 4) -> int:
    """Maximum repetition count of any contiguous ``n``-gram in ``token_ids``."""
    if (L := len(token_ids)) < n or n < 1:
        return 0
    ids = [int(t) for t in token_ids]
    return max(Counter(tuple(ids[i : i + n]) for i in range(L - n + 1)).values())


def _is_nonneg_int_v80(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def normalize_eos_token_ids_v80(eos_token_id: EosTokenSpecV80) -> tuple[int, ...]:
    """Normalize ``None``, single ``int``, or collection of ``int`` EOS IDs to deduplicated non-negative tuple."""
    if eos_token_id is None:
        return ()
    if isinstance(eos_token_id, bool):
        raise ValueError(f"eos_token_id must be int or collection of ints, got bool ({eos_token_id!r})")
    if isinstance(eos_token_id, int):
        return (int(eos_token_id),) if eos_token_id >= 0 else ()
    if not isinstance(eos_token_id, Collection) or isinstance(eos_token_id, (str, bytes, Mapping)):
        raise ValueError(f"eos_token_id must be int or collection of ints, got {type(eos_token_id).__name__}")
    raw_items: list[Any] = list(eos_token_id)
    for raw in raw_items:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"EOS token IDs must be ints, got {raw!r}")
    if isinstance(eos_token_id, (set, frozenset)):
        raw_items.sort()
    return tuple(dict.fromkeys(int(iv) for iv in raw_items if int(iv) >= 0))


def resolve_eos_token_ids_v80(tokenizer: Any) -> tuple[int, ...]:
    """Collect valid non-negative ``tokenizer.eos_token_id`` plus ``<|im_end|>`` & ``<|endoftext|>`` vocab IDs."""
    out: list[int] = []
    seen: set[int] = set()
    def _add_valid(cand: Any) -> None:
        if _is_nonneg_int_v80(cand) and cand not in seen:
            seen.add(cand)
            out.append(int(cand))
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and not isinstance(raw_eos, bool):
        _add_valid(raw_eos)
    elif isinstance(raw_eos, Collection) and not isinstance(raw_eos, (str, bytes)):
        seq = (
            sorted(x for x in raw_eos if isinstance(x, int) and not isinstance(x, bool))
            if isinstance(raw_eos, (set, frozenset)) else raw_eos
        )
        for item in seq:
            _add_valid(item)
    added_enc, get_vocab_fn = getattr(tokenizer, "added_tokens_encoder", None), getattr(tokenizer, "get_vocab", None)
    added_map = added_enc if isinstance(added_enc, Mapping) else None
    vocab_raw = get_vocab_fn() if callable(get_vocab_fn) else None
    vocab_map = vocab_raw if isinstance(vocab_raw, Mapping) else None
    conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    inv_fn = getattr(tokenizer, "convert_ids_to_tokens", None)
    unk_id = unk_raw if _is_nonneg_int_v80(unk_raw := getattr(tokenizer, "unk_token_id", None)) else None
    explicit_eos = set(out)
    def _add_extra(cand: Any) -> None:
        if _is_nonneg_int_v80(cand) and not (unk_id is not None and cand == unk_id and cand not in explicit_eos):
            _add_valid(cand)
    for tok_s in _SPECIAL_EOS_TOKENS_V80:
        if added_map is not None and tok_s in added_map:
            _add_extra(added_map[tok_s])
        elif vocab_map is not None and tok_s in vocab_map:
            _add_extra(vocab_map[tok_s])
        elif callable(conv_fn) and _is_nonneg_int_v80(cand := conv_fn(tok_s)) and not (
            (callable(inv_fn) and inv_fn(cand) != tok_s) or (not callable(inv_fn) and vocab_map is not None)
        ):
            _add_extra(cand)
    return tuple(out)


def truncate_at_first_eos_v80(token_ids: Sequence[int], eos_token_id: EosTokenSpecV80) -> list[int]:
    """Return ``token_ids`` truncated inclusively at the earliest stop ID in ``eos_token_id``."""
    out, eos_set = [int(x) for x in token_ids], set(normalize_eos_token_ids_v80(eos_token_id))
    if eos_set:
        for idx, tok in enumerate(out):
            if tok in eos_set:
                return out[: idx + 1]
    return out


def strip_terminal_eos_ids_v80(token_ids: Sequence[int], eos_token_id: EosTokenSpecV80) -> list[int]:
    """Strip trailing EOS token IDs (single or multi-EOS) for answer parsing while preserving archived IDs (`B08`)."""
    out, eos_set = [int(x) for x in token_ids], set(normalize_eos_token_ids_v80(eos_token_id))
    while eos_set and out and out[-1] in eos_set:
        out.pop()
    return out


def _tail_text_new_numeric_count_v80(
    text: str, total_tokens: int, tail_window_len: int, min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80
) -> int:
    clean = _strip_eos_markers_v80(str(text))
    norm_txt, matches = _replace_bounded_fracs_v80(clean), _extract_fallback_numbers_v80(clean)
    if not matches or total_tokens < 1:
        return 0
    win_start_char = max(0, min(len(norm_txt), int(len(norm_txt) * (total_tokens - tail_window_len) / total_tokens)))
    tail_all = [val for pos, val in matches if pos >= win_start_char]
    freq = Counter(tail_all)
    return sum(1 for v in tail_all if freq[v] < min_repeat)


def analyze_tail_repetition_v80(
    token_ids: Sequence[int] | None, *, token_is_numeric: Sequence[bool] | None = None,
    token_texts: Sequence[str] | None = None, token_roles: Sequence[str] | None = None, text: str | None = None,
    tail_window: int = DEFAULT_TAIL_WINDOW_V80, n: int = DEFAULT_LOOP_NGRAM_V80,
    min_repeat: int = DEFAULT_LOOP_MIN_REPEAT_V80, min_tail_coverage: float = DEFAULT_LOOP_MIN_TAIL_COVERAGE_V80,
    max_unique_ratio: float = DEFAULT_LOOP_MAX_UNIQUE_RATIO_V80,
    min_window_tokens: int = DEFAULT_LOOP_MIN_WINDOW_TOKENS_V80,
    terminal_block_min_copies: int = DEFAULT_TERMINAL_BLOCK_MIN_COPIES_V80,
    severe_coverage: float = DEFAULT_SEVERE_LOOP_COVERAGE_V80,
    severe_max_unique: float = DEFAULT_SEVERE_LOOP_MAX_UNIQUE_V80,
) -> dict[str, Any]:
    """Classify degenerate repetition loops with exact terminal periodicity, tail n-gram & composite-numeral guards."""
    return _analyze_tail_repetition_core_v80(
        token_ids, token_is_numeric=token_is_numeric, token_texts=token_texts, token_roles=token_roles,
        text=text, text_numeric_counter=_tail_text_new_numeric_count_v80, tail_window=tail_window, n=n,
        min_repeat=min_repeat, min_tail_coverage=min_tail_coverage, max_unique_ratio=max_unique_ratio,
        min_window_tokens=min_window_tokens, terminal_block_min_copies=terminal_block_min_copies,
        severe_coverage=severe_coverage, severe_max_unique=severe_max_unique,
    )


def extract_gsm8k_answer_v80(
    text: str, *, gold_answer: str | None = None, token_ids: Sequence[int] | None = None,
    token_is_numeric: Sequence[bool] | None = None, token_texts: Sequence[str] | None = None,
    token_roles: Sequence[str] | None = None, hit_max_tokens: bool = False,
    initial_think_depth: int = 0, tail_window: int = DEFAULT_TAIL_WINDOW_V80,
) -> dict[str, Any]:
    """Strict & fallback GSM8K answer parser + tail-loop & truncation-aware failure-mode census."""
    gold_norm, clean_text = normalize_numeric_answer_v80(gold_answer), _strip_eos_markers_v80(str(text))
    visible_text, closed_think = _strip_thinking_spans(clean_text, initial_depth=initial_think_depth)
    strict_raw: str | None = None
    if closed_think:
        if m_hash := list(_HASH_ANS_RE.finditer(visible_text)):
            cand = _strip_eos_markers_v80(m_hash[-1].group(1)).strip()
            if normalize_numeric_answer_v80(cand) is not None:
                strict_raw = cand
            elif cand.endswith(("!", "?", ";")) and normalize_numeric_answer_v80(cand[:-1].strip()) is not None:
                strict_raw = cand[:-1].strip()
        if strict_raw is None and (boxed := _extract_last_boxed(visible_text)) is not None:
            strict_raw = _strip_eos_markers_v80(boxed).strip()
    strict_norm = normalize_numeric_answer_v80(strict_raw)
    parsed_nums = [val for _, val in _extract_fallback_numbers_v80(clean_text)]
    fallback_norm, trace_num_norms = (parsed_nums[-1] if parsed_nums else None), set(parsed_nums)
    correct_strict = (gold_norm is not None) and (strict_norm == gold_norm)
    correct_fallback = (gold_norm is not None) and (fallback_norm == gold_norm)
    gold_in_trace = bool(correct_strict or correct_fallback or (gold_norm is not None and gold_norm in trace_num_norms))
    max_rep = max_ngram_repeat_v80(token_ids, n=4) if token_ids is not None else 0
    tail_info = analyze_tail_repetition_v80(
        token_ids, token_is_numeric=token_is_numeric, token_texts=token_texts,
        token_roles=token_roles, text=clean_text, tail_window=tail_window,
    )
    failure_mode, strict_outcome = classify_failure_mode_v80(
        correct_strict=correct_strict, is_repetition_loop=bool(tail_info["is_repetition_loop"]),
        closed_think=closed_think, hit_max_tokens=hit_max_tokens, strict_pred=strict_norm, gold_in_trace=gold_in_trace,
    )
    return {
        "gold_norm": gold_norm, "strict_pred": strict_norm, "fallback_pred": fallback_norm,
        "correct_strict": bool(correct_strict), "correct_fallback": bool(correct_fallback),
        "gold_in_trace": bool(gold_in_trace), "closed_think": bool(closed_think),
        "hit_max_tokens": bool(hit_max_tokens), "max_ngram_repeat": int(max_rep),
        **tail_info, "strict_outcome": strict_outcome, "failure_mode": failure_mode,
    }


def classify_token_roles_v80(
    token_ids: Sequence[int], token_texts: Sequence[str], *, prompt_texts: Sequence[str] = (),
) -> list[str]:
    """Deterministic 7-role tagger matching spec §3.1 ``CANONICAL_TOKEN_ROLES_V80``."""
    L = len(token_ids)
    if len(token_texts) != L:
        raise ValueError(f"token_ids ({L}) and token_texts ({len(token_texts)}) length mismatch")
    prompt_ents = {w.strip().lower() for w in prompt_texts if len(w.strip()) >= 3 and w.strip().isalpha()}
    seen_ngrams: dict[tuple[int, ...], int] = {}
    loop_pos: set[int] = set()
    for i in range(max(0, L - 3)):
        ng = (int(token_ids[i]), int(token_ids[i + 1]), int(token_ids[i + 2]), int(token_ids[i + 3]))
        seen_ngrams[ng] = c = seen_ngrams.get(ng, 0) + 1
        if c >= 3:
            loop_pos.update((i, i + 1, i + 2, i + 3))
    roles: list[str] = []
    for i, raw in enumerate(token_texts):
        s, sl = (st := str(raw).strip()), st.lower()
        roles.append(
            "repeat_loop_token" if i in loop_pos else
            "think_delimiter_format" if ("<think>" in sl or "</think>" in sl or "####" in sl or "\\boxed" in sl) else
            "digit_number" if (s and any(ch.isdigit() for ch in s)) else
            "math_op_sign" if (s and all(ch in _MATH_OPS for ch in s)) else
            "plan_branch_discourse" if sl in _PLAN_WORDS else
            "variable_entity_recall" if (len(sl) >= 3 and sl in prompt_ents) else "prose_other"
        )
    return roles


def summarize_role_stratified_metrics_v80(
    roles: Sequence[str], kl_fwd: Sequence[float], gamma_t: Sequence[float], entropy_t: Sequence[float],
    is_flip: Sequence[bool], *, kl_rev: Sequence[float] | None = None, gamma_s: Sequence[float] | None = None,
    top2_mass_t: Sequence[float] | None = None, s_rank_t1: Sequence[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate forward/reverse KL, Teacher/Student margins, top-2 mass, rank, and flip rate across all 7 roles."""
    buckets: dict[str, list[int]] = {r: [] for r in CANONICAL_TOKEN_ROLES_V80}
    for i, r in enumerate(roles):
        if r in buckets:
            buckets[r].append(i)
    def _m(xs: Sequence[float] | None, idxs: list[int]) -> float | None:
        return None if (xs is None or not idxs) else float(sum(xs[i] for i in idxs) / len(idxs))
    return {
        rn: {
            "count": len(ix), "mean_kl_fwd": _m(kl_fwd, ix), "mean_kl_rev": _m(kl_rev, ix),
            "mean_gamma_t": _m(gamma_t, ix), "mean_gamma_s": _m(gamma_s, ix), "mean_top2_mass_t": _m(top2_mass_t, ix),
            "mean_entropy_t": _m(entropy_t, ix), "mean_student_rank_t1": _m(s_rank_t1, ix),
            "flip_rate": float(sum(1 for i in ix if is_flip[i]) / len(ix)) if ix else None,
        }
        for rn, ix in buckets.items()
    }
