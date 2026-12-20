# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict & fallback GSM8K rational answer parser, 5-way failure census, and 7-role token tagger."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from chord_v80.reasoning_anatomy.types import CANONICAL_TOKEN_ROLES_V80

_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_EOS_MARKER_RE = re.compile(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>|</s>))+\s*$")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_NUM_RE = re.compile(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:\s*/\s*[-+]?\d+)?")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_PLAN_WORDS = frozenset(
    {
        "wait",
        "let",
        "lets",
        "let's",
        "first",
        "next",
        "then",
        "so",
        "therefore",
        "thus",
        "check",
        "verify",
        "step",
        "suppose",
        "assume",
        "now",
        "finally",
        "hence",
        "recall",
        "alternatively",
        "instead",
        "hmm",
        "actually",
        "however",
        "but",
    }
)
_MATH_OPS = frozenset({"+", "-", "*", "/", "=", "<", ">", "%", "^", "×", "÷", "±", "(", ")"})


def _strip_thinking_spans(text: str) -> tuple[str, bool]:
    """Strip balanced ``<think>...</think>`` spans and any unclosed trailing ``<think>`` block."""
    out_parts: list[str] = []
    pos = 0
    depth = 0
    for m in _THINK_TAG_RE.finditer(text):
        tag = m.group(0).lower()
        if depth == 0:
            out_parts.append(text[pos : m.start()])
        if tag == "<think>":
            depth += 1
        elif depth > 0:
            depth -= 1
        pos = m.end()
    if depth == 0:
        out_parts.append(text[pos:])
    return "".join(out_parts), (depth == 0)


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last ``\\boxed{...}`` supporting nested braces (e.g. ``\\frac{3}{4}``)."""
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    i = idx + len(r"\boxed{")
    depth = 1
    start = i
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return text[start : i - 1] if depth == 0 else None


def normalize_numeric_answer_v80(raw: str | None) -> str | None:
    """Canonical exact-rational numeric normalizer (handles ``\\frac``, ``.5``, ``1 / 2``, rejects ``12/``)."""
    if raw is None:
        return None
    s = _FRAC_RE.sub(r"\1/\2", str(raw).strip())
    s = s.replace("$", "").replace("€", "").replace("£", "").replace(",", "").replace("%", "").strip()
    if s.endswith(".") and re.fullmatch(r"[-+]?\d+\.", s):
        s = s[:-1]
    elif s.endswith("."):
        s = s[:-1].strip()
    s = re.sub(r"\s*/\s*", "/", s)
    if not s or s.endswith("/") or s.startswith("/"):
        return None
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[-+]?\d+)?", s) is None:
        return None
    try:
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            den_v = int(den_s)
            if den_v == 0:
                return None
            frac = Fraction(Decimal(num_s)) / Fraction(den_v)
        else:
            frac = Fraction(Decimal(s))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


def max_ngram_repeat_v80(token_ids: Sequence[int], n: int = 4) -> int:
    """Maximum repetition count of any contiguous ``n``-gram in ``token_ids``."""
    L = len(token_ids)
    if L < n or n < 1:
        return 0
    counts: dict[tuple[int, ...], int] = {}
    best = 0
    for i in range(L - n + 1):
        ng = tuple(int(token_ids[j]) for j in range(i, i + n))
        c = counts.get(ng, 0) + 1
        counts[ng] = c
        if c > best:
            best = c
    return best


def strip_terminal_eos_ids_v80(token_ids: Sequence[int], eos_token_id: int | None) -> list[int]:
    """Strip trailing ``eos_token_id`` tokens for answer parsing while preserving archived IDs (`B08`)."""
    out = [int(x) for x in token_ids]
    if eos_token_id is None:
        return out
    eos_i = int(eos_token_id)
    while out and out[-1] == eos_i:
        out.pop()
    return out


def extract_gsm8k_answer_v80(
    text: str,
    *,
    gold_answer: str | None = None,
    token_ids: Sequence[int] | None = None,
    hit_max_tokens: bool = False,
) -> dict[str, Any]:
    """Strict & fallback GSM8K answer parser + 5-way failure-mode census (``B08`` hardened)."""
    gold_norm = normalize_numeric_answer_v80(gold_answer)
    clean_text = _EOS_MARKER_RE.sub("", str(text))
    visible_text, closed_think = _strip_thinking_spans(clean_text)

    strict_raw: str | None = None
    if closed_think:
        m_hash = list(_HASH_ANS_RE.finditer(visible_text))
        if m_hash:
            cand = _EOS_MARKER_RE.sub("", m_hash[-1].group(1)).strip()
            cand_norm = normalize_numeric_answer_v80(cand)
            if cand_norm is not None:
                strict_raw = cand
            elif not cand.rstrip().endswith("/"):
                m_f = _FRAC_RE.search(cand)
                strict_raw = m_f.group(0) if m_f else None
        if strict_raw is None:
            boxed = _extract_last_boxed(visible_text)
            if boxed is not None:
                strict_raw = _EOS_MARKER_RE.sub("", boxed).strip()
    strict_norm = normalize_numeric_answer_v80(strict_raw)

    all_nums = list(_NUM_RE.finditer(_FRAC_RE.sub(r"\1/\2", clean_text)))
    fallback_raw = all_nums[-1].group(0) if all_nums else None
    fallback_norm = normalize_numeric_answer_v80(fallback_raw)

    correct_strict = (gold_norm is not None) and (strict_norm == gold_norm)
    correct_fallback = (gold_norm is not None) and (fallback_norm == gold_norm)
    max_rep = max_ngram_repeat_v80(token_ids, n=4) if token_ids is not None else 0

    if correct_strict:
        failure_mode = "correct"
    elif max_rep >= 5:
        failure_mode = "repetition_loop"
    elif hit_max_tokens and (correct_fallback or (gold_norm is not None and gold_norm in clean_text)):
        failure_mode = "pure_truncation"
    elif hit_max_tokens and not closed_think:
        failure_mode = "reverify_truncation"
    else:
        failure_mode = "math_semantic_error"

    return {
        "gold_norm": gold_norm,
        "strict_pred": strict_norm,
        "fallback_pred": fallback_norm,
        "correct_strict": bool(correct_strict),
        "correct_fallback": bool(correct_fallback),
        "closed_think": bool(closed_think),
        "hit_max_tokens": bool(hit_max_tokens),
        "max_ngram_repeat": int(max_rep),
        "failure_mode": failure_mode,
    }


def classify_token_roles_v80(
    token_ids: Sequence[int],
    token_texts: Sequence[str],
    *,
    prompt_texts: Sequence[str] = (),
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
        c = seen_ngrams.get(ng, 0) + 1
        seen_ngrams[ng] = c
        if c >= 3:
            loop_pos.update((i, i + 1, i + 2, i + 3))

    roles: list[str] = []
    for i, raw in enumerate(token_texts):
        s = str(raw).strip()
        sl = s.lower()
        if i in loop_pos:
            roles.append("repeat_loop_token")
        elif "<think>" in sl or "</think>" in sl or "####" in sl or "\\boxed" in sl:
            roles.append("think_delimiter_format")
        elif s and any(ch.isdigit() for ch in s):
            roles.append("digit_number")
        elif s and all(ch in _MATH_OPS for ch in s):
            roles.append("math_op_sign")
        elif sl in _PLAN_WORDS:
            roles.append("plan_branch_discourse")
        elif len(sl) >= 3 and sl in prompt_ents:
            roles.append("variable_entity_recall")
        else:
            roles.append("prose_other")
    return roles


def summarize_role_stratified_metrics_v80(
    roles: Sequence[str],
    kl_fwd: Sequence[float],
    gamma_t: Sequence[float],
    entropy_t: Sequence[float],
    is_flip: Sequence[bool],
    *,
    kl_rev: Sequence[float] | None = None,
    gamma_s: Sequence[float] | None = None,
    top2_mass_t: Sequence[float] | None = None,
    s_rank_t1: Sequence[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate forward/reverse KL, Teacher/Student margins, top-2 mass, rank, and flip rate across all 7 roles."""
    buckets: dict[str, list[int]] = {r: [] for r in CANONICAL_TOKEN_ROLES_V80}
    for i, r in enumerate(roles):
        if r in buckets:
            buckets[r].append(i)
    out: dict[str, dict[str, Any]] = {}
    for role_nm, idxs in buckets.items():
        cnt = len(idxs)
        if cnt == 0:
            out[role_nm] = {
                "count": 0,
                "mean_kl_fwd": None,
                "mean_kl_rev": None,
                "mean_gamma_t": None,
                "mean_gamma_s": None,
                "mean_top2_mass_t": None,
                "mean_entropy_t": None,
                "mean_student_rank_t1": None,
                "flip_rate": None,
            }
        else:
            out[role_nm] = {
                "count": cnt,
                "mean_kl_fwd": float(sum(kl_fwd[i] for i in idxs) / cnt),
                "mean_kl_rev": None if kl_rev is None else float(sum(kl_rev[i] for i in idxs) / cnt),
                "mean_gamma_t": float(sum(gamma_t[i] for i in idxs) / cnt),
                "mean_gamma_s": None if gamma_s is None else float(sum(gamma_s[i] for i in idxs) / cnt),
                "mean_top2_mass_t": None if top2_mass_t is None else float(sum(top2_mass_t[i] for i in idxs) / cnt),
                "mean_entropy_t": float(sum(entropy_t[i] for i in idxs) / cnt),
                "mean_student_rank_t1": None if s_rank_t1 is None else float(sum(s_rank_t1[i] for i in idxs) / cnt),
                "flip_rate": float(sum(1 for i in idxs if is_flip[i]) / cnt),
            }
    return out
