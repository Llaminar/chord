# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pillar 2: GSM8K and MATH-500 extraction & batched chain-of-thought evaluators."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    assert_generation_identity_v80,
    decode_generated_until_eos_v80,
    extract_finite_timing_ms_v80,
    left_pad_token_batches_v80,
    resolve_eos_token_ids_v80,
)
from chord_v80.competency_eval.math_equivalence import (
    gsm8k_answers_equal_v80,
    math500_answers_equal_v80,
    normalize_math_expr_v80,
    read_brace_group_v80,
    try_eval_math_float_v80,
    try_parse_exact_rational_v80,
)

__all__ = [
    "MathProblemV80",
    "clear_pretokenized_math_cache_v80",
    "evaluate_gsm8k_v80",
    "evaluate_math500_v80",
    "extract_gsm8k_answer_v80",
    "extract_last_boxed_v80",
    "extract_math500_answer_v80",
    "format_gsm8k_prompt_v80",
    "format_math500_prompt_v80",
    "gsm8k_answers_equal_v80",
    "make_smoke_math_problems_v80",
    "math500_answers_equal_v80",
    "normalize_math_expr_v80",
    "pretokenize_math_problems_v80",
    "try_eval_math_float_v80",
    "try_parse_exact_rational_v80",
]

_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*\$?\s*([^\n;]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"[-+]?(?:\d+\s+\d+/\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/[-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)"
)


@dataclass(frozen=True)
class MathProblemV80:
    """Single GSM8K or MATH-500 math reasoning problem."""

    problem_id: str
    dataset: str
    question: str
    gold_answer: str
    level: str = ""
    subject: str = ""


def format_gsm8k_prompt_v80(question: str) -> str:
    """Format a GSM8K problem for deterministic chain-of-thought generation."""
    return (
        "Solve the following math problem step by step. "
        "Put your final numeric answer on the last line in the exact format: #### <number>\n\n"
        f"Question: {str(question).strip()}\nSolution:"
    )


def format_math500_prompt_v80(question: str) -> str:
    """Format a MATH-500 problem for deterministic chain-of-thought generation."""
    return (
        "Solve the following competition math problem step by step. "
        "Put your final simplified answer inside \\boxed{...}.\n\n"
        f"Problem: {str(question).strip()}\nSolution:"
    )


def _normalize_unicode_minus_v80(text: str) -> str:
    return str(text).replace("−", "-").replace("–", "-").replace("—", "-")


def extract_last_boxed_v80(text: str) -> str | None:
    """Extract the content of the LAST balanced ``\\boxed{...}`` or ``\\fbox{...}`` expression."""
    src = _normalize_unicode_minus_v80(text)
    last_val: str | None = None
    idx = 0
    n = len(src)
    while idx < n:
        hit_box = src.find("\\boxed", idx)
        hit_fbox = src.find("\\fbox", idx)
        candidates = [p for p in (hit_box, hit_fbox) if p != -1]
        if not candidates:
            break
        pos = min(candidates)
        cmd_len = 6 if src.startswith("\\boxed", pos) else 5
        after = pos + cmd_len
        if after < n and src[after].isalpha():
            idx = after
            continue
        inner, next_pos = read_brace_group_v80(src, after)
        if inner is not None:
            last_val = inner.strip()
            idx = next_pos
            continue
        scan = after
        while scan < n and src[scan].isspace():
            scan += 1
        if scan < n and src[scan] == "{":
            idx = scan + 1
            continue
        m_tok = re.match(r"\s*([^\s$,.;]+)", src[after:])
        if m_tok is not None:
            last_val = m_tok.group(1).strip()
            idx = after + m_tok.end()
        else:
            idx = after
    return last_val


def extract_gsm8k_answer_v80(text: str) -> str | None:
    """Extract final numeric answer from GSM8K CoT (handling Unicode minus, decimals & mixed fracs)."""
    src = _normalize_unicode_minus_v80(text)
    hash_hits = _HASH_ANS_RE.findall(src)
    if hash_hits:
        cand = hash_hits[-1].strip().rstrip(".,;!?")
        m_num = _NUMBER_RE.search(cand.replace("$", ""))
        return m_num.group(0).strip() if m_num is not None else cand

    boxed = extract_last_boxed_v80(src)
    if boxed is not None and boxed.strip():
        return boxed.strip()

    fin_hits = _FINAL_ANS_RE.findall(src)
    if fin_hits:
        cand = fin_hits[-1].strip().rstrip(".,;!?")
        m_num = _NUMBER_RE.search(cand.replace("$", ""))
        if m_num is not None:
            return m_num.group(0).strip()

    nums = _NUMBER_RE.findall(src)
    return nums[-1].strip() if nums else None


def extract_math500_answer_v80(text: str) -> str | None:
    """Extract final answer from a MATH-500 completion (preferring nested ``\\boxed{...}``)."""
    src = _normalize_unicode_minus_v80(text)
    boxed = extract_last_boxed_v80(src)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    hash_hits = _HASH_ANS_RE.findall(src)
    if hash_hits:
        return hash_hits[-1].strip().rstrip(".,;!?")
    fin_hits = _FINAL_ANS_RE.findall(src)
    if fin_hits:
        return fin_hits[-1].strip().rstrip(".,;!?")
    return None


_PRETOKENIZED_MATH_CACHE_V80: dict[tuple[Any, ...], tuple[tuple[int, ...], ...]] = {}


def _math_cache_key_v80(
    tokenizer: Any, benchmark_name: str, problems: Sequence[MathProblemV80]
) -> tuple[Any, ...]:
    return (id(tokenizer), str(benchmark_name), tuple((p.problem_id, p.question) for p in problems))


def pretokenize_math_problems_v80(
    tokenizer: Any,
    problems: Sequence[MathProblemV80],
    *,
    benchmark_name: str,
    prompt_fn: Callable[[str], str],
    store_cache: bool = True,
) -> list[list[int]]:
    """Pre-tokenize GSM8K/MATH-500 prompts once on CPU BEFORE ``GPUMonitorThreadV80`` arms."""
    key = _math_cache_key_v80(tokenizer, benchmark_name, problems)
    cached = _PRETOKENIZED_MATH_CACHE_V80.get(key)
    if cached is not None:
        return [list(seq) for seq in cached]
    seqs = [list(tokenizer.encode(prompt_fn(p.question))) for p in problems]
    if store_cache:
        if len(_PRETOKENIZED_MATH_CACHE_V80) >= 8:
            _PRETOKENIZED_MATH_CACHE_V80.clear()
        _PRETOKENIZED_MATH_CACHE_V80[key] = tuple(tuple(s) for s in seqs)
    return seqs


def clear_pretokenized_math_cache_v80() -> None:
    """Release any pre-tokenized math prompt cache populated prior to live GPU evaluation."""
    _PRETOKENIZED_MATH_CACHE_V80.clear()


def _plan_math_batches_v80(tok_seqs: Sequence[Sequence[int]], batch_size: int) -> list[list[int]]:
    """Pack exact-length full batches first, then nearest-length sorted batches (descending ``len(batch)``)."""
    bsz = max(1, int(batch_size))
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, seq in enumerate(tok_seqs):
        by_len[len(seq)].append(idx)
    batches: list[list[int]] = []
    leftovers: list[int] = []
    for _plen, idxs in sorted(by_len.items()):
        n_full = (len(idxs) // bsz) * bsz
        for start in range(0, n_full, bsz):
            batches.append(idxs[start : start + bsz])
        leftovers.extend(idxs[n_full:])
    for start in range(0, len(leftovers), bsz):
        batches.append(leftovers[start : start + bsz])
    # Descending batch size keeps static Chord bridge cache warm (<= 1 realloc on final tail batch)
    batches.sort(key=lambda ch: (-len(ch), max(len(tok_seqs[i]) for i in ch), ch[0]))
    return batches


def _evaluate_math_suite_v80(
    model: Any,
    tokenizer: Any,
    problems: Sequence[MathProblemV80],
    *,
    benchmark_name: str,
    prompt_fn: Callable[[str], str],
    extract_fn: Callable[[str], str | None],
    equal_fn: Callable[[str | None, str | None], bool],
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
) -> dict[str, Any]:
    """Shared deterministic batched greedy evaluator for GSM8K and MATH-500."""
    if not problems:
        raise ValueError(f"{benchmark_name} problems must be non-empty")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    ids_seen = [p.problem_id for p in problems]
    if len(set(ids_seen)) != len(ids_seen):
        raise ValueError(f"Duplicate problem_id detected in {benchmark_name} problems")

    t0 = time.perf_counter()
    dev = torch.device(device)
    eos_ids = resolve_eos_token_ids_v80(model, tokenizer, eos_token_id)
    tok_seqs_all = pretokenize_math_problems_v80(
        tokenizer, problems, benchmark_name=benchmark_name, prompt_fn=prompt_fn, store_cache=False
    )
    batches = _plan_math_batches_v80(tok_seqs_all, int(batch_size))
    outcomes: list[bool] = [False] * len(problems)
    num_extracted = 0
    by_subject: dict[str, dict[str, int]] = {}
    by_level: dict[str, dict[str, int]] = {}
    total_prefill_ms = 0.0
    total_decode_ms = 0.0

    for batch_idxs in batches:
        batch = [problems[i] for i in batch_idxs]
        tok_seqs = [tok_seqs_all[i] for i in batch_idxs]
        input_ids, attn_mask = left_pad_token_batches_v80(tok_seqs, pad_token_id=pad_token_id, device=dev)
        gen_out = generate_fn(
            model,
            input_ids,
            attn_mask,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
        )
        assert_generation_identity_v80(gen_out, expect_transpiled=expect_transpiled)
        total_prefill_ms += extract_finite_timing_ms_v80(gen_out, "prefill_ms")
        total_decode_ms += extract_finite_timing_ms_v80(gen_out, "decode_ms")
        gen_ids = gen_out["generated_ids"].detach().to("cpu").tolist()
        gen_lens = gen_out["gen_lengths"].detach().to("cpu").tolist()

        for orig_idx, prob, raw_ids, g_len in zip(batch_idxs, batch, gen_ids, gen_lens, strict=True):
            gen_text = decode_generated_until_eos_v80(tokenizer, raw_ids[: int(g_len)], eos_token_ids=eos_ids)
            pred = extract_fn(gen_text)
            if pred is not None:
                num_extracted += 1
            ok = bool(equal_fn(pred, prob.gold_answer))
            outcomes[orig_idx] = ok
            if prob.subject:
                slot = by_subject.setdefault(prob.subject, {"correct": 0, "total": 0})
                slot["total"] += 1
                slot["correct"] += int(ok)
            if prob.level:
                slot_l = by_level.setdefault(prob.level, {"correct": 0, "total": 0})
                slot_l["total"] += 1
                slot_l["correct"] += int(ok)

    total = len(problems)
    correct = sum(outcomes)
    report: dict[str, Any] = {
        "benchmark": benchmark_name,
        "num_problems": total,
        "num_correct": int(correct),
        "accuracy": float(correct) / float(total),
        "extraction_rate": float(num_extracted) / float(total),
        "outcomes": outcomes,
        "prefill_ms_total": total_prefill_ms,
        "decode_ms_total": total_decode_ms,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    if by_subject:
        report["by_subject"] = {
            k: {**v, "accuracy": float(v["correct"]) / float(v["total"])} for k, v in sorted(by_subject.items())
        }
    if by_level:
        report["by_level"] = {
            k: {**v, "accuracy": float(v["correct"]) / float(v["total"])} for k, v in sorted(by_level.items())
        }
    return report


def evaluate_gsm8k_v80(
    model: Any,
    tokenizer: Any,
    problems: Sequence[MathProblemV80],
    *,
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
) -> dict[str, Any]:
    """Evaluate GSM8K free-generation CoT accuracy."""
    return _evaluate_math_suite_v80(
        model, tokenizer, problems, benchmark_name="gsm8k", prompt_fn=format_gsm8k_prompt_v80,
        extract_fn=extract_gsm8k_answer_v80, equal_fn=gsm8k_answers_equal_v80, generate_fn=generate_fn,
        batch_size=batch_size, max_new_tokens=max_new_tokens, device=device, pad_token_id=pad_token_id,
        eos_token_id=eos_token_id, vocab_chunk_size=vocab_chunk_size, expect_transpiled=expect_transpiled,
    )


def evaluate_math500_v80(
    model: Any,
    tokenizer: Any,
    problems: Sequence[MathProblemV80],
    *,
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 768,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
) -> dict[str, Any]:
    """Evaluate MATH-500 free-generation CoT accuracy with nested ``\\boxed`` equivalence."""
    return _evaluate_math_suite_v80(
        model, tokenizer, problems, benchmark_name="math500", prompt_fn=format_math500_prompt_v80,
        extract_fn=extract_math500_answer_v80, equal_fn=math500_answers_equal_v80, generate_fn=generate_fn,
        batch_size=batch_size, max_new_tokens=max_new_tokens, device=device, pad_token_id=pad_token_id,
        eos_token_id=eos_token_id, vocab_chunk_size=vocab_chunk_size, expect_transpiled=expect_transpiled,
    )


def make_smoke_math_problems_v80() -> tuple[list[MathProblemV80], list[MathProblemV80]]:
    """Deterministic offline GSM8K & MATH-500 problems for synthetic ``--smoke`` verification."""
    gsm = [
        MathProblemV80("SmokeGSM/0", "gsm8k", "Alice buys 3 apples at $2 each and 1 pear at $4. Total?", "10"),
        MathProblemV80("SmokeGSM/1", "gsm8k", "A train travels 60 miles per hour for 2.5 hours. Distance?", "150"),
    ]
    m500 = [
        MathProblemV80(
            "SmokeMATH/0", "math500", "Simplify \\frac{2}{4} + \\frac{1}{4}.", "\\frac{3}{4}", "Level 1", "Algebra"
        ),
        MathProblemV80(
            "SmokeMATH/1", "math500", "Compute \\frac{1}{\\sqrt{2}} rationalized.", "\\frac{\\sqrt{2}}{2}",
            "Level 2", "Algebra"
        ),
    ]
    return gsm, m500
