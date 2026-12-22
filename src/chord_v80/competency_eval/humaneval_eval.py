# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pillar 1: HumanEval code generation evaluator with isolated subprocess sandbox."""

from __future__ import annotations

import ast
import re
import time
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
from chord_v80.skill_discovery.sandbox_eval import (
    SANDBOX_TRUST_BOUNDARY_V80,
    run_python_unittest_isolated_v80,
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FENCED_PY_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_STOP_PREFIXES: tuple[str, ...] = (
    "if __name__",
    "assert ",
    "# Test",
    "# Example",
    "print(",
)
_TOP_PY_ALLOWED: tuple[str, ...] = ("import ", "from ", "def ", "async def ", "class ", "@", "#")
_TOP_CONST_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?::[^=]+)?=\s*\S")
_ONE_LINE_DEF_RE = re.compile(r"^(?:async\s+)?def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*(?:->[^:]+)?:\s*[^#\s]")


@dataclass(frozen=True)
class HumanEvalProblemV80:
    """Single HumanEval coding benchmark task (100% disjoint from MBPP)."""

    task_id: str
    prompt: str
    test: str
    entry_point: str
    canonical_solution: str = ""


def format_humaneval_prompt_v80(problem: HumanEvalProblemV80, *, instruct_prefix: bool = False) -> str:
    """Format a HumanEval problem prompt deterministically for greedy completion."""
    if instruct_prefix:
        return (
            "Complete the following Python function. Return only valid Python code.\n\n"
            f"{problem.prompt}"
        )
    return str(problem.prompt)


def _extract_fenced_code_v80(text: str) -> str:
    """Extract first Python fenced code block (stripping any leading/trailing prose)."""
    m_block = _FENCED_PY_RE.search(text)
    if m_block is not None:
        return m_block.group(1)
    if "```" in text:
        stripped = text.lstrip()
        if stripped.startswith("```"):
            nl = stripped.find("\n")
            after = stripped[nl + 1 :] if nl != -1 else ""
            return after.split("```", 1)[0]
        return text.split("```", 1)[0]
    return text


def _is_top_python_stmt_v80(ln: str) -> bool:
    return ln.startswith(_TOP_PY_ALLOWED) or (_TOP_CONST_RE.match(ln) is not None)


def _trim_trailing_prose_via_ast_v80(prefix: str, kept: list[str], ep: str) -> str:
    candidate = prefix + "\n".join(kept) + "\n"
    try:
        ast.parse(candidate)
        return candidate
    except SyntaxError:
        pass
    for end in range(len(kept) - 1, 0, -1):
        cand = prefix + "\n".join(kept[:end]) + "\n"
        try:
            tree = ast.parse(cand)
        except SyntaxError:
            continue
        if (not ep) or any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == ep for n in tree.body
        ):
            return cand
    return candidate


def extract_humaneval_completion_v80(prompt: str, generated_text: str, entry_point: str) -> str:
    """Extract executable Python module source (handling fences, constants, 1-line defs & helpers)."""
    text = _extract_fenced_code_v80(str(generated_text))
    prefix_lines = str(prompt).splitlines(keepends=True)
    ep = str(entry_point).strip()
    def_idx: int | None = None
    for idx in range(len(prefix_lines) - 1, -1, -1):
        m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prefix_lines[idx])
        if m_def is not None and (not ep or m_def.group(1) == ep):
            def_idx = idx
            break
    target_re = re.compile(rf"^(?:async\s+)?def\s+{re.escape(ep)}\s*\(") if ep else None
    lines = text.splitlines()
    has_target_redef = bool(
        target_re is not None and any((not ln.startswith((" ", "\t"))) and target_re.match(ln.strip()) for ln in lines)
    )

    kept: list[str] = []
    saw_target_def = False
    saw_target_body = False
    for ln in lines:
        s = ln.strip()
        if ln.startswith(_STOP_PREFIXES):
            break
        is_top = bool(s) and (not ln.startswith((" ", "\t")))
        if has_target_redef:
            if is_top and target_re is not None and target_re.match(s):
                saw_target_def = True
                if _ONE_LINE_DEF_RE.match(s) is not None:
                    saw_target_body = True
                kept.append(ln)
                continue
            if is_top and saw_target_def and saw_target_body:
                if _is_top_python_stmt_v80(ln):
                    kept.append(ln)
                    continue
                break
            if is_top and not saw_target_def and not _is_top_python_stmt_v80(ln):
                continue
            if saw_target_def and s and ln.startswith((" ", "\t")):
                saw_target_body = True
            kept.append(ln)
        else:
            if is_top:
                if _is_top_python_stmt_v80(ln):
                    kept.append(ln)
                    continue
                break
            if s and ln.startswith((" ", "\t")):
                saw_target_body = True
            kept.append(ln)

    prefix = "".join(prefix_lines[:def_idx]) if (has_target_redef and def_idx is not None) else str(prompt)
    return _trim_trailing_prose_via_ast_v80(prefix, kept, ep)


def classify_humaneval_verdict_v80(verdict: dict[str, Any]) -> str:
    """Classify isolated sandbox execution result into passed/syntax/assertion/timeout/runtime."""
    if bool(verdict.get("passed", False)):
        return "passed"
    if bool(verdict.get("timed_out", False)):
        return "timeout"
    if not bool(verdict.get("syntax_valid", False)):
        return "syntax"
    if str(verdict.get("error_type", "")) == "AssertionError":
        return "assertion"
    return "runtime"


def verify_humaneval_candidate_v80(
    candidate_code: str,
    problem: HumanEvalProblemV80,
    *,
    timeout_sec: float = 3.0,
    memory_mb: int = 512,
) -> dict[str, Any]:
    """Execute a HumanEval candidate in the isolated subprocess sandbox."""
    ep = str(problem.entry_point).strip()
    if not _IDENT_RE.match(ep):
        raise ValueError(f"Invalid HumanEval entry_point identifier: {problem.entry_point!r}")
    test_src = str(problem.test)
    if not test_src.strip():
        raise ValueError(f"HumanEval problem {problem.task_id!r} has empty test harness")

    verdict = run_python_unittest_isolated_v80(
        candidate_code=candidate_code,
        test_assertions=[test_src, f"check({ep})"],
        test_setup_code="",
        timeout_sec=float(timeout_sec),
        memory_mb=int(memory_mb),
    )
    category = classify_humaneval_verdict_v80(verdict)
    return {
        "task_id": problem.task_id,
        "entry_point": ep,
        "passed": bool(verdict["passed"]),
        "category": category,
        "syntax_valid": bool(verdict["syntax_valid"]),
        "timed_out": bool(verdict["timed_out"]),
        "error_type": verdict.get("error_type"),
        "error_msg": verdict.get("error_msg"),
        "elapsed_sec": float(verdict["elapsed_sec"]),
    }


def evaluate_humaneval_v80(
    model: Any,
    tokenizer: Any,
    problems: Sequence[HumanEvalProblemV80],
    *,
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    timeout_sec: float = 3.0,
    memory_mb: int = 512,
    instruct_prefix: bool = False,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
) -> dict[str, Any]:
    """Run deterministic greedy HumanEval pass@1 with isolated sandbox verification."""
    if not problems:
        raise ValueError("problems must be non-empty")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    ids_seen = [p.task_id for p in problems]
    if len(set(ids_seen)) != len(ids_seen):
        raise ValueError("Duplicate task_id detected in HumanEval problems")

    t0 = time.perf_counter()
    dev = torch.device(device)
    eos_ids = resolve_eos_token_ids_v80(model, tokenizer, eos_token_id)
    results: list[dict[str, Any]] = []
    outcomes: list[bool] = []
    breakdown: dict[str, int] = {"passed": 0, "syntax": 0, "assertion": 0, "timeout": 0, "runtime": 0}
    total_prefill_ms = 0.0
    total_decode_ms = 0.0

    for start in range(0, len(problems), int(batch_size)):
        batch = list(problems[start : start + int(batch_size)])
        prompts = [format_humaneval_prompt_v80(p, instruct_prefix=instruct_prefix) for p in batch]
        tok_seqs = [tokenizer.encode(txt) for txt in prompts]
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

        for prob, raw_ids, g_len in zip(batch, gen_ids, gen_lens, strict=True):
            gen_text = decode_generated_until_eos_v80(tokenizer, raw_ids[: int(g_len)], eos_token_ids=eos_ids)
            cand_code = extract_humaneval_completion_v80(prob.prompt, gen_text, prob.entry_point)
            verdict = verify_humaneval_candidate_v80(
                cand_code, prob, timeout_sec=timeout_sec, memory_mb=memory_mb
            )
            breakdown[verdict["category"]] += 1
            outcomes.append(bool(verdict["passed"]))
            results.append(verdict)

    num_total = len(problems)
    num_passed = int(breakdown["passed"])
    return {
        "benchmark": "humaneval",
        "sandbox_trust_boundary": SANDBOX_TRUST_BOUNDARY_V80,
        "num_problems": num_total,
        "num_passed": num_passed,
        "pass_at_1": float(num_passed) / float(num_total),
        "failure_breakdown": breakdown,
        "outcomes": outcomes,
        "per_problem": results,
        "prefill_ms_total": total_prefill_ms,
        "decode_ms_total": total_decode_ms,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def make_smoke_humaneval_problems_v80() -> list[HumanEvalProblemV80]:
    """Deterministic offline HumanEval-style problems for synthetic ``--smoke`` verification."""
    return [
        HumanEvalProblemV80(
            task_id="SmokeHumanEval/0",
            prompt=(
                "from typing import List\n\n"
                "def add_one_all(nums: List[int]) -> List[int]:\n"
                '    """Return each integer incremented by 1."""\n'
            ),
            test=(
                "def check(candidate):\n"
                "    assert candidate([1, 2, 3]) == [2, 3, 4]\n"
                "    assert candidate([]) == []\n"
            ),
            entry_point="add_one_all",
            canonical_solution="    return [x + 1 for x in nums]\n",
        ),
        HumanEvalProblemV80(
            task_id="SmokeHumanEval/1",
            prompt=(
                "def is_even_sum(a: int, b: int) -> bool:\n"
                '    """Return True iff a + b is even."""\n'
            ),
            test=(
                "def check(candidate):\n"
                "    assert candidate(2, 4) is True\n"
                "    assert candidate(2, 3) is False\n"
            ),
            entry_point="is_even_sum",
            canonical_solution="    return (a + b) % 2 == 0\n",
        ),
    ]
