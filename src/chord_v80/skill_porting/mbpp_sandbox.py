# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Isolated resource-limited Python unit-test sandbox, completion extraction, and MBPP evaluation."""

from __future__ import annotations

import math
import os
import re
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.skill_porting.chunked_eval import greedy_decode_chunked_v73
from chord_v80.skill_porting.config import load_v73_transport_deps
from chord_v80.skill_porting.prompts import _format_mbpp_prompt, _normalize_mbpp_test_setup


def _should_stop_mbpp_generation(tokenizer: Any, gen_ids: Sequence[int]) -> bool:
    """Boundary detector for greedy MBPP decoding (R2-05):
    - Stops on ``\\nassert `` or ``\\nif __name__`` in recent tail.
    - Stops on markdown fence `` ``` `` ONLY when it is a CLOSING fence (``count >= 2`` OR
      ``count == 1`` with non-whitespace code BEFORE the fence); NEVER truncates an opening
      ``\\n```python\\n`` fence before the solution body is emitted!"""
    if len(gen_ids) < 8:
        return False
    full_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    tail = full_text[-96:]
    if ("\nassert " in tail) or ("\nif __name__" in tail):
        return True
    fence_count = full_text.count("```")
    if fence_count >= 2:
        return True
    if fence_count == 1:
        before_fence = full_text.split("```", 1)[0]
        if len(before_fence.strip()) > 0:
            return True
    return False


def extract_python_completion_v73(prompt_prefix: str, generated_text: str) -> str:
    """Cleanly extract a single Python function/solution completion from raw greedy output (B09/R2-05)."""
    text = generated_text
    if "```" in text:
        stripped_lead = text.lstrip()
        if stripped_lead.startswith("```"):
            nl_pos = stripped_lead.find("\n")
            after_open = stripped_lead[nl_pos + 1 :] if nl_pos != -1 else ""
            text = after_open.split("```", 1)[0]
        else:
            before_fence, _ = text.split("```", 1)
            text = before_fence

    prefix_lines = prompt_prefix.splitlines(keepends=True)
    def_line_idx: int | None = None
    target_fn_name: str | None = None
    for idx in range(len(prefix_lines) - 1, -1, -1):
        m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prefix_lines[idx])
        if m_def is not None:
            def_line_idx = idx
            target_fn_name = m_def.group(1)
            break

    target_def_re = (
        re.compile(rf"^(?:async\s+)?def\s+{re.escape(target_fn_name)}\s*\(")
        if target_fn_name is not None
        else None
    )

    lines = text.splitlines()
    kept: list[str] = []
    redefines_target = False
    saw_indented_body = False
    for ln in lines:
        stripped = ln.strip()
        if ln.startswith(("assert ", "if __name__", "# Test", "# Example", "print(")):
            break
        is_top_level_def = (not ln.startswith((" ", "\t"))) and ln.startswith(("def ", "async def ", "class "))
        if is_top_level_def:
            if (
                (not redefines_target)
                and (not saw_indented_body)
                and target_def_re is not None
                and target_def_re.match(stripped) is not None
            ):
                redefines_target = True
                kept.append(ln)
                continue
            if len(kept) > 0:
                break
        if stripped and ln.startswith((" ", "\t")):
            saw_indented_body = True
        kept.append(ln)

    if redefines_target and def_line_idx is not None:
        base_prefix = "".join(prefix_lines[:def_line_idx])
        return base_prefix + "\n".join(kept) + "\n"
    return prompt_prefix + "\n".join(kept) + "\n"


def _apply_sandbox_rlimits(cpu_sec: int, mem_bytes: int) -> None:
    """Apply POSIX session isolation and RLIMIT_CPU / RLIMIT_AS / RLIMIT_FSIZE caps."""
    os.setsid()
    for limit_const, bounds in (
        (resource.RLIMIT_CPU, (cpu_sec, cpu_sec)),
        (resource.RLIMIT_AS, (mem_bytes, mem_bytes)),
        (resource.RLIMIT_FSIZE, (0, 0)),
    ):
        try:
            resource.setrlimit(limit_const, bounds)
        except (ValueError, OSError):
            pass


def run_python_unittest_sandboxed_v73(
    candidate_code: str,
    test_assertions: Sequence[str],
    *,
    test_setup_code: str = "",
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
) -> dict[str, Any]:
    """Execute ``candidate_code`` + ``test_assertions`` inside an isolated, timeout-bounded,
    resource-capped subprocess (``python -I -S -B``, no user site-packages, capped RAM/CPU/FSIZE,
    process-group kill on timeout) with a per-run random sentinel after all assertions."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_float(timeout_sec, "timeout_sec", min_val=0.05, strict_min=False)
    usp73._check_int(memory_mb, "memory_mb", min_val=32, max_val=16384)
    clean_asserts = [str(a) for a in test_assertions if isinstance(a, str) and len(a.strip()) > 0]
    if len(clean_asserts) == 0:
        raise ValueError("test_assertions must contain at least one non-empty assertion")

    if not isinstance(candidate_code, str) or len(candidate_code.strip()) == 0:
        return {
            "syntax_valid": False,
            "passed": False,
            "timed_out": False,
            "error_type": "EmptyCode",
            "error_msg": "Candidate code is empty",
            "elapsed_sec": 0.0,
        }
    try:
        compile(candidate_code, "<candidate>", "exec")
        syntax_valid = True
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "passed": False,
            "timed_out": False,
            "error_type": "SyntaxError",
            "error_msg": f"{exc.msg} (line {exc.lineno})",
            "elapsed_sec": 0.0,
        }

    sentinel = f"__CHORD_SANDBOX_PASS_{secrets.token_hex(12)}__"
    test_block = "\n".join(clean_asserts)
    # R2-06: Prefix sentinel with `\n` so candidate `print(..., end=" ")` never fuses onto the sentinel line!
    full_script = f"{test_setup_code}\n{candidate_code}\n{test_block}\nprint('\\n' + {sentinel!r}, flush=True)\n"
    mem_bytes = int(memory_mb) * 1024 * 1024
    cpu_sec = max(1, int(math.ceil(timeout_sec)) + 1)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="chord_py_sandbox_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-c", full_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmpdir,
            env={"PYTHONHASHSEED": "0", "PATH": ""},
            text=True,
            preexec_fn=lambda: _apply_sandbox_rlimits(cpu_sec, mem_bytes),
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            elapsed = time.perf_counter() - t0
            out_lines = [ln.strip() for ln in stdout.splitlines()]
            if proc.returncode == 0 and sentinel in out_lines:
                return {
                    "syntax_valid": syntax_valid,
                    "passed": True,
                    "timed_out": False,
                    "error_type": None,
                    "error_msg": None,
                    "elapsed_sec": elapsed,
                }
            if proc.returncode == 0:
                return {
                    "syntax_valid": syntax_valid,
                    "passed": False,
                    "timed_out": False,
                    "error_type": "EarlyExitWithoutSentinel",
                    "error_msg": "Subprocess exited 0 before completing test assertions",
                    "elapsed_sec": elapsed,
                }
            err_lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            last_err = err_lines[-1] if err_lines else f"exit_code={proc.returncode}"
            err_type = last_err.split(":", 1)[0].strip() if ":" in last_err else last_err.split()[0].strip()
            return {
                "syntax_valid": syntax_valid,
                "passed": False,
                "timed_out": False,
                "error_type": err_type[:64],
                "error_msg": last_err[:240],
                "elapsed_sec": elapsed,
            }
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return {
                "syntax_valid": syntax_valid,
                "passed": False,
                "timed_out": True,
                "error_type": "TimeoutExpired",
                "error_msg": f"Exceeded {timeout_sec}s sandbox timeout",
                "elapsed_sec": time.perf_counter() - t0,
            }


def summarize_problem_flips_v73(
    base_results: Sequence[Mapping[str, Any]],
    ported_results: Sequence[Mapping[str, Any]],
    teacher_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact pass@1 %, syntax_valid %, timeout counts, and problem-flip table comparing
    ``Base Target`` vs ``Ported Target (0 grad steps)`` (and optional ``Source Teacher``),
    keyed deterministically by ``task_id``."""
    n_probs = len(base_results)
    if n_probs == 0 or len(ported_results) != n_probs:
        raise ValueError("base_results and ported_results must be non-empty and have equal length")
    if teacher_results is not None and len(teacher_results) != n_probs:
        raise ValueError(f"teacher_results length ({len(teacher_results)}) != base_results length ({n_probs})")

    def _index_by_task_id(
        rows: Sequence[Mapping[str, Any]], label: str
    ) -> tuple[list[Any], dict[Any, Mapping[str, Any]]]:
        order: list[Any] = []
        mapping: dict[Any, Mapping[str, Any]] = {}
        for idx, r in enumerate(rows):
            tid = r.get("task_id", idx)
            if tid in mapping:
                raise ValueError(f"Duplicate task_id {tid!r} in {label}")
            order.append(tid)
            mapping[tid] = r
        return order, mapping

    base_order, base_map = _index_by_task_id(base_results, "base_results")
    _, port_map = _index_by_task_id(ported_results, "ported_results")
    if set(base_map.keys()) != set(port_map.keys()):
        raise ValueError("base_results and ported_results must cover identical task_id sets")
    if teacher_results is not None:
        _, teach_map = _index_by_task_id(teacher_results, "teacher_results")
        if set(teach_map.keys()) != set(base_map.keys()):
            raise ValueError("teacher_results task_id set does not match base_results")

    def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n_pass = sum(1 for r in rows if bool(r["passed"]))
        n_syn = sum(1 for r in rows if bool(r["syntax_valid"]))
        n_to = sum(1 for r in rows if bool(r["timed_out"]))
        return {
            "num_problems": len(rows),
            "passed": n_pass,
            "pass_at_1_pct": 100.0 * float(n_pass) / float(len(rows)),
            "syntax_valid": n_syn,
            "syntax_valid_pct": 100.0 * float(n_syn) / float(len(rows)),
            "timeouts": n_to,
        }

    flips_gain: list[dict[str, Any]] = []
    flips_loss: list[dict[str, Any]] = []
    both_pass = 0
    both_fail = 0
    for tid in base_order:
        b_r = base_map[tid]
        p_r = port_map[tid]
        bp, pp = bool(b_r["passed"]), bool(p_r["passed"])
        if bp and pp:
            both_pass += 1
        elif (not bp) and pp:
            flips_gain.append(
                {
                    "task_id": tid,
                    "base_error": b_r.get("error_type"),
                    "base_code_head": str(b_r.get("code", ""))[:180],
                    "ported_code_head": str(p_r.get("code", ""))[:180],
                }
            )
        elif bp and (not pp):
            flips_loss.append(
                {
                    "task_id": tid,
                    "ported_error": p_r.get("error_type"),
                    "base_code_head": str(b_r.get("code", ""))[:180],
                    "ported_code_head": str(p_r.get("code", ""))[:180],
                }
            )
        else:
            both_fail += 1

    base_agg = _agg(base_results)
    port_agg = _agg(ported_results)
    out: dict[str, Any] = {
        "base_target": base_agg,
        "ported_target": port_agg,
        "delta_pass_at_1_pct": port_agg["pass_at_1_pct"] - base_agg["pass_at_1_pct"],
        "flip_table": {
            "both_pass": both_pass,
            "base_fail_ported_pass": len(flips_gain),
            "base_pass_ported_fail": len(flips_loss),
            "both_fail": both_fail,
            "gained_problems": flips_gain[:20],
            "regressed_problems": flips_loss[:20],
        },
    }
    if teacher_results is not None:
        out["source_teacher"] = _agg(teacher_results)
    return out


@torch.no_grad()
def evaluate_mbpp_functional_v73(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    adapter: Any | None = None,
    max_new_tokens: int = 256,
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
    vocab_chunk_size: int = 4096,
) -> list[dict[str, Any]]:
    """Run deterministic chunked ``< V`` greedy decoding + sandboxed unit-test execution across
    a sequence of MBPP tasks (B03, B07, B08, B09, B10)."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0]) if len(eos_id) > 0 else None
    elif eos_id is not None:
        eos_id = int(eos_id)

    results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        header, _ = _format_mbpp_prompt(task)
        enc = tokenizer(header, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc["input_ids"]

        def _stop_on_boundary(gen_ids: list[int]) -> bool:
            return _should_stop_mbpp_generation(tokenizer, gen_ids)

        dec = greedy_decode_chunked_v73(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            adapter=adapter,
            eos_token_id=eos_id,
            stop_fn=_stop_on_boundary,
            sync_early_stop=True,
            return_details=True,
            vocab_chunk_size=vocab_chunk_size,
        )
        valid_seq = bool(dec["valid"][0].item())
        seq_len_emitted = int(dec["lengths"][0].item())
        if not valid_seq:
            results.append(
                {
                    "task_id": task.get("task_id", idx),
                    "code": header,
                    "syntax_valid": False,
                    "passed": False,
                    "timed_out": False,
                    "error_type": "NonfiniteDecodeLogits",
                    "error_msg": "Nonfinite logits encountered during chunked greedy decoding",
                    "elapsed_sec": 0.0,
                }
            )
            continue
        emitted_ids = [t for t in dec["tokens"][0, :seq_len_emitted].detach().to("cpu").tolist() if t >= 0]
        gen_str = tokenizer.decode(emitted_ids, skip_special_tokens=True)
        cand_code = extract_python_completion_v73(header, gen_str)
        test_list = list(task.get("test_list", ()))
        setup_code = _normalize_mbpp_test_setup(task)
        sb = run_python_unittest_sandboxed_v73(
            cand_code,
            test_list,
            test_setup_code=setup_code,
            timeout_sec=timeout_sec,
            memory_mb=memory_mb,
        )
        results.append(
            {
                "task_id": task.get("task_id", idx),
                "code": cand_code,
                **sb,
            }
        )
    return results
