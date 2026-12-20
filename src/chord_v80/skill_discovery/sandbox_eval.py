# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Isolated, thread-safe, bounded-I/O & nonce-authenticated Python sandbox (zero skill_porting)."""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_MAX_OUTPUT_BYTES = 4096
SANDBOX_TRUST_BOUNDARY_V80 = "colab_isolated_subprocess_rlimit_nonce_verdict_no_seccomp_container"

_RUNNER_HARNESS_SRC = r"""
import json, math, os, resource, sys

def _main():
    res_p = sys.argv[1]
    cpu_sec = int(sys.argv[2])
    mem_bytes = int(sys.argv[3])
    code_p = sys.argv[4]
    nonce = os.environ.pop("CHORD_VERDICT_NONCE", "")

    for const_name, bounds in (
        ("RLIMIT_CPU", (cpu_sec, cpu_sec)),
        ("RLIMIT_AS", (mem_bytes, mem_bytes)),
        ("RLIMIT_FSIZE", (65536, 65536)),
    ):
        lim = getattr(resource, const_name, None)
        if lim is not None:
            try:
                _soft, hard = resource.getrlimit(lim)
                b0 = min(bounds[0], hard) if hard != resource.RLIM_INFINITY else bounds[0]
                b1 = min(bounds[1], hard) if hard != resource.RLIM_INFINITY else bounds[1]
                resource.setrlimit(lim, (b0, b1))
            except (ValueError, OSError):
                pass

    with open(code_p, "r", encoding="utf-8") as fh:
        payload = json.loads(fh.read())
    sys.argv = ["<candidate>"]
    cand_ns = {"__name__": "__chord_candidate__"}
    out = {"nonce": nonce, "passed": False, "error_type": None, "error_msg": None}
    try:
        exec(compile(payload["setup"], "<setup>", "exec"), cand_ns, cand_ns)
        exec(compile(payload["candidate"], "<candidate>", "exec"), cand_ns, cand_ns)
        test_ns = dict(cand_ns)
        for idx, stmt in enumerate(payload["assertions"]):
            exec(compile(stmt, f"<test_{idx}>", "exec"), test_ns, test_ns)
        out["passed"] = True
    except BaseException as exc:
        out["error_type"] = type(exc).__name__[:64]
        out["error_msg"] = str(exc)[:240]
    with open(res_p, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out))

_main()
"""


def strip_eos_and_decode_v80(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Truncate generated token IDs at the first EOS/special stop token BEFORE decoding."""
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}
    kept: list[int] = []
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if eos_id is not None and tid == eos_id:
            break
        if tid in special_ids:
            continue
        kept.append(tid)
    if not kept:
        return ""
    try:
        return str(tokenizer.decode(kept, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(kept))


def extract_python_completion_v80(prompt_prefix: str, generated_text: str) -> str:
    """Extract a single Python function completion from greedy output (example-conditioned)."""
    text = str(generated_text)
    if "```" in text:
        stripped = text.lstrip()
        if stripped.startswith("```"):
            nl = stripped.find("\n")
            after = stripped[nl + 1 :] if nl != -1 else ""
            text = after.split("```", 1)[0]
        else:
            text = text.split("```", 1)[0]

    prefix_lines = prompt_prefix.splitlines(keepends=True)
    def_idx: int | None = None
    target_fn: str | None = None
    for idx in range(len(prefix_lines) - 1, -1, -1):
        m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prefix_lines[idx])
        if m_def is not None:
            def_idx = idx
            target_fn = m_def.group(1)
            break
    target_re = (
        re.compile(rf"^(?:async\s+)?def\s+{re.escape(target_fn)}\s*\(") if target_fn is not None else None
    )

    kept: list[str] = []
    redefines = False
    saw_body = False
    for ln in text.splitlines():
        s = ln.strip()
        if ln.startswith(("assert ", "if __name__", "# Test", "# Example", "print(")):
            break
        is_top = (not ln.startswith((" ", "\t"))) and ln.startswith(("def ", "async def ", "class "))
        if is_top:
            if (not redefines) and (not saw_body) and target_re is not None and target_re.match(s) is not None:
                redefines = True
                kept.append(ln)
                continue
            if kept:
                break
        if s and ln.startswith((" ", "\t")):
            saw_body = True
        kept.append(ln)

    if redefines and def_idx is not None:
        return "".join(prefix_lines[:def_idx]) + "\n".join(kept) + "\n"
    return prompt_prefix + "\n".join(kept) + "\n"


def run_python_unittest_isolated_v80(
    candidate_code: str,
    test_assertions: Sequence[str],
    *,
    test_setup_code: str = "",
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
) -> dict[str, Any]:
    """Run candidate Python code in a thread-safe isolated process with bounded I/O & nonce verdict (B21)."""
    if float(timeout_sec) < 0.05:
        raise ValueError(f"timeout_sec must be >= 0.05, got {timeout_sec}")
    if int(memory_mb) < 32:
        raise ValueError(f"memory_mb must be >= 32, got {memory_mb}")
    clean_asserts = [str(a) for a in test_assertions if isinstance(a, str) and a.strip()]
    if not clean_asserts:
        raise ValueError("test_assertions must contain at least one non-empty assertion")
    if not isinstance(candidate_code, str) or not candidate_code.strip():
        return {
            "syntax_valid": False, "passed": False, "timed_out": False,
            "error_type": "EmptyCode", "error_msg": "Candidate code is empty", "elapsed_sec": 0.0,
        }
    try:
        compile(candidate_code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {
            "syntax_valid": False, "passed": False, "timed_out": False,
            "error_type": "SyntaxError", "error_msg": f"{exc.msg} (line {exc.lineno})", "elapsed_sec": 0.0,
        }

    cpu_sec = max(1, int(math.ceil(float(timeout_sec))) + 1)
    mem_bytes = int(memory_mb) * 1024 * 1024
    nonce = secrets.token_hex(16)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="chord_disc_sb_") as tmpdir:
        td = Path(tmpdir)
        harness_p = td / "_harness.py"
        code_p = td / "_payload.json"
        res_p = td / "_result.json"
        out_p = td / "_stdout.txt"
        err_p = td / "_stderr.txt"
        harness_p.write_text(_RUNNER_HARNESS_SRC, encoding="utf-8")
        code_p.write_text(
            json.dumps({"setup": str(test_setup_code), "candidate": str(candidate_code), "assertions": clean_asserts}),
            encoding="utf-8",
        )
        env = {"PYTHONHASHSEED": "0", "PATH": "", "PYTHONNOUSERSITE": "1", "CHORD_VERDICT_NONCE": nonce}
        with out_p.open("wb") as f_out, err_p.open("wb") as f_err:
            proc = subprocess.Popen(
                [sys.executable, "-S", "-B", str(harness_p), str(res_p), str(cpu_sec), str(mem_bytes), str(code_p)],
                stdin=subprocess.DEVNULL,
                stdout=f_out,
                stderr=f_err,
                cwd=str(td),
                env=env,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=float(timeout_sec))
                elapsed = float(time.perf_counter() - t0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return {
                    "syntax_valid": True, "passed": False, "timed_out": True,
                    "error_type": "TimeoutExpired", "error_msg": f"Exceeded {timeout_sec}s sandbox timeout",
                    "elapsed_sec": float(time.perf_counter() - t0),
                }

        if res_p.is_file():
            try:
                raw = json.loads(res_p.read_bytes()[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace"))
            except (ValueError, OSError):
                raw = None
            if not isinstance(raw, dict) or str(raw.get("nonce", "")) != nonce:
                return {
                    "syntax_valid": True, "passed": False, "timed_out": False,
                    "error_type": "SandboxTamper", "error_msg": "Verdict nonce/format mismatch", "elapsed_sec": elapsed,
                }
            return {
                "syntax_valid": True,
                "passed": bool(raw.get("passed", False)),
                "timed_out": False,
                "error_type": raw.get("error_type"),
                "error_msg": raw.get("error_msg"),
                "elapsed_sec": elapsed,
            }
        err_bytes = err_p.read_bytes()[:_MAX_OUTPUT_BYTES] if err_p.is_file() else b""
        err_tail = err_bytes.decode("utf-8", errors="replace").strip()
        return {
            "syntax_valid": True, "passed": False, "timed_out": False,
            "error_type": f"ProcessExit{proc.returncode}",
            "error_msg": err_tail[-240:] if err_tail else f"No result file (rc={proc.returncode})",
            "elapsed_sec": elapsed,
        }
