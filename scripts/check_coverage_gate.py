#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Enforce >= 90% line AND >= 90% branch coverage (overall and per-file) across `chord_v80/`.

Runs `pytest` under `coverage.py` (`branch = true`), reads strict RFC-8259 `coverage.json`,
prints a crisp per-file coverage table, and exits non-zero if `pytest` fails or if overall OR
ANY individual module under `chord_v80/` falls below `min_line` (default 90.0%) or `min_branch`
(default 90.0%).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pct(covered: int, total: int) -> float:
    if total <= 0:
        return 100.0
    return (100.0 * float(covered)) / float(total)


def evaluate_coverage_json(
    cov_data: dict[str, Any],
    *,
    min_line: float = 90.0,
    min_branch: float = 90.0,
    source_prefix: str = "src/chord_v80",
) -> dict[str, Any]:
    files_obj = cov_data.get("files")
    if not isinstance(files_obj, dict) or not files_obj:
        raise ValueError("coverage.json contains no measured files")

    prefix_norm = source_prefix.strip("/").replace("\\", "/")
    per_file: list[dict[str, Any]] = []
    tot_stmts = 0
    tot_cov_lines = 0
    tot_branches = 0
    tot_cov_branches = 0
    failed_files: list[dict[str, Any]] = []

    for raw_path, info in sorted(files_obj.items()):
        norm = raw_path.replace("\\", "/")
        if not (norm == prefix_norm or norm.startswith(prefix_norm + "/") or f"/{prefix_norm}/" in norm):
            continue
        if f"/{prefix_norm}/" in norm:
            norm = prefix_norm + "/" + norm.split(f"/{prefix_norm}/", 1)[1]
        summary = info.get("summary", {})
        stmts = int(summary.get("num_statements", 0))
        cov_l = int(summary.get("covered_lines", 0))
        branches = int(summary.get("num_branches", 0))
        cov_b = int(summary.get("covered_branches", 0))

        line_pct = _pct(cov_l, stmts)
        branch_pct = _pct(cov_b, branches)
        file_ok = (line_pct >= min_line) and (branch_pct >= min_branch)

        tot_stmts += stmts
        tot_cov_lines += cov_l
        tot_branches += branches
        tot_cov_branches += cov_b

        rec = {
            "file": norm,
            "statements": stmts,
            "covered_lines": cov_l,
            "line_pct": round(line_pct, 2),
            "branches": branches,
            "covered_branches": cov_b,
            "branch_pct": round(branch_pct, 2),
            "passed": file_ok,
        }
        per_file.append(rec)
        if not file_ok:
            failed_files.append(rec)

    if not per_file or tot_stmts == 0:
        raise ValueError(f"No statements measured under source prefix {source_prefix!r}")

    overall_line_pct = _pct(tot_cov_lines, tot_stmts)
    overall_branch_pct = _pct(tot_cov_branches, tot_branches)
    overall_ok = (overall_line_pct >= min_line) and (overall_branch_pct >= min_branch) and (len(failed_files) == 0)

    return {
        "passed": overall_ok,
        "min_line": min_line,
        "min_branch": min_branch,
        "overall": {
            "files": len(per_file),
            "statements": tot_stmts,
            "covered_lines": tot_cov_lines,
            "line_pct": round(overall_line_pct, 2),
            "branches": tot_branches,
            "covered_branches": tot_cov_branches,
            "branch_pct": round(overall_branch_pct, 2),
        },
        "files": per_file,
        "failed_files": failed_files,
    }


def format_coverage_table(result: dict[str, Any]) -> str:
    header = f"{'File':<52} {'Stmts':>6} {'Line%':>7} {'Br':>6} {'Br%':>7} {'Status':>7}"
    sep = "-" * len(header)
    lines = [header, sep]
    for f in result["files"]:
        st = "PASS" if f["passed"] else "FAIL"
        lines.append(
            f"{f['file']:<52} {f['statements']:>6d} {f['line_pct']:>6.2f}% "
            f"{f['branches']:>6d} {f['branch_pct']:>6.2f}% {st:>7}"
        )
    ov = result["overall"]
    lines.append(sep)
    ov_st = "PASS" if result["passed"] else "FAIL"
    lines.append(
        f"{'TOTAL':<52} {ov['statements']:>6d} {ov['line_pct']:>6.2f}% "
        f"{ov['branches']:>6d} {ov['branch_pct']:>6.2f}% {ov_st:>7}"
    )
    return "\n".join(lines)


def run_coverage_gate(
    *,
    repo_root: Path = REPO_ROOT,
    source: str = "src/chord_v80",
    tests: str = "tests",
    min_line: float = 90.0,
    min_branch: float = 90.0,
    extra_pytest_args: list[str] | None = None,
    quiet_pytest: bool = False,
) -> dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    py_path_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    for extra in (str(repo_root / "src"), str(repo_root)):
        if extra not in py_path_parts:
            py_path_parts.insert(0, extra)
    env["PYTHONPATH"] = os.pathsep.join(py_path_parts)

    with tempfile.TemporaryDirectory(prefix="chord_cov_gate_") as td:
        cov_file = Path(td) / ".coverage"
        cov_json = Path(td) / "coverage.json"
        env["COVERAGE_FILE"] = str(cov_file)

        run_cmd = [
            sys.executable,
            "-B",
            "-m",
            "coverage",
            "run",
            "--branch",
            f"--source={source}",
            "-m",
            "pytest",
            tests,
        ]
        if quiet_pytest:
            run_cmd.append("-q")
        if extra_pytest_args:
            run_cmd.extend(extra_pytest_args)

        proc = subprocess.run(
            run_cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE if quiet_pytest else None,
            stderr=subprocess.PIPE if quiet_pytest else None,
            check=False,
        )
        if proc.returncode != 0:
            if quiet_pytest:
                sys.stderr.write((proc.stdout or b"").decode("utf-8", errors="replace"))
                sys.stderr.write((proc.stderr or b"").decode("utf-8", errors="replace"))
            raise RuntimeError(f"pytest under coverage exited with code {proc.returncode}")

        json_cmd = [sys.executable, "-B", "-m", "coverage", "json", "-o", str(cov_json)]
        jproc = subprocess.run(
            json_cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            check=False,
        )
        if jproc.returncode != 0 or not cov_json.is_file():
            err = jproc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"coverage json failed (rc={jproc.returncode}): {err}")

        cov_data = json.loads(cov_json.read_text(encoding="utf-8"))
        return evaluate_coverage_json(
            cov_data,
            min_line=min_line,
            min_branch=min_branch,
            source_prefix=source,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Enforce >= 90% line & branch coverage gate across chord_v80/.")
    ap.add_argument("--source", default="src/chord_v80", help="Source package directory (default: src/chord_v80)")
    ap.add_argument("--tests", default="tests", help="Tests directory (default: tests)")
    ap.add_argument("--min-line", type=float, default=90.0, help="Minimum line coverage % (default: 90.0)")
    ap.add_argument("--min-branch", type=float, default=90.0, help="Minimum branch coverage % (default: 90.0)")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary")
    ap.add_argument("--quiet-pytest", action="store_true", help="Suppress pytest stdout unless failing")
    ap.add_argument("pytest_args", nargs="*", help="Extra arguments forwarded to pytest")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = run_coverage_gate(
            repo_root=args.repo_root,
            source=args.source,
            tests=args.tests,
            min_line=float(args.min_line),
            min_branch=float(args.min_branch),
            extra_pytest_args=args.pytest_args or None,
            quiet_pytest=bool(args.quiet_pytest or args.json),
        )
    except Exception as exc:
        print(f"Coverage gate FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        print(format_coverage_table(res))
        if not res["passed"]:
            print(
                f"\nCoverage gate FAILED (required >= {res['min_line']:.1f}% line "
                f"AND >= {res['min_branch']:.1f}% branch).",
                file=sys.stderr,
            )
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
