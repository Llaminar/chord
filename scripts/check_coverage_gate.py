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
from concurrent.futures import ThreadPoolExecutor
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


def _is_test_module(path: Path) -> bool:
    if path.suffix != ".py":
        return False
    if any(part == "__pycache__" or part.startswith(".") for part in path.parts):
        return False
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def _discover_parallel_test_targets(
    repo_root: Path,
    tests: str,
    extra_pytest_args: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Split a test directory (or leading `.py` file arguments) for parallel LPT sharding."""
    extra = list(extra_pytest_args or [])
    raw_target = Path(tests)
    resolved = raw_target if raw_target.is_absolute() else (repo_root / raw_target)

    file_paths: list[Path] = []
    remaining: list[str] = extra
    if resolved.is_dir():
        file_paths = [p for p in resolved.rglob("*.py") if _is_test_module(p.relative_to(resolved))]
    elif resolved.is_file():
        file_paths = [resolved]
        idx = 0
        while idx < len(extra) and not extra[idx].startswith("-"):
            cand = Path(extra[idx])
            cand_res = cand if cand.is_absolute() else (repo_root / cand)
            if cand_res.is_file() and cand_res.suffix == ".py":
                file_paths.append(cand_res)
                idx += 1
            else:
                break
        remaining = extra[idx:]

    if len(file_paths) <= 1:
        return [], extra

    # Deterministic Longest-Processing-Time-first (file size descending, path ascending)
    # so large suites start immediately without straggler bucket imbalance.
    def _rel_str(p: Path) -> str:
        try:
            return str(p.relative_to(repo_root))
        except ValueError:
            return str(p)

    ordered = sorted(
        file_paths,
        key=lambda p: (-p.stat().st_size, _rel_str(p)),
    )
    return [_rel_str(p) for p in ordered], remaining


def _run_parallel_coverage_shards(
    *,
    repo_root: Path,
    source: str,
    test_targets: list[str],
    extra_pytest_args: list[str],
    env: dict[str, str],
    td: Path,
    cov_file: Path,
    jobs: int,
    quiet_pytest: bool,
) -> None:
    effective_jobs = max(1, min(int(jobs), len(test_targets)))
    allow_empty_shard = bool(extra_pytest_args)

    def _run_one(item: tuple[int, str]) -> tuple[int, str, Path, subprocess.CompletedProcess[bytes]]:
        idx, test_target = item
        shard_cov = td / f".coverage.shard_{idx}"
        shard_env = dict(env)
        shard_env["COVERAGE_FILE"] = str(shard_cov)
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "coverage",
            "run",
            "--branch",
            f"--source={source}",
            "-m",
            "pytest",
            test_target,
        ]
        if quiet_pytest:
            cmd.append("-q")
        if extra_pytest_args:
            cmd.extend(extra_pytest_args)
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=shard_env,
            capture_output=True,
            check=False,
        )
        return idx, test_target, shard_cov, proc

    with ThreadPoolExecutor(max_workers=effective_jobs) as pool:
        results = list(pool.map(_run_one, enumerate(test_targets)))

    failures: list[tuple[str, int]] = []
    passed_shards = 0
    shard_cov_files: list[str] = []
    for _idx, test_target, shard_cov, proc in results:
        rc = proc.returncode
        shard_ok = (rc == 0) or (allow_empty_shard and rc == 5)
        if not shard_ok:
            failures.append((test_target, rc))
            sys.stderr.write(f"=== Shard FAILED ({test_target}, rc={rc}) ===\n")
            sys.stderr.write((proc.stdout or b"").decode("utf-8", errors="replace"))
            sys.stderr.write((proc.stderr or b"").decode("utf-8", errors="replace"))
        else:
            if rc == 0:
                passed_shards += 1
            if not quiet_pytest:
                sys.stdout.write((proc.stdout or b"").decode("utf-8", errors="replace"))
                sys.stderr.write((proc.stderr or b"").decode("utf-8", errors="replace"))
            if shard_cov.is_file():
                shard_cov_files.append(str(shard_cov))

    if failures:
        summary = ", ".join(f"{t}(rc={rc})" for t, rc in failures)
        raise RuntimeError(f"pytest under coverage failed in {len(failures)}/{len(test_targets)} shard(s): {summary}")
    if passed_shards == 0:
        raise RuntimeError("pytest under coverage collected zero tests across all shards (rc=5)")
    if not shard_cov_files:
        raise RuntimeError("coverage combine failed: no shard coverage data files were produced")

    combine_env = dict(env)
    combine_env["COVERAGE_FILE"] = str(cov_file)
    cproc = subprocess.run(
        [sys.executable, "-B", "-m", "coverage", "combine", *shard_cov_files],
        cwd=str(repo_root),
        env=combine_env,
        capture_output=True,
        check=False,
    )
    if cproc.returncode != 0 or not cov_file.is_file():
        err = (cproc.stderr or b"").decode("utf-8", errors="replace")
        out = (cproc.stdout or b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"coverage combine failed (rc={cproc.returncode}): {out}{err}")


def run_coverage_gate(
    *,
    repo_root: Path = REPO_ROOT,
    source: str = "src/chord_v80",
    tests: str = "tests",
    min_line: float = 90.0,
    min_branch: float = 90.0,
    extra_pytest_args: list[str] | None = None,
    quiet_pytest: bool = False,
    jobs: int = 1,
) -> dict[str, Any]:
    if int(jobs) < 1:
        raise ValueError(f"--jobs must be >= 1, got {jobs}")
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
        td_path = Path(td)
        cov_file = td_path / ".coverage"
        cov_json = td_path / "coverage.json"
        env["COVERAGE_FILE"] = str(cov_file)

        parallel_targets: list[str] = []
        remaining_args: list[str] = list(extra_pytest_args or [])
        if int(jobs) > 1:
            parallel_targets, remaining_args = _discover_parallel_test_targets(
                repo_root,
                tests,
                extra_pytest_args,
            )

        if len(parallel_targets) > 1:
            _run_parallel_coverage_shards(
                repo_root=repo_root,
                source=source,
                test_targets=parallel_targets,
                extra_pytest_args=remaining_args,
                env=env,
                td=td_path,
                cov_file=cov_file,
                jobs=int(jobs),
                quiet_pytest=quiet_pytest,
            )
        else:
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
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel pytest/coverage worker processes across test files (default: 1)",
    )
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
            jobs=int(args.jobs),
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
