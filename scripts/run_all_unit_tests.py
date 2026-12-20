#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Run all Chord repository unit tests (Lean 4 build/audit, Lean<->Python bridge, and all Python test suites)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    category: str
    cmd: tuple[str, ...]


@dataclass(frozen=True)
class SuiteResult:
    name: str
    category: str
    status: str  # "PASS", "FAIL", "SKIP"
    wall_sec: float
    returncode: int
    output_tail: str = ""


def _find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file() and os.access(elan_lake, os.X_OK):
        return str(elan_lake)
    return None


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.is_file() and os.access(local_uv, os.X_OK):
        return str(local_uv)
    return None


def _resolve_python_prefix(
    repo_root: Path,
    packages: tuple[str, ...] = ("torch", "numpy"),
    *,
    optimize: bool = False,
) -> tuple[str, ...]:
    """Return command prefix capable of running `-B [-O] -Werror` scripts with required packages."""
    imports = ", ".join(packages)
    probe = subprocess.run(
        [sys.executable, "-B", "-c", f"import {imports}"],
        cwd=str(repo_root),
        capture_output=True,
        check=False,
    )
    py_flags = ("-B", "-O", "-Werror") if optimize else ("-B", "-Werror")
    if probe.returncode == 0:
        return (sys.executable, *py_flags)

    uv_bin = _find_uv()
    if uv_bin is not None:
        with_args: list[str] = []
        for pkg in packages:
            with_args.extend(["--with", pkg])
        return (uv_bin, "run", "--no-project", *with_args, "python3", *py_flags)

    raise RuntimeError(
        f"Python executable {sys.executable!r} lacks packages ({imports}) "
        "and `uv` was not found on PATH or ~/.local/bin/uv."
    )


def _build_env(lake_bin: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_COMPILE_DISABLE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if lake_bin is not None:
        lake_dir = str(Path(lake_bin).resolve().parent)
        cur_path = env.get("PATH", "")
        if lake_dir not in cur_path.split(os.pathsep):
            env["PATH"] = f"{lake_dir}{os.pathsep}{cur_path}" if cur_path else lake_dir
    return env


def _build_python_suites(
    repo_root: Path,
    py_prefix: tuple[str, ...],
    py_tf_prefix: tuple[str, ...],
    tmp_dir: Path,
) -> list[SuiteSpec]:
    def py(rel_script: str, *extra: str, with_transformers: bool = False) -> tuple[str, ...]:
        base = py_tf_prefix if with_transformers else py_prefix
        return base + (str(repo_root / rel_script), *extra)

    suites: list[SuiteSpec] = [
        # Quickstart smokes (mirroring .github/workflows/python.yml `quickstart-smoke`)
        SuiteSpec(
            "quickstart_smoke_v73",
            "python_smoke",
            py(
                "benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py",
                "--smoke",
                "--chord-v73",
                "--enable-tier1",
                "--out",
                str(tmp_dir / "smoke_v73_tier1.json"),
            ),
        ),
        SuiteSpec(
            "quickstart_smoke_grouped_paged",
            "python_smoke",
            py(
                "benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py",
                "--smoke",
                "--chord-v73",
                "--attn-mode",
                "grouped_paged",
                "--enable-tier1",
                "--out",
                str(tmp_dir / "smoke_grouped_paged.json"),
            ),
        ),
        # All 16 CI v73-self-tests (mirroring .github/workflows/python.yml `v73-self-tests`)
        SuiteSpec(
            "chord_v70_macroblock", "python_v73", py("benchmarks/v7_0_transport/chord_v70_macroblock.py", "--self-test")
        ),
        SuiteSpec(
            "subquadratic_grouped_paged_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/subquadratic_grouped_paged_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "atg_transport_v70", "python_v73", py("benchmarks/v7_0_transport/atg_transport_v70.py", "--self-test")
        ),
        SuiteSpec(
            "tier1_zero_backprop_v70",
            "python_v73",
            py("benchmarks/v7_0_transport/tier1_zero_backprop_v70.py", "--self-test"),
        ),
        SuiteSpec(
            "healing_engine_v70", "python_v73", py("benchmarks/v7_0_transport/healing_engine_v70.py", "--self-test")
        ),
        SuiteSpec(
            "pilot_qwen35_0p8b_v70",
            "python_v73",
            py("benchmarks/v7_0_transport/pilot_qwen35_0p8b_v70.py", "--self-test"),
        ),
        SuiteSpec(
            "vocab_compression_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/vocab_compression_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "attn_to_delta_transport_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/attn_to_delta_transport_v73.py", "--self-test"),
        ),
        SuiteSpec("eval_suite_v73", "python_v73", py("benchmarks/v7_0_transport/eval_suite_v73.py", "--self-test")),
        SuiteSpec(
            "pilot_qwen25_0p5b_hybrid_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/pilot_qwen25_0p5b_hybrid_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "sub5pct_compression_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/sub5pct_compression_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "pilot_qwen35_4b_thinking_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/pilot_qwen35_4b_thinking_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "cuda_v73_dyadic_flash_cpu",
            "python_v73",
            py("benchmarks/v7_0_transport/cuda_v73_dyadic_flash.py", "--self-test", "--skip-offline-nvrtc"),
        ),
        SuiteSpec(
            "deepseek_v41_transpiler_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/deepseek_v41_transpiler_v73.py", "--self-test", "--smoke"),
        ),
        SuiteSpec(
            "qwen38_flash_next_transpiler_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/qwen38_flash_next_transpiler_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "qwen38_flash_next_transpiler_v73_smoke",
            "python_smoke",
            py("benchmarks/v7_0_transport/qwen38_flash_next_transpiler_v73.py", "--smoke"),
        ),
        SuiteSpec(
            "nemochonk_nano_transpiler_v73",
            "python_v73",
            py("benchmarks/v7_0_transport/nemochonk_nano_transpiler_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "nemochonk_nano_transpiler_v73_smoke",
            "python_smoke",
            py("benchmarks/v7_0_transport/nemochonk_nano_transpiler_v73.py", "--smoke"),
        ),
        # All 3 CI reproduce-smoke runners (mirroring .github/workflows/python.yml `reproduce-smoke`)
        SuiteSpec(
            "reproduce_v73_vocab_20pct_smoke",
            "python_reproduce",
            py("scripts/reproduce/reproduce_v73_vocab_20pct.py", "--smoke"),
        ),
        SuiteSpec(
            "reproduce_v73_eval_suite_smoke",
            "python_reproduce",
            py("scripts/reproduce/reproduce_v73_eval_suite.py", "--smoke"),
        ),
        SuiteSpec(
            "reproduce_v73_compile_and_dp_smoke",
            "python_reproduce",
            py("scripts/reproduce/reproduce_v73_compile_and_dp.py", "--smoke", "--section", "dp", "--seeds", "2026"),
        ),
        # All 8 cleared v7.3 & v8.0 modules
        SuiteSpec(
            "oneshot_kld_tuner_v73",
            "python_v80",
            py("benchmarks/v7_0_transport/oneshot_kld_tuner_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "unified_skill_porting_v73",
            "python_v80",
            py("benchmarks/v7_0_transport/unified_skill_porting_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "real_code_skill_porting_v73",
            "python_v80",
            py("benchmarks/v7_0_transport/real_code_skill_porting_v73.py", "--self-test"),
        ),
        SuiteSpec(
            "streaming_ooc_transpiler_v80",
            "python_v80",
            py("benchmarks/v7_0_transport/streaming_ooc_transpiler_v80.py", "--self-test"),
        ),
        SuiteSpec(
            "minimax_vocab_coverage_v80",
            "python_v80",
            py("benchmarks/v7_0_transport/minimax_vocab_coverage_v80.py", "--self-test"),
        ),
        SuiteSpec(
            "adaptive_dyadic_retrieval_v80",
            "python_v80",
            py("benchmarks/v7_0_transport/adaptive_dyadic_retrieval_v80.py", "--self-test"),
        ),
        SuiteSpec(
            "dense_to_hybrid_recipe_v80",
            "python_v80",
            py("benchmarks/v7_0_transport/dense_to_hybrid_recipe_v80.py", "--self-test", with_transformers=True),
        ),
        SuiteSpec(
            "universal_calibration_builder_v80",
            "python_v80",
            py("benchmarks/v7_0_transport/universal_calibration_builder_v80.py", "--self-test", "--seed", "42"),
        ),
    ]
    return suites


def _run_suite(spec: SuiteSpec, repo_root: Path, env: dict[str, str], timeout_sec: int) -> SuiteResult:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(spec.cmd),
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        wall = time.perf_counter() - t0
        if proc.returncode == 0:
            return SuiteResult(spec.name, spec.category, "PASS", wall, 0)
        lines = (proc.stdout or "").splitlines()
        tail = "\n".join(lines[-40:])
        return SuiteResult(spec.name, spec.category, "FAIL", wall, proc.returncode, tail)
    except subprocess.TimeoutExpired as exc:
        wall = time.perf_counter() - t0
        raw_out = (
            exc.stdout
            if isinstance(exc.stdout, str)
            else (exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "")
        )
        lines = raw_out.splitlines()
        tail = "\n".join(lines[-40:]) + f"\n[TIMEOUT after {timeout_sec}s]"
        return SuiteResult(spec.name, spec.category, "FAIL", wall, 124, tail)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run all Chord repository unit tests (Lean 4 + Lean<->Python Bridge + all Python test suites)."
    )
    ap.add_argument(
        "--require-lean",
        action="store_true",
        help="Fail closed if `lake` is not available on PATH or ~/.elan/bin/lake",
    )
    ap.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 build/audit suite")
    ap.add_argument(
        "--jobs",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 2) // 2)),
        help="Max parallel worker subprocesses for Python test suites (default: min(4, nproc//2))",
    )
    ap.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional case-insensitive substring filter on suite names",
    )
    ap.add_argument(
        "--timeout-sec",
        type=int,
        default=1200,
        help="Per-suite timeout in seconds (default: 1200)",
    )
    args = ap.parse_args(argv)

    if args.jobs < 1:
        print("Error: --jobs must be >= 1", file=sys.stderr)
        return 2
    if args.timeout_sec < 1:
        print("Error: --timeout-sec must be >= 1", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[1]
    t_total0 = time.perf_counter()
    lake_bin = None if args.skip_lean else _find_lake()

    if not args.skip_lean and lake_bin is None and args.require_lean:
        print(
            "Error: --require-lean was specified, but `lake` was not found on PATH or ~/.elan/bin/lake.",
            file=sys.stderr,
        )
        return 1

    try:
        py_prefix = _resolve_python_prefix(repo_root, ("torch", "numpy"))
        py_opt_prefix = _resolve_python_prefix(repo_root, ("torch", "numpy"), optimize=True)
        py_tf_prefix = _resolve_python_prefix(repo_root, ("torch", "numpy", "transformers"))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    env = _build_env(lake_bin)
    flt = args.filter.lower() if args.filter else None

    def matches_filter(name: str) -> bool:
        return flt is None or flt in name.lower()

    results: list[SuiteResult] = []
    print_lock = threading.Lock()

    def record(res: SuiteResult) -> None:
        results.append(res)
        with print_lock:
            print(f"  [{res.status:4s}] {res.name:<42s} ({res.category:<16s}) {res.wall_sec:6.2f}s", flush=True)

    print(
        f"Chord Unified Unit Test Runner | jobs={args.jobs} | lake={'FOUND' if lake_bin else 'MISSING/SKIPPED'} | "
        f"py={' '.join(py_prefix)}",
        flush=True,
    )

    # 1. Lean 4 Build + Audit Suite (sequential so Lake lockfiles never contend)
    lean_specs: list[SuiteSpec] = []
    if not args.skip_lean:
        if lake_bin is not None:
            lean_specs = [
                SuiteSpec("lean_build_wfail", "lean", (lake_bin, "build", "--wfail")),
                SuiteSpec(
                    "lean_build_bridge_exes",
                    "lean",
                    (lake_bin, "build", "--wfail", "chord_export_specs", "chord_oracle"),
                ),
                SuiteSpec("lean_test_chord_audit", "lean", (lake_bin, "test")),
                SuiteSpec(
                    "lean_trust0_umbrella",
                    "lean",
                    (lake_bin, "env", "lean", "--trust=0", "-DwarningAsError=true", "Chord.lean"),
                ),
            ]
        else:
            print(
                "  [WARN] `lake` not found on PATH or ~/.elan/bin/lake; "
                "skipping Lean 4 suite (pass --require-lean to fail closed).",
                flush=True,
            )
            for sname in (
                "lean_build_wfail",
                "lean_build_bridge_exes",
                "lean_test_chord_audit",
                "lean_trust0_umbrella",
            ):
                if matches_filter(sname):
                    record(SuiteResult(sname, "lean", "SKIP", 0.0, 0))

    lean_specs = [s for s in lean_specs if matches_filter(s.name)]

    # 2. Lean <-> Python Bridge Suite (runs after Lean build when scripts/check_lean_python_bridge.py exists)
    bridge_script = repo_root / "scripts" / "check_lean_python_bridge.py"
    bridge_spec: SuiteSpec | None = None
    if bridge_script.is_file() and matches_filter("lean_python_bridge"):
        bridge_args = [str(bridge_script)]
        if lake_bin is not None or args.require_lean:
            bridge_args.extend(["--require-lean", "--verify-exe-binaries"])
        bridge_spec = SuiteSpec("lean_python_bridge", "bridge", py_opt_prefix + tuple(bridge_args))

    with tempfile.TemporaryDirectory(prefix="chord_unit_tests_") as td:
        tmp_dir = Path(td)
        py_suites = [
            s for s in _build_python_suites(repo_root, py_prefix, py_tf_prefix, tmp_dir) if matches_filter(s.name)
        ]

        # Run Lean + Bridge sequentially in a dedicated worker while Python suites execute in parallel!
        def run_lean_and_bridge() -> list[SuiteResult]:
            out: list[SuiteResult] = []
            lean_ok = True
            for ls in lean_specs:
                res = _run_suite(ls, repo_root, env, args.timeout_sec)
                out.append(res)
                with print_lock:
                    print(f"  [{res.status:4s}] {res.name:<42s} ({res.category:<16s}) {res.wall_sec:6.2f}s", flush=True)
                if res.status != "PASS":
                    lean_ok = False
            if bridge_spec is not None:
                if lean_ok:
                    res = _run_suite(bridge_spec, repo_root, env, args.timeout_sec)
                else:
                    res = SuiteResult(
                        bridge_spec.name,
                        bridge_spec.category,
                        "FAIL",
                        0.0,
                        1,
                        "Skipped due to prior Lean suite failure.",
                    )
                out.append(res)
                with print_lock:
                    print(f"  [{res.status:4s}] {res.name:<42s} ({res.category:<16s}) {res.wall_sec:6.2f}s", flush=True)
            return out

        has_lean_track = bool(lean_specs) or (bridge_spec is not None)
        max_workers = args.jobs + (1 if has_lean_track else 0)
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            lean_fut = pool.submit(run_lean_and_bridge) if has_lean_track else None
            py_futs = {pool.submit(_run_suite, s, repo_root, env, args.timeout_sec): s for s in py_suites}
            for fut in as_completed(py_futs):
                record(fut.result())
            if lean_fut is not None:
                results.extend(lean_fut.result())

    total_wall = time.perf_counter() - t_total0
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_skip = sum(1 for r in results if r.status == "SKIP")

    print("\n=== Chord Unit Test Summary ===", flush=True)
    for r in sorted(results, key=lambda x: (x.category, x.name)):
        print(f"  {r.status:4s} | {r.wall_sec:6.2f}s | {r.category:<16s} | {r.name}", flush=True)
    print(
        f"\nTOTAL: {len(results)} suites | PASS={n_pass} | FAIL={n_fail} | SKIP={n_skip} | wall={total_wall:.2f}s",
        flush=True,
    )

    if n_fail > 0:
        print("\n=== Failure Diagnostics ===", file=sys.stderr, flush=True)
        for r in results:
            if r.status == "FAIL":
                print(f"\n--- FAIL: {r.name} (rc={r.returncode}) ---", file=sys.stderr, flush=True)
                print(r.output_tail, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
