# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for ``scripts/check_file_limits.py`` and ``scripts/check_coverage_gate.py``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts import check_coverage_gate, check_file_limits

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_file_limits_hard_cap_never_exempt_and_ratchet(tmp_path: Path) -> None:
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "benchmarks").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)

    (tmp_path / "src" / "pkg" / "ok.py").write_text("x = 1\n" * 10, encoding="utf-8")
    (tmp_path / "src" / "pkg" / "big.py").write_text("x = 1\n" * 12, encoding="utf-8")
    (tmp_path / "benchmarks" / "legacy.py").write_text("x = 1\n" * 3005, encoding="utf-8")
    (tmp_path / "benchmarks" / "shrunk.py").write_text("x = 1\n" * 5, encoding="utf-8")

    # Never-exempt prefix inside legacy limits JSON is rejected immediately
    bad_legacy = tmp_path / "scripts" / ".bad_limits.json"
    bad_legacy.write_text(json.dumps({"legacy_max_lines": {"src/pkg/big.py": 3010}}), encoding="utf-8")
    with pytest.raises(ValueError, match="never-exempt"):
        check_file_limits.load_legacy_limits(bad_legacy)

    # Valid legacy limits JSON
    legacy_path = tmp_path / "scripts" / ".legacy_line_limits.json"
    legacy_path.write_text(
        json.dumps(
            {
                "legacy_max_lines": {
                    "benchmarks/legacy.py": 3005,
                    "benchmarks/shrunk.py": 3010,
                }
            }
        ),
        encoding="utf-8",
    )

    # Oversized file in src/ fails hard limit=10
    res_fail = check_file_limits.check_file_limits(repo_root=tmp_path, max_lines=10, limits_path=legacy_path)
    assert not res_fail["passed"]
    assert any(v["path"] == "src/pkg/big.py" for v in res_fail["violations"])

    # Shrink src/pkg/big.py -> passes, and shrunk.py is flagged as removable
    (tmp_path / "src" / "pkg" / "big.py").write_text("x = 1\n" * 5, encoding="utf-8")
    res_ok = check_file_limits.check_file_limits(repo_root=tmp_path, max_lines=10, limits_path=legacy_path)
    assert res_ok["passed"]
    assert any(r["path"] == "benchmarks/shrunk.py" for r in res_ok["removable_legacy_entries"])

    # Growing legacy file by +1 line fails strict ratchet
    (tmp_path / "benchmarks" / "legacy.py").write_text("x = 1\n" * 3006, encoding="utf-8")
    res_grow = check_file_limits.check_file_limits(repo_root=tmp_path, max_lines=10, limits_path=legacy_path)
    assert not res_grow["passed"]
    assert any(v["path"] == "benchmarks/legacy.py" and v["is_legacy_ratchet"] for v in res_grow["violations"])


def test_file_limits_staged_mode_reads_git_index(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    p = tmp_path / "src" / "mod.py"
    p.write_text("x = 1\n" * 12, encoding="utf-8")
    subprocess.run(["git", "add", "src/mod.py"], cwd=tmp_path, check=True)
    p.write_text("x = 1\n" * 3, encoding="utf-8")

    legacy_path = tmp_path / ".legacy.json"
    legacy_path.write_text(json.dumps({"legacy_max_lines": {}}), encoding="utf-8")
    res = check_file_limits.check_file_limits(
        repo_root=tmp_path,
        max_lines=10,
        limits_path=legacy_path,
        staged=True,
    )
    assert not res["passed"]
    assert res["violations"][0]["lines"] == 12


def test_file_limits_live_repo_passes() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-Werror", str(REPO_ROOT / "scripts" / "check_file_limits.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASSED" in proc.stdout


def test_coverage_gate_evaluator_pass_and_fail_cases() -> None:
    passing_payload = {
        "files": {
            "src/chord_v80/a.py": {
                "summary": {
                    "covered_lines": 48,
                    "num_statements": 50,
                    "covered_branches": 10,
                    "num_branches": 10,
                }
            },
            "src/chord_v80/b.py": {
                "summary": {
                    "covered_lines": 47,
                    "num_statements": 50,
                    "covered_branches": 9,
                    "num_branches": 10,
                }
            },
        }
    }
    res_ok = check_coverage_gate.evaluate_coverage_json(passing_payload, min_line=90.0, min_branch=90.0)
    assert res_ok["passed"] is True
    assert len(res_ok["files"]) == 2 and not res_ok["failed_files"]
    table = check_coverage_gate.format_coverage_table(res_ok)
    assert "TOTAL" in table and "PASS" in table

    # Per-file branch failure (< 90%) fails even if overall >= 90%!
    failing_branch = {
        "files": {
            "src/chord_v80/a.py": {
                "summary": {
                    "covered_lines": 50,
                    "num_statements": 50,
                    "covered_branches": 11,
                    "num_branches": 11,
                }
            },
            "src/chord_v80/b.py": {
                "summary": {
                    "covered_lines": 45,
                    "num_statements": 50,
                    "covered_branches": 8,
                    "num_branches": 9,
                }
            },
        }
    }
    res_fail = check_coverage_gate.evaluate_coverage_json(failing_branch, min_line=90.0, min_branch=90.0)
    assert res_fail["passed"] is False
    assert any(f["file"] == "src/chord_v80/b.py" for f in res_fail["failed_files"])

    # Empty source files fails closed
    with pytest.raises(ValueError, match="no measured files"):
        check_coverage_gate.evaluate_coverage_json({"files": {}}, min_line=90.0, min_branch=90.0)


def test_coverage_gate_parallel_jobs_parity_and_failure_propagation(tmp_path: Path) -> None:
    """Verify `--jobs 2` / `--jobs > len(files)` matches `--jobs 1` bit-for-bit & fails closed."""
    pkg = tmp_path / "src" / "mini_pkg"
    tests_dir = tmp_path / "tests"
    pkg.mkdir(parents=True)
    tests_dir.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "def classify(x: int) -> str:\n"
        "    if x > 0:\n"
        "        return 'pos'\n"
        "    return 'nonpos'\n",
        encoding="utf-8",
    )
    # Split opposite branches across two separate test files + a zero-hit test file!
    (tests_dir / "test_pos.py").write_text(
        "from mini_pkg.mod import classify\n"
        "def test_pos() -> None:\n"
        "    assert classify(3) == 'pos'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_nonpos.py").write_text(
        "from mini_pkg.mod import classify\n"
        "def test_nonpos() -> None:\n"
        "    assert classify(0) == 'nonpos'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_unrelated.py").write_text(
        "def test_unrelated() -> None:\n"
        "    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )

    res_j1 = check_coverage_gate.run_coverage_gate(
        repo_root=tmp_path,
        source="src/mini_pkg",
        tests="tests",
        quiet_pytest=True,
        jobs=1,
    )
    res_j2 = check_coverage_gate.run_coverage_gate(
        repo_root=tmp_path,
        source="src/mini_pkg",
        tests="tests",
        quiet_pytest=True,
        jobs=2,
    )
    # `--jobs > len(test_files)` caps cleanly to `len(test_files)` and preserves exact parity.
    res_j8 = check_coverage_gate.run_coverage_gate(
        repo_root=tmp_path,
        source="src/mini_pkg",
        tests="tests",
        quiet_pytest=True,
        jobs=8,
    )
    assert res_j1["passed"] is True
    assert res_j2 == res_j1
    assert res_j8 == res_j1
    assert res_j2["overall"]["line_pct"] == 100.0
    assert res_j2["overall"]["branch_pct"] == 100.0

    # Explicit multi-file `--tests tests/test_pos.py tests/test_nonpos.py` preserves parity with `--jobs 2`
    res_multi = check_coverage_gate.run_coverage_gate(
        repo_root=tmp_path,
        source="src/mini_pkg",
        tests="tests/test_pos.py",
        extra_pytest_args=["tests/test_nonpos.py"],
        quiet_pytest=True,
        jobs=2,
    )
    assert res_multi == res_j1

    # Invalid `--jobs 0` fails closed
    with pytest.raises(ValueError, match="--jobs must be >= 1"):
        check_coverage_gate.run_coverage_gate(repo_root=tmp_path, source="src/mini_pkg", tests="tests", jobs=0)

    # Failing shard propagates non-zero error strictly
    (tests_dir / "test_boom.py").write_text("def test_boom() -> None:\n    assert False\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="shard"):
        check_coverage_gate.run_coverage_gate(
            repo_root=tmp_path,
            source="src/mini_pkg",
            tests="tests",
            quiet_pytest=True,
            jobs=2,
        )


def test_coverage_gate_matrix_shard_emit_and_merge_parity(tmp_path: Path) -> None:
    """Verify `--shard-index/--shard-count --emit-cov-data` + `--merge-cov-data` matches full run bit-for-bit."""
    pkg = tmp_path / "src" / "mini_pkg"
    tests_dir = tmp_path / "tests"
    out_dir = tmp_path / "cov_out"
    pkg.mkdir(parents=True)
    tests_dir.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "def classify(x: int) -> str:\n"
        "    if x > 0:\n"
        "        return 'pos'\n"
        "    return 'nonpos'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_pos.py").write_text(
        "from mini_pkg.mod import classify\n"
        "def test_pos() -> None:\n"
        "    assert classify(3) == 'pos'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_nonpos.py").write_text(
        "from mini_pkg.mod import classify\n"
        "def test_nonpos() -> None:\n"
        "    assert classify(0) == 'nonpos'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_unrelated.py").write_text(
        "def test_unrelated() -> None:\n"
        "    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )

    full = check_coverage_gate.run_coverage_gate(
        repo_root=tmp_path,
        source="src/mini_pkg",
        tests="tests",
        quiet_pytest=True,
        jobs=2,
    )

    shard_files: list[Path] = []
    for idx in range(2):
        shard_path = out_dir / f"coverage-shard-{idx}.db"
        rc = check_coverage_gate.main(
            [
                "--repo-root",
                str(tmp_path),
                "--source",
                "src/mini_pkg",
                "--tests",
                "tests",
                "--quiet-pytest",
                "--jobs",
                "2",
                "--shard-index",
                str(idx),
                "--shard-count",
                "2",
                "--emit-cov-data",
                str(shard_path),
            ]
        )
        assert rc == 0
        assert shard_path.is_file()
        shard_files.append(shard_path)

    merged = check_coverage_gate.merge_coverage_data(
        cov_data_paths=shard_files,
        repo_root=tmp_path,
        source="src/mini_pkg",
    )
    assert merged == full
    assert merged["overall"]["line_pct"] == 100.0
    assert merged["overall"]["branch_pct"] == 100.0
    # `--keep` preserves emitted shard data files intact for re-runs / diagnostics
    assert all(p.is_file() for p in shard_files)

    # CLI `--merge-cov-data` returns 0 on passing merged shards
    assert (
        check_coverage_gate.main(
            [
                "--repo-root",
                str(tmp_path),
                "--source",
                "src/mini_pkg",
                "--merge-cov-data",
                *(str(p) for p in shard_files),
            ]
        )
        == 0
    )

    # Uncovered file under source fails closed even across merged shards
    (pkg / "dead.py").write_text("def unused(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    shard_files_dead: list[Path] = []
    for idx in range(2):
        sp = out_dir / f"coverage-dead-{idx}.db"
        check_coverage_gate.run_coverage_gate(
            repo_root=tmp_path,
            source="src/mini_pkg",
            tests="tests",
            quiet_pytest=True,
            jobs=2,
            shard_index=idx,
            shard_count=2,
            emit_cov_data=sp,
        )
        shard_files_dead.append(sp)
    merged_dead = check_coverage_gate.merge_coverage_data(
        cov_data_paths=shard_files_dead,
        repo_root=tmp_path,
        source="src/mini_pkg",
    )
    assert merged_dead["passed"] is False
    assert any(f["file"] == "src/mini_pkg/dead.py" for f in merged_dead["failed_files"])

    # Invalid shard arguments fail closed
    with pytest.raises(ValueError, match="--shard-index"):
        check_coverage_gate.run_coverage_gate(
            repo_root=tmp_path, source="src/mini_pkg", tests="tests", shard_count=2, shard_index=None
        )
    with pytest.raises(ValueError, match="exceeds discovered test file count"):
        check_coverage_gate.run_coverage_gate(
            repo_root=tmp_path, source="src/mini_pkg", tests="tests", shard_count=10, shard_index=0
        )
    with pytest.raises(FileNotFoundError, match="not found"):
        check_coverage_gate.merge_coverage_data(
            cov_data_paths=[out_dir / "missing.db"],
            repo_root=tmp_path,
            source="src/mini_pkg",
        )
    assert (
        check_coverage_gate.main(
            [
                "--repo-root",
                str(tmp_path),
                "--shard-count",
                "2",
                "--shard-index",
                "0",
                "--merge-cov-data",
                str(shard_files[0]),
            ]
        )
        == 1
    )
