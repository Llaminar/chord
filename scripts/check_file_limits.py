#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Enforce hard <= 3,000 lines/file limit across the repository with a strict non-growing legacy ratchet.

Rules:
  1. Every source file under `chord_v80/`, `tests/`, `scripts/`, and every newly added source file
     MUST have `<= 3,000` lines (NEVER exempt).
  2. Existing legacy files listed in `scripts/.legacy_line_limits.json` are strictly ratcheted:
     their line count may NEVER exceed their recorded baseline (`0` growth allowed), and entries
     are permanently removed once refactored to `<= 3,000` lines.
  3. Supports `--staged` mode reading staged git index blobs via `git show :<path>` so partial
     staging cannot slip an oversized file past pre-commit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIMITS_FILE = Path(__file__).resolve().parent / ".legacy_line_limits.json"
DEFAULT_MAX_LINES = 3000

SOURCE_EXTS = frozenset(
    {
        ".lean",
        ".py",
        ".cpp",
        ".c",
        ".cu",
        ".cuh",
        ".h",
        ".hpp",
        ".sh",
        ".yml",
        ".yaml",
        ".toml",
        ".rs",
        ".js",
        ".ts",
    }
)
SPECIAL_NAMES = frozenset({"pre-commit"})
SKIP_DIRS = frozenset({".git", ".lake", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".ruff_cache"})
NEVER_EXEMPT_PREFIXES = ("src/", "tests/", "scripts/")


def is_source_path(rel_posix: str) -> bool:
    p = Path(rel_posix)
    if any(part in SKIP_DIRS for part in p.parts):
        return False
    return p.suffix in SOURCE_EXTS or p.name in SPECIAL_NAMES


def count_lines_bytes(data: bytes) -> int:
    if not data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def load_legacy_limits(limits_path: Path) -> dict[str, int]:
    if not limits_path.is_file():
        return {}
    raw = json.loads(limits_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Legacy limits file must be a JSON object: {limits_path}")
    limits_obj = raw.get("legacy_max_lines", raw)
    if not isinstance(limits_obj, dict):
        raise ValueError(f"legacy_max_lines must be a JSON object: {limits_path}")
    out: dict[str, int] = {}
    for k, v in limits_obj.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int) or v <= DEFAULT_MAX_LINES:
            raise ValueError(f"Invalid legacy limit entry {k!r}: {v!r}")
        if any(k.startswith(pref) for pref in NEVER_EXEMPT_PREFIXES):
            raise ValueError(f"Path {k!r} is in a never-exempt directory and cannot appear in legacy limits")
        out[k] = v
    return out


def _git_staged_paths(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=str(repo_root),
        capture_output=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]


def _git_staged_blob(repo_root: Path, rel_posix: str) -> bytes:
    proc = subprocess.run(
        ["git", "show", f":{rel_posix}"],
        cwd=str(repo_root),
        capture_output=True,
        check=True,
    )
    return proc.stdout


def discover_source_files(repo_root: Path) -> list[str]:
    found: list[str] = []
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        if is_source_path(rel):
            found.append(rel)
    return found


def check_file_limits(
    *,
    repo_root: Path = REPO_ROOT,
    paths: list[str] | None = None,
    staged: bool = False,
    max_lines: int = DEFAULT_MAX_LINES,
    limits_path: Path = DEFAULT_LIMITS_FILE,
) -> dict[str, Any]:
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValueError(f"max_lines must be a positive int, got {max_lines!r}")

    legacy = load_legacy_limits(limits_path)
    if staged:
        rel_paths = [p for p in _git_staged_paths(repo_root) if is_source_path(p)]
    elif paths:
        rel_paths = []
        for raw_p in paths:
            p = Path(raw_p)
            abs_p = p.resolve() if p.is_absolute() else (repo_root / p).resolve()
            try:
                rel = abs_p.relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel = raw_p.replace("\\", "/")
            if is_source_path(rel):
                rel_paths.append(rel)
    else:
        rel_paths = discover_source_files(repo_root)

    violations: list[dict[str, Any]] = []
    ratchet_warnings: list[dict[str, Any]] = []
    checked = 0

    for rel in rel_paths:
        if staged:
            data = _git_staged_blob(repo_root, rel)
        else:
            p = Path(rel) if Path(rel).is_absolute() else (repo_root / rel)
            if not p.is_file():
                continue
            data = p.read_bytes()
        n_lines = count_lines_bytes(data)
        checked += 1

        never_exempt = any(rel.startswith(pref) for pref in NEVER_EXEMPT_PREFIXES)
        if never_exempt:
            cap = max_lines
        else:
            cap = legacy.get(rel, max_lines)

        if n_lines > cap:
            violations.append(
                {
                    "path": rel,
                    "lines": n_lines,
                    "limit": cap,
                    "is_legacy_ratchet": (not never_exempt and rel in legacy),
                }
            )
        elif not never_exempt and rel in legacy and n_lines <= max_lines:
            ratchet_warnings.append({"path": rel, "lines": n_lines, "old_legacy_limit": legacy[rel]})

    return {
        "passed": len(violations) == 0,
        "checked_files": checked,
        "max_lines": max_lines,
        "legacy_entries": len(legacy),
        "violations": violations,
        "removable_legacy_entries": ratchet_warnings,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Enforce hard <= 3,000 lines/file limit + non-growing legacy ratchet.")
    ap.add_argument("paths", nargs="*", help="Optional specific source paths to check")
    ap.add_argument("--staged", action="store_true", help="Inspect staged git index blobs")
    ap.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help="Hard line cap (default: 3000)")
    ap.add_argument("--limits-file", type=Path, default=DEFAULT_LIMITS_FILE, help="Legacy ratchet JSON file")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root directory")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = check_file_limits(
        repo_root=args.repo_root,
        paths=args.paths or None,
        staged=bool(args.staged),
        max_lines=int(args.max_lines),
        limits_path=args.limits_file,
    )
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        if res["passed"]:
            print(
                f"File line-limit check PASSED ({res['checked_files']} source files; "
                f"hard limit={res['max_lines']}, legacy ratchet={res['legacy_entries']})."
            )
            for item in res["removable_legacy_entries"]:
                print(
                    f"  [note] {item['path']} is now {item['lines']} <= {res['max_lines']} lines "
                    f"(remove from scripts/.legacy_line_limits.json)"
                )
        else:
            print(f"File line-limit check FAILED ({len(res['violations'])} violations):", file=sys.stderr)
            for v in res["violations"]:
                kind = "legacy ratchet" if v["is_legacy_ratchet"] else "hard limit"
                print(f"  FAIL {v['path']}: {v['lines']} lines > {v['limit']} ({kind})", file=sys.stderr)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
