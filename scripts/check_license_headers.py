#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Verify (and optionally apply) exact 4-line AGPL-3.0-or-later copyright headers on Chord source files."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

COPYRIGHT_LINE = "Copyright (c) 2026 David Sanftenberg. All rights reserved."
LICENSE_LINE = "Released under GNU AGPLv3 (or later) license as described in the file LICENSE."
SPDX_LINE = "SPDX-License-Identifier: AGPL-3.0-or-later"
SOURCE_LINE = "Source: https://github.com/Llaminar/chord"

LEAN_HEADER = (
    "/-\n"
    f"{COPYRIGHT_LINE}\n"
    f"{LICENSE_LINE}\n"
    f"{SPDX_LINE}\n"
    f"{SOURCE_LINE}\n"
    "-/\n\n"
)

HASH_HEADER = (
    f"# {COPYRIGHT_LINE}\n"
    f"# {LICENSE_LINE}\n"
    f"# {SPDX_LINE}\n"
    f"# {SOURCE_LINE}\n"
)

CPP_HEADER = (
    f"// {COPYRIGHT_LINE}\n"
    f"// {LICENSE_LINE}\n"
    f"// {SPDX_LINE}\n"
    f"// {SOURCE_LINE}\n"
)

SLASH_COMMENT_EXTS = {".cpp", ".c", ".cu", ".cuh", ".h", ".hpp", ".rs", ".js", ".ts"}
HASH_COMMENT_EXTS = {".py", ".sh", ".yml", ".yaml", ".toml"}
SOURCE_EXTS = {".lean"} | SLASH_COMMENT_EXTS | HASH_COMMENT_EXTS
SPECIAL_NAMES = {"pre-commit"}
IGNORED_DIRS = {
    ".git",
    ".lake",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
}


def is_source_file(p: Path) -> bool:
    if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in p.parts):
        return False
    return p.suffix in SOURCE_EXTS or p.name in SPECIAL_NAMES


def missing_header_items(text: str) -> list[str]:
    """Return missing/invalid header items in the top 12 lines (empty list means valid)."""
    head = "\n".join(text.splitlines()[:12])
    issues: list[str] = []
    if COPYRIGHT_LINE not in head:
        issues.append("missing COPYRIGHT_LINE")
    if LICENSE_LINE not in head:
        issues.append("missing LICENSE_LINE")
    if SPDX_LINE not in head:
        issues.append("missing SPDX_LINE")
    if SOURCE_LINE not in head:
        issues.append("missing SOURCE_LINE")
    if "Apache" in head:
        issues.append("contains forbidden 'Apache' notice")
    return issues


def has_valid_header(text: str) -> bool:
    return len(missing_header_items(text)) == 0


def fix_text(path: Path, text: str) -> str:
    # Upgrade any existing Apache-2.0 or legacy repo URL header in place
    if "Released under Apache 2.0 license as described in the file LICENSE." in text:
        text = text.replace(
            "Released under Apache 2.0 license as described in the file LICENSE.",
            LICENSE_LINE,
        ).replace(
            "SPDX-License-Identifier: Apache-2.0",
            SPDX_LINE,
        )
    if "Source: https://github.com/Llaminar/ml-research" in text:
        text = text.replace(
            "Source: https://github.com/Llaminar/ml-research",
            SOURCE_LINE,
        )
    if has_valid_header(text):
        return text

    if path.suffix == ".lean":
        return LEAN_HEADER + text.lstrip("\n")
    if path.suffix in SLASH_COMMENT_EXTS:
        return CPP_HEADER + "\n" + text.lstrip("\n")

    # Hash-commented files (.py, .sh, .yml, .yaml, .toml, pre-commit): preserve shebang if present
    lines = text.splitlines(keepends=True)
    if lines and lines[0].startswith("#!"):
        return lines[0] + HASH_HEADER + "".join(lines[1:])
    return HASH_HEADER + text


def check_staged(repo_root: Path) -> int:
    """Validate staged git index blobs via `git show :<path>` (immune to partial staging)."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        print(f"Failed to query staged git files: {err}", file=sys.stderr)
        return 1

    raw_paths = [p for p in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0") if p]
    staged_sources = [rel for rel in raw_paths if is_source_file(Path(rel))]

    failures: list[tuple[str, list[str]]] = []
    for rel in staged_sources:
        blob = subprocess.run(
            ["git", "-C", str(repo_root), "show", f":{rel}"],
            capture_output=True,
            check=False,
        )
        if blob.returncode != 0:
            failures.append((rel, ["failed to read staged git index blob"]))
            continue
        try:
            text = blob.stdout.decode("utf-8")
        except UnicodeDecodeError:
            failures.append((rel, ["staged source file is not valid UTF-8"]))
            continue
        issues = missing_header_items(text)
        if issues:
            failures.append((rel, issues))

    if failures:
        print("Missing/invalid AGPL-3.0-or-later copyright header in staged index blob(s):", file=sys.stderr)
        for rel, issues in failures:
            print(f"  {rel}: {', '.join(issues)}", file=sys.stderr)
        return 1
    print(f"Staged license header check PASSED ({len(staged_sources)} staged source file(s)).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify (or apply) exact 4-line AGPL-3.0-or-later copyright headers on Chord source files."
    )
    ap.add_argument("--fix", action="store_true", help="Insert or upgrade missing/old headers in place")
    ap.add_argument(
        "--staged",
        action="store_true",
        help="Check staged git index blobs (`git show :<path>`) instead of working tree files",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to parent of scripts/)",
    )
    ap.add_argument("paths", nargs="*", help="Files or directories to check (default: repo root)")
    args = ap.parse_args(argv)

    if args.staged and args.fix:
        print("Error: --staged cannot be combined with --fix", file=sys.stderr)
        return 2
    if args.staged and args.paths:
        print("Error: --staged does not take positional paths", file=sys.stderr)
        return 2

    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    if args.staged:
        return check_staged(repo_root)

    targets = [Path(p) for p in args.paths] if args.paths else [repo_root]
    files: list[Path] = []
    missing_targets: list[Path] = []
    for t in targets:
        if not t.exists():
            missing_targets.append(t)
        elif t.is_dir():
            files.extend(sorted(p for p in t.rglob("*") if p.is_file() and is_source_file(p)))
        elif t.is_file() and is_source_file(t):
            files.append(t)

    if missing_targets:
        print("Specified path(s) do not exist:", file=sys.stderr)
        for mt in missing_targets:
            print(f"  {mt}", file=sys.stderr)
        return 1

    failures: list[tuple[Path, list[str]]] = []
    fixed = 0
    for f in files:
        try:
            orig = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            failures.append((f, ["source file is not valid UTF-8"]))
            continue
        issues = missing_header_items(orig)
        if not issues:
            continue
        if args.fix:
            updated = fix_text(f, orig)
            if updated != orig:
                f.write_text(updated, encoding="utf-8")
                fixed += 1
            remaining = missing_header_items(updated)
            if remaining:
                failures.append((f, remaining))
        else:
            failures.append((f, issues))

    if args.fix:
        if failures:
            print(
                f"Updated {fixed} file(s), but {len(failures)} file(s) still have invalid headers:",
                file=sys.stderr,
            )
            for f, issues in failures:
                print(f"  {f}: {', '.join(issues)}", file=sys.stderr)
            return 1
        print(f"Updated AGPL-3.0-or-later headers on {fixed} file(s) (checked {len(files)} source files).")
        return 0
    if failures:
        print("Missing/invalid AGPL-3.0-or-later copyright header in:", file=sys.stderr)
        for f, issues in failures:
            print(f"  {f}: {', '.join(issues)}", file=sys.stderr)
        return 1
    print(f"License header check PASSED ({len(files)} source files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
