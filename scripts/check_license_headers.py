#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Verify (and optionally apply) AGPL-3.0-or-later copyright headers on Chord source files."""
from __future__ import annotations

import argparse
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

SOURCE_EXTS = {".lean", ".py", ".cpp", ".c", ".cu", ".h", ".hpp", ".sh", ".yml", ".yaml"}
SPECIAL_NAMES = {"pre-commit"}


def is_source_file(p: Path) -> bool:
    if any(part in {".git", ".lake", "__pycache__"} for part in p.parts):
        return False
    return p.suffix in SOURCE_EXTS or p.name in SPECIAL_NAMES


def has_valid_header(text: str) -> bool:
    head = "\n".join(text.splitlines()[:12])
    return (
        COPYRIGHT_LINE in head
        and SPDX_LINE in head
        and "Apache" not in head
    )


def fix_text(path: Path, text: str) -> str:
    # First upgrade any existing Apache-2.0 header in place
    if "Released under Apache 2.0 license as described in the file LICENSE." in text:
        text = text.replace(
            "Released under Apache 2.0 license as described in the file LICENSE.",
            LICENSE_LINE,
        ).replace(
            "SPDX-License-Identifier: Apache-2.0",
            SPDX_LINE,
        )
    if has_valid_header(text):
        return text

    if path.suffix == ".lean":
        return LEAN_HEADER + text.lstrip("\n")
    if path.suffix in {".cpp", ".c", ".cu", ".h", ".hpp"}:
        return CPP_HEADER + "\n" + text.lstrip("\n")

    # Hash-commented files (.py, .sh, .yml, pre-commit): preserve shebang if present
    lines = text.splitlines(keepends=True)
    if lines and lines[0].startswith("#!"):
        return lines[0] + HASH_HEADER + "".join(lines[1:])
    return HASH_HEADER + text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true", help="Insert or upgrade missing/old headers in place")
    ap.add_argument("paths", nargs="*", help="Files or directories to check (default: repo root)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    targets = [Path(p) for p in args.paths] if args.paths else [repo_root]
    files: list[Path] = []
    for t in targets:
        if t.is_dir():
            files.extend(sorted(p for p in t.rglob("*") if p.is_file() and is_source_file(p)))
        elif t.is_file() and is_source_file(t):
            files.append(t)

    missing: list[Path] = []
    fixed = 0
    for f in files:
        orig = f.read_text(encoding="utf-8")
        if has_valid_header(orig):
            continue
        if args.fix:
            updated = fix_text(f, orig)
            if updated != orig:
                f.write_text(updated, encoding="utf-8")
                fixed += 1
        else:
            missing.append(f)

    if args.fix:
        print(f"Updated AGPL-3.0-or-later headers on {fixed} file(s) (checked {len(files)} source files).")
        return 0
    if missing:
        print("Missing/invalid AGPL-3.0-or-later copyright header in:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1
    print(f"License header check PASSED ({len(files)} source files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
