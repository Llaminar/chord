#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Validate README.md for GitHub-Flavored Markdown table integrity and zero raw LaTeX.

Catches:
  1. Unescaped '|' inside Markdown table cells (including inside inline code),
     mismatched column counts, malformed separator rows, empty cells, odd
     backtick counts, or non-table lines accidentally splitting a table.
  2. Inline or display LaTeX ($...$, $$...$$, $`...`$) and raw LaTeX macros
     (\\tan, \\theta, \\lvert, \\sum, etc.) outside fenced code blocks, which
     fall back to raw TeX when GitHub's client-side MathJax is unavailable or
     throttled on large READMEs / mobile clients.
  3. Broken local file/directory links.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LATEX_MACRO_RE = re.compile(
    r"\\(?:"
    r"tan|sin|cos|theta|Delta|Phi|alpha|beta|gamma|tau|lambda|varepsilon|"
    r"epsilon|delta|omega|mu|pi|lvert|rvert|mathcal|operatorname|mathbb|"
    r"mathbf|mathrm|texttt|text|le|ge|lt|gt|ne|in|sum|prod|sqrt|lceil|"
    r"rceil|lfloor|rfloor|otimes|cong|wedge|iff|approx|pm|subseteq|frac|ln|log|deg"
    r")\b"
)

INLINE_MATH_RE = re.compile(r"\$`[^`\n]+`\$|\$(?!\s)[^$\n]+?(?<!\s)\$")
LOCAL_LINK_RE = re.compile(r"\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")


def count_unescaped_pipes(line: str) -> int:
    """Count '|' characters not preceded by an odd number of backslashes."""
    count = 0
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "|":
            bs = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                count += 1
        i += 1
    return count


def split_table_cells(stripped_line: str) -> list[str]:
    """Split a GFM table row on unescaped '|' characters (stripping outer pipes)."""
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(stripped_line)
    while i < n:
        if stripped_line[i] == "|":
            bs = 0
            j = i - 1
            while j >= 0 and stripped_line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                cells.append("".join(cur))
                cur = []
                i += 1
                continue
        cur.append(stripped_line[i])
        i += 1
    cells.append("".join(cur))
    # Leading and trailing '|' create empty outer sentinel slots.
    if cells and cells[0] == "":
        cells = cells[1:]
    if cells and cells[-1] == "":
        cells = cells[:-1]
    return cells


def find_unescaped_pipes_in_code(line: str) -> list[str]:
    """Return snippets of unescaped '|' inside backtick code spans on a table row."""
    hits: list[str] = []
    in_code = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif ch == "|" and in_code:
            hits.append(line[max(0, i - 12) : min(n, i + 13)])
        i += 1
    return hits


def check_markdown(
    text: str,
    repo_root: Path,
    label: str = "README.md",
    base_dir: Path | None = None,
) -> list[str]:
    """Return a list of human-readable formatting errors for the given Markdown."""
    errors: list[str] = []
    lines = text.splitlines()

    in_fence = False
    fence_char = ""
    fence_len = 0

    in_table = False
    table_start = 0
    expected_pipes = 0
    table_row_index = 0

    for idx, line in enumerate(lines, 1):
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
                fence_char = ""
                fence_len = 0
            in_table = False
            continue

        if in_fence:
            continue

        stripped = line.strip()

        # 1. Check inline/display LaTeX and stray TeX macros outside fenced code.
        if "$$" in line:
            errors.append(f"{label}:{idx}: display LaTeX '$$' is disallowed in README (use plain Unicode/code)")
        else:
            math_match = INLINE_MATH_RE.search(line)
            if math_match:
                errors.append(
                    f"{label}:{idx}: inline LaTeX {math_match.group(0)!r} is disallowed in README "
                    "(use table-safe Unicode/backtick notation)"
                )
        macro_match = LATEX_MACRO_RE.search(line)
        if macro_match:
            snippet = line[max(0, macro_match.start() - 12) : min(len(line), macro_match.end() + 18)]
            errors.append(
                f"{label}:{idx}: raw LaTeX macro {macro_match.group(0)!r} near {snippet!r}"
            )

        # 2. Check GFM table structure.
        if stripped.startswith("|"):
            pipes = count_unescaped_pipes(stripped)
            if not stripped.endswith("|"):
                errors.append(f"{label}:{idx}: table row does not end with '|'")
            if line.count("`") % 2 != 0:
                errors.append(f"{label}:{idx}: unmatched backtick in table row")
            code_pipes = find_unescaped_pipes_in_code(line)
            for snip in code_pipes:
                errors.append(
                    f"{label}:{idx}: unescaped '|' inside inline code in table row near {snip!r} (escape as '\\|')"
                )
            if not in_table:
                in_table = True
                table_start = idx
                expected_pipes = pipes
                table_row_index = 0
            else:
                table_row_index += 1
                if pipes != expected_pipes:
                    errors.append(
                        f"{label}:{idx}: table column mismatch (table started at line {table_start}: "
                        f"expected {expected_pipes - 1} columns / {expected_pipes} pipes, got {pipes - 1} / {pipes})"
                    )
                cells = split_table_cells(stripped)
                if table_row_index == 1:
                    if not cells or not all(SEP_CELL_RE.match(c.strip()) for c in cells):
                        errors.append(f"{label}:{idx}: malformed GFM table separator row")
                else:
                    for col_i, cell in enumerate(cells, 1):
                        if cell.strip() == "":
                            errors.append(
                                f"{label}:{idx}: empty cell at column {col_i} (table started at line {table_start})"
                            )
        else:
            if (
                in_table
                and stripped != ""
                and idx < len(lines)
                and lines[idx].strip().startswith("|")
            ):
                errors.append(
                    f"{label}:{idx}: non-table line sandwiched inside a table (accidental line break?)"
                )
            in_table = False

        # 3. Check local file/directory links (relative to document directory or repo root).
        doc_dir = base_dir if base_dir is not None else repo_root
        for link_match in LOCAL_LINK_RE.finditer(line):
            target = link_match.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if not ((doc_dir / target).exists() or (repo_root / target).exists()):
                errors.append(f"{label}:{idx}: broken local link target {target!r}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="Markdown files to validate (default: README.md)")
    parser.add_argument("--stdin", action="store_true", help="Read Markdown content from stdin")
    parser.add_argument("--label", default="README.md", help="Filename label when using --stdin")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root used to validate relative links",
    )
    args = parser.parse_args()

    all_errors: list[str] = []
    if args.stdin:
        text = sys.stdin.read()
        label_clean = args.label.split(" (", 1)[0].strip()
        stdin_base = (args.repo_root / label_clean).parent if label_clean else args.repo_root
        all_errors.extend(check_markdown(text, args.repo_root, label=args.label, base_dir=stdin_base))
    else:
        targets = [Path(f) for f in (args.files or [args.repo_root / "README.md"])]
        for target in targets:
            resolved = target if target.is_absolute() else (args.repo_root / target)
            text = resolved.read_text(encoding="utf-8")
            all_errors.extend(check_markdown(text, args.repo_root, label=str(target), base_dir=resolved.parent))

    if all_errors:
        print(f"README Markdown check FAILED ({len(all_errors)} issue(s)):", file=sys.stderr)
        for err in all_errors[:40]:
            print(f"  - {err}", file=sys.stderr)
        if len(all_errors) > 40:
            print(f"  ... and {len(all_errors) - 40} more", file=sys.stderr)
        return 1

    print("README Markdown check PASSED (0 table/LaTeX/link issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
