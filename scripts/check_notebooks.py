#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Validate reproducible Colab notebooks under `experiments/` and `benchmarks/notebooks/`.

Enforces the Chord Reproducible Experiments & Benchmarks contract defined in
`.agents/skills/reproducible-experiments/SKILL.md`:
  1. Valid strict RFC-8259 JSON (`allow_nan=False`, zero NaN/Infinity) & nbformat >= 4.
  2. Colab GPU accelerator metadata (`metadata.colab.gpuType` or `metadata.accelerator`).
  3. All required narrative sections across Markdown cells:
     - Open-in-Colab GitHub launch badge pointing to the notebook's exact repo path
     - Hypothesis
     - Protocol & Hardware Environment (explicitly mentioning GPU hardware)
     - Results
     - Conclusion & Discussion
  4. At least two executable Python code cells (setup/rerun + result verification),
     every code cell parsing cleanly with `ast.parse` (after stripping IPython magics/shell escapes).
  5. All local relative links to `benchmarks/`, `experiments/`, `Chord/`, `src/`, `docs/`, or
     `AGENTS.md` resolve to existing files in the repository.
  6. Zero raw secret/token leaks or oversized base64 blobs (> 2 MB/notebook).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK_DIRS: tuple[str, ...] = ("experiments", "benchmarks/notebooks")
MAX_NOTEBOOK_BYTES = 2 * 1024 * 1024

_LOCAL_LINK_RE = re.compile(r"\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
_GPU_MENTION_RE = re.compile(r"\b(NVIDIA|GPU|L4|A100|H100|T4|G4|sm_89|sm_80|CUDA)\b", re.IGNORECASE)
_SECRET_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,})"
)

_REQUIRED_HEADING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hypothesis", re.compile(r"^#{1,3}\s+(?:\d+\.\s*)?.*hypothesis", re.IGNORECASE | re.MULTILINE)),
    ("Protocol", re.compile(r"^#{1,3}\s+(?:\d+\.\s*)?.*protocol", re.IGNORECASE | re.MULTILINE)),
    ("Results", re.compile(r"^#{1,3}\s+(?:\d+\.\s*)?.*results", re.IGNORECASE | re.MULTILINE)),
    (
        "Conclusion & Discussion",
        re.compile(
            r"^#{1,3}\s+(?:\d+\.\s*)?.*(?:conclusion.*discussion|discussion.*conclusion)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)


def _reject_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden in notebook: {token}")


def _cell_source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(line) for line in src)
    if isinstance(src, str):
        return src
    raise ValueError(f"Invalid cell source type: {type(src).__name__}")


def _strip_ipython_lines(code: str) -> str:
    """Replace IPython `%magic` / `!shell` lines with `pass` so pure Python syntax parses cleanly."""
    out: list[str] = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            out.append(f"{indent}pass  # ipython")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def discover_notebooks(
    repo_root: Path = REPO_ROOT,
    dirs: tuple[str, ...] = DEFAULT_NOTEBOOK_DIRS,
) -> list[Path]:
    found: list[Path] = []
    for rel_dir in dirs:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for nb in sorted(base.rglob("*.ipynb")):
            if ".ipynb_checkpoints" in nb.parts:
                continue
            found.append(nb)
    return found


def validate_notebook(path: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    try:
        rel_posix = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_posix = path.name

    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_NOTEBOOK_BYTES:
        errors.append(f"{rel_posix}: notebook exceeds {MAX_NOTEBOOK_BYTES} bytes ({len(raw_bytes)} B)")

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"{rel_posix}: invalid UTF-8 ({exc})"]

    if _SECRET_RE.search(raw_text):
        errors.append(f"{rel_posix}: detected potential secret/API token pattern")

    try:
        nb = json.loads(raw_text, parse_constant=_reject_rfc8259_constant)
    except Exception as exc:
        return [f"{rel_posix}: invalid strict RFC-8259 JSON ({exc})"]

    if not isinstance(nb, dict):
        return [f"{rel_posix}: root JSON value must be an object"]

    nbformat = nb.get("nbformat")
    if not isinstance(nbformat, int) or nbformat < 4:
        errors.append(f"{rel_posix}: nbformat must be integer >= 4, got {nbformat!r}")

    meta = nb.get("metadata")
    if not isinstance(meta, dict):
        errors.append(f"{rel_posix}: missing top-level metadata object")
    else:
        colab_meta = meta.get("colab")
        has_gpu_meta = (isinstance(colab_meta, dict) and bool(colab_meta.get("gpuType"))) or bool(
            meta.get("accelerator")
        )
        if not has_gpu_meta:
            errors.append(f"{rel_posix}: missing metadata.colab.gpuType or metadata.accelerator")

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return errors + [f"{rel_posix}: notebook contains no cells"]

    md_chunks: list[str] = []
    code_cells = 0
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errors.append(f"{rel_posix}: cell[{idx}] is not a JSON object")
            continue
        ctype = cell.get("cell_type")
        try:
            text = _cell_source_text(cell)
        except ValueError as exc:
            errors.append(f"{rel_posix}: cell[{idx}]: {exc}")
            continue

        if ctype == "markdown":
            md_chunks.append(text)
            for link_target in _LOCAL_LINK_RE.findall(text):
                if link_target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                    continue
                resolved = (path.parent / link_target).resolve()
                if not resolved.exists():
                    errors.append(f"{rel_posix}: cell[{idx}] broken local link -> {link_target}")
        elif ctype == "code":
            code_cells += 1
            if not text.strip():
                errors.append(f"{rel_posix}: cell[{idx}] is an empty code cell")
                continue
            try:
                ast.parse(_strip_ipython_lines(text), filename=f"{rel_posix}#cell{idx}")
            except SyntaxError as exc:
                errors.append(f"{rel_posix}: cell[{idx}] Python syntax error: {exc.msg} (line {exc.lineno})")

    full_md = "\n\n".join(md_chunks)
    expected_badge_suffix = f"colab.research.google.com/github/Llaminar/chord/blob/main/{rel_posix}"
    if expected_badge_suffix not in full_md:
        errors.append(f"{rel_posix}: missing Open-in-Colab link containing '{expected_badge_suffix}'")

    for label, pat in _REQUIRED_HEADING_PATTERNS:
        if not pat.search(full_md):
            errors.append(f"{rel_posix}: missing required Markdown section heading for '{label}'")

    if not _GPU_MENTION_RE.search(full_md):
        errors.append(f"{rel_posix}: Markdown narrative must explicitly document target GPU hardware")

    if code_cells < 2:
        errors.append(f"{rel_posix}: expected >= 2 executable code cells (setup/rerun + results), found {code_cells}")

    return errors


def check_all_notebooks(
    repo_root: Path = REPO_ROOT,
    dirs: tuple[str, ...] = DEFAULT_NOTEBOOK_DIRS,
    *,
    require_non_empty: bool = True,
) -> dict[str, Any]:
    notebooks = discover_notebooks(repo_root=repo_root, dirs=dirs)
    all_errors: list[str] = []
    if require_non_empty and not notebooks:
        all_errors.append(f"No .ipynb notebooks found under {', '.join(dirs)}")
    for nb in notebooks:
        all_errors.extend(validate_notebook(nb, repo_root=repo_root))
    return {
        "passed": len(all_errors) == 0,
        "notebooks_checked": len(notebooks),
        "notebooks": [nb.relative_to(repo_root).as_posix() for nb in notebooks],
        "errors": all_errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate Chord reproducible Colab notebooks.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root directory")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary")
    ap.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Optional explicit .ipynb files to validate (defaults to experiments/ and benchmarks/notebooks/)",
    )
    args = ap.parse_args(argv)

    if args.paths:
        errs: list[str] = []
        checked: list[str] = []
        for p in args.paths:
            abs_p = p if p.is_absolute() else (args.repo_root / p)
            if not abs_p.is_file():
                errs.append(f"{p}: file not found")
                continue
            checked.append(str(p))
            errs.extend(validate_notebook(abs_p, repo_root=args.repo_root))
        res = {"passed": len(errs) == 0, "notebooks_checked": len(checked), "notebooks": checked, "errors": errs}
    else:
        res = check_all_notebooks(repo_root=args.repo_root)

    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    elif res["passed"]:
        print(f"Notebook integrity check PASSED ({res['notebooks_checked']} Colab notebooks validated).")
    else:
        for err in res["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Notebook integrity check FAILED ({len(res['errors'])} error(s)).", file=sys.stderr)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
