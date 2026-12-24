#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Execute a Chord Google Colab `.ipynb` notebook end-to-end (dogfood runner).

Drives live GPU experiments and benchmarks directly from their repository Colab
notebooks (`--live-gpu`), or verifies archived strict RFC-8259 inspection cells
offline (`--archived-only`). Zero third-party notebook execution dependencies
required (pure Python stdlib + target runtime environment).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_LIVE_ASSIGN_RE = re.compile(r"^(\s*RUN_LIVE_GPU\s*=\s*)(?:True|False)(\s*(?:#.*)?)$", re.MULTILINE)


def _reject_non_rfc8259(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden in notebook: {token}")


def _cell_source(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(x) for x in src)
    if isinstance(src, str):
        return src
    raise ValueError(f"Unsupported notebook cell source type: {type(src).__name__}")


def _rewrite_live_toggle(code: str, *, live_gpu: bool) -> str:
    val = "True" if live_gpu else "False"
    return _RUN_LIVE_ASSIGN_RE.sub(rf"\g<1>{val}\g<2>", code)


def _run_shell_line(cmd: str, *, cwd: Path, cell_idx: int) -> None:
    stripped = cmd.strip()
    if not stripped:
        return
    print(f"[nb cell {cell_idx}] $ {stripped}", flush=True)
    proc = subprocess.run(["bash", "-lc", stripped], cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Notebook cell {cell_idx} shell command failed (rc={proc.returncode}): {stripped}")


def _handle_magic_line(magic: str, *, cwd: Path, cell_idx: int) -> Path:
    stripped = magic.strip()
    if stripped.startswith("%cd "):
        target = stripped[4:].strip()
        new_cwd = (cwd / target).resolve() if not os.path.isabs(target) else Path(target).resolve()
        if not new_cwd.is_dir():
            raise FileNotFoundError(f"Cell {cell_idx} %cd target does not exist: {new_cwd}")
        os.chdir(new_cwd)
        return new_cwd
    if stripped.startswith("%env "):
        expr = stripped[5:].strip()
        if "=" in expr:
            key, val = expr.split("=", 1)
            os.environ[key.strip()] = val.strip()
        return cwd
    # Non-fatal IPython display magics (e.g., %matplotlib inline)
    return cwd


def execute_notebook(
    notebook_path: Path,
    *,
    live_gpu: bool = False,
    workdir: Path | None = None,
    skip_shell_in_archived: bool = True,
) -> dict[str, Any]:
    """Execute all code cells in `notebook_path` sequentially in a shared namespace."""
    nb_abs = notebook_path.resolve()
    if not nb_abs.is_file():
        raise FileNotFoundError(f"Notebook not found: {nb_abs}")

    nb = json.loads(nb_abs.read_text(encoding="utf-8"), parse_constant=_reject_non_rfc8259)
    cells = nb.get("cells")
    if not isinstance(cells, list):
        raise ValueError(f"Notebook has invalid 'cells' field: {nb_abs}")

    run_dir = (workdir if workdir is not None else nb_abs.parent).resolve()
    prev_cwd = Path.cwd()
    prev_env_live = os.environ.get("CHORD_RUN_LIVE_GPU")
    os.environ["CHORD_RUN_LIVE_GPU"] = "1" if live_gpu else "0"

    t_start = time.monotonic()
    ns: dict[str, Any] = {"__name__": "__main__", "__file__": str(nb_abs)}
    code_cells_run = 0
    cell_timings: list[dict[str, Any]] = []

    try:
        os.chdir(run_dir)
        cur_cwd = run_dir
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict) or cell.get("cell_type") != "code":
                continue
            raw_code = _cell_source(cell)
            if not raw_code.strip():
                continue

            code = _rewrite_live_toggle(raw_code, live_gpu=live_gpu)
            cell_t0 = time.monotonic()
            print(f"\n=== Executing {nb_abs.name} :: cell {idx} (live_gpu={live_gpu}) ===", flush=True)

            # Flush contiguous pure-Python blocks around IPython !shell / %magic lines
            py_buf: list[str] = []

            def _flush_py(buf: list[str], c_idx: int) -> None:
                if not buf:
                    return
                block = "\n".join(buf) + "\n"
                if block.strip():
                    compiled = compile(block, f"{nb_abs.name}#cell{c_idx}", "exec")
                    exec(compiled, ns, ns)
                buf.clear()

            for line in code.splitlines():
                lstripped = line.lstrip()
                if lstripped.startswith("!") and len(line) == len(lstripped):
                    _flush_py(py_buf, idx)
                    if live_gpu or not skip_shell_in_archived:
                        _run_shell_line(lstripped[1:], cwd=cur_cwd, cell_idx=idx)
                elif lstripped.startswith("%") and len(line) == len(lstripped):
                    _flush_py(py_buf, idx)
                    cur_cwd = _handle_magic_line(lstripped, cwd=cur_cwd, cell_idx=idx)
                else:
                    py_buf.append(line)
            _flush_py(py_buf, idx)

            elapsed_s = round(time.monotonic() - cell_t0, 3)
            cell_timings.append({"cell_index": idx, "elapsed_s": elapsed_s})
            code_cells_run += 1
    finally:
        os.chdir(prev_cwd)
        if prev_env_live is None:
            os.environ.pop("CHORD_RUN_LIVE_GPU", None)
        else:
            os.environ["CHORD_RUN_LIVE_GPU"] = prev_env_live

    return {
        "passed": True,
        "notebook": str(nb_abs),
        "live_gpu": bool(live_gpu),
        "code_cells_executed": code_cells_run,
        "total_elapsed_s": round(time.monotonic() - t_start, 3),
        "cell_timings": cell_timings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dogfood-execute a Chord Colab notebook (.ipynb).")
    ap.add_argument("notebook", type=Path, help="Path to the .ipynb notebook to execute")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live-gpu", action="store_true", help="Set RUN_LIVE_GPU=True and execute full live GPU run")
    mode.add_argument(
        "--archived-only",
        action="store_true",
        help="Set RUN_LIVE_GPU=False and verify archived strict RFC-8259 inspection cells",
    )
    ap.add_argument("--workdir", type=Path, default=None, help="Working directory (defaults to notebook parent)")
    ap.add_argument(
        "--run-shell-in-archived",
        action="store_true",
        help="Also execute top-level !shell lines in --archived-only mode",
    )
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary")
    args = ap.parse_args(argv)

    try:
        res = execute_notebook(
            args.notebook,
            live_gpu=bool(args.live_gpu),
            workdir=args.workdir,
            skip_shell_in_archived=not bool(args.run_shell_in_archived),
        )
    except Exception as exc:
        print(f"Notebook execution FAILED ({args.notebook}): {exc}", file=sys.stderr)
        return 1

    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        mode_lbl = "LIVE-GPU" if res["live_gpu"] else "ARCHIVED-ONLY"
        print(
            f"\nNotebook dogfood execution PASSED [{mode_lbl}]: {args.notebook} "
            f"({res['code_cells_executed']} code cells in {res['total_elapsed_s']}s)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
