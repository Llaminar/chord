# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Resumable Stage 1–3 Reasoning-Trace Observatory Runner (#2115)."""

from __future__ import annotations

import os

# Mandatory Ozaki FP64 emulation enforced BEFORE importing torch (`AGENTS.md` Rule 5)
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chord_v80.reasoning_anatomy_resume.cli import (  # noqa: E402
    run_resumable_observatory_cli_v80,
)


def main(argv: Sequence[str] | None = None) -> int:
    return run_resumable_observatory_cli_v80(argv)


if __name__ == "__main__":
    raise SystemExit(main())
