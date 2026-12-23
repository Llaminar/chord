# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Black-Box Output-Only Model Recreation Stage 1 Probe."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Enforce Ozaki FP64 emulation env vars BEFORE torch / CUDA runtime initialization (Rule #666)
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chord_v80.blackbox_recreation.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
