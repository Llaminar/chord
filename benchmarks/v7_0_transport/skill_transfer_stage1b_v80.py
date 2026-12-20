#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Stage 1B two-regime cross-architecture skill discovery."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# AGENTS.md Rule 5: Set Ozaki FP64 Tensor-Core emulation BEFORE importing torch!
os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chord_v80.skill_discovery.stage1b import *  # noqa: E402, F403
from chord_v80.skill_discovery.stage1b import main_stage1b_v80  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_stage1b_v80())
