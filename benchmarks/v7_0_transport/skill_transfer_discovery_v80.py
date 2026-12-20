#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Stage 1 Cross-Architecture Skill-Transfer Discovery.

Sets mandatory Ada/L4 cuBLAS Ozaki FP64 Tensor-Core emulation environment variables
unconditionally BEFORE importing PyTorch (AGENTS.md Section 1 Rule 5 / #1361).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Mandatory pre-import cuBLAS Ozaki FP64 Tensor-Core emulation (#1361).
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chord_v80.skill_discovery.cli import main_v80  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_v80())
