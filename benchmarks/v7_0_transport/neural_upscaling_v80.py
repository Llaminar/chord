#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 DLSS-Style Neural Model Upscaling (Ozaki FP64 pre-torch env)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Enforce Ozaki FP64 emulation BEFORE importing torch!
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chord_v80.neural_upscaling.cli import main_neural_upscaling_v80  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_neural_upscaling_v80())
