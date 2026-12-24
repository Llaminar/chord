#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Qwen4 Option C Fast Triton-W8 + CUDAGraph Decode Engine."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


def _main() -> int:
    from chord_v80.qwen4_moe_transpile.fast_decode_bench import main_qwen4_fast_decode_v80

    return main_qwen4_fast_decode_v80()


if __name__ == "__main__":
    raise SystemExit(_main())
