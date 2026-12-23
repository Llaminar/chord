# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B L4-Resident Chord MoE + N-Gram."""

from __future__ import annotations

import os
import sys

if "torch" not in sys.modules:
    os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

from chord_v80.qwen25_7b_moe_transpile.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
