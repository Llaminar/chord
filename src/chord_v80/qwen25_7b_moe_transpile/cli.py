# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Command-line interface for Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B Chord MoE + N-Gram transpiler."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import torch

from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    DEFAULT_QWEN25_7B_MODEL_ID_V80,
    DEFAULT_QWEN25_7B_REV_V80,
)
from chord_v80.qwen25_7b_moe_transpile.eval_and_runner import (
    run_live_hf_step1_v80,
    run_step1_smoke_v80,
)
from chord_v80.qwen25_7b_moe_transpile.self_test import run_step1_self_test_v80

__all__ = [
    "build_step1_arg_parser_v80",
    "main",
]


def build_step1_arg_parser_v80() -> argparse.ArgumentParser:
    """Build strict CLI parser supporting ``--self-test``, ``--smoke``, and ``--live-hf``."""
    p = argparse.ArgumentParser(
        prog="qwen25_7b_moe_transpile_v80",
        description="Step 1: Qwen2.5-7B-Instruct Dense -> ~5.9B L4-Resident Chord MoE + Lossless N-Gram Transpiler.",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run deterministic self-test & 4-dtype FakeCUDA audit.")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic MiniQwen2 end-to-end Step 1 smoke test.")
    mode.add_argument("--live-hf", action="store_true", help="Run live HuggingFace GPU-first Step 1 transpilation.")

    p.add_argument("--model-id", default=DEFAULT_QWEN25_7B_MODEL_ID_V80, help="HuggingFace model ID for --live-hf.")
    p.add_argument("--revision", default=DEFAULT_QWEN25_7B_REV_V80, help="Pinned HuggingFace revision SHA.")
    p.add_argument("--device", default="cpu", help="Target device (must be cuda for --live-hf; CPU fails closed RC=1).")
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("float32", "bfloat16", "float16", "float64"),
        help="Execution dtype.",
    )
    p.add_argument("--seq-len", type=int, default=128, help="Calibration/eval sequence length for --live-hf.")
    p.add_argument("--max-new-tokens", type=int, default=16, help="Greedy & MTP self-spec tokens to verify.")
    p.add_argument("--max-cached-tokens", type=int, default=256, help="Max cached calibration tokens per layer.")
    p.add_argument("--beam-width", type=int, default=4, help="Dyadic bridge beam width (default 4; Triton 2K..128K).")
    p.add_argument("--w-keep", type=int, default=12_800, help="Retained SwiGLU channels per layer (12800 -> ~5.92B).")
    p.add_argument("--k-active", type=int, default=6, help="Active routed experts per token (6/16 -> 6400 width).")
    p.add_argument(
        "--use-dp-heterogeneous-k",
        action="store_true",
        default=None,
        help="Enable DP heterogeneous per-layer k_active (default True for --live-hf, False for --smoke).",
    )
    p.add_argument("--no-dp-heterogeneous-k", action="store_true", help="Disable DP heterogeneous per-layer k_active.")
    p.add_argument(
        "--o6-heal-steps",
        type=int,
        default=60,
        help="O6 selective KL healing steps on --live-hf (0 disables; fail-closed rollback on KL regression).",
    )
    p.add_argument("--o6-heal-lr", type=float, default=3.0e-4, help="Peak learning rate for O6 selective healing.")
    p.add_argument(
        "--hadamard-verify-tol",
        type=float,
        default=None,
        help="Optional Value-Hadamard readout tolerance (default 0.05 for live BF16, sealed defaults otherwise).",
    )
    p.add_argument("--out-json", default=None, help="Optional path to write strict RFC-8259 JSON report.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on fail-closed errors (including ``--live-hf --device cpu``)."""
    parser = build_step1_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.self_test:
            res = run_step1_self_test_v80()
            print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.smoke:
            dt_map = {
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float64": torch.float64,
            }
            use_dp_sm = bool(args.use_dp_heterogeneous_k) and not bool(args.no_dp_heterogeneous_k)
            res = run_step1_smoke_v80(
                device=str(args.device),
                dtype=dt_map[str(args.dtype)],
                out_json=args.out_json,
                use_dp_heterogeneous_k=use_dp_sm,
            )
            print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            return 0
        use_dp_live = False if bool(args.no_dp_heterogeneous_k) else True
        res = run_live_hf_step1_v80(
            model_id=str(args.model_id),
            revision=str(args.revision),
            device=str(args.device),
            dtype_str=str(args.dtype),
            seq_len=int(args.seq_len),
            max_new_tokens=int(args.max_new_tokens),
            max_cached_tokens=int(args.max_cached_tokens),
            beam_width=int(args.beam_width),
            w_keep=int(args.w_keep),
            k_active=int(args.k_active),
            use_dp_heterogeneous_k=use_dp_live,
            o6_heal_steps=int(args.o6_heal_steps),
            o6_heal_lr=float(args.o6_heal_lr),
            hadamard_verify_tol=args.hadamard_verify_tol,
            out_json=args.out_json,
        )
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
