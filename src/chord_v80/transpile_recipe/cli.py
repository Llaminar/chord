# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI runner for the Lean-guided Chord v8.0 transpile & zero-backprop MTP recipe."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.transpile_recipe.recipe import (
    run_live_hf_v80,
    run_self_test_v80,
    run_smoke_v80,
)

__all__ = [
    "build_arg_parser_v80",
    "main",
]


def build_arg_parser_v80() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lean-guided Chord v8.0 transpile recipe & zero-backprop Fisher-optimal MTP head."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run Lean #47-#51 parity + 4-dtype FakeCUDA self-test.")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic mini-Qwen2 Stages 0->3 smoke transpile.")
    mode.add_argument("--live-hf", action="store_true", help="Run live HuggingFace checkpoint transpile (CUDA-only).")
    parser.add_argument("--model-id", type=str, default=None, help="HuggingFace model ID (required with --live-hf).")
    parser.add_argument("--device", type=str, default="cuda", help="Target device for --live-hf (must be cuda).")
    parser.add_argument("--hub-spec", type=str, default="hubQwen2505B", help="Certified HubSpec name for Stage 0.")
    parser.add_argument("--gamma", type=int, default=4, help="MTP draft horizon gamma.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Tokens to decode in Stage 3.")
    parser.add_argument("--vocab-cap", type=int, default=4096, help="Prompt-scoped active vocabulary cap.")
    parser.add_argument("--specs-path", type=str, default=None, help="Optional path to _lean_certified_specs.json.")
    parser.add_argument("--output", type=str, default=None, help="Optional strict RFC-8259 JSON output file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        result = run_self_test_v80(specs_path=args.specs_path)
        payload = dumps_strict_rfc8259(result)
        if args.output:
            atomic_write_text(Path(args.output), payload)
        print(payload)
        return 0 if bool(result.get("passed")) else 1
    if args.smoke:
        result = run_smoke_v80(output_path=args.output, specs_path=args.specs_path)
        print(dumps_strict_rfc8259(result))
        return 0 if bool(result.get("ok")) else 1
    if not args.model_id:
        print("Error: --model-id is required with --live-hf", file=sys.stderr)
        return 2
    result = run_live_hf_v80(
        args.model_id,
        device=args.device,
        output_path=args.output,
        gamma=args.gamma,
        max_new_tokens=args.max_new_tokens,
        vocab_cap=args.vocab_cap,
        hub_spec_name=args.hub_spec,
        specs_path=args.specs_path,
    )
    print(dumps_strict_rfc8259(result))
    return 0 if bool(result.get("ok")) else 1
