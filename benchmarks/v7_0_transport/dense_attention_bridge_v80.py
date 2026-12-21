# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Stage 4 Minimax Positive Affine Exponential Dyadic Bridge (Lean #48)."""

from __future__ import annotations

import os

# Mandatory Ozaki FP64 emulation exported BEFORE importing torch (`AGENTS.md` Rule 5 / Astra §6.4)
os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

import argparse  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chord_v80.dense_bridge import (  # noqa: E402
    CANONICAL_BRIDGE_ARMS_V80,
    run_live_hf_dense_bridge_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.hub.json_strict import dumps_strict_rfc8259  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v8.0 Stage 4 Minimax Positive Affine Exponential Dyadic Bridge (10-Arm Ablation)"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run FP64 Lean #48 parity + 4-dtype FakeCUDA audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature synthetic 10-arm A0-A9 smoke verification")
    mode.add_argument("--live-hf", action="store_true", help="Run live CUDA 10-arm ablation on pinned HF checkpoint")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--cal-batch-size", type=int, default=1)
    p.add_argument("--num-decoys", type=int, default=8)
    p.add_argument("--arms", type=str, nargs="+", default=list(CANONICAL_BRIDGE_ARMS_V80))
    p.add_argument("--sink-len", type=int, default=4)
    p.add_argument("--local-windows", type=int, nargs="+", default=[64, 256])
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--middle-b-open", type=int, default=32)
    p.add_argument("--anchor-b-open", type=int, default=64)
    p.add_argument("--tau-wake", type=float, default=0.20)
    p.add_argument("--calib-eta", type=float, default=2.0)
    p.add_argument("--num-features-a9", type=int, default=64)
    p.add_argument("--chunk-v", type=int, default=4096)
    p.add_argument("--token-chunk", type=int, default=512)
    p.add_argument("--q-chunk", type=int, default=128)
    p.add_argument("--corpus-jsonl", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--monitor-interval-s", type=float, default=10.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.self_test:
            res = run_self_test_v80(device=args.device)
            print(dumps_strict_rfc8259(res))
            return 0 if res.get("self_test_passed") else 1
        if args.smoke:
            res = run_smoke_v80(device=args.device)
            print(dumps_strict_rfc8259(res))
            return 0 if res.get("smoke_passed") else 1
        res = run_live_hf_dense_bridge_v80(
            model_id=args.model_id,
            model_revision=args.model_revision,
            device=args.device,
            dtype_str=args.dtype,
            seq_len=args.seq_len,
            eval_batch_size=args.eval_batch_size,
            cal_batch_size=args.cal_batch_size,
            num_decoys=args.num_decoys,
            arms=tuple(args.arms),
            sink_len=args.sink_len,
            local_windows=tuple(args.local_windows),
            page_size=args.page_size,
            middle_b_open=args.middle_b_open,
            anchor_b_open=args.anchor_b_open,
            tau_wake=args.tau_wake,
            calib_eta=args.calib_eta,
            num_features_a9=args.num_features_a9,
            chunk_v=args.chunk_v,
            token_chunk=args.token_chunk,
            q_chunk=args.q_chunk,
            corpus_jsonl=args.corpus_jsonl,
            output_path=args.output,
            monitor_interval_s=args.monitor_interval_s,
        )
        gates = res["primary_report"]["acceptance_gates"]
        passed = bool(gates.get("all_gates_passed", False))
        print(
            dumps_strict_rfc8259(
                {
                    "ok": passed,
                    "offline_10_gates_passed": bool(gates.get("offline_10_gates_passed", False)),
                    "schema_version": res["schema_version"],
                    "model_id": res["model_id"],
                    "model_revision": res["model_revision"],
                    "primary_window": res["primary_window"],
                    "acceptance_gates": gates,
                    "output": str(args.output) if args.output is not None else None,
                }
            )
        )
        return 0 if passed else 2
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
