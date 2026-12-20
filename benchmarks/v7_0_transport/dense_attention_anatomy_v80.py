# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Empirical Dense Softmax Attention Anatomy Observatory (`#1396`)."""

from __future__ import annotations

import os

# AGENTS.md Rule 5 (#1361/#1372 B14): enforce cuBLAS Ozaki FP64 Tensor-Core emulation BEFORE importing torch!
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from chord_v80.attention_anatomy.cli import (  # noqa: E402
    run_live_hf_attention_anatomy_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.hub.json_strict import dumps_strict_rfc8259  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v8.0 Empirical Dense Softmax Attention Anatomy Observatory")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Run synthetic conservation & parity self-test.")
    grp.add_argument("--smoke", action="store_true", help="Run synthetic end-to-end 3-stage observatory smoke test.")
    grp.add_argument("--live-hf", action="store_true", help="Run live GPU HF observatory on Qwen2.5 (CPU fail-closed).")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B", help="HF model ID for --live-hf.")
    p.add_argument("--model-revision", type=str, default=None, help="Optional HF model revision / commit SHA.")
    p.add_argument("--device", type=str, default="cuda", help="Execution device (--live-hf enforces cuda).")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--seq-len", type=int, default=1024, help="Sequence length per domain for Stage 1 & 2.")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size per microbatch (`B=1` safe for 7B!).")
    p.add_argument("--num-microbatches", type=int, default=1, help="Sequential disjoint microbatches per domain.")
    p.add_argument("--num-decoys", type=int, default=32, help="Number of template-matched decoys in retrieval probe.")
    p.add_argument("--decoy-sweep-counts", type=str, default="0,4,8,16,32", help="Comma-separated Sweep 4a counts.")
    p.add_argument("--min-tokens-per-domain", type=int, default=None, help="Optional aggregate tokens/domain floor.")
    p.add_argument("--stage3-max-seq-len", type=int, default=None, help="Optional Stage 3 seq len cap (None=full).")
    p.add_argument("--corpus-jsonl", type=str, default=None, help="Optional local 4-domain JSONL corpus path.")
    p.add_argument("--monitor-interval-s", type=float, default=30.0, help="Rule 3 GPU monitor polling interval.")
    p.add_argument("--output", type=str, default=None, help="Optional strict RFC-8259 JSON output path.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.self_test:
            res = run_self_test_v80(device="cpu" if args.device == "cpu" else args.device)
            ok = bool(res.get("self_test_passed", False))
        elif args.smoke:
            res = run_smoke_v80(device="cpu" if args.device == "cpu" else args.device)
            ok = bool(res.get("smoke_passed", False))
        else:
            sweep_counts = (
                tuple(int(x.strip()) for x in args.decoy_sweep_counts.split(",") if x.strip())
                if args.decoy_sweep_counts
                else None
            )
            res = run_live_hf_attention_anatomy_v80(
                model_id=args.model_id,
                model_revision=args.model_revision,
                device=args.device,
                dtype_str=args.dtype,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                num_microbatches=args.num_microbatches,
                num_decoys=args.num_decoys,
                decoy_sweep_counts=sweep_counts,
                min_tokens_per_domain=args.min_tokens_per_domain,
                stage3_max_seq_len=args.stage3_max_seq_len,
                corpus_jsonl=args.corpus_jsonl,
                output_path=args.output,
                monitor_interval_s=args.monitor_interval_s,
            )
            ok = True
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    text = dumps_strict_rfc8259(res)
    if args.output and not args.live_hf:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text if len(text) <= 4096 else dumps_strict_rfc8259({
        "schema_version": res.get("schema_version"),
        "synthetic_verification_only": res.get("synthetic_verification_only"),
        "ok": ok,
        "domains": res.get("domains"),
        "output": args.output,
    }))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
