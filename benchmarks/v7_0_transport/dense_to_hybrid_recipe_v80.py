# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible thin facade (< 250 lines) for ``chord_v80.dense_to_hybrid`` (Iter-1 & Iter-2).

All pure library logic lives in modular ``src/chord_v80/dense_to_hybrid/`` submodules.
Standalone ``--self-test`` / ``--smoke`` runners live in ``tests/_dense_to_hybrid_selftest.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
from tests._dense_to_hybrid_selftest import (  # noqa: E402, F401
    _require_v80,
    _run_hardened_fake_cuda_purity_audit_v80,
    run_self_test_v80,
    run_synthetic_smoke_v80,
)

import chord_v80.dense_to_hybrid as _d2h_pkg  # noqa: E402
from chord_v80.dense_to_hybrid import (  # noqa: E402
    _VALID_DEPLOYMENT_REGIMES,
    DeploymentRegimeV80,
    _run_hf_dense_to_hybrid_pipeline_v80,
    _validate_int_strict,
    _validate_seed_strict,
    assert_strict_rfc8259_json_v80,
    run_iter2_dense_to_hybrid_pipeline_v80,
)
from chord_v80.hub.hf_unwrap import select_runtime_dtype_v80  # noqa: E402

globals().update({k: getattr(_d2h_pkg, k) for k in _d2h_pkg.__all__})

__all__ = [
    *_d2h_pkg.__all__,
    "_require_v80",
    "_run_hardened_fake_cuda_purity_audit_v80",
    "main",
    "run_live_hf_dense_to_hybrid_v80",
    "run_live_hf_iter2_dense_to_hybrid_v80",
    "run_self_test_v80",
    "run_synthetic_smoke_v80",
]


def _load_live_hf_cuda_model_v80(model_name: str) -> tuple[Any, Any, torch.device, torch.dtype, str, str]:
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a nonempty string")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Live HF Dense-to-Hybrid recipe requires CUDA GPU (strict #666 hard rule — refusing CPU model eval!)"
        )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    run_dtype = select_runtime_dtype_v80(dev, requested="auto", compute_capability=(cc_major, cc_minor))
    gpu_name = torch.cuda.get_device_name(0)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_name, dtype=run_dtype, trust_remote_code=False, attn_implementation="sdpa"
        )
        .to(device=dev)
        .eval()
    )
    return model, tokenizer, dev, run_dtype, gpu_name, f"{cc_major}.{cc_minor}"


@torch.no_grad()
def run_live_hf_dense_to_hybrid_v80(
    *,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    deployment_regime: DeploymentRegimeV80 = "static_frontier",
    n_retained_groups: int = 12,
    seqlen_diag: int = 512,
    target_cache_seqlen: int = 8192,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Live CUDA GPU Iter-1 Dense-to-Hybrid 3-Probe + Equal-Byte Split Shootout (fails closed without CUDA)."""
    if deployment_regime not in _VALID_DEPLOYMENT_REGIMES:
        raise ValueError(f"deployment_regime must be in {_VALID_DEPLOYMENT_REGIMES}, got {deployment_regime!r}")
    n_ret_i = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0)
    seq_diag_i = _validate_int_strict(seqlen_diag, "seqlen_diag", min_val=64)
    tgt_seq_i = _validate_int_strict(target_cache_seqlen, "target_cache_seqlen", min_val=64)
    seed_i = _validate_seed_strict(seed, "seed")
    model, tokenizer, dev, run_dtype, gpu_name, cc_str = _load_live_hf_cuda_model_v80(model_name)
    return _run_hf_dense_to_hybrid_pipeline_v80(
        model,
        tokenizer,
        model_name=model_name,
        dev=dev,
        run_dtype=run_dtype,
        gpu_name=gpu_name,
        cc_str=cc_str,
        deployment_regime=deployment_regime,
        n_retained_groups=n_ret_i,
        seqlen_diag=seq_diag_i,
        target_cache_seqlen=tgt_seq_i,
        seed=seed_i,
        synthetic_verification_only=False,
    )


@torch.no_grad()
def run_live_hf_iter2_dense_to_hybrid_v80(
    *,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    seqlen_cal: int = 256,
    seqlen_eval: int = 512,
    target_cache_seqlen: int = 8192,
    write_rank: int = 3,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Live CUDA GPU Iteration-2 5-Track O(1) Shootout (diverse cal + cumulant + het DP + 2-stage ridge)."""
    seq_cal_i = _validate_int_strict(seqlen_cal, "seqlen_cal", min_val=32)
    seq_eval_i = _validate_int_strict(seqlen_eval, "seqlen_eval", min_val=64)
    tgt_seq_i = _validate_int_strict(target_cache_seqlen, "target_cache_seqlen", min_val=64)
    p_rank = _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    seed_i = _validate_seed_strict(seed, "seed")
    model, tokenizer, dev, run_dtype, gpu_name, cc_str = _load_live_hf_cuda_model_v80(model_name)
    return run_iter2_dense_to_hybrid_pipeline_v80(
        model,
        tokenizer,
        model_name=model_name,
        dev=dev,
        run_dtype=run_dtype,
        gpu_name=gpu_name,
        cc_str=cc_str,
        seqlen_cal=seq_cal_i,
        seqlen_eval=seq_eval_i,
        target_cache_seqlen=tgt_seq_i,
        write_rank=p_rank,
        seed=seed_i,
        synthetic_verification_only=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Dense-to-Hybrid Root-Cause Diagnostic & Optimal Transpile Recipe"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run full synthetic self-test + 4-dtype FakeCUDA audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature offline Qwen2 3-probe + split smoke test")
    mode.add_argument("--live-hf", action="store_true", help="Run live GPU diagnostic + split shootout (requires CUDA)")
    parser.add_argument("--iter2", action="store_true", help="Run Iteration-2 5-track O(1) pipeline with --live-hf")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--regime", type=str, default="static_frontier", choices=_VALID_DEPLOYMENT_REGIMES)
    parser.add_argument("--n-retained-groups", type=int, default=12)
    parser.add_argument("--seqlen-cal", type=int, default=256)
    parser.add_argument("--seqlen-diag", type=int, default=512)
    parser.add_argument("--target-cache-seqlen", type=int, default=8192)
    parser.add_argument("--write-rank", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test_v80()
    elif args.smoke:
        res = run_synthetic_smoke_v80()
    elif args.iter2:
        res = run_live_hf_iter2_dense_to_hybrid_v80(
            model_name=args.model,
            seqlen_cal=args.seqlen_cal,
            seqlen_eval=args.seqlen_diag,
            target_cache_seqlen=args.target_cache_seqlen,
            write_rank=args.write_rank,
            seed=args.seed,
        )
    else:
        res = run_live_hf_dense_to_hybrid_v80(
            model_name=args.model,
            deployment_regime=args.regime,
            n_retained_groups=args.n_retained_groups,
            seqlen_diag=args.seqlen_diag,
            target_cache_seqlen=args.target_cache_seqlen,
            seed=args.seed,
        )

    out_s = assert_strict_rfc8259_json_v80(res)
    if args.output_json:
        Path(args.output_json).write_text(out_s + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
