# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, Smoke & Live HF Adaptive Compute Observatory Runner (closes F11 & F12)."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from chord_v80.adaptive_compute.observatory import (
    DEFAULT_ALLOC_AVG_BUDGETS_V80,
    DEFAULT_M_OUT_SWEEP_V80,
    run_adaptive_compute_observatory_v80,
)
from chord_v80.adaptive_compute.rate_distortion import DEFAULT_RD_BUDGETS_V80
from chord_v80.adaptive_compute.self_test import (
    ADAPTIVE_COMPUTE_SCHEMA_V80,
    run_fakecuda_4dtype_adaptive_audit_v80,
    run_self_test_v80,
)
from chord_v80.attention_anatomy.corpus import (
    MiniDenseGqaModelV80,
    _resolve_preload_immutable_revision_v80,
    _resolve_strict_immutable_revision_v80,
    build_multidecoy_sweep_batches_v80,
    load_real_4domain_corpus_v80,
    verify_global_16gram_disjointness_v80,
)
from chord_v80.dense_bridge.cli import (
    _build_hf_doc_disjoint_jsonl_v80,
    _filter_hf_eval_16gram_clean_v80,
    _split_jsonl_cal_eval_docs_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

__all__ = [
    "ADAPTIVE_COMPUTE_SCHEMA_V80",
    "main",
    "run_fakecuda_4dtype_adaptive_audit_v80",
    "run_live_hf_adaptive_compute_v80",
    "run_self_test_v80",
    "run_smoke_v80",
]


def _persist_stop_and_fix_abort_v80(
    output_path: Path | None,
    *,
    model_id: str,
    model_revision: str,
    mon: Any,
) -> None:
    """Atomically write byte-identical ``aborted_stop_and_fix`` JSON to BOTH output & partial paths (F12)."""
    if output_path is None:
        return
    abort_payload = {
        "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
        "synthetic_verification_only": False,
        "status": "aborted_stop_and_fix",
        "model_id": model_id,
        "model_revision": model_revision,
        "gpu_telemetry": {
            "samples": list(mon.samples),
            "stop_and_fix_triggered": True,
            "stop_and_fix_alerts": list(mon.stop_and_fix_alerts),
        },
    }
    raw_ab = dumps_strict_rfc8259(abort_payload)
    atomic_write_text(Path(f"{output_path}.partial.json"), raw_ab)
    atomic_write_text(Path(output_path), raw_ab)


@torch.no_grad()
def run_smoke_v80(output_path: Path | None = None, device: str = "cpu") -> dict[str, Any]:
    """End-to-end synthetic mini-model verification exercising all 4 Stage 1 observatory stages."""
    dev = torch.device(device)
    torch.manual_seed(20260849)
    model = MiniDenseGqaModelV80(
        vocab_size=64, d_model=32, n_layers=2, num_heads=4, num_kv_heads=2
    ).to(dev)
    model.eval()
    t_len = 52
    cal_batches = {
        "prose": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
        "code": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
    }
    eval_batches = {
        "prose": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
        "code": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
        "math": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
        "multi_decoy_retrieval": torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64),
    }
    two_hop = torch.randint(0, 64, (1, t_len), device=dev, dtype=torch.int64)
    ret_meta = {"needle_start_pos": 6, "needle_pos": 7, "needle_span": [6, 8]}
    th_meta = {"needle_start_pos": 8, "needle_pos": 9, "hop2_start_pos": 14, "hop2_pos": 15}

    partials_written: list[str] = []

    def _on_partial(stage_name: str, part_data: dict[str, Any]) -> None:
        partials_written.append(stage_name)
        if output_path is not None:
            part_payload = {
                "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
                "synthetic_verification_only": True,
                "partial_checkpoint": True,
                "completed_stage": stage_name,
                **part_data,
            }
            atomic_write_text(Path(f"{output_path}.partial.json"), dumps_strict_rfc8259(part_payload))

    obs = run_adaptive_compute_observatory_v80(
        model, eval_batches, cal_batches=cal_batches, retrieval_meta=ret_meta,
        two_hop_batch=two_hop, two_hop_meta=th_meta,
        budgets=(1, 2, 4), alloc_avg_budgets=(1, 2), m_out_sweep=(0, 2), m_out_p2=2,
        sink_len=4, local_window=16, page_size=8, sample_q=8, q_chunk=16, chunk_v=32, token_chunk=16,
        partial_cb=_on_partial,
    )
    payload: dict[str, Any] = {
        "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
        "synthetic_verification_only": True,
        "partials_written": partials_written,
        "observatory": obs,
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload


@torch.no_grad()
def run_live_hf_adaptive_compute_v80(
    *,
    model_id: str,
    model_revision: str | None = None,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    seq_len: int = 4096,
    eval_batch_size: int = 1,
    cal_batch_size: int = 1,
    num_decoys: int = 8,
    budgets: Sequence[int] = DEFAULT_RD_BUDGETS_V80,
    alloc_avg_budgets: Sequence[int] = DEFAULT_ALLOC_AVG_BUDGETS_V80,
    m_out_sweep: Sequence[int] = DEFAULT_M_OUT_SWEEP_V80,
    m_out_p2: int = 8,
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    sample_q: int = 64,
    q_chunk: int = 128,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    corpus_jsonl: Path | None = None,
    output_path: Path | None = None,
    monitor_interval_s: float = 10.0,
    auto_model_cls: Any | None = None,
    auto_tokenizer_cls: Any | None = None,
) -> dict[str, Any]:
    """CUDA-only fail-closed live HF Stage 1 adaptive-compute observatory runner."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            f"Live HF adaptive compute observatory requires physical CUDA GPU (AGENTS.md Rule 1); got device={device!r}"
        )
    if int(cal_batch_size) <= 0:
        raise ValueError(f"cal_batch_size must be >= 1 (F11 fail-closed calibration); got {cal_batch_size}")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {tuple(dtype_map.keys())}")
    dt = dtype_map[dtype_str]
    dev = torch.device(device)
    preload_rev, preload_arg = _resolve_preload_immutable_revision_v80(model_id, model_revision)

    if auto_model_cls is None or auto_tokenizer_cls is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        auto_model_cls = auto_model_cls or AutoModelForCausalLM
        auto_tokenizer_cls = auto_tokenizer_cls or AutoTokenizer

    tok = auto_tokenizer_cls.from_pretrained(model_id, revision=preload_arg)
    model = auto_model_cls.from_pretrained(
        model_id, revision=preload_arg, dtype=dt, attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    resolved_rev = _resolve_strict_immutable_revision_v80(model_id, model, preload_rev)

    eval_bs = max(1, int(eval_batch_size))
    cal_bs = int(cal_batch_size)
    cal_jsonl, eval_jsonl, two_hop_docs = (
        _split_jsonl_cal_eval_docs_v80(corpus_jsonl)
        if corpus_jsonl is not None
        else _build_hf_doc_disjoint_jsonl_v80()
    )
    cal_raw, _, _ = load_real_4domain_corpus_v80(
        tok, seq_len=int(seq_len), batch_size=cal_bs, num_decoys=int(num_decoys),
        device=dev, corpus_jsonl=cal_jsonl,
    )
    cal_batches = {dom: t for dom, t in cal_raw.items() if dom != "multi_decoy_retrieval"}
    if not cal_batches:
        raise ValueError("Held-out calibration corpus produced zero calibration batches (F11)")
    if corpus_jsonl is None:
        eval_jsonl = _filter_hf_eval_16gram_clean_v80(
            tok, cal_batches, eval_jsonl, seq_len=int(seq_len), batch_size=eval_bs
        )
    eval_batches, ret_meta, _ = load_real_4domain_corpus_v80(
        tok, seq_len=int(seq_len), batch_size=eval_bs, num_decoys=int(num_decoys),
        decoy_sweep_counts=(int(num_decoys),), device=dev, corpus_jsonl=eval_jsonl,
    )

    th_dev = eval_batches["multi_decoy_retrieval"].device
    two_hop_raw, two_hop_meta = build_multidecoy_sweep_batches_v80(
        tok, two_hop_docs, seq_len=int(seq_len), decoy_counts=(), batch_size=eval_bs, device=th_dev
    )["two_hop_associative"]
    two_hop_batch = two_hop_raw[:eval_bs]

    disj_map: dict[str, torch.Tensor] = {f"eval_{d}": t for d, t in eval_batches.items()}
    for dom, t in cal_batches.items():
        disj_map[f"cal_{dom}"] = t
    disj_map["eval_two_hop_associative"] = two_hop_batch
    disj = verify_global_16gram_disjointness_v80(disj_map)
    if not disj["disjoint_ok"]:
        raise RuntimeError(f"Corpus 16-gram overlap detected: {disj}")

    st_res = run_self_test_v80(device="cpu")
    if not bool(st_res["self_test_passed"]):
        raise RuntimeError(f"Pre-flight Lean #49 self-test failed (F11 fail-closed): {st_res['checks']}")

    t_start = time.perf_counter()
    mon_ctx: Any = (
        GPUMonitorThreadV80(
            interval_s=float(monitor_interval_s), low_gpu_util_threshold_pct=20.0, strict_stop_and_fix=True
        )
        if dev.type == "cuda"
        else nullcontext(None)
    )

    def _on_partial(stage_name: str, part_data: dict[str, Any]) -> None:
        if output_path is not None:
            part_payload = {
                "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
                "synthetic_verification_only": False,
                "partial_checkpoint": True,
                "completed_stage": stage_name,
                "model_id": model_id,
                "model_revision": resolved_rev,
                **part_data,
            }
            atomic_write_text(Path(f"{output_path}.partial.json"), dumps_strict_rfc8259(part_payload))

    mon_ref: Any = None
    abort_written = False
    try:
        with mon_ctx as mon:
            mon_ref = mon
            obs = run_adaptive_compute_observatory_v80(
                model, eval_batches, cal_batches=cal_batches,
                retrieval_meta=ret_meta, two_hop_batch=two_hop_batch, two_hop_meta=two_hop_meta,
                budgets=budgets, alloc_avg_budgets=alloc_avg_budgets, m_out_sweep=m_out_sweep,
                m_out_p2=m_out_p2, sink_len=sink_len, local_window=local_window, page_size=page_size,
                sample_q=sample_q, q_chunk=q_chunk, chunk_v=chunk_v, token_chunk=token_chunk,
                monitor=mon, partial_cb=_on_partial,
            )
    finally:
        # Persist abort payload on ANY exit path (normal, ValueError, RuntimeError, or __exit__ exception; F12!)
        if mon_ref is not None and bool(mon_ref.stop_and_fix_triggered):
            _persist_stop_and_fix_abort_v80(output_path, model_id=model_id, model_revision=resolved_rev, mon=mon_ref)
            abort_written = True
    if abort_written:
        raise RuntimeError(
            f"Rule 3 GPU monitor triggered stop-and-fix: {list(mon_ref.stop_and_fix_alerts)}"
        )

    gpu_telemetry: dict[str, Any] = (
        {
            "samples": list(mon_ref.samples),
            "step_timings": list(mon_ref.step_timings),
            "stop_and_fix_triggered": bool(mon_ref.stop_and_fix_triggered),
            "stop_and_fix_alerts": list(mon_ref.stop_and_fix_alerts),
        }
        if mon_ref is not None
        else {}
    )

    pkg_dir = Path(__file__).resolve().parent
    facade_path = pkg_dir.parents[2] / "benchmarks" / "v7_0_transport" / "adaptive_compute_observatory_v80.py"
    src_paths = sorted(pkg_dir.glob("*.py")) + ([facade_path] if facade_path.is_file() else [])
    prov = build_run_provenance_v80(
        source_paths=src_paths, model_id=model_id, model_revision=resolved_rev,
        dataset_splits=disj["split_hashes"],
        extra={
            "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
            "seq_len": int(seq_len),
            "local_window": int(local_window),
            "page_size": int(page_size),
            "m_out_p2": int(m_out_p2),
            "budgets": [int(b) for b in budgets],
            "alloc_avg_budgets": [int(b) for b in alloc_avg_budgets],
        },
    )
    payload: dict[str, Any] = {
        "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
        "synthetic_verification_only": False,
        "model_id": model_id,
        "model_revision": resolved_rev,
        "dtype": dtype_str,
        "seq_len": int(seq_len),
        "corpus_disjointness": disj,
        "self_test_passed": bool(st_res["self_test_passed"]),
        "observatory": obs,
        "gpu_telemetry": gpu_telemetry,
        "total_elapsed_s": time.perf_counter() - t_start,
        "run_provenance": prov,
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v8.0 Stage 1 Adaptive Compute & Rate-Distortion Observatory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run Lean #49 parity + 4-dtype FakeCUDA audit")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic mini-model end-to-end smoke test")
    mode.add_argument("--live-hf", action="store_true", help="Run live HF model on physical CUDA GPU")
    p.add_argument("--device", type=str, default="cuda", help="Target device (live-hf requires cuda)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--cal-batch-size", type=int, default=1)
    p.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_RD_BUDGETS_V80))
    p.add_argument("--alloc-budgets", type=int, nargs="+", default=list(DEFAULT_ALLOC_AVG_BUDGETS_V80))
    p.add_argument("--m-out-sweep", type=int, nargs="+", default=list(DEFAULT_M_OUT_SWEEP_V80))
    p.add_argument("--m-out-p2", type=int, default=8)
    p.add_argument("--sink-len", type=int, default=4)
    p.add_argument("--local-window", type=int, default=64)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--sample-q", type=int, default=64)
    p.add_argument("--q-chunk", type=int, default=128)
    p.add_argument("--corpus-jsonl", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for adaptive compute observatory."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        res = run_self_test_v80(device="cpu")
        print(dumps_strict_rfc8259(res))
        return 0 if bool(res["self_test_passed"]) else 1
    if args.smoke:
        res = run_smoke_v80(output_path=args.output, device="cpu")
        print(dumps_strict_rfc8259({"schema_version": res["schema_version"], "partials": res["partials_written"]}))
        return 0
    try:
        res = run_live_hf_adaptive_compute_v80(
            model_id=args.model_id, model_revision=args.model_revision, device=args.device,
            dtype_str=args.dtype, seq_len=args.seq_len, eval_batch_size=args.eval_batch_size,
            cal_batch_size=args.cal_batch_size, budgets=args.budgets,
            alloc_avg_budgets=args.alloc_budgets, m_out_sweep=args.m_out_sweep, m_out_p2=args.m_out_p2,
            sink_len=args.sink_len, local_window=args.local_window, page_size=args.page_size,
            sample_q=args.sample_q, q_chunk=args.q_chunk, corpus_jsonl=args.corpus_jsonl,
            output_path=args.output,
        )
        print(dumps_strict_rfc8259({"schema_version": res["schema_version"], "model_id": res["model_id"]}))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
