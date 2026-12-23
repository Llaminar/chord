# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, Smoke & Live HF runner for the Unified Stage 1 SwiGLU Observatory."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.attention_anatomy.corpus import (
    _resolve_preload_immutable_revision_v80,
    _resolve_strict_immutable_revision_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80
from chord_v80.swiglu_subcircuit.corpus_and_controls import (
    CAPABILITY_TIERS_V80,
    MiniSwiGLUGqaModelV80,
    StratifiedItemV80,
    build_locked_3way_tier_splits_v80,
    build_paired_world_controls_v80,
)
from chord_v80.swiglu_subcircuit.observatory import OBSERVATORY_MODES_V80, run_swiglu_subcircuit_observatory_v80
from chord_v80.swiglu_subcircuit.self_test import SWIGLU_SUBCIRCUIT_SCHEMA_V80, run_self_test_v80

__all__ = [
    "QWEN25_7B_INSTRUCT_MODEL_ID",
    "QWEN25_7B_INSTRUCT_REV",
    "load_locked_corpus_manifest_v80",
    "main",
    "run_live_hf_swiglu_subcircuit_v80",
    "run_smoke_v80",
]

QWEN25_7B_INSTRUCT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
QWEN25_7B_INSTRUCT_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_PAIRED_WORLD_ARMS_V80: tuple[str, ...] = ("closed_book", "relevant_fact", "unrelated_fact", "nonce_extract")


def _provenance_source_paths_v80() -> tuple[Path, ...]:
    pkg_dir = Path(__file__).resolve().parent
    v80_root = pkg_dir.parent
    repo_root = pkg_dir.parents[2]
    candidates = (
        pkg_dir,
        repo_root / "benchmarks" / "v7_0_transport" / "swiglu_subcircuit_observatory_v80.py",
        v80_root / "numerics" / "jacobi.py",
        v80_root / "numerics" / "cholesky_woodbury.py",
        v80_root / "numerics" / "bellman_dp.py",
        v80_root / "numerics" / "purity_spy.py",
        v80_root / "attention_anatomy" / "corpus.py",
        v80_root / "reasoning_anatomy" / "live_loader.py",
    )
    return tuple(p for p in candidates if p.exists())


def _rows_to_int64_v80(rows: Sequence[Sequence[int]], device: torch.device) -> Tensor:
    """Construct ``[B, S]`` ``int64`` tensor on ``device`` with ZERO ``aten.lift_fresh``."""
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows > 0 else 0
    probe = torch.empty((0,), device=device, dtype=torch.int64)
    if n_rows == 0 or n_cols == 0:
        return torch.empty((n_rows, n_cols), device=device, dtype=torch.int64)
    if is_fake(probe):
        return torch.full((n_rows, n_cols), int(rows[0][0]), device=device, dtype=torch.int64)
    buf = array.array("q", (int(v) for row in rows for v in row))
    return torch.frombuffer(buf, dtype=torch.int64).reshape(n_rows, n_cols).clone().to(device=device)


def _lengths_to_mask_v80(lengths: Sequence[int], seq_len: int, device: torch.device) -> Tensor:
    """Build ``[B, seq_len]`` scored mask purely on ``device`` with ZERO ``aten.lift_fresh``."""
    if not lengths:
        return torch.empty((0, seq_len), device=device, dtype=torch.bool)
    len_t = torch.cat([torch.full((1,), int(n), device=device, dtype=torch.int64) for n in lengths], dim=0)
    pos = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
    return pos < len_t.unsqueeze(1)


def _persist_stop_and_fix_abort_v80(
    output_path: Path | None,
    *,
    model_id: str,
    model_revision: str,
    mon: Any,
) -> None:
    """Atomically persist ``aborted_stop_and_fix`` JSON on Rule 3 GPU utilization alerts."""
    if output_path is None:
        return
    payload = {
        "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
        "synthetic_verification_only": False,
        "status": "aborted_stop_and_fix",
        "model_id": model_id,
        "model_revision": model_revision,
        "gpu_telemetry": {
            "samples": list(mon.samples),
            "step_timings": list(getattr(mon, "step_timings", ())),
            "stop_and_fix_triggered": True,
            "stop_and_fix_alerts": list(mon.stop_and_fix_alerts),
        },
    }
    raw = dumps_strict_rfc8259(payload)
    atomic_write_text(Path(f"{output_path}.partial.json"), raw)
    atomic_write_text(Path(output_path), raw)


def load_locked_corpus_manifest_v80(
    manifest_path: Path,
    tokenizer: Any,
    *,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    """Load & validate a locked 3-way capability corpus manifest (cal/val/eval + paired world controls).

    Strictly deduplicates groups & questions across ALL splits and tiers via
    ``build_locked_3way_tier_splits_v80`` and NEVER tiles a single hardcoded prompt string.
    """
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Corpus manifest not found: {m_path}")
    raw_bytes = m_path.read_bytes()
    corpus_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict) or "items_by_tier" not in raw:
        raise ValueError("Corpus manifest JSON must contain an 'items_by_tier' mapping")

    cal_n = int(raw.get("cal_count", 16))
    val_n = int(raw.get("val_count", 8))
    eval_n = int(raw.get("eval_count", 16))
    seed = str(raw.get("seed", "chord_v80_swiglu_stage1_seed"))
    items_by_tier: dict[str, list[StratifiedItemV80]] = {}
    for tier in CAPABILITY_TIERS_V80:
        recs = raw["items_by_tier"].get(tier)
        if not isinstance(recs, list) or not recs:
            raise ValueError(f"Corpus manifest is missing non-empty item list for tier {tier!r}")
        items_by_tier[tier] = [
            StratifiedItemV80(
                item_id=str(r["item_id"]),
                tier=tier,
                group_key=str(r.get("group_key", "")),
                text=str(r["text"]),
                token_ids=(),
                answer=str(r.get("answer", "")),
            )
            for r in recs
        ]

    splits = build_locked_3way_tier_splits_v80(
        items_by_tier, cal_count=cal_n, val_count=val_n, eval_count=eval_n, seed=seed
    )
    pad_id = int(getattr(tokenizer, "eos_token_id", None) or getattr(tokenizer, "pad_token_id", None) or 0)

    def _encode_texts(texts: Sequence[str]) -> tuple[Tensor, Tensor, Tensor]:
        id_rows: list[list[int]] = []
        n_reals: list[int] = []
        for txt in texts:
            ids = list(tokenizer.encode(txt))
            if not ids:
                ids = [pad_id]
                n_real = 0
            else:
                n_real = min(len(ids), seq_len)
            if len(ids) >= seq_len:
                id_rows.append(ids[:seq_len])
            else:
                id_rows.append(ids + [pad_id] * (seq_len - len(ids)))
            n_reals.append(n_real)
        n_rows = len(id_rows)
        pids_t = (
            torch.arange(n_rows, device=device, dtype=torch.int64).unsqueeze(1).expand(n_rows, seq_len).contiguous()
        )
        return (
            _rows_to_int64_v80(id_rows, device),
            _lengths_to_mask_v80(n_reals, seq_len, device),
            pids_t,
        )

    def _encode_split(split_name: str) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        ids_out: dict[str, Tensor] = {}
        masks_out: dict[str, Tensor] = {}
        pids_out: dict[str, Tensor] = {}
        for tier in CAPABILITY_TIERS_V80:
            t_ids, t_mask, t_pid = _encode_texts([it.text for it in splits[split_name][tier]])
            ids_out[tier] = t_ids
            masks_out[tier] = t_mask
            pids_out[tier] = t_pid
        return ids_out, masks_out, pids_out

    cal_batches, cal_masks, cal_pids = _encode_split("calibration")
    val_batches, val_masks, val_pids = _encode_split("validation")
    eval_batches, eval_masks, eval_pids = _encode_split("evaluation")

    paired_facts = raw.get("paired_world_facts", [])
    paired_controls = build_paired_world_controls_v80(paired_facts) if paired_facts else []
    paired_world_batches: dict[str, Tensor] = {}
    paired_world_scored_masks: dict[str, Tensor] = {}
    if paired_controls:
        for arm_name in _PAIRED_WORLD_ARMS_V80:
            arm_texts = [f"{rec[arm_name]['prompt']} {rec[arm_name]['answer']}".strip() for rec in paired_controls]
            a_ids, a_mask, _ = _encode_texts(arm_texts)
            paired_world_batches[arm_name] = a_ids
            paired_world_scored_masks[arm_name] = a_mask

    return {
        "cal_batches": cal_batches,
        "val_batches": val_batches,
        "eval_batches": eval_batches,
        "cal_scored_masks": cal_masks,
        "val_scored_masks": val_masks,
        "eval_scored_masks": eval_masks,
        "cal_problem_ids": cal_pids,
        "val_problem_ids": val_pids,
        "eval_problem_ids": eval_pids,
        "paired_world_batches": paired_world_batches,
        "paired_world_scored_masks": paired_world_scored_masks,
        "split_counts": {"calibration": cal_n, "validation": val_n, "evaluation": eval_n},
        "paired_world_controls_count": len(paired_controls),
        "corpus_sha256": corpus_sha256,
        "manifest_path": str(m_path),
    }


@torch.no_grad()
def run_smoke_v80(
    output_path: Path | None = None,
    *,
    mode: str = "both",
    device: str = "cpu",
) -> dict[str, Any]:
    """End-to-end synthetic mini-SwiGLU verification exercising Stage 0 + Track 1 + Track 2 (3-way splits)."""
    dev = torch.device(device)
    torch.manual_seed(20260852)
    model = MiniSwiGLUGqaModelV80(vocab_size=96, d_model=24, d_ff=72, n_layers=2, num_heads=4, num_kv_heads=2).to(dev)
    model.eval()
    cal_batches = {t: torch.randint(0, 96, (2, 16), device=dev, dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    val_batches = {t: torch.randint(0, 96, (2, 16), device=dev, dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    eval_batches = {t: torch.randint(0, 96, (2, 16), device=dev, dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    partials: list[str] = []

    def _on_stage(stage_name: str, stage_data: dict[str, Any]) -> None:
        partials.append(stage_name)
        if output_path is not None:
            p_obj = {
                "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
                "synthetic_verification_only": True,
                "partial_checkpoint": True,
                "completed_stage": stage_name,
                **stage_data,
            }
            atomic_write_text(Path(f"{output_path}.partial.json"), dumps_strict_rfc8259(p_obj))

    t0 = time.monotonic()
    obs = run_swiglu_subcircuit_observatory_v80(
        model,
        cal_batches,
        eval_batches,
        val_batches=val_batches,
        mode=mode,
        cut_fractions=(0.15,),
        layer27_keep_width=64,
        chunk_v=24,
        fisher_draws=8,
        max_cached_tokens_per_tier=16,
        moe_w_shared=8,
        moe_n_experts=4,
        moe_k_active=2,
        moe_bg_ranks=(0, 4),
        on_stage_complete=_on_stage,
    )
    payload = {
        "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
        "synthetic_verification_only": True,
        "status": "completed",
        "elapsed_s": time.monotonic() - t0,
        "partials_written": partials,
        "observatory": obs,
        "provenance": build_run_provenance_v80(
            entrypoint=str(Path(__file__).name),
            argv=sys.argv[1:],
            model_id="synthetic_mini_swiglu_gqa",
            model_revision="synthetic_verification_only",
            source_paths=_provenance_source_paths_v80(),
            probe_packages=False,
        ),
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload


@torch.no_grad()
def run_live_hf_swiglu_subcircuit_v80(
    *,
    model_id: str = QWEN25_7B_INSTRUCT_MODEL_ID,
    model_revision: str | None = QWEN25_7B_INSTRUCT_REV,
    corpus_manifest: Path | None = None,
    mode: str = "both",
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    seq_len: int = 512,
    chunk_v: int = 4096,
    output_path: Path | None = None,
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    strict_ozaki_env: bool = True,
) -> dict[str, Any]:
    """Run live HuggingFace Stage 1 SwiGLU Observatory strictly on CUDA (fail-closed on CPU or missing manifest!)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"--live-hf strictly requires CUDA GPU (Rule #666); "
            f"got device={device!r}, cuda_available={torch.cuda.is_available()}"
        )
    if mode not in OBSERVATORY_MODES_V80:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {OBSERVATORY_MODES_V80}")
    if corpus_manifest is None:
        raise ValueError("--live-hf requires --corpus-manifest pointing to a locked 3-way capability corpus JSON")

    ozaki_env = {
        "CUBLAS_EMULATE_DOUBLE_PRECISION": os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION"),
        "CUBLAS_EMULATION_STRATEGY": os.environ.get("CUBLAS_EMULATION_STRATEGY"),
    }
    ozaki_ok = (
        ozaki_env["CUBLAS_EMULATE_DOUBLE_PRECISION"] == "1" and ozaki_env["CUBLAS_EMULATION_STRATEGY"] == "performant"
    )
    if strict_ozaki_env and not ozaki_ok:
        raise RuntimeError(
            f"--live-hf requires Ozaki FP64 emulation env vars exported before torch init; got {ozaki_env}"
        )

    # Mandatory fail-closed self-test pre-flight before loading checkpoint
    st = run_self_test_v80()
    if not st["self_test_passed"]:
        raise RuntimeError(f"Pre-flight self-test FAILED: {st['checks']}")

    # _resolve_preload_immutable_revision_v80 returns (resolved_for_provenance, revision_for_from_pretrained)
    expected_rev, preload_rev = _resolve_preload_immutable_revision_v80(model_id, model_revision)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported dtype={dtype_name!r}; expected one of {tuple(dtype_map)}")
    dt = dtype_map[dtype_name]

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import (#666 / Gate 5)

    load_kw: dict[str, Any] = {"revision": preload_rev} if preload_rev is not None else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kw)
    corpus_bundle = load_locked_corpus_manifest_v80(Path(corpus_manifest), tokenizer, seq_len=int(seq_len), device=dev)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, **load_kw).to(dev)
    model.eval()
    loaded_commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    if (
        isinstance(expected_rev, str)
        and _HEX40_RE.fullmatch(expected_rev)
        and isinstance(loaded_commit, str)
        and loaded_commit.strip()
        and loaded_commit.strip().lower() != expected_rev.lower()
    ):
        raise RuntimeError(
            f"Loaded model _commit_hash={loaded_commit!r} conflicts with pinned revision={expected_rev!r} (fail-closed)"
        )
    resolved_rev = _resolve_strict_immutable_revision_v80(model_id, model, expected_rev)

    partials: list[str] = []
    t0 = time.monotonic()
    last_stage_t = [t0]

    with GPUMonitorThreadV80(interval_s=20.0, strict_stop_and_fix=True) as mon:

        def _on_stage(stage_name: str, stage_data: dict[str, Any]) -> None:
            now_t = time.monotonic()
            step_s = max(0.0, now_t - last_stage_t[0])
            last_stage_t[0] = now_t
            partials.append(stage_name)
            try:
                mon.record_step(stage_name, step_time_s=step_s)
            except RuntimeError:
                _persist_stop_and_fix_abort_v80(output_path, model_id=model_id, model_revision=resolved_rev, mon=mon)
                raise
            if mon.stop_and_fix_triggered:
                _persist_stop_and_fix_abort_v80(output_path, model_id=model_id, model_revision=resolved_rev, mon=mon)
                raise RuntimeError(
                    f"Rule 3 GPU stop-and-fix triggered at stage {stage_name}: {mon.stop_and_fix_alerts}"
                )
            if output_path is not None:
                atomic_write_text(
                    Path(f"{output_path}.partial.json"),
                    dumps_strict_rfc8259(
                        {
                            "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
                            "synthetic_verification_only": False,
                            "partial_checkpoint": True,
                            "completed_stage": stage_name,
                            "model_id": model_id,
                            "model_revision": resolved_rev,
                            **stage_data,
                        }
                    ),
                )

        obs = run_swiglu_subcircuit_observatory_v80(
            model,
            corpus_bundle["cal_batches"],
            corpus_bundle["eval_batches"],
            val_batches=corpus_bundle["val_batches"],
            cal_scored_masks=corpus_bundle["cal_scored_masks"],
            eval_scored_masks=corpus_bundle["eval_scored_masks"],
            val_scored_masks=corpus_bundle["val_scored_masks"],
            cal_problem_ids=corpus_bundle["cal_problem_ids"],
            val_problem_ids=corpus_bundle["val_problem_ids"],
            eval_problem_ids=corpus_bundle["eval_problem_ids"],
            paired_world_batches=corpus_bundle["paired_world_batches"] or None,
            paired_world_scored_masks=corpus_bundle["paired_world_scored_masks"] or None,
            mode=mode,
            chunk_v=int(chunk_v),
            max_collector_bytes=2 * 1024 * 1024 * 1024,
            bridge_context_factory=bridge_context_factory,
            on_stage_complete=_on_stage,
        )
        if mon.stop_and_fix_triggered:
            _persist_stop_and_fix_abort_v80(output_path, model_id=model_id, model_revision=resolved_rev, mon=mon)
            raise RuntimeError(f"Rule 3 GPU stop-and-fix triggered during live run: {mon.stop_and_fix_alerts}")
        telemetry = {
            "samples": list(mon.samples),
            "step_timings": list(mon.step_timings),
            "stop_and_fix_triggered": False,
            "stop_and_fix_alerts": [],
        }

    payload = {
        "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
        "synthetic_verification_only": False,
        "status": "completed",
        "model_id": model_id,
        "model_revision": resolved_rev,
        "dtype": dtype_name,
        "ozaki_fp64_env": ozaki_env,
        "corpus_manifest": corpus_bundle["manifest_path"],
        "corpus_sha256": corpus_bundle["corpus_sha256"],
        "split_counts": corpus_bundle["split_counts"],
        "paired_world_controls_count": corpus_bundle["paired_world_controls_count"],
        "elapsed_s": time.monotonic() - t0,
        "partials_written": partials,
        "gpu_telemetry": telemetry,
        "observatory": obs,
        "provenance": build_run_provenance_v80(
            entrypoint=str(Path(__file__).name),
            argv=sys.argv[1:],
            model_id=model_id,
            model_revision=resolved_rev,
            source_paths=_provenance_source_paths_v80(),
            extra={"corpus_sha256": corpus_bundle["corpus_sha256"]},
            probe_packages=True,
        ),
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``swiglu_subcircuit`` Stage 1 Observatory."""
    parser = argparse.ArgumentParser(description="Chord v8.0 Unified Stage 1 SwiGLU Observatory")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Run mathematical identity & 4-dtype FakeCUDA audit")
    grp.add_argument("--smoke", action="store_true", help="Run synthetic mini-SwiGLU end-to-end observatory")
    grp.add_argument(
        "--live-hf", action="store_true", help="Run live HuggingFace CUDA observatory (fail-closed on CPU)"
    )
    parser.add_argument("--mode", choices=OBSERVATORY_MODES_V80, default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-id", default=QWEN25_7B_INSTRUCT_MODEL_ID)
    parser.add_argument("--model-revision", default=QWEN25_7B_INSTRUCT_REV)
    parser.add_argument("--corpus-manifest", type=Path, default=None)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--chunk-v", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test_v80()
        if args.output is not None:
            atomic_write_text(args.output, dumps_strict_rfc8259(res))
        print(dumps_strict_rfc8259(res))
        return 0 if res["self_test_passed"] else 1

    if args.smoke:
        res = run_smoke_v80(output_path=args.output, mode=args.mode, device=args.device)
        summary = {
            "schema_version": res["schema_version"],
            "status": res["status"],
            "partials": res["partials_written"],
        }
        print(dumps_strict_rfc8259(summary))
        return 0

    try:
        res = run_live_hf_swiglu_subcircuit_v80(
            model_id=args.model_id,
            model_revision=args.model_revision,
            corpus_manifest=args.corpus_manifest,
            mode=args.mode,
            device=args.device,
            dtype_name=args.dtype,
            seq_len=args.seq_len,
            chunk_v=args.chunk_v,
            output_path=args.output,
        )
    except Exception as exc:
        print(dumps_strict_rfc8259({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1
    summary = {"schema_version": res["schema_version"], "status": res["status"], "partials": res["partials_written"]}
    print(dumps_strict_rfc8259(summary))
    return 0
