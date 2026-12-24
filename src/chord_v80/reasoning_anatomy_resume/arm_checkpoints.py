# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Atomic per-stage & per-arm checkpoint I/O and resumable rollout/swap helpers (#2115/#2684)."""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.reasoning_anatomy.gsm8k_parser import EosTokenSpecV80
from chord_v80.reasoning_anatomy.stage1_eval import batched_generate_all_v80, evaluate_arm_traces_v80
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import ReasoningObservatoryConfigV80

CHECKPOINT_SCHEMA_V80 = "chord.v8_0.reasoning_anatomy_stage_checkpoint.v1"
STAGE_CHECKPOINT_NAMES_V80 = frozenset({"stage1", "stage2", "stage3", "stage1_teacher", "stage1_student"})
_ARM_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def stage_checkpoint_path_v80(output_json: str | Path, budget: int, stage: str) -> Path:
    """Canonical atomic checkpoint path ``{output_json}.b{budget}.{stage}.json``."""
    if stage not in STAGE_CHECKPOINT_NAMES_V80:
        raise ValueError(
            f"Unsupported checkpoint stage {stage!r}; expected one of {sorted(STAGE_CHECKPOINT_NAMES_V80)}"
        )
    return Path(f"{output_json}.b{int(budget)}.{stage}.json")


def stage_arm_checkpoint_path_v80(output_json: str | Path, budget: int, arm_name: str) -> Path:
    """Canonical atomic Stage 3 arm checkpoint path ``{output_json}.b{budget}.stage3.{arm_name}.json``."""
    if not isinstance(arm_name, str) or not _ARM_NAME_RE.fullmatch(arm_name):
        raise ValueError(f"Unsupported Stage 3 checkpoint arm_name {arm_name!r}")
    return Path(f"{output_json}.b{int(budget)}.stage3.{arm_name}.json")


def load_validated_checkpoint_v80(
    path: Path,
    *,
    expected_stage: str,
    expected_budget: int,
    expected_fingerprint: str,
    on_mismatch: str,
) -> dict[str, Any] | None:
    """Load and fingerprint-validate an atomic RFC-8259 checkpoint under ``error``/``recompute`` policy."""
    if not path.is_file():
        return None
    try:
        obj = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant {c!r}")),
        )
    except Exception as exc:
        if on_mismatch == "recompute":
            return None
        raise ValueError(f"Corrupt stage checkpoint at {path}: {exc}") from exc
    raw_bud = obj.get("budget") if isinstance(obj, dict) else None
    bud_match = isinstance(raw_bud, int) and not isinstance(raw_bud, bool) and raw_bud == int(expected_budget)
    valid = (
        isinstance(obj, dict)
        and obj.get("checkpoint_schema_version") == CHECKPOINT_SCHEMA_V80
        and obj.get("checkpoint_stage") == expected_stage
        and bud_match
        and obj.get("checkpoint_fingerprint") == expected_fingerprint
    )
    if not valid:
        if on_mismatch == "recompute":
            return None
        raise ValueError(
            f"Checkpoint mismatch at {path}: expected stage={expected_stage!r} budget={expected_budget} "
            f"fingerprint={expected_fingerprint[:12]}..."
        )
    return obj


def write_atomic_checkpoint_v80(
    path: Path,
    *,
    stage: str,
    budget: int,
    fingerprint: str,
    payload: Mapping[str, Any],
) -> None:
    """Atomically write a fingerprint-bound RFC-8259 JSON checkpoint."""
    doc: dict[str, Any] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_V80,
        "checkpoint_stage": str(stage),
        "budget": int(budget),
        "checkpoint_fingerprint": str(fingerprint),
        **payload,
    }
    atomic_write_text(path, dumps_strict_rfc8259(doc, indent=2) + "\n")


def record_step_if_present_v80(monitor: Any, stage_name: str, elapsed_s: float) -> None:
    """Record a completed stage/arm step on ``monitor`` if it supports ``record_step``."""
    if monitor is not None and hasattr(monitor, "record_step"):
        monitor.record_step(stage_name, elapsed_s)


def extract_macro_arm_summary_v80(arm_eval: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Stage 3 macro-swap summary fields from an arm evaluation dictionary."""
    return {
        "strict_accuracy": arm_eval["strict_accuracy"],
        "fallback_accuracy": arm_eval["fallback_accuracy"],
        "thinking_closure_rate": arm_eval["thinking_closure_rate"],
        "failure_mode_census": arm_eval["failure_mode_census"],
        "strict_outcome_counts": arm_eval["strict_outcome_counts"],
        "strict_truncated_rate": arm_eval["strict_truncated_rate"],
        "strict_wrong_rate": arm_eval["strict_wrong_rate"],
        "strict_accuracy_excluding_truncated": arm_eval["strict_accuracy_excluding_truncated"],
        "unclosed_think_count": arm_eval["unclosed_think_count"],
        "unclosed_think_rate": arm_eval["unclosed_think_rate"],
        "unclosed_think_fallback_correct_count": arm_eval["unclosed_think_fallback_correct_count"],
    }


@torch.no_grad()
def run_or_resume_rollout_v80(
    decoder: StatefulHybridDecoderV80,
    prompts_all: Sequence[Sequence[int]],
    *,
    stage_key: str,
    budget: int,
    cfg: ReasoningObservatoryConfigV80,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: EosTokenSpecV80,
    output_json: str | Path | None,
    fingerprint: str,
    resume_from_checkpoints: bool,
    on_checkpoint_mismatch: str,
    monitor: Any,
    t_start: float,
) -> tuple[list[list[int]], float, bool]:
    """Run or resume a single Stage 1 greedy rollout (``stage1_teacher`` or ``stage1_student``) atomically."""
    ckpt_p = stage_checkpoint_path_v80(output_json, budget, stage_key) if output_json is not None else None
    loaded = (
        load_validated_checkpoint_v80(
            ckpt_p,
            expected_stage=stage_key,
            expected_budget=budget,
            expected_fingerprint=fingerprint,
            on_mismatch=on_checkpoint_mismatch,
        )
        if (resume_from_checkpoints and ckpt_p is not None)
        else None
    )
    if loaded is not None:
        return [[int(x) for x in row] for row in loaded["gen_ids"]], float(loaded.get("elapsed_s", 0.0)), True

    t0 = time.perf_counter()
    gens = batched_generate_all_v80(
        decoder,
        prompts_all,
        max_new_tokens=budget,
        eos_token_id=eos_id,
        batch_size=cfg.batch_size,
        device=device,
        dtype=dtype,
        early_stop_check_every=cfg.early_stop_check_every,
    )
    elapsed_s = float(time.perf_counter() - t0)
    record_step_if_present_v80(monitor, f"budget_{budget}_{stage_key}", elapsed_s)
    print(
        f"[P0#1-resumable] budget={budget} stage={stage_key} elapsed={elapsed_s:.1f}s "
        f"total={time.perf_counter() - t_start:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    if ckpt_p is not None:
        write_atomic_checkpoint_v80(
            ckpt_p,
            stage=stage_key,
            budget=budget,
            fingerprint=fingerprint,
            payload={"elapsed_s": elapsed_s, "gen_ids": [[int(x) for x in g] for g in gens]},
        )
    return gens, elapsed_s, False


@torch.no_grad()
def run_or_resume_stage3_arm_v80(
    arm_name: str,
    arm_mod: nn.Module,
    prompts_all: Sequence[Sequence[int]],
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    budget: int,
    cfg: ReasoningObservatoryConfigV80,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: EosTokenSpecV80,
    output_json: str | Path | None,
    fingerprint: str,
    resume_from_checkpoints: bool,
    on_checkpoint_mismatch: str,
    monitor: Any,
    t_start: float,
) -> tuple[dict[str, Any], float, float, bool]:
    """Run or resume a single Stage 3 macro-swap arm atomically."""
    stage_key = f"stage3_{arm_name}"
    ckpt_p = stage_arm_checkpoint_path_v80(output_json, budget, arm_name) if output_json is not None else None
    loaded = (
        load_validated_checkpoint_v80(
            ckpt_p,
            expected_stage=stage_key,
            expected_budget=budget,
            expected_fingerprint=fingerprint,
            on_mismatch=on_checkpoint_mismatch,
        )
        if (resume_from_checkpoints and ckpt_p is not None)
        else None
    )
    if loaded is not None:
        return (
            dict(loaded["arm_summary"]),
            float(loaded["strict_accuracy"]),
            float(loaded.get("elapsed_s", 0.0)),
            True,
        )

    t0 = time.perf_counter()
    arm_dec = StatefulHybridDecoderV80(
        arm_mod,
        max_seq_len=cfg.max_seq_len,
        vocab_chunk_size=cfg.vocab_chunk_size,
        use_cuda_graph=cfg.use_cuda_graph,
        decode_logit_dtype=cfg.decode_logit_dtype,
    )
    gens = batched_generate_all_v80(
        arm_dec,
        prompts_all,
        max_new_tokens=budget,
        eos_token_id=eos_id,
        batch_size=cfg.batch_size,
        device=device,
        dtype=dtype,
        early_stop_check_every=cfg.early_stop_check_every,
    )
    arm_eval = evaluate_arm_traces_v80(gens, problems, tokenizer, budget=budget, eos_token_id=eos_id)
    summary = extract_macro_arm_summary_v80(arm_eval)
    strict_acc = float(arm_eval["strict_accuracy"])
    elapsed_s = float(time.perf_counter() - t0)
    record_step_if_present_v80(monitor, f"budget_{budget}_{stage_key}", elapsed_s)
    print(
        f"[P0#1-resumable] budget={budget} stage=3_arm arm={arm_name} elapsed={elapsed_s:.1f}s "
        f"total={time.perf_counter() - t_start:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    if ckpt_p is not None:
        write_atomic_checkpoint_v80(
            ckpt_p,
            stage=stage_key,
            budget=budget,
            fingerprint=fingerprint,
            payload={
                "arm_name": str(arm_name),
                "elapsed_s": elapsed_s,
                "strict_accuracy": strict_acc,
                "arm_summary": summary,
            },
        )
    return summary, strict_acc, elapsed_s, False
