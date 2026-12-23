# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Atomic per-stage checkpointing & exact deterministic resume for Stages 1–3 Observatory (#2115)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy.causal_analysis import (
    build_population_sequences_v80,
    run_multi_pivot_causal_suite_v80,
)
from chord_v80.reasoning_anatomy.causal_patching import (
    build_pointer_shared_swap_models_v80,
    compute_macro_swap_interaction_v80,
)
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    EosTokenSpecV80,
    normalize_eos_token_ids_v80,
    resolve_eos_token_ids_v80,
)
from chord_v80.reasoning_anatomy.stage1_eval import (
    _validate_unique_problem_ids_v80,
    batched_generate_all_v80,
    collect_stage1_for_budget_v80,
    evaluate_arm_traces_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import (
    REASONING_ANATOMY_SCHEMA_V80,
    ReasoningObservatoryConfigV80,
)
from chord_v80.reasoning_anatomy_resume.stage2_flush_safe import collect_layer_geometry_flush_safe_v80

CHECKPOINT_SCHEMA_V80 = "chord.v8_0.reasoning_anatomy_stage_checkpoint.v1"
_UNSET_EOS: Any = object()


def stage_checkpoint_path_v80(output_json: str | Path, budget: int, stage: str) -> Path:
    """Canonical atomic checkpoint path ``{output_json}.b{budget}.{stage}.json``."""
    if stage not in ("stage1", "stage2", "stage3"):
        raise ValueError(f"Unsupported checkpoint stage {stage!r}; expected 'stage1', 'stage2', or 'stage3'")
    return Path(f"{output_json}.b{int(budget)}.{stage}.json")


def compute_stage_checkpoint_fingerprint_v80(
    *,
    budget: int,
    problems: Sequence[Mapping[str, Any]],
    wt2_windows: Sequence[Sequence[int]],
    cfg: ReasoningObservatoryConfigV80,
    eos_ids: Sequence[int],
    artifact_identity: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 binding budget, splits, WT2 windows, config, EOS IDs, and artifact identity."""
    payload: dict[str, Any] = {
        "schema_version": REASONING_ANATOMY_SCHEMA_V80,
        "budget": int(budget),
        "eos_ids": [int(x) for x in eos_ids],
        "config": cfg.to_dict(),
        "problems": [
            [str(p["problem_id"]), [int(t) for t in p["prompt_ids"]], str(p["gold_answer"])] for p in problems
        ],
        "wt2_windows": [[int(t) for t in w] for w in wt2_windows],
    }
    if artifact_identity:
        payload["artifact_identity"] = {str(k): artifact_identity[k] for k in sorted(artifact_identity)}
    raw = dumps_strict_rfc8259(payload).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def serialize_trace_bundle_v80(trace_bundle: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert Stage 1 ``_trace_bundle`` (including GPU integer top-1/runner-up tensors) to strict RFC-8259 JSON."""
    out: list[dict[str, Any]] = []
    for rec in trace_bundle:
        sc = rec.get("score_s")
        sc_ser: dict[str, list[int]] | None = None
        if isinstance(sc, Mapping) and "teacher_top1_id" in sc and "teacher_runnerup_id" in sc:
            t1 = sc["teacher_top1_id"].detach().to("cpu").reshape(-1).tolist()
            t2 = sc["teacher_runnerup_id"].detach().to("cpu").reshape(-1).tolist()
            sc_ser = {"teacher_top1_id": [int(x) for x in t1], "teacher_runnerup_id": [int(x) for x in t2]}
        out.append(
            {
                "problem_id": str(rec["problem_id"]),
                "prompt_ids": [int(x) for x in rec["prompt_ids"]],
                "prompt_pieces": [str(x) for x in rec["prompt_pieces"]],
                "teacher_gen_ids": [int(x) for x in rec["teacher_gen_ids"]],
                "teacher_pieces": [str(x) for x in rec["teacher_pieces"]],
                "roles_t": [str(x) for x in rec["roles_t"]],
                "student_gen_ids": [int(x) for x in rec["student_gen_ids"]],
                "roles_s": [str(x) for x in rec["roles_s"]],
                "gold_answer": str(rec["gold_answer"]),
                "prompt_initial_think_depth": int(rec["prompt_initial_think_depth"]),
                "prompt_opens_think": bool(rec["prompt_opens_think"]),
                "t0_raw_divergence": None if rec["t0_raw_divergence"] is None else int(rec["t0_raw_divergence"]),
                "student_correct_strict": bool(rec["student_correct_strict"]),
                "score_s": sc_ser,
            }
        )
    return out


def deserialize_trace_bundle_v80(
    serialized: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Reconstruct Stage 1 ``_trace_bundle`` with exact ``int64`` tensors on ``device`` for Stage 2."""
    out: list[dict[str, Any]] = []
    for rec in serialized:
        sc_raw = rec.get("score_s")
        sc_restored: dict[str, Tensor] | None = None
        if isinstance(sc_raw, Mapping):
            sc_restored = {
                "teacher_top1_id": torch.tensor([sc_raw["teacher_top1_id"]], dtype=torch.int64).to(device=device),
                "teacher_runnerup_id": torch.tensor([sc_raw["teacher_runnerup_id"]], dtype=torch.int64).to(
                    device=device
                ),
            }
        out.append(
            {
                "problem_id": str(rec["problem_id"]),
                "prompt_ids": [int(x) for x in rec["prompt_ids"]],
                "prompt_pieces": [str(x) for x in rec["prompt_pieces"]],
                "teacher_gen_ids": [int(x) for x in rec["teacher_gen_ids"]],
                "teacher_pieces": [str(x) for x in rec["teacher_pieces"]],
                "roles_t": [str(x) for x in rec["roles_t"]],
                "student_gen_ids": [int(x) for x in rec["student_gen_ids"]],
                "roles_s": [str(x) for x in rec["roles_s"]],
                "gold_answer": str(rec["gold_answer"]),
                "prompt_initial_think_depth": int(rec["prompt_initial_think_depth"]),
                "prompt_opens_think": bool(rec["prompt_opens_think"]),
                "t0_raw_divergence": None if rec["t0_raw_divergence"] is None else int(rec["t0_raw_divergence"]),
                "student_correct_strict": bool(rec["student_correct_strict"]),
                "score_s": sc_restored,
                "ss_rec": None,
            }
        )
    return out


def _load_validated_checkpoint_v80(
    path: Path,
    *,
    expected_stage: str,
    expected_budget: int,
    expected_fingerprint: str,
    on_mismatch: str,
) -> dict[str, Any] | None:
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


def _record_step_if_present(monitor: Any, stage_name: str, elapsed_s: float) -> None:
    if monitor is not None and hasattr(monitor, "record_step"):
        monitor.record_step(stage_name, elapsed_s)


def _extract_macro_arm_summary(arm_eval: Mapping[str, Any]) -> dict[str, Any]:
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
def run_resumable_observatory_pipeline_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    problems: Sequence[Mapping[str, Any]],
    wt2_windows: Sequence[Sequence[int]],
    tokenizer: Any,
    cfg: ReasoningObservatoryConfigV80,
    *,
    device: torch.device,
    dtype: torch.dtype,
    output_json: str | Path | None = None,
    provenance_kwargs: Mapping[str, Any] | None = None,
    extra_telemetry: Sequence[dict[str, Any]] = (),
    monitor: Any = None,
    synthetic_verification_only: bool = False,
    eos_token_ids: EosTokenSpecV80 = _UNSET_EOS,
    resume_from_checkpoints: bool = True,
    on_checkpoint_mismatch: str = "error",
    stage2_site_batch_size: int = 8,
    stage2_prefill_batch_size: int = 6,
    artifact_identity: Mapping[str, Any] | None = None,
    flush_fn: Callable[[torch.device], None] | None = None,
    stage1_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full Stages 1–3 Observatory with atomic per-stage checkpoints & Rule-3-safe Stage 2 (#2115)."""
    if on_checkpoint_mismatch not in ("error", "recompute"):
        raise ValueError(f"on_checkpoint_mismatch must be 'error' or 'recompute', got {on_checkpoint_mismatch!r}")
    cfg.validate()
    _validate_unique_problem_ids_v80(problems)
    t_start = time.perf_counter()
    eos_ids = (
        resolve_eos_token_ids_v80(tokenizer)
        if eos_token_ids is _UNSET_EOS
        else normalize_eos_token_ids_v80(eos_token_ids)
    )
    eos_id: tuple[int, ...] | None = eos_ids if eos_ids else None
    t_dec = StatefulHybridDecoderV80(
        teacher_model,
        max_seq_len=cfg.max_seq_len,
        vocab_chunk_size=cfg.vocab_chunk_size,
        use_cuda_graph=cfg.use_cuda_graph,
    )
    s_dec = StatefulHybridDecoderV80(
        student_model,
        max_seq_len=cfg.max_seq_len,
        vocab_chunk_size=cfg.vocab_chunk_size,
        use_cuda_graph=cfg.use_cuda_graph,
    )
    swap_models = build_pointer_shared_swap_models_v80(teacher_model, student_model)
    prompts_all = [[int(x) for x in p["prompt_ids"]] for p in problems]
    do_stage1 = stage1_fn if stage1_fn is not None else collect_stage1_for_budget_v80
    fp_identity = dict(artifact_identity or {})
    fp_identity.setdefault("dtype", str(dtype))

    stage1_by_budget: dict[str, Any] = {}
    stage2_by_budget: dict[str, Any] = {}
    stage3_by_budget: dict[str, Any] = {}
    step_timings: dict[str, float] = {}
    resumed_stages: list[str] = []

    for bud in cfg.budgets:
        b_int = int(bud)
        b_key = str(b_int)
        tb0 = time.perf_counter()
        fp = compute_stage_checkpoint_fingerprint_v80(
            budget=b_int,
            problems=problems,
            wt2_windows=wt2_windows,
            cfg=cfg,
            eos_ids=eos_ids,
            artifact_identity=fp_identity,
        )
        s1_ckpt_p = stage_checkpoint_path_v80(output_json, b_int, "stage1") if output_json is not None else None
        s2_ckpt_p = stage_checkpoint_path_v80(output_json, b_int, "stage2") if output_json is not None else None
        s3_ckpt_p = stage_checkpoint_path_v80(output_json, b_int, "stage3") if output_json is not None else None

        s1_loaded = (
            _load_validated_checkpoint_v80(
                s1_ckpt_p,
                expected_stage="stage1",
                expected_budget=b_int,
                expected_fingerprint=fp,
                on_mismatch=on_checkpoint_mismatch,
            )
            if (resume_from_checkpoints and s1_ckpt_p is not None)
            else None
        )
        if s1_loaded is not None:
            s1 = dict(s1_loaded["stage1_report"])
            bundle = deserialize_trace_bundle_v80(s1_loaded["serialized_trace_bundle"], device=device)
            t_s1 = float(s1_loaded.get("stage1_elapsed_s", 0.0))
            resumed_stages.append(f"budget_{b_key}_stage1")
        else:
            s1_raw = do_stage1(
                t_dec, s_dec, problems, tokenizer, budget=b_int, cfg=cfg, device=device, dtype=dtype, eos_id=eos_id
            )
            t_s1 = time.perf_counter() - tb0
            bundle = s1_raw.pop("_trace_bundle")
            s1 = s1_raw
            _record_step_if_present(monitor, f"budget_{b_key}_stage1", t_s1)
            tot_s = time.perf_counter() - t_start
            print(
                f"[P0#1-resumable] budget={b_key} stage=1 elapsed={t_s1:.1f}s total={tot_s:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            if s1_ckpt_p is not None:
                ckpt1 = {
                    "checkpoint_schema_version": CHECKPOINT_SCHEMA_V80,
                    "checkpoint_stage": "stage1",
                    "budget": b_int,
                    "checkpoint_fingerprint": fp,
                    "stage1_elapsed_s": float(t_s1),
                    "stage1_report": s1,
                    "serialized_trace_bundle": serialize_trace_bundle_v80(bundle),
                }
                atomic_write_text(s1_ckpt_p, dumps_strict_rfc8259(ckpt1, indent=2) + "\n")
        step_timings[f"budget_{b_key}_stage1_s"] = float(t_s1)
        stage1_by_budget[b_key] = s1

        s2_loaded = (
            _load_validated_checkpoint_v80(
                s2_ckpt_p,
                expected_stage="stage2",
                expected_budget=b_int,
                expected_fingerprint=fp,
                on_mismatch=on_checkpoint_mismatch,
            )
            if (resume_from_checkpoints and s2_ckpt_p is not None)
            else None
        )
        if s2_loaded is not None:
            stage2_by_budget[b_key] = dict(s2_loaded["stage2_report"])
            causal_stage3 = dict(s2_loaded["stage3_causal_parts"])
            t_s2 = float(s2_loaded.get("stage2_elapsed_s", 0.0))
            resumed_stages.append(f"budget_{b_key}_stage2")
        else:
            t2_0 = time.perf_counter()
            causal_suite = run_multi_pivot_causal_suite_v80(
                teacher_model, student_model, t_dec, s_dec, bundle, s1["fcd_pivots"], cfg, device=device, dtype=dtype
            )
            piv_ffn_drifts = causal_suite.pop("_pivot_ffn_hidden_drifts")
            pop_seqs = build_population_sequences_v80(
                bundle, s1["fcd_pivots"], wt2_windows, device, pivot_neighborhood=cfg.pivot_neighborhood
            )
            geom_rep = collect_layer_geometry_flush_safe_v80(
                t_dec,
                pop_seqs,
                grassmann_ks=cfg.grassmann_ks,
                device=device,
                dtype=dtype,
                site_batch_size=int(stage2_site_batch_size),
                prefill_batch_size=min(int(stage2_prefill_batch_size), int(cfg.batch_size)),
                teacher_student_pair=(teacher_model, student_model),
                pivot_hidden_drifts=piv_ffn_drifts,
                monitor=monitor,
                flush_fn=flush_fn,
            )
            t_s2 = time.perf_counter() - t2_0
            _record_step_if_present(monitor, f"budget_{b_key}_stage2", t_s2)
            tot_s2 = time.perf_counter() - t_start
            print(
                f"[P0#1-resumable] budget={b_key} stage=2 elapsed={t_s2:.1f}s total={tot_s2:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            s2_rep = {
                "layer_geometry": geom_rep,
                "gdn_and_full_attn_at_pivots": causal_suite["gdn_and_full_attn_at_pivots"],
                "logit_flip_attribution": causal_suite["logit_flip_attribution"],
            }
            causal_stage3 = {
                "surgical_patches": causal_suite["surgical_patches"],
                "single_layer_causal_sweep": causal_suite["single_layer_causal_sweep"],
            }
            stage2_by_budget[b_key] = s2_rep
            if s2_ckpt_p is not None:
                ckpt2 = {
                    "checkpoint_schema_version": CHECKPOINT_SCHEMA_V80,
                    "checkpoint_stage": "stage2",
                    "budget": b_int,
                    "checkpoint_fingerprint": fp,
                    "stage2_elapsed_s": float(t_s2),
                    "stage2_report": s2_rep,
                    "stage3_causal_parts": causal_stage3,
                }
                atomic_write_text(s2_ckpt_p, dumps_strict_rfc8259(ckpt2, indent=2) + "\n")
        step_timings[f"budget_{b_key}_stage2_s"] = float(t_s2)

        s3_loaded = (
            _load_validated_checkpoint_v80(
                s3_ckpt_p,
                expected_stage="stage3",
                expected_budget=b_int,
                expected_fingerprint=fp,
                on_mismatch=on_checkpoint_mismatch,
            )
            if (resume_from_checkpoints and s3_ckpt_p is not None)
            else None
        )
        if s3_loaded is not None:
            stage3_by_budget[b_key] = dict(s3_loaded["stage3_report"])
            t_s3 = float(s3_loaded.get("stage3_elapsed_s", 0.0))
            resumed_stages.append(f"budget_{b_key}_stage3")
        else:
            t3_0 = time.perf_counter()
            macro_arms: dict[str, Any] = {}
            arm_accs: dict[str, float] = {}
            for arm_nm, arm_mod in swap_models.items():
                if arm_nm == "T":
                    arm_eval = s1["teacher"]
                elif arm_nm == "S":
                    arm_eval = s1["student"]
                else:
                    arm_dec = StatefulHybridDecoderV80(
                        arm_mod,
                        max_seq_len=cfg.max_seq_len,
                        vocab_chunk_size=cfg.vocab_chunk_size,
                        use_cuda_graph=cfg.use_cuda_graph,
                    )
                    gens = batched_generate_all_v80(
                        arm_dec,
                        prompts_all,
                        max_new_tokens=b_int,
                        eos_token_id=eos_id,
                        batch_size=cfg.batch_size,
                        device=device,
                        dtype=dtype,
                        early_stop_check_every=cfg.early_stop_check_every,
                    )
                    arm_eval = evaluate_arm_traces_v80(gens, problems, tokenizer, budget=b_int, eos_token_id=eos_id)
                macro_arms[arm_nm] = _extract_macro_arm_summary(arm_eval)
                arm_accs[arm_nm] = float(arm_eval["strict_accuracy"])
            t_s3 = time.perf_counter() - t3_0
            _record_step_if_present(monitor, f"budget_{b_key}_stage3", t_s3)
            s3_rep = {
                "macro_swap_arms": macro_arms,
                "macro_swap_interaction": compute_macro_swap_interaction_v80(arm_accs),
                "surgical_patches": causal_stage3["surgical_patches"],
                "single_layer_causal_sweep": causal_stage3["single_layer_causal_sweep"],
            }
            stage3_by_budget[b_key] = s3_rep
            if s3_ckpt_p is not None:
                ckpt3 = {
                    "checkpoint_schema_version": CHECKPOINT_SCHEMA_V80,
                    "checkpoint_stage": "stage3",
                    "budget": b_int,
                    "checkpoint_fingerprint": fp,
                    "stage3_elapsed_s": float(t_s3),
                    "stage3_report": s3_rep,
                }
                atomic_write_text(s3_ckpt_p, dumps_strict_rfc8259(ckpt3, indent=2) + "\n")
        step_timings[f"budget_{b_key}_stage3_s"] = float(t_s3)
        step_timings[f"budget_{b_key}_s"] = float(time.perf_counter() - tb0)

        if output_json is not None:
            partial_p = Path(f"{output_json}.partial.json")
            partial_rep = {
                "schema_version": REASONING_ANATOMY_SCHEMA_V80,
                "partial_checkpoint": True,
                "completed_budgets": list(stage1_by_budget.keys()),
                "resolved_eos_token_ids": list(eos_ids),
                "synthetic_verification_only": bool(synthetic_verification_only),
                "elapsed_seconds": float(time.perf_counter() - t_start),
                "step_timings_seconds": dict(step_timings),
                "resumed_stages": list(resumed_stages),
                "stage1_dual_prefix_and_fcd": stage1_by_budget,
                "stage2_subspace_and_state_geometry": stage2_by_budget,
                "stage3_causal_localization": stage3_by_budget,
            }
            atomic_write_text(partial_p, dumps_strict_rfc8259(partial_rep, indent=2) + "\n")

    prov_kw = dict(provenance_kwargs or {})
    prov_kw.setdefault(
        "source_paths",
        [
            "src/chord_v80/reasoning_anatomy",
            "src/chord_v80/reasoning_anatomy_resume",
            "benchmarks/v7_0_transport/reasoning_trace_resumable_runner_v80.py",
        ],
    )
    prov_kw.setdefault("seeds", {"observatory_seed": int(cfg.seed)})
    provenance = build_run_provenance_v80(**prov_kw)

    monitor_meta: dict[str, Any] = {}
    if monitor is not None:
        monitor_meta = {
            "step_timings": list(getattr(monitor, "step_timings", [])),
            "stop_and_fix_triggered": bool(getattr(monitor, "stop_and_fix_triggered", False)),
            "stop_and_fix_alerts": list(getattr(monitor, "stop_and_fix_alerts", [])),
        }

    report: dict[str, Any] = {
        "schema_version": REASONING_ANATOMY_SCHEMA_V80,
        "synthetic_verification_only": bool(synthetic_verification_only),
        "resolved_eos_token_ids": list(eos_ids),
        "device": str(device),
        "dtype": str(dtype),
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "step_timings_seconds": step_timings,
        "resumed_stages": resumed_stages,
        "config": cfg.to_dict(),
        "stage1_dual_prefix_and_fcd": stage1_by_budget,
        "stage2_subspace_and_state_geometry": stage2_by_budget,
        "stage3_causal_localization": stage3_by_budget,
        "gpu_telemetry": list(extra_telemetry),
        "monitor_summary": monitor_meta,
        "run_provenance": provenance,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report
