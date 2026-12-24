# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end Stage 1–3 Empirical Reasoning-Trace Observatory orchestration & strict JSON provenance."""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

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
from chord_v80.reasoning_anatomy.subspace_geometry import collect_layer_geometry_v80
from chord_v80.reasoning_anatomy.types import (
    REASONING_ANATOMY_SCHEMA_V80,
    ReasoningObservatoryConfigV80,
)

_UNSET_EOS: Any = object()


@torch.no_grad()
def run_observatory_pipeline_v80(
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
) -> dict[str, Any]:
    """Execute full Stages 1–3 Observatory across ALL budgets (``B11``–``B18``) and emit strict RFC-8259 JSON."""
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
        decode_logit_dtype=cfg.decode_logit_dtype,
    )
    s_dec = StatefulHybridDecoderV80(
        student_model,
        max_seq_len=cfg.max_seq_len,
        vocab_chunk_size=cfg.vocab_chunk_size,
        use_cuda_graph=cfg.use_cuda_graph,
        decode_logit_dtype=cfg.decode_logit_dtype,
    )
    swap_models = build_pointer_shared_swap_models_v80(teacher_model, student_model)
    prompts_all = [[int(x) for x in p["prompt_ids"]] for p in problems]

    stage1_by_budget: dict[str, Any] = {}
    stage2_by_budget: dict[str, Any] = {}
    stage3_by_budget: dict[str, Any] = {}
    step_timings: dict[str, float] = {}

    for bud in cfg.budgets:
        b_key = str(int(bud))
        tb0 = time.perf_counter()
        s1 = collect_stage1_for_budget_v80(
            t_dec, s_dec, problems, tokenizer, budget=int(bud), cfg=cfg, device=device, dtype=dtype, eos_id=eos_id
        )
        t_s1 = time.perf_counter() - tb0
        step_timings[f"budget_{b_key}_stage1_s"] = float(t_s1)
        if monitor is not None and hasattr(monitor, "record_step"):
            monitor.record_step(f"budget_{b_key}_stage1", t_s1)
        print(
            f"[P0#1] budget={b_key} stage=1 elapsed={t_s1:.1f}s total={time.perf_counter() - t_start:.1f}s",
            file=sys.stderr, flush=True,
        )
        bundle = s1.pop("_trace_bundle")
        stage1_by_budget[b_key] = s1

        t2_0 = time.perf_counter()
        causal_suite = run_multi_pivot_causal_suite_v80(
            teacher_model, student_model, t_dec, s_dec, bundle, s1["fcd_pivots"], cfg, device=device, dtype=dtype
        )
        piv_ffn_drifts = causal_suite.pop("_pivot_ffn_hidden_drifts")
        pop_seqs = build_population_sequences_v80(
            bundle, s1["fcd_pivots"], wt2_windows, device, pivot_neighborhood=cfg.pivot_neighborhood
        )
        geom_rep = collect_layer_geometry_v80(
            t_dec,
            pop_seqs,
            grassmann_ks=cfg.grassmann_ks,
            device=device,
            dtype=dtype,
            prefill_batch_size=min(8, cfg.batch_size),
            teacher_student_pair=(teacher_model, student_model),
            pivot_hidden_drifts=piv_ffn_drifts,
            monitor=monitor,
        )
        t_s2 = time.perf_counter() - t2_0
        step_timings[f"budget_{b_key}_stage2_s"] = float(t_s2)
        if monitor is not None and hasattr(monitor, "record_step"):
            monitor.record_step(f"budget_{b_key}_stage2", t_s2)
        print(
            f"[P0#1] budget={b_key} stage=2 elapsed={t_s2:.1f}s total={time.perf_counter() - t_start:.1f}s",
            file=sys.stderr, flush=True,
        )
        stage2_by_budget[b_key] = {
            "layer_geometry": geom_rep,
            "gdn_and_full_attn_at_pivots": causal_suite["gdn_and_full_attn_at_pivots"],
            "logit_flip_attribution": causal_suite["logit_flip_attribution"],
        }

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
                    decode_logit_dtype=cfg.decode_logit_dtype,
                )
                gens = batched_generate_all_v80(
                    arm_dec,
                    prompts_all,
                    max_new_tokens=int(bud),
                    eos_token_id=eos_id,
                    batch_size=cfg.batch_size,
                    device=device,
                    dtype=dtype,
                    early_stop_check_every=cfg.early_stop_check_every,
                )
                arm_eval = evaluate_arm_traces_v80(gens, problems, tokenizer, budget=int(bud), eos_token_id=eos_id)
            macro_arms[arm_nm] = {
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
            arm_accs[arm_nm] = float(arm_eval["strict_accuracy"])
        t_s3 = time.perf_counter() - t3_0
        step_timings[f"budget_{b_key}_stage3_s"] = float(t_s3)
        if monitor is not None and hasattr(monitor, "record_step"):
            monitor.record_step(f"budget_{b_key}_stage3", t_s3)
        stage3_by_budget[b_key] = {
            "macro_swap_arms": macro_arms,
            "macro_swap_interaction": compute_macro_swap_interaction_v80(arm_accs),
            "surgical_patches": causal_suite["surgical_patches"],
            "single_layer_causal_sweep": causal_suite["single_layer_causal_sweep"],
        }
        step_timings[f"budget_{b_key}_s"] = float(time.perf_counter() - tb0)
        print(
            f"[P0#1] budget={b_key} stage=3 elapsed={t_s3:.1f}s budget_total={step_timings[f'budget_{b_key}_s']:.1f}s",
            file=sys.stderr, flush=True,
        )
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
                "stage1_dual_prefix_and_fcd": stage1_by_budget,
                "stage2_subspace_and_state_geometry": stage2_by_budget,
                "stage3_causal_localization": stage3_by_budget,
            }
            atomic_write_text(partial_p, dumps_strict_rfc8259(partial_rep, indent=2) + "\n")

    prov_kw = dict(provenance_kwargs or {})
    prov_kw.setdefault(
        "source_paths",
        ["src/chord_v80/reasoning_anatomy", "benchmarks/v7_0_transport/reasoning_trace_observatory_v80.py"],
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
