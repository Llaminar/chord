# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Paired Dense vs. Transpiled Chord competency orchestrator with real Rule 3 monitoring & Gate 11."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    CompetencyBridgeConfigV80,
    DecodeBackendV80,
    compute_calibration_table_sha256_v80,
    prepare_calibration_table_for_model_v80,
    verify_transpiled_wrapper_config_v80,
)
from chord_v80.competency_eval.humaneval_eval import (
    HumanEvalProblemV80,
    evaluate_humaneval_v80,
    format_humaneval_prompt_v80,
)
from chord_v80.competency_eval.ifeval_eval import IFEvalPromptV80, evaluate_ifeval_v80
from chord_v80.competency_eval.long_context_eval import (
    DEFAULT_CONTEXT_LENGTHS_V80,
    MultiDocQaSourceV80,
    build_long_context_suite_for_length_v80,
    evaluate_long_context_length_v80,
)
from chord_v80.competency_eval.math_eval import (
    MathProblemV80,
    evaluate_gsm8k_v80,
    evaluate_math500_v80,
    format_gsm8k_prompt_v80,
    format_math500_prompt_v80,
)
from chord_v80.competency_eval.mc_eval import MultipleChoiceItemV80, evaluate_multiple_choice_v80
from chord_v80.competency_eval.stats_and_gates import (
    SUPPORTED_BRIDGE_ARMS_V80,
    build_gate11_free_generation_evidence_v80,
    compute_paired_binary_summary_v80,
    compute_paired_continuous_summary_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

COMPETENCY_EVAL_SCHEMA_V80 = "chord.v8_0.transpiled_competency_bench.v1"
CANONICAL_PILLARS_V80: tuple[str, ...] = (
    "humaneval", "gsm8k", "math500", "mmlu", "arc_challenge", "ifeval", "long_context",
)
_FREE_GEN_BENCHMARKS: tuple[str, ...] = ("humaneval", "gsm8k", "math500", "ifeval")


@dataclass(frozen=True)
class CompetencyDatasetsV80:
    """Container holding prepared benchmark datasets for paired Dense vs. Chord evaluation."""

    humaneval: Sequence[HumanEvalProblemV80] = ()
    gsm8k: Sequence[MathProblemV80] = ()
    math500: Sequence[MathProblemV80] = ()
    mmlu: Sequence[MultipleChoiceItemV80] = ()
    arc_challenge: Sequence[MultipleChoiceItemV80] = ()
    ifeval: Sequence[IFEvalPromptV80] = ()
    multidoc_qa_sources: Sequence[MultiDocQaSourceV80] | None = None


@dataclass(frozen=True)
class CompetencySuiteConfigV80:
    """Configuration for paired Dense vs. Transpiled Chord 5-pillar + 2K->32K evaluation."""

    pillars: tuple[str, ...] = CANONICAL_PILLARS_V80
    arms: tuple[str, ...] = ("A7",)
    context_lengths: tuple[int, ...] = DEFAULT_CONTEXT_LENGTHS_V80
    batch_size: int = 4
    long_context_batch_size: int = 1
    max_new_tokens_code: int = 512
    max_new_tokens_math: int = 512
    max_new_tokens_ifeval: int = 512
    max_new_tokens_long_context: int = 32
    profile_decode_tokens: int = 32
    long_context_n_per_task: int = 5
    humaneval_timeout_sec: float = 3.0
    humaneval_memory_mb: int = 512
    vocab_chunk_size: int = 4096
    seed: int = 20260901
    n_bootstrap: int = 2000
    bridge_config: CompetencyBridgeConfigV80 = field(default_factory=CompetencyBridgeConfigV80)
    calib_table_sha256: str | None = None
    require_calibrated_a8: bool = False
    output_path: Path | None = None
    monitor_interval_s: float = 10.0
    strict_stop_and_fix: bool = True


def _partial_checkpoint_path_v80(output_path: Path | None) -> Path | None:
    return None if output_path is None else (output_path.parent / f"{output_path.stem}.partial.json")


def _flush_partial_checkpoint_v80(partial_path: Path | None, payload: Mapping[str, Any]) -> None:
    if partial_path is not None:
        atomic_write_text(partial_path, dumps_strict_rfc8259(dict(payload)) + "\n")


def _safe_ratio_v80(num: float, den: float) -> float | None:
    return None if den <= 0.0 else (float(num) / float(den))


def _resolve_pad_token_id_v80(tokenizer: Any) -> int:
    """Resolve pad_token_id without treating ``0`` as falsy (`P1.3`)."""
    raw_pad = getattr(tokenizer, "pad_token_id", None)
    if raw_pad is not None and type(raw_pad) is not bool:
        return int(raw_pad)
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if raw_eos is not None and type(raw_eos) is not bool:
        return int(raw_eos)
    return 0


def _summarize_gpu_monitor_v80(mon: GPUMonitorThreadV80) -> dict[str, Any]:
    """Extract strict RFC-8259 summary telemetry from real ``GPUMonitorThreadV80`` (`P0.1`)."""
    samples = list(mon.samples)
    gpu_utils = [float(s["gpu_util_pct"]) for s in samples if s.get("available") and s.get("gpu_util_pct") is not None]
    vrams = [float(s["vram_used_mib"]) for s in samples if s.get("available") and s.get("vram_used_mib") is not None]
    return {
        "samples_count": len(samples),
        "step_timings": list(mon.step_timings),
        "stop_and_fix_triggered": bool(mon.stop_and_fix_triggered),
        "stop_and_fix_alerts": list(mon.stop_and_fix_alerts),
        "mean_gpu_util_pct": (sum(gpu_utils) / float(len(gpu_utils))) if gpu_utils else None,
        "max_vram_used_mib": max(vrams) if vrams else None,
    }


def _assert_monitor_healthy_v80(
    mon: GPUMonitorThreadV80 | None, stage: str, *, state: dict[str, Any],
    partial_path: Path | None, output_path: Path | None,
) -> None:
    if mon is not None and bool(mon.stop_and_fix_triggered):
        state.update(
            status="aborted_stop_and_fix", free_generation_evidence=None,
            free_generation_evidence_by_arm={}, gpu_monitor=_summarize_gpu_monitor_v80(mon),
        )
        _flush_partial_checkpoint_v80(partial_path, state)
        if output_path is not None:
            atomic_write_text(output_path, dumps_strict_rfc8259(state) + "\n")
        raise RuntimeError(f"Rule 3 STOP-AND-FIX triggered at {stage}: {list(mon.stop_and_fix_alerts)!r}")


def _wrap_backend_with_monitor_v80(
    backend: DecodeBackendV80, mon: GPUMonitorThreadV80 | None, check_fn: Callable[[str], None]
) -> DecodeBackendV80:
    if mon is None:
        return backend

    def _gen(*a: Any, **kw: Any) -> dict[str, Any]:
        check_fn("batch:generate:pre")
        out = backend.generate_fn(*a, **kw)
        check_fn("batch:generate:post")
        return out

    def _score(*a: Any, **kw: Any) -> Any:
        check_fn("batch:score_choices:pre")
        out = backend.score_choices_fn(*a, **kw)
        check_fn("batch:score_choices:post")
        return out

    return DecodeBackendV80(
        name=backend.name, is_live_bridge_decode=backend.is_live_bridge_decode,
        config_cls=backend.config_cls, transpile_fn=backend.transpile_fn, generate_fn=_gen, score_choices_fn=_score,
    )


def _dataset_split_descriptors_v80(datasets: CompetencyDatasetsV80) -> dict[str, Any]:
    """Build deterministic full-content dataset split payload for ``build_run_provenance_v80`` (`P1.1`)."""
    splits: dict[str, Any] = {}
    if datasets.humaneval:
        splits["humaneval"] = [
            [p.task_id, p.prompt, p.test, p.entry_point, p.canonical_solution] for p in datasets.humaneval
        ]
    if datasets.gsm8k:
        splits["gsm8k"] = [[p.problem_id, p.question, p.gold_answer] for p in datasets.gsm8k]
    if datasets.math500:
        splits["math500"] = [[p.problem_id, p.question, p.gold_answer, p.level, p.subject] for p in datasets.math500]
    if datasets.mmlu:
        splits["mmlu"] = [
            [it.item_id, it.subject, it.prompt, list(it.choice_texts), it.gold_index] for it in datasets.mmlu
        ]
    if datasets.arc_challenge:
        splits["arc_challenge"] = [
            [it.item_id, it.prompt, list(it.choice_texts), it.gold_index] for it in datasets.arc_challenge
        ]
    if datasets.ifeval:
        splits["ifeval"] = [
            [p.key, p.prompt, list(p.instruction_id_list), list(p.kwargs_list)] for p in datasets.ifeval
        ]
    if datasets.multidoc_qa_sources:
        splits["multidoc_qa"] = [
            [s.qa_id, s.question, list(s.gold_answers), list(s.supporting_docs), list(s.distractor_docs)]
            for s in datasets.multidoc_qa_sources
        ]
    return splits


def _strip_raw_outcomes_for_report_v80(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in ("outcomes", "instruction_outcomes", "f1_scores", "per_problem")}


def _compute_pillar_seq_cap_v80(
    pillar: str, tokenizer: Any, datasets: CompetencyDatasetsV80, config: CompetencySuiteConfigV80,
    model: Any | None = None,
) -> int:
    """Compute exact per-pillar cache capacity & enforce ``max_position_embeddings`` (`P1.3`)."""
    if pillar == "humaneval":
        max_p = max((len(tokenizer.encode(format_humaneval_prompt_v80(p))) for p in datasets.humaneval), default=0)
        req, headroom = max_p + int(config.max_new_tokens_code), 32
    elif pillar == "gsm8k":
        max_p = max((len(tokenizer.encode(format_gsm8k_prompt_v80(p.question))) for p in datasets.gsm8k), default=0)
        req, headroom = max_p + int(config.max_new_tokens_math), 32
    elif pillar == "math500":
        max_p = max((len(tokenizer.encode(format_math500_prompt_v80(p.question))) for p in datasets.math500), default=0)
        req, headroom = max_p + int(config.max_new_tokens_math), 32
    elif pillar == "ifeval":
        max_p = max((len(tokenizer.encode(p.prompt)) for p in datasets.ifeval), default=0)
        req, headroom = max_p + int(config.max_new_tokens_ifeval), 32
    elif pillar in ("mmlu", "arc_challenge"):
        mc_items = datasets.mmlu if pillar == "mmlu" else datasets.arc_challenge
        req = max(
            (len(tokenizer.encode(it.prompt)) + max(len(tokenizer.encode(c)) for c in it.choice_texts)
             for it in mc_items),
            default=0,
        )
        headroom = 16
    else:
        raise ValueError(f"Unknown pillar: {pillar!r}")
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if type(max_pos) is int and max_pos > 0:
        if req > max_pos:
            raise ValueError(
                f"Pillar {pillar!r} required length ({req}) exceeds max_position_embeddings={max_pos} (`P1.3`)"
            )
        cap = min(req + headroom, max_pos)
        if pillar in ("mmlu", "arc_challenge") and max_pos >= 2048:
            cap = min(max(2048, 1 << max(1, cap - 1).bit_length()), max_pos)
        return cap
    return req + headroom


def _run_with_optional_arm_v80(
    model: Any, backend: DecodeBackendV80, arm: str | None, bridge_cfg: CompetencyBridgeConfigV80,
    fn: Callable[[bool], dict[str, Any]], *, device: str | torch.device = "cpu",
    step_max_seq_len: int | None = None, require_calibrated_a8: bool = False,
    expected_calib_sha256: str | None = None,
) -> dict[str, Any]:
    if arm is None:
        if getattr(model, "_chord_bridge_wrapper", None) is not None:
            raise RuntimeError("Dense evaluation attempted while _chord_bridge_wrapper is still attached")
        return fn(False)
    arm_cfg = bridge_cfg.with_arm(arm, max_seq_len=step_max_seq_len)
    decode_cfg = arm_cfg.to_decode_config(backend.config_cls) if backend.is_live_bridge_decode else arm_cfg
    with backend.transpile_fn(model, config=decode_cfg):
        v_kw: dict[str, Any] = {
            "device": device, "require_calibrated_a8": require_calibrated_a8,
            "expected_calib_sha256": expected_calib_sha256,
        }
        verify_transpiled_wrapper_config_v80(model, arm, arm_cfg, **v_kw)
        res = fn(True)
        verify_transpiled_wrapper_config_v80(model, arm, arm_cfg, **v_kw)
        return res


def _compare_efficiency_v80(dense_eff: Mapping[str, Any], chord_eff: Mapping[str, Any]) -> dict[str, Any]:
    d_pre, c_pre = float(dense_eff["prefill_ms"]), float(chord_eff["prefill_ms"])
    d_tps, c_tps = float(dense_eff["decode_tok_per_s"]), float(chord_eff["decode_tok_per_s"])
    d_mem, c_mem = float(dense_eff["peak_vram_gib"]), float(chord_eff["peak_vram_gib"])
    d_st, c_st = float(dense_eff["state_vram_gib"]), float(chord_eff["state_vram_gib"])
    return {
        "dense": dict(dense_eff), "chord": dict(chord_eff),
        "prefill_speedup_vs_dense": _safe_ratio_v80(d_pre, c_pre),
        "decode_tps_ratio_vs_dense": _safe_ratio_v80(c_tps, d_tps),
        "vram_saving_gib": d_mem - c_mem, "peak_vram_ratio_vs_dense": _safe_ratio_v80(c_mem, d_mem),
        "state_vram_saving_gib": d_st - c_st, "state_vram_ratio_vs_dense": _safe_ratio_v80(c_st, d_st),
    }


def _evaluate_single_pillar_v80(
    pillar: str, model: Any, tokenizer: Any, datasets: CompetencyDatasetsV80, backend: DecodeBackendV80,
    config: CompetencySuiteConfigV80, device: torch.device, pad_token_id: int, *, expect_transpiled: bool,
) -> dict[str, Any]:
    common: dict[str, Any] = {
        "batch_size": config.batch_size, "device": device, "pad_token_id": pad_token_id,
        "vocab_chunk_size": config.vocab_chunk_size,
    }
    if pillar == "humaneval":
        return evaluate_humaneval_v80(
            model, tokenizer, datasets.humaneval, generate_fn=backend.generate_fn,
            max_new_tokens=config.max_new_tokens_code, timeout_sec=config.humaneval_timeout_sec,
            memory_mb=config.humaneval_memory_mb, expect_transpiled=expect_transpiled, **common,
        )
    if pillar == "gsm8k":
        return evaluate_gsm8k_v80(
            model, tokenizer, datasets.gsm8k, generate_fn=backend.generate_fn,
            max_new_tokens=config.max_new_tokens_math, expect_transpiled=expect_transpiled, **common,
        )
    if pillar == "math500":
        return evaluate_math500_v80(
            model, tokenizer, datasets.math500, generate_fn=backend.generate_fn,
            max_new_tokens=config.max_new_tokens_math, expect_transpiled=expect_transpiled, **common,
        )
    if pillar == "mmlu":
        return evaluate_multiple_choice_v80(
            model, tokenizer, datasets.mmlu, benchmark_name="mmlu",
            score_choices_fn=backend.score_choices_fn, length_normalize=False, **common,
        )
    if pillar == "arc_challenge":
        return evaluate_multiple_choice_v80(
            model, tokenizer, datasets.arc_challenge, benchmark_name="arc_challenge",
            score_choices_fn=backend.score_choices_fn, length_normalize=True, **common,
        )
    if pillar == "ifeval":
        return evaluate_ifeval_v80(
            model, tokenizer, datasets.ifeval, generate_fn=backend.generate_fn,
            max_new_tokens=config.max_new_tokens_ifeval, expect_transpiled=expect_transpiled, **common,
        )
    raise ValueError(f"Unknown pillar: {pillar!r}")


def _validate_suite_config_v80(config: CompetencySuiteConfigV80) -> None:
    if not config.arms:
        raise ValueError("config.arms must contain at least one bridge arm (e.g. ('A7',))")
    if len(set(config.arms)) != len(config.arms):
        raise ValueError(f"Duplicate arms are forbidden (`P0.3`): {config.arms!r}")
    bad_arms = [a for a in config.arms if a not in SUPPORTED_BRIDGE_ARMS_V80]
    if bad_arms:
        raise ValueError(f"Unsupported arms {bad_arms!r}; expected subset of {SUPPORTED_BRIDGE_ARMS_V80}")
    if len(set(config.pillars)) != len(config.pillars):
        raise ValueError(f"Duplicate pillars are forbidden (`P0.3`): {config.pillars!r}")
    invalid_p = [p for p in config.pillars if p not in CANONICAL_PILLARS_V80]
    if invalid_p:
        raise ValueError(f"Unsupported pillars {invalid_p!r}; expected subset of {CANONICAL_PILLARS_V80}")
    if len(set(int(c) for c in config.context_lengths)) != len(config.context_lengths):
        raise ValueError(f"Duplicate context_lengths are forbidden (`P0.3`): {config.context_lengths!r}")
    if "long_context" in config.pillars and not config.context_lengths:
        raise ValueError("context_lengths must be non-empty when 'long_context' pillar is selected")
    if config.require_calibrated_a8 and ("A8" in config.arms) and config.bridge_config.calib_table is None:
        raise ValueError("Arm A8 requires a fitted BucketCalibrationTableV80 (`--calib-table`, `P0.3`)")


def run_paired_competency_suite_v80(
    model: Any, tokenizer: Any, datasets: CompetencyDatasetsV80, *, config: CompetencySuiteConfigV80,
    backend: DecodeBackendV80, device: str | torch.device = "cpu", model_id: str = "synthetic",
    model_revision: str = "synthetic", dtype_str: str = "float32", dataset_revisions: Mapping[str, str] | None = None,
    gpu_monitor: GPUMonitorThreadV80 | None = None, synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Run paired Dense vs. Transpiled Chord across all selected pillars + 2K->32K context ladder."""
    _validate_suite_config_v80(config)
    t_start = time.perf_counter()
    dev = torch.device(device)
    pad_id = _resolve_pad_token_id_v80(tokenizer)
    partial_path = _partial_checkpoint_path_v80(config.output_path)

    eff_bridge_cfg = config.bridge_config
    if config.calib_table_sha256 is not None and eff_bridge_cfg.calib_table is None:
        raise ValueError("calib_table_sha256 supplied without a fitted calib_table (`P0.3`)")
    eff_cal_sha: str | None = None
    if ("A8" in config.arms) and (eff_bridge_cfg.calib_table is not None):
        cal_ready = prepare_calibration_table_for_model_v80(eff_bridge_cfg.calib_table, model, dev)
        actual_sha = compute_calibration_table_sha256_v80(cal_ready)
        if config.calib_table_sha256 is not None and config.calib_table_sha256.strip().lower() != actual_sha:
            raise ValueError(
                f"calib_table_sha256 ({config.calib_table_sha256!r}) mismatches prepared table ({actual_sha}) (`P0.3`)"
            )
        eff_cal_sha = actual_sha
        b_fields = {f: getattr(eff_bridge_cfg, f) for f in eff_bridge_cfg.__dataclass_fields__}
        b_fields["calib_table"] = cal_ready
        eff_bridge_cfg = CompetencyBridgeConfigV80(**b_fields)

    provenance = build_run_provenance_v80(
        source_paths=(Path(__file__).resolve().parent,), model_id=str(model_id), model_revision=str(model_revision),
        dataset_splits=_dataset_split_descriptors_v80(datasets), seeds={"suite_seed": int(config.seed)},
        extra={
            "schema_version": COMPETENCY_EVAL_SCHEMA_V80, "arms": list(config.arms), "dtype": str(dtype_str),
            "device": str(dev), "dataset_revisions": dict(dataset_revisions or {}),
            "calib_table_sha256": eff_cal_sha,
        },
    )

    state: dict[str, Any] = {
        "schema_version": COMPETENCY_EVAL_SCHEMA_V80, "synthetic_verification_only": bool(synthetic_verification_only),
        "status": "in_progress", "model_id": str(model_id), "model_revision": str(model_revision),
        "device": str(dev), "dtype": str(dtype_str), "backend": backend.name,
        "is_live_bridge_decode": bool(backend.is_live_bridge_decode), "arms": list(config.arms),
        "pillars_requested": list(config.pillars), "completed_steps": [], "benchmarks": {},
        "long_context": {"context_lengths": [], "by_length": {}}, "provenance": provenance,
    }

    def _check_mon(stage: str) -> None:
        _assert_monitor_healthy_v80(
            gpu_monitor, stage, state=state, partial_path=partial_path, output_path=config.output_path
        )

    def _record_step(stage_label: str, dt_s: float) -> None:
        if gpu_monitor is None:
            return
        try:
            gpu_monitor.record_step(stage_label, dt_s)
        except RuntimeError:
            _check_mon(f"record_step:{stage_label}")
            raise
        _check_mon(f"after:{stage_label}")

    backend = _wrap_backend_with_monitor_v80(backend, gpu_monitor, _check_mon)

    fg_dense_outcomes: dict[str, list[bool]] = {arm: [] for arm in config.arms}
    fg_chord_outcomes: dict[str, list[bool]] = {arm: [] for arm in config.arms}
    fg_per_bench: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in config.arms}
    max_free_gen_seq_len = 0
    max_any_seq_len = 0

    for pillar in config.pillars:
        if pillar == "long_context":
            continue
        _check_mon(f"before:benchmark:{pillar}")
        t_step = time.perf_counter()
        pillar_cap = _compute_pillar_seq_cap_v80(pillar, tokenizer, datasets, config, model=model)
        max_any_seq_len = max(max_any_seq_len, pillar_cap)
        if pillar in _FREE_GEN_BENCHMARKS:
            max_free_gen_seq_len = max(max_free_gen_seq_len, pillar_cap)
        def _eval_p(exp: bool, p: str = pillar) -> dict[str, Any]:
            return _evaluate_single_pillar_v80(
                p, model, tokenizer, datasets, backend, config, dev, pad_id, expect_transpiled=exp
            )

        dense_res = _run_with_optional_arm_v80(model, backend, None, eff_bridge_cfg, _eval_p, device=dev)
        _check_mon(f"benchmark:{pillar}:dense")
        arm_reports: dict[str, Any] = {}
        for arm in config.arms:
            chord_res = _run_with_optional_arm_v80(
                model, backend, arm, eff_bridge_cfg, _eval_p, device=dev, step_max_seq_len=pillar_cap,
                require_calibrated_a8=config.require_calibrated_a8,
                expected_calib_sha256=eff_cal_sha if arm == "A8" else None,
            )
            _check_mon(f"benchmark:{pillar}:{arm}")
            paired = compute_paired_binary_summary_v80(
                dense_res["outcomes"], chord_res["outcomes"],
                seed=config.seed, n_bootstrap=config.n_bootstrap, device=dev,
            )
            arm_rec: dict[str, Any] = {
                "metrics": _strip_raw_outcomes_for_report_v80(chord_res),
                "paired_vs_dense": paired,
            }
            if pillar == "ifeval":
                arm_rec["instruction_level_paired_vs_dense"] = compute_paired_binary_summary_v80(
                    dense_res["instruction_outcomes"], chord_res["instruction_outcomes"],
                    seed=config.seed + 7, n_bootstrap=config.n_bootstrap, device=dev,
                )
            arm_reports[arm] = arm_rec
            if pillar in _FREE_GEN_BENCHMARKS:
                fg_dense_outcomes[arm].extend(dense_res["outcomes"])
                fg_chord_outcomes[arm].extend(chord_res["outcomes"])
                fg_per_bench[arm][pillar] = {
                    "num_prompts": int(paired["num_items"]),
                    "dense_rate": float(paired["dense_rate"]),
                    "bridge_rate": float(paired["chord_rate"]),
                    "retention_ratio": paired["retention_ratio"],
                }

        state["benchmarks"][pillar] = {"dense": _strip_raw_outcomes_for_report_v80(dense_res), "arms": arm_reports}
        state["completed_steps"].append(f"benchmark:{pillar}")
        _record_step(f"benchmark:{pillar}", time.perf_counter() - t_step)
        _flush_partial_checkpoint_v80(partial_path, state)

    if "long_context" in config.pillars:
        max_pos_emb = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        decode_reserve = max(int(config.max_new_tokens_long_context), int(config.profile_decode_tokens))
        for ctx_len in config.context_lengths:
            _check_mon(f"before:long_context:{ctx_len}")
            t_step = time.perf_counter()
            c_total = int(ctx_len)
            if type(max_pos_emb) is int and c_total > max_pos_emb:
                raise ValueError(
                    f"Requested context_len={c_total} exceeds model max_position_embeddings={max_pos_emb} (`P1.3`)"
                )
            prompt_budget = c_total - decode_reserve
            if prompt_budget < 32:
                raise ValueError(f"context_len={c_total} too small for decode_reserve={decode_reserve}")
            max_free_gen_seq_len = max(max_free_gen_seq_len, c_total)
            max_any_seq_len = max(max_any_seq_len, c_total)
            task_items = build_long_context_suite_for_length_v80(
                tokenizer, context_len=prompt_budget, n_per_task=config.long_context_n_per_task,
                multidoc_sources=datasets.multidoc_qa_sources, seed=config.seed,
            )

            def _eval_lc(
                exp: bool, ti: dict[str, Any] = task_items, pb: int = prompt_budget, ct: int = c_total
            ) -> dict[str, Any]:
                return evaluate_long_context_length_v80(
                    model, tokenizer, ti, context_len=pb, generate_fn=backend.generate_fn,
                    batch_size=config.long_context_batch_size, max_new_tokens=config.max_new_tokens_long_context,
                    profile_decode_tokens=config.profile_decode_tokens, device=dev, pad_token_id=pad_id,
                    vocab_chunk_size=config.vocab_chunk_size, expect_transpiled=exp, target_total_len=ct,
                )

            dense_lc = _run_with_optional_arm_v80(model, backend, None, eff_bridge_cfg, _eval_lc, device=dev)
            _check_mon(f"long_context:{c_total}:dense")
            lc_arm_reports: dict[str, Any] = {}
            for arm in config.arms:
                chord_lc = _run_with_optional_arm_v80(
                    model, backend, arm, eff_bridge_cfg, _eval_lc, device=dev, step_max_seq_len=c_total,
                    require_calibrated_a8=config.require_calibrated_a8,
                    expected_calib_sha256=eff_cal_sha if arm == "A8" else None,
                )
                _check_mon(f"long_context:{c_total}:{arm}")
                per_task_paired: dict[str, Any] = {}
                for t_name in dense_lc["tasks"]:
                    d_t, c_t = dense_lc["tasks"][t_name], chord_lc["tasks"][t_name]
                    per_task_paired[t_name] = {
                        "exact_match_paired": compute_paired_binary_summary_v80(
                            d_t["outcomes"], c_t["outcomes"],
                            seed=config.seed + c_total, n_bootstrap=config.n_bootstrap, device=dev,
                        ),
                        "f1_paired": compute_paired_continuous_summary_v80(
                            d_t["f1_scores"], c_t["f1_scores"],
                            seed=config.seed + c_total + 13, n_bootstrap=config.n_bootstrap, device=dev,
                        ),
                    }
                ov_em = compute_paired_binary_summary_v80(
                    dense_lc["outcomes"], chord_lc["outcomes"],
                    seed=config.seed + c_total + 29, n_bootstrap=config.n_bootstrap, device=dev,
                )
                ov_f1 = compute_paired_continuous_summary_v80(
                    dense_lc["f1_scores"], chord_lc["f1_scores"],
                    seed=config.seed + c_total + 31, n_bootstrap=config.n_bootstrap, device=dev,
                )
                lc_arm_reports[arm] = {
                    "overall_exact_match": float(chord_lc["overall_exact_match"]),
                    "overall_f1": float(chord_lc["overall_f1"]),
                    "overall_em_paired_vs_dense": ov_em, "overall_f1_paired_vs_dense": ov_f1,
                    "per_task_paired": per_task_paired,
                    "efficiency_vs_dense": _compare_efficiency_v80(dense_lc["efficiency"], chord_lc["efficiency"]),
                }
                fg_dense_outcomes[arm].extend(dense_lc["outcomes"])
                fg_chord_outcomes[arm].extend(chord_lc["outcomes"])
                fg_per_bench[arm][f"long_context_{c_total}"] = {
                    "num_prompts": int(ov_em["num_items"]), "dense_rate": float(ov_em["dense_rate"]),
                    "bridge_rate": float(ov_em["chord_rate"]), "retention_ratio": ov_em["retention_ratio"],
                }

            state["long_context"]["context_lengths"].append(c_total)
            state["long_context"]["by_length"][str(c_total)] = {
                "dense": {
                    "target_context_len": c_total, "prompt_tokens": prompt_budget,
                    "overall_exact_match": float(dense_lc["overall_exact_match"]),
                    "overall_f1": float(dense_lc["overall_f1"]),
                    "tasks": {tn: _strip_raw_outcomes_for_report_v80(tv) for tn, tv in dense_lc["tasks"].items()},
                    "efficiency": dict(dense_lc["efficiency"]),
                },
                "arms": lc_arm_reports,
            }
            state["completed_steps"].append(f"long_context:{c_total}")
            _record_step(f"long_context:{c_total}", time.perf_counter() - t_step)
            _flush_partial_checkpoint_v80(partial_path, state)

    seq_len_bind = max(1, int(max_free_gen_seq_len if max_free_gen_seq_len > 0 else max_any_seq_len))
    gate11_by_arm: dict[str, Any] = {}
    for arm in config.arms:
        if fg_dense_outcomes[arm]:
            gate11_by_arm[arm] = build_gate11_free_generation_evidence_v80(
                **eff_bridge_cfg.with_arm(arm).to_gate11_binding(seq_len_bind),
                dense_outcomes=fg_dense_outcomes[arm], chord_outcomes=fg_chord_outcomes[arm],
                per_benchmark_rates=fg_per_bench[arm], verified_transpiled=True,
                calib_table_sha256=eff_cal_sha if arm == "A8" else None,
                seed=config.seed, n_bootstrap=config.n_bootstrap, device=dev,
            )

    _check_mon("before:final_checkpoint")
    primary_arm = "A8" if "A8" in gate11_by_arm else config.arms[0]
    bridge_bind = eff_bridge_cfg.with_arm(primary_arm).to_gate11_binding(seq_len_bind)
    if primary_arm == "A8" and eff_cal_sha is not None:
        bridge_bind["calib_table_sha256"] = eff_cal_sha
    state.update(
        status="completed", bridge_config=bridge_bind, free_generation_evidence_by_arm=gate11_by_arm,
        free_generation_evidence=gate11_by_arm.get(primary_arm), elapsed_sec=float(time.perf_counter() - t_start),
    )
    if gpu_monitor is not None:
        state["gpu_monitor"] = _summarize_gpu_monitor_v80(gpu_monitor)

    _flush_partial_checkpoint_v80(partial_path, state)
    if config.output_path is not None:
        atomic_write_text(config.output_path, dumps_strict_rfc8259(state) + "\n")
    _check_mon("after:final_checkpoint")
    return state
