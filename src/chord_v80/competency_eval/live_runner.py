# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fail-closed live CUDA entrypoint with real ``GPUMonitorThreadV80`` context manager (`P0.1`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    CompetencyBridgeConfigV80,
    DecodeBackendV80,
    load_bucket_calibration_table_v80,
    resolve_decode_backend_v80,
)
from chord_v80.competency_eval.hf_loaders import (
    load_arc_challenge_dataset_v80,
    load_gsm8k_dataset_v80,
    load_hf_model_and_tokenizer_v80,
    load_humaneval_dataset_v80,
    load_ifeval_dataset_v80,
    load_math500_dataset_v80,
    load_mmlu_dataset_v80,
    load_multidoc_qa_dataset_v80,
)
from chord_v80.competency_eval.runner import (
    CompetencyDatasetsV80,
    CompetencySuiteConfigV80,
    _flush_partial_checkpoint_v80,
    _partial_checkpoint_path_v80,
    _summarize_gpu_monitor_v80,
    _validate_suite_config_v80,
    run_paired_competency_suite_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80


def run_live_hf_competency_v80(
    *,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    model_revision: str | None = None,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    config: CompetencySuiteConfigV80 | None = None,
    calib_table_path: Path | None = None,
    dataset_revisions: Mapping[str, str] | None = None,
    humaneval_n: int | None = None,
    gsm8k_n: int | None = 200,
    math_n: int | None = 200,
    mmlu_n: int | None = 400,
    arc_n: int | None = None,
    ifeval_n: int | None = None,
    multidoc_n: int | None = 16,
    load_dataset_fn: Callable[..., Any] | None = None,
    auto_model_cls: Any | None = None,
    auto_tokenizer_cls: Any | None = None,
    backend: DecodeBackendV80 | None = None,
) -> dict[str, Any]:
    """Fail-closed live CUDA entrypoint running unmodified Dense vs. Transpiled Chord on HF checkpoint."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"Rule 1 fail-closed: --live-hf requires an active CUDA GPU (got device={device!r}, "
            f"cuda_available={torch.cuda.is_available()})"
        )
    base_cfg = config or CompetencySuiteConfigV80()
    if base_cfg.strict_stop_and_fix is not True:
        raise ValueError("Rule 3 fail-closed: --live-hf requires strict_stop_and_fix=True (`P0.1`)")
    bridge_cfg = base_cfg.bridge_config
    cal_sha = base_cfg.calib_table_sha256
    if calib_table_path is not None:
        cal_tbl, cal_sha = load_bucket_calibration_table_v80(calib_table_path)
        b_fields = {f: getattr(bridge_cfg, f) for f in bridge_cfg.__dataclass_fields__}
        b_fields["calib_table"] = cal_tbl
        bridge_cfg = CompetencyBridgeConfigV80(**b_fields)
    out_path = base_cfg.output_path or Path("transpiled_competency_live_result.json")
    s_fields = {f: getattr(base_cfg, f) for f in base_cfg.__dataclass_fields__}
    s_fields.update(
        bridge_config=bridge_cfg,
        calib_table_sha256=cal_sha,
        require_calibrated_a8=True,
        output_path=out_path,
    )
    suite_cfg = CompetencySuiteConfigV80(**s_fields)
    _validate_suite_config_v80(suite_cfg)

    resolved_backend = backend if backend is not None else resolve_decode_backend_v80(require_live=True)
    if not resolved_backend.is_live_bridge_decode:
        raise RuntimeError("Rule 1 fail-closed: --live-hf requires live chord_v80.dense_bridge_decode (zero fallback)")

    model, tokenizer, resolved_rev = load_hf_model_and_tokenizer_v80(
        model_id,
        model_revision=model_revision,
        device=str(dev),
        dtype_str=dtype_str,
        auto_model_cls=auto_model_cls,
        auto_tokenizer_cls=auto_tokenizer_cls,
    )
    p_set = set(suite_cfg.pillars)
    ld = load_dataset_fn
    d_revs = dict(dataset_revisions or {})
    pinned_revs: dict[str, str] = {}
    datasets = CompetencyDatasetsV80(
        humaneval=load_humaneval_dataset_v80(
            max_problems=humaneval_n, revision=d_revs.get("openai/openai_humaneval"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "humaneval" in p_set else (),
        gsm8k=load_gsm8k_dataset_v80(
            max_problems=gsm8k_n, revision=d_revs.get("openai/gsm8k"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "gsm8k" in p_set else (),
        math500=load_math500_dataset_v80(
            max_problems=math_n, revision=d_revs.get("HuggingFaceH4/MATH-500"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "math500" in p_set else (),
        mmlu=load_mmlu_dataset_v80(
            max_items=mmlu_n, revision=d_revs.get("cais/mmlu"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "mmlu" in p_set else (),
        arc_challenge=load_arc_challenge_dataset_v80(
            max_items=arc_n, revision=d_revs.get("allenai/ai2_arc"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "arc_challenge" in p_set else (),
        ifeval=load_ifeval_dataset_v80(
            max_prompts=ifeval_n, revision=d_revs.get("google/IFEval"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "ifeval" in p_set else (),
        multidoc_qa_sources=load_multidoc_qa_dataset_v80(
            max_items=multidoc_n, revision=d_revs.get("hotpotqa/hotpot_qa"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "long_context" in p_set else None,
    )

    with GPUMonitorThreadV80(
        interval_s=float(suite_cfg.monitor_interval_s),
        strict_stop_and_fix=bool(suite_cfg.strict_stop_and_fix),
    ) as mon:
        res = run_paired_competency_suite_v80(
            model,
            tokenizer,
            datasets,
            config=suite_cfg,
            backend=resolved_backend,
            device=dev,
            model_id=model_id,
            model_revision=resolved_rev,
            dtype_str=dtype_str,
            dataset_revisions=pinned_revs,
            gpu_monitor=mon,
            synthetic_verification_only=False,
        )
    # Attach post-exit monitor summary (monitor thread is now joined!) and fail closed if triggered (`P0.1`/`P2.5`)
    res["gpu_monitor"] = _summarize_gpu_monitor_v80(mon)
    if bool(mon.stop_and_fix_triggered):
        res["status"] = "aborted_stop_and_fix"
        res["free_generation_evidence"] = None
        res["free_generation_evidence_by_arm"] = {}
        _flush_partial_checkpoint_v80(_partial_checkpoint_path_v80(suite_cfg.output_path), res)
        atomic_write_text(out_path, dumps_strict_rfc8259(res) + "\n")
        raise RuntimeError(
            f"Rule 3 STOP-AND-FIX triggered during live evaluation/finalization: {list(mon.stop_and_fix_alerts)!r}"
        )
    _flush_partial_checkpoint_v80(_partial_checkpoint_path_v80(suite_cfg.output_path), res)
    atomic_write_text(out_path, dumps_strict_rfc8259(res) + "\n")
    return res
