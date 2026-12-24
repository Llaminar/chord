# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resumable per-stage checkpointing & flush-safe Stage 2 runner for Reasoning-Trace Observatory (#2115)."""

from __future__ import annotations

from chord_v80.reasoning_anatomy_resume.arm_checkpoints import (
    CHECKPOINT_SCHEMA_V80,
    stage_arm_checkpoint_path_v80,
    stage_checkpoint_path_v80,
)
from chord_v80.reasoning_anatomy_resume.checkpoint_runner import (
    compute_stage_checkpoint_fingerprint_v80,
    deserialize_trace_bundle_v80,
    run_resumable_observatory_pipeline_v80,
    serialize_trace_bundle_v80,
)
from chord_v80.reasoning_anatomy_resume.cli import (
    audit_flush_safe_fakecuda_4dtype_v80,
    build_resumable_arg_parser_v80,
    run_resumable_live_hf_v80,
    run_resumable_observatory_cli_v80,
    run_resumable_self_test_v80,
    run_resumable_smoke_v80,
)
from chord_v80.reasoning_anatomy_resume.stage2_flush_safe import (
    collect_layer_geometry_flush_safe_gpu_v80,
    collect_layer_geometry_flush_safe_v80,
)

__all__ = [
    "CHECKPOINT_SCHEMA_V80",
    "audit_flush_safe_fakecuda_4dtype_v80",
    "build_resumable_arg_parser_v80",
    "collect_layer_geometry_flush_safe_gpu_v80",
    "collect_layer_geometry_flush_safe_v80",
    "compute_stage_checkpoint_fingerprint_v80",
    "deserialize_trace_bundle_v80",
    "run_resumable_live_hf_v80",
    "run_resumable_observatory_cli_v80",
    "run_resumable_observatory_pipeline_v80",
    "run_resumable_self_test_v80",
    "run_resumable_smoke_v80",
    "serialize_trace_bundle_v80",
    "stage_arm_checkpoint_path_v80",
    "stage_checkpoint_path_v80",
]
