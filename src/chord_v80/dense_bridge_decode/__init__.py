# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stateful ``O(log T)`` Minimax Dyadic Bridge prefill & decode engine for long-context GQA LLMs (up to 32K)."""

from __future__ import annotations

from chord_v80.dense_bridge_decode.cache import (
    IncrementalDyadicBridgeCacheV80,
    IncrementalLayerTreeStateV80,
)
from chord_v80.dense_bridge_decode.config import (
    RETRIEVAL_MODE_M66_V80,
    RETRIEVAL_MODE_M67_M68_V80,
    SUPPORTED_DECODE_ARMS_V80,
    SUPPORTED_RETRIEVAL_MODES_V80,
    BridgeDecodeConfigV80,
    estimate_state_memory_bytes_v80,
)
from chord_v80.dense_bridge_decode.frontier_ops import run_incremental_bridge_attn_v80
from chord_v80.dense_bridge_decode.generation import (
    generate_batched_v80,
    score_choices_batched_v80,
)
from chord_v80.dense_bridge_decode.hf_transpiler import (
    TranspiledQwen2ChordWrapperV80,
    transpile_qwen2_to_chord_bridge_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_frontier import (
    M67M68TreeSidecarV80,
    get_or_create_m67_m68_sidecar_v80,
    select_frontier_m67_m68_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_math import (
    M68TailCertV80,
    RoPEPlaneSpecV80,
    build_m67_level_bands_v80,
    build_rope_plane_spec_v80,
    compute_m68_kkt_head_budgets_v80,
    compute_m68_tail_cert_v80,
    eval_m67_u67_enclosures_v80,
    eval_m68_bennett_closed_moments_v80,
    extract_plane_pairs_v80,
    phi68_bennett_v80,
    rotate_plane_pairs_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_runtime import (
    eval_bridge_attn_m67_m68_core_v80,
    run_bridge_attn_m67_m68_v80,
)
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    FrontierTelemetryV80,
    compute_optimal_head_budgets_v80,
    evaluate_stochastic_parity_v80,
    validate_budget_policy_v80,
)
from chord_v80.dense_bridge_decode.triton_batch_invariant_ops import (
    TRITON_BI_KERNEL_SRC,
    can_use_triton_bi_v80,
    measure_batch_drift_bound_v80,
    triton_bi_linear_v80,
    triton_bi_rmsnorm_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_kernels import (
    TRITON_DECODE_KERNEL_SRC,
    can_use_triton_decode_v80,
    clear_decode_cuda_graph_cache_v80,
    minimax_decode_bridge_attn_v80,
)
from chord_v80.dense_bridge_decode.triton_frontier_ops import triton_select_frontier_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import (
    TRITON_FRONTIER_KERNEL_SRC,
    can_use_triton_frontier_v80,
    frontier_workspace_dims_v80,
    tau_wake_to_thresh_lo_f32_v80,
)
from chord_v80.dense_bridge_decode.triton_kernel_selftest_v80 import run_kernel_self_test_v80
from chord_v80.dense_bridge_decode.triton_mtp_ops import (
    triton_mtp_predict_hidden_all_v80,
    triton_mtp_sliced_logits_all_v80,
)
from chord_v80.dense_bridge_decode.triton_mtp_src import (
    TRITON_MTP_KERNEL_SRC,
    can_use_triton_mtp_v80,
)
from chord_v80.dense_bridge_decode.triton_resident_attn_ops import (
    clear_k2_workspace_cache_v80,
    triton_k2_resident_attn_v80,
)
from chord_v80.dense_bridge_decode.triton_resident_attn_src import (
    TRITON_K2_RESIDENT_ATTN_SRC,
    can_use_triton_k2_v80,
)
from chord_v80.dense_bridge_decode.triton_rope_append_ops import (
    triton_append_kv_masked_v80,
    triton_fused_rope_append_kv_v80,
    triton_rollback_kv_tree_v80,
)
from chord_v80.dense_bridge_decode.triton_rope_append_src import (
    TRITON_ROPE_APPEND_SRC,
    can_use_triton_rope_append_v80,
)
from chord_v80.dense_bridge_decode.triton_sampling_ops import (
    SamplingConfigV80,
    SamplingResultV80,
    SpecVerifyResultV80,
    philox4x32_10_u32_v80,
    philox_uniform_v80,
    sample_from_hidden_v80,
    spec_verify_analytical_emitted_law_v80,
    triton_sample_next_token_v80,
    triton_spec_verify_sample_v80,
)
from chord_v80.dense_bridge_decode.triton_sampling_src import (
    TRITON_SAMPLING_KERNEL_SRC,
    can_use_triton_sampling_v80,
)
from chord_v80.dense_bridge_decode.triton_tree_ops import (
    triton_append_kv_step1_v80,
    triton_compute_leaf_range_v80,
    triton_merge_parent_range_v80,
)
from chord_v80.dense_bridge_decode.triton_tree_src import (
    TRITON_TREE_KERNEL_SRC,
    can_use_triton_tree_v80,
)

__all__ = [
    "BUDGET_POLICY_OPTIMAL_V80",
    "BUDGET_POLICY_UNIFORM_V80",
    "RETRIEVAL_MODE_M66_V80",
    "RETRIEVAL_MODE_M67_M68_V80",
    "SUPPORTED_DECODE_ARMS_V80",
    "SUPPORTED_RETRIEVAL_MODES_V80",
    "TRITON_BI_KERNEL_SRC",
    "TRITON_DECODE_KERNEL_SRC",
    "TRITON_FRONTIER_KERNEL_SRC",
    "TRITON_K2_RESIDENT_ATTN_SRC",
    "TRITON_MTP_KERNEL_SRC",
    "TRITON_ROPE_APPEND_SRC",
    "TRITON_SAMPLING_KERNEL_SRC",
    "TRITON_TREE_KERNEL_SRC",
    "BridgeDecodeConfigV80",
    "FrontierTelemetryV80",
    "IncrementalDyadicBridgeCacheV80",
    "IncrementalLayerTreeStateV80",
    "M67M68TreeSidecarV80",
    "M68TailCertV80",
    "RoPEPlaneSpecV80",
    "SamplingConfigV80",
    "SamplingResultV80",
    "SpecVerifyResultV80",
    "TranspiledQwen2ChordWrapperV80",
    "build_m67_level_bands_v80",
    "build_rope_plane_spec_v80",
    "can_use_triton_bi_v80",
    "can_use_triton_decode_v80",
    "can_use_triton_frontier_v80",
    "can_use_triton_k2_v80",
    "can_use_triton_mtp_v80",
    "can_use_triton_rope_append_v80",
    "can_use_triton_sampling_v80",
    "can_use_triton_tree_v80",
    "clear_decode_cuda_graph_cache_v80",
    "clear_k2_workspace_cache_v80",
    "compute_m68_kkt_head_budgets_v80",
    "compute_m68_tail_cert_v80",
    "compute_optimal_head_budgets_v80",
    "estimate_state_memory_bytes_v80",
    "eval_bridge_attn_m67_m68_core_v80",
    "eval_m67_u67_enclosures_v80",
    "eval_m68_bennett_closed_moments_v80",
    "evaluate_stochastic_parity_v80",
    "extract_plane_pairs_v80",
    "frontier_workspace_dims_v80",
    "generate_batched_v80",
    "get_or_create_m67_m68_sidecar_v80",
    "measure_batch_drift_bound_v80",
    "minimax_decode_bridge_attn_v80",
    "phi68_bennett_v80",
    "philox4x32_10_u32_v80",
    "philox_uniform_v80",
    "rotate_plane_pairs_v80",
    "run_bridge_attn_m67_m68_v80",
    "run_incremental_bridge_attn_v80",
    "run_kernel_self_test_v80",
    "sample_from_hidden_v80",
    "score_choices_batched_v80",
    "select_frontier_m67_m68_v80",
    "spec_verify_analytical_emitted_law_v80",
    "tau_wake_to_thresh_lo_f32_v80",
    "transpile_qwen2_to_chord_bridge_v80",
    "triton_append_kv_masked_v80",
    "triton_append_kv_step1_v80",
    "triton_bi_linear_v80",
    "triton_bi_rmsnorm_v80",
    "triton_compute_leaf_range_v80",
    "triton_fused_rope_append_kv_v80",
    "triton_k2_resident_attn_v80",
    "triton_merge_parent_range_v80",
    "triton_mtp_predict_hidden_all_v80",
    "triton_mtp_sliced_logits_all_v80",
    "triton_rollback_kv_tree_v80",
    "triton_sample_next_token_v80",
    "triton_select_frontier_v80",
    "triton_spec_verify_sample_v80",
    "validate_budget_policy_v80",
]
