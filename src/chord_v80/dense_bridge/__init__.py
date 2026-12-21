# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Stage 4 Minimax Positive Affine Exponential Dyadic Bridge (Lean Module #48)."""

from __future__ import annotations

from chord_v80.dense_bridge.adaptive_frontier import (
    AdaptiveFrontierV80,
    compute_exact_prefix_bounds_v80,
    select_adaptive_frontier_v80,
)
from chord_v80.dense_bridge.arms import (
    CANONICAL_BRIDGE_ARMS_V80,
    DEFAULT_WIDTH_BUCKET_EDGES_V80,
    SUBQUADRATIC_BRIDGE_ARMS_V80,
    BucketCalibrationTableV80,
    compute_bridge_arm_layer_output_v80,
    compute_bridge_needle_mass_v80,
    default_anchor_layers_v80,
    fit_layer_bucket_calibration_v80,
    positive_feature_state_attn_v80,
)
from chord_v80.dense_bridge.cli import (
    DENSE_BRIDGE_SCHEMA_V80,
    run_fakecuda_4dtype_bridge_audit_v80,
    run_live_hf_dense_bridge_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.dense_bridge.diagnostics import (
    compute_dense_vs_bridge_routing_tv_chunk_v80,
    evaluate_stage4_acceptance_gates_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    PerQueryCoverV80,
    build_dyadic_moment_tree_v80,
    build_per_query_cover_v80,
    compact_tree_slots_v80,
    compute_cell_enclosures_v80,
    evaluate_certificate_bounds_v80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
    minimax_fitted_score_v80,
    minimax_slope_v80,
    node_bytes_v80,
)
from chord_v80.dense_bridge.observatory import (
    fit_model_bucket_calibration_v80,
    run_dense_bridge_ablation_v80,
    verify_exact_cell_parity_v80,
)
from chord_v80.dense_bridge.tiled_bridge import (
    clear_a9_projection_cache_v80,
    compute_band_sink_local_exact_v80,
)
from chord_v80.dense_bridge.triton_bridge_kernels import (
    TRITON_BRIDGE_KERNEL_SRC,
    can_use_triton_bridge_v80,
    clear_bridge_cuda_graph_cache_v80,
    minimax_dyadic_bridge_attn_v80,
    run_chunked_minimax_bridge_v80,
)

__all__ = [
    "CANONICAL_BRIDGE_ARMS_V80",
    "DEFAULT_WIDTH_BUCKET_EDGES_V80",
    "DENSE_BRIDGE_SCHEMA_V80",
    "SUBQUADRATIC_BRIDGE_ARMS_V80",
    "TRITON_BRIDGE_KERNEL_SRC",
    "AdaptiveFrontierV80",
    "BucketCalibrationTableV80",
    "DyadicMomentTreeV80",
    "PerQueryCoverV80",
    "build_dyadic_moment_tree_v80",
    "build_per_query_cover_v80",
    "can_use_triton_bridge_v80",
    "clear_a9_projection_cache_v80",
    "clear_bridge_cuda_graph_cache_v80",
    "compact_tree_slots_v80",
    "compute_band_sink_local_exact_v80",
    "compute_bridge_arm_layer_output_v80",
    "compute_bridge_needle_mass_v80",
    "compute_cell_enclosures_v80",
    "compute_dense_vs_bridge_routing_tv_chunk_v80",
    "compute_exact_prefix_bounds_v80",
    "default_anchor_layers_v80",
    "evaluate_certificate_bounds_v80",
    "evaluate_stage4_acceptance_gates_v80",
    "fit_layer_bucket_calibration_v80",
    "fit_model_bucket_calibration_v80",
    "higham_gamma_v80",
    "logaddexp_safe_v80",
    "minimax_alpha_and_gap_v80",
    "minimax_dyadic_bridge_attn_v80",
    "minimax_fitted_score_v80",
    "minimax_slope_v80",
    "node_bytes_v80",
    "positive_feature_state_attn_v80",
    "run_chunked_minimax_bridge_v80",
    "run_dense_bridge_ablation_v80",
    "run_fakecuda_4dtype_bridge_audit_v80",
    "run_live_hf_dense_bridge_v80",
    "run_self_test_v80",
    "run_smoke_v80",
    "select_adaptive_frontier_v80",
    "verify_exact_cell_parity_v80",
]
