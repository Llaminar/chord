# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Empirical Dense Softmax Attention Anatomy Observatory (`#1396` North Star Stage 1)."""

from __future__ import annotations

from chord_v80.attention_anatomy.bridge_error import (
    compute_counterfactual_4way_output_gpu_v80,
    compute_streamed_terminal_kl_v80,
    compute_tiled_attention_tv_shift_gpu_v80,
    run_stage3_bridge_error_attribution_v80,
)
from chord_v80.attention_anatomy.cli import (
    ATTENTION_ANATOMY_SCHEMA_V80,
    CANONICAL_ANATOMY_DOMAINS_V80,
    MiniDenseGqaModelV80,
    load_real_4domain_corpus_v80,
    run_attention_anatomy_observatory_v80,
    run_live_hf_attention_anatomy_v80,
    run_self_test_v80,
    run_smoke_v80,
    verify_global_16gram_disjointness_v80,
)
from chord_v80.attention_anatomy.corpus import build_multidecoy_sweep_batches_v80
from chord_v80.attention_anatomy.counterfactuals import causal_design_d_smooth_state_gpu_v80
from chord_v80.attention_anatomy.dual_role import (
    CANONICAL_FIRING_GRID_V80,
    classify_4way_head_taxonomy_v80,
    compute_auroc_prauc_gpu_v80,
    compute_kl_weighted_fn_leak_gpu_v80,
    compute_online_query_gate_features_gpu_v80,
    compute_regime_firing_grid_gpu_v80,
    evaluate_query_gate_predictability_gpu_v80,
    fit_causal_online_query_gate_scores_gpu_v80,
    summarize_conditional_firing_kl_gpu_v80,
)
from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    analyze_layer_stage1_gpu_v80,
    apply_rotary_half_v80,
    build_rope_cos_sin_v80,
    compute_addressing_factorization_gpu_v80,
    compute_multidecoy_geometry_gpu_v80,
    compute_smooth_tail_spectrum_and_dp_fit_gpu_v80,
    compute_topk_remote_mass_tiled_v80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.attention_anatomy.triton_anatomy_kernels import (
    TRITON_ANATOMY_KERNEL_SRC,
    attn_anatomy_4way_tiled_v80,
    can_use_triton_anatomy_v80,
    clear_anatomy_cuda_graph_cache_v80,
)

__all__ = [
    "ATTENTION_ANATOMY_SCHEMA_V80",
    "CANONICAL_ANATOMY_DOMAINS_V80",
    "CANONICAL_FIRING_GRID_V80",
    "TRITON_ANATOMY_KERNEL_SRC",
    "GqaAttnLayerRefV80",
    "MiniDenseGqaModelV80",
    "analyze_layer_stage1_gpu_v80",
    "apply_rotary_half_v80",
    "attn_anatomy_4way_tiled_v80",
    "build_multidecoy_sweep_batches_v80",
    "build_rope_cos_sin_v80",
    "can_use_triton_anatomy_v80",
    "causal_design_d_smooth_state_gpu_v80",
    "classify_4way_head_taxonomy_v80",
    "clear_anatomy_cuda_graph_cache_v80",
    "compute_addressing_factorization_gpu_v80",
    "compute_auroc_prauc_gpu_v80",
    "compute_counterfactual_4way_output_gpu_v80",
    "compute_kl_weighted_fn_leak_gpu_v80",
    "compute_multidecoy_geometry_gpu_v80",
    "compute_online_query_gate_features_gpu_v80",
    "compute_regime_firing_grid_gpu_v80",
    "compute_smooth_tail_spectrum_and_dp_fit_gpu_v80",
    "compute_streamed_terminal_kl_v80",
    "compute_tiled_attention_tv_shift_gpu_v80",
    "compute_topk_remote_mass_tiled_v80",
    "discover_gqa_attention_layers_v80",
    "evaluate_query_gate_predictability_gpu_v80",
    "fit_causal_online_query_gate_scores_gpu_v80",
    "load_real_4domain_corpus_v80",
    "run_attention_anatomy_observatory_v80",
    "run_live_hf_attention_anatomy_v80",
    "run_self_test_v80",
    "run_smoke_v80",
    "run_stage3_bridge_error_attribution_v80",
    "summarize_conditional_firing_kl_gpu_v80",
    "verify_global_16gram_disjointness_v80",
]
