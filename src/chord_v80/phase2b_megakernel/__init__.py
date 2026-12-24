# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Phase 2B: Always <= 2-Launch Per-Layer Cooperative Megakernels + Shared Rank-r Projected Moments."""

from chord_v80.phase2b_megakernel.config import (
    L4_BF16_TFLOPS_V80,
    L4_DRAM_GBPS_V80,
    L4_SM_COUNT_V80,
    L4_VRAM_BYTES_V80,
    Phase2BMegakernelConfigV80,
    Phase2BRooflineReportV80,
    compute_rope_slow_jcut_v80,
    estimate_phase2b_memory_and_roofline_v80,
    resolve_head_b_open_list_v80,
    resolve_head_b_open_v80,
)
from chord_v80.phase2b_megakernel.cuda_megakernel_src import (
    CUDA_PHASE2B_MEGAKERNEL_SRC,
    can_use_cuda_megakernel_v80,
    load_cuda_megakernel_ext_v80,
)
from chord_v80.phase2b_megakernel.fast_prefill import (
    run_phase2b_sdpa_exact_prefill_v80,
    update_dyadic_tree_only_v80,
)
from chord_v80.phase2b_megakernel.key_envelope import (
    build_key_envelope_basis_v80,
    compute_leaf_key_envelope_v80,
    eval_clipped_secant_tilt_v80,
    eval_lean_m66_u_bound_v80,
    merge_key_envelope_v80,
)
from chord_v80.phase2b_megakernel.m67_m68_cert import (
    M68_COV_RANK_V80,
    allocate_kkt_head_b_open_v80,
    build_rope_band_table_v80,
    classify_rope_three_bands_v80,
    compute_leaf_m67_m68_stats_v80,
    compute_rope_frequencies_v80,
    eval_bennett_closed_cell_m68_v80,
    eval_u67_anchor_envelope_v80,
    merge_m67_m68_stats_v80,
    phi68_bennett_v80,
    score_tree_nodes_m67_v80,
    select_m67_m68_frontier_ref_v80,
)
from chord_v80.phase2b_megakernel.megakernel_ops import (
    Phase2BGraphRunnerV80,
    Phase2BLayerScratchV80,
    Phase2BLayerWeightsV80,
    compute_rope_cos_sin_half_v80,
    extract_qwen2_layer_weights_v80,
    run_phase2b_layer_pytorch_ref_v80,
    run_phase2b_layer_v80,
)
from chord_v80.phase2b_megakernel.observatory_adapter import (
    VALID_OBSERVATORY_ARMS_V80,
    HFLongContextSpecV80,
    Phase2BObservatoryAdapterV80,
    collect_phase2b_whitebox_probe_v80,
    format_observatory_l4_commands_v80,
    inspect_hf_long_context_config_v80,
    load_hf_model_for_observatory_v80,
    recommend_prefill_chunk_v80,
)
from chord_v80.phase2b_megakernel.observatory_probe import calibrate_kv_anchor_and_basis_v80
from chord_v80.phase2b_megakernel.projected_moments import (
    ProjectedDyadicStateV80,
    build_orthonormal_value_basis_v80,
    dequantize_kv_int8_v80,
    eval_lean_m63_closed_cell_v80,
    eval_projected_closed_cell_v80,
    merge_projected_chan_v80,
    quantize_kv_int8_v80,
)
from chord_v80.phase2b_megakernel.qwen2_adapter import (
    Phase2BQwen2RunnerV80,
    format_nsys_ncu_audit_commands_v80,
)

__all__ = [
    "CUDA_PHASE2B_MEGAKERNEL_SRC",
    "HFLongContextSpecV80",
    "L4_BF16_TFLOPS_V80",
    "L4_DRAM_GBPS_V80",
    "L4_SM_COUNT_V80",
    "L4_VRAM_BYTES_V80",
    "M68_COV_RANK_V80",
    "Phase2BGraphRunnerV80",
    "Phase2BLayerScratchV80",
    "Phase2BLayerWeightsV80",
    "Phase2BMegakernelConfigV80",
    "Phase2BObservatoryAdapterV80",
    "Phase2BQwen2RunnerV80",
    "Phase2BRooflineReportV80",
    "ProjectedDyadicStateV80",
    "VALID_OBSERVATORY_ARMS_V80",
    "allocate_kkt_head_b_open_v80",
    "build_key_envelope_basis_v80",
    "build_orthonormal_value_basis_v80",
    "build_rope_band_table_v80",
    "calibrate_kv_anchor_and_basis_v80",
    "can_use_cuda_megakernel_v80",
    "classify_rope_three_bands_v80",
    "collect_phase2b_whitebox_probe_v80",
    "compute_leaf_key_envelope_v80",
    "compute_leaf_m67_m68_stats_v80",
    "compute_rope_cos_sin_half_v80",
    "compute_rope_frequencies_v80",
    "compute_rope_slow_jcut_v80",
    "dequantize_kv_int8_v80",
    "estimate_phase2b_memory_and_roofline_v80",
    "eval_bennett_closed_cell_m68_v80",
    "eval_clipped_secant_tilt_v80",
    "eval_lean_m63_closed_cell_v80",
    "eval_lean_m66_u_bound_v80",
    "eval_projected_closed_cell_v80",
    "eval_u67_anchor_envelope_v80",
    "extract_qwen2_layer_weights_v80",
    "format_nsys_ncu_audit_commands_v80",
    "format_observatory_l4_commands_v80",
    "inspect_hf_long_context_config_v80",
    "load_cuda_megakernel_ext_v80",
    "load_hf_model_for_observatory_v80",
    "merge_key_envelope_v80",
    "merge_m67_m68_stats_v80",
    "merge_projected_chan_v80",
    "phi68_bennett_v80",
    "quantize_kv_int8_v80",
    "recommend_prefill_chunk_v80",
    "resolve_head_b_open_list_v80",
    "resolve_head_b_open_v80",
    "run_phase2b_layer_pytorch_ref_v80",
    "run_phase2b_layer_v80",
    "run_phase2b_sdpa_exact_prefill_v80",
    "score_tree_nodes_m67_v80",
    "select_m67_m68_frontier_ref_v80",
    "update_dyadic_tree_only_v80",
]
