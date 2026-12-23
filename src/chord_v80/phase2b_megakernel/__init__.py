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
from chord_v80.phase2b_megakernel.megakernel_ops import (
    Phase2BGraphRunnerV80,
    Phase2BLayerScratchV80,
    Phase2BLayerWeightsV80,
    compute_rope_cos_sin_half_v80,
    extract_qwen2_layer_weights_v80,
    run_phase2b_layer_pytorch_ref_v80,
    run_phase2b_layer_v80,
)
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
    "L4_BF16_TFLOPS_V80",
    "L4_DRAM_GBPS_V80",
    "L4_SM_COUNT_V80",
    "L4_VRAM_BYTES_V80",
    "Phase2BGraphRunnerV80",
    "Phase2BLayerScratchV80",
    "Phase2BLayerWeightsV80",
    "Phase2BMegakernelConfigV80",
    "Phase2BQwen2RunnerV80",
    "Phase2BRooflineReportV80",
    "ProjectedDyadicStateV80",
    "build_orthonormal_value_basis_v80",
    "can_use_cuda_megakernel_v80",
    "compute_rope_cos_sin_half_v80",
    "compute_rope_slow_jcut_v80",
    "dequantize_kv_int8_v80",
    "estimate_phase2b_memory_and_roofline_v80",
    "eval_lean_m63_closed_cell_v80",
    "eval_projected_closed_cell_v80",
    "extract_qwen2_layer_weights_v80",
    "format_nsys_ncu_audit_commands_v80",
    "load_cuda_megakernel_ext_v80",
    "merge_projected_chan_v80",
    "quantize_kv_int8_v80",
    "resolve_head_b_open_list_v80",
    "resolve_head_b_open_v80",
    "run_phase2b_layer_pytorch_ref_v80",
    "run_phase2b_layer_v80",
]
