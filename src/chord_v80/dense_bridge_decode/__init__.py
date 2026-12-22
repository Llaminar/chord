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
    SUPPORTED_DECODE_ARMS_V80,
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
    "SUPPORTED_DECODE_ARMS_V80",
    "TRITON_DECODE_KERNEL_SRC",
    "TRITON_FRONTIER_KERNEL_SRC",
    "TRITON_TREE_KERNEL_SRC",
    "BridgeDecodeConfigV80",
    "IncrementalDyadicBridgeCacheV80",
    "IncrementalLayerTreeStateV80",
    "TranspiledQwen2ChordWrapperV80",
    "can_use_triton_decode_v80",
    "can_use_triton_frontier_v80",
    "can_use_triton_tree_v80",
    "clear_decode_cuda_graph_cache_v80",
    "estimate_state_memory_bytes_v80",
    "frontier_workspace_dims_v80",
    "generate_batched_v80",
    "minimax_decode_bridge_attn_v80",
    "run_incremental_bridge_attn_v80",
    "score_choices_batched_v80",
    "transpile_qwen2_to_chord_bridge_v80",
    "triton_append_kv_step1_v80",
    "triton_compute_leaf_range_v80",
    "triton_merge_parent_range_v80",
    "triton_select_frontier_v80",
]
