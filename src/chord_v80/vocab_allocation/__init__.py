# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Matched-Budget Backbone-vs-Vocab Allocation + Low-Rank-Sparse Vocab (`VAS01`–`VAS10`)."""

from __future__ import annotations

from chord_v80.vocab_allocation.backbone_obs import (
    BackboneSnapshotV80,
    SwiGluLayerRefV80,
    apply_layer_group_obs_prune_gpu_v80,
    collect_swiglu_grams_gpu_v80,
    compile_global_group_obs_backbone_v80,
    compute_group_obs_saliencies_gpu_v80,
    discover_swiglu_mlps_v80,
    rank_global_group_obs_gpu_v80,
    restore_swiglu_backbone_v80,
    snapshot_swiglu_backbone_v80,
)
from chord_v80.vocab_allocation.corpus_eval import (
    collect_vocab_row_weights_gpu_v80,
    collect_vocab_token_counts_gpu_v80,
    evaluate_model_5domain_gpu_v80,
    extract_teacher_lm_head_v80,
    forward_final_hidden_with_optional_vocab_v80,
    load_corpus_from_jsonl_v80,
    load_real_5domain_disjoint_corpora_v80,
    pack_5domain_splits_v80,
    split_disjoint_docs_v80,
    verify_corpus_disjointness_v80,
)
from chord_v80.vocab_allocation.ledgers import (
    VOCAB_ALLOCATION_SCHEMA_V80,
    AllocationPointSpecV80,
    build_qwen35_0p8b_allocation_grid_v80,
    compute_component_interaction_v80,
    fit_convex_allocation_curve_v80,
    lrs_csr_bytes_v80,
    lrs_csr_valid_v80,
    lrs_hybrid_bytes_v80,
    lrs_hybrid_valid_v80,
    verify_vas_lean_ledgers_v80,
)
from chord_v80.vocab_allocation.lrs_compiler import (
    benchmark_lrs_latency_gpu_v80,
    compile_lrs_vocab_gpu_v80,
)
from chord_v80.vocab_allocation.lrs_vocab import LowRankSparseVocabV80
from chord_v80.vocab_allocation.sweep_pipeline import (
    run_live_hf_vocab_allocation_v80,
    run_vocab_allocation_sweep_v80,
    save_strict_rfc8259_json_v80,
)
from chord_v80.vocab_allocation.triton_lrs_kernels import (
    TRITON_LRS_KERNEL_SRC,
    can_use_triton_lrs_v80,
    clear_lrs_cuda_graph_cache_v80,
    triton_lrs_embed_lookup_v80,
    triton_lrs_lmhead_tile_v80,
)

__all__ = [
    "TRITON_LRS_KERNEL_SRC",
    "VOCAB_ALLOCATION_SCHEMA_V80",
    "AllocationPointSpecV80",
    "BackboneSnapshotV80",
    "LowRankSparseVocabV80",
    "SwiGluLayerRefV80",
    "apply_layer_group_obs_prune_gpu_v80",
    "benchmark_lrs_latency_gpu_v80",
    "build_qwen35_0p8b_allocation_grid_v80",
    "can_use_triton_lrs_v80",
    "clear_lrs_cuda_graph_cache_v80",
    "collect_swiglu_grams_gpu_v80",
    "collect_vocab_row_weights_gpu_v80",
    "collect_vocab_token_counts_gpu_v80",
    "compile_global_group_obs_backbone_v80",
    "compile_lrs_vocab_gpu_v80",
    "compute_component_interaction_v80",
    "compute_group_obs_saliencies_gpu_v80",
    "discover_swiglu_mlps_v80",
    "evaluate_model_5domain_gpu_v80",
    "extract_teacher_lm_head_v80",
    "fit_convex_allocation_curve_v80",
    "forward_final_hidden_with_optional_vocab_v80",
    "load_corpus_from_jsonl_v80",
    "load_real_5domain_disjoint_corpora_v80",
    "lrs_csr_bytes_v80",
    "lrs_csr_valid_v80",
    "lrs_hybrid_bytes_v80",
    "lrs_hybrid_valid_v80",
    "pack_5domain_splits_v80",
    "rank_global_group_obs_gpu_v80",
    "restore_swiglu_backbone_v80",
    "run_live_hf_vocab_allocation_v80",
    "run_vocab_allocation_sweep_v80",
    "save_strict_rfc8259_json_v80",
    "snapshot_swiglu_backbone_v80",
    "split_disjoint_docs_v80",
    "triton_lrs_embed_lookup_v80",
    "triton_lrs_lmhead_tile_v80",
    "verify_corpus_disjointness_v80",
    "verify_vas_lean_ledgers_v80",
]
