# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Empirical Reasoning-Trace Anatomy & Causal Observatory package."""

from __future__ import annotations

from chord_v80.reasoning_anatomy.causal_patching import (
    PointerSharedHybridViewV80,
    build_pointer_shared_swap_models_v80,
    compute_macro_swap_interaction_v80,
    run_single_layer_causal_sweep_gpu_v80,
    run_single_layer_causal_sweep_v80,
    run_surgical_causal_patches_gpu_v80,
    run_surgical_causal_patches_v80,
)
from chord_v80.reasoning_anatomy.census_recensus import (
    recensus_arm_records_v80,
    recensus_report_file_v80,
    recensus_report_v80,
    summarize_arm_records_v80,
)
from chord_v80.reasoning_anatomy.cli import (
    build_arg_parser_v80,
    main,
    run_observatory_self_test_v80,
    run_observatory_smoke_v80,
)
from chord_v80.reasoning_anatomy.fcd_locator import (
    classify_token_roles_v80,
    extract_gsm8k_answer_v80,
    first_raw_divergence_index_v80,
    generate_counterfactual_batch_gpu_v80,
    locate_fcd_pivots_batched_v80,
    max_ngram_repeat_v80,
    normalize_numeric_answer_v80,
    score_dual_prefix_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
)
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    analyze_tail_repetition_v80,
    classify_failure_mode_v80,
    infer_numeric_flags_from_tokens_v80,
    normalize_eos_token_ids_v80,
    prompt_initial_think_depth_v80,
    prompt_opens_think_v80,
    resolve_eos_token_ids_v80,
    truncate_at_first_eos_v80,
)
from chord_v80.reasoning_anatomy.live_loader import (
    GPUMonitorThreadV80,
    ensure_live_cuda_device_v80,
    format_gsm8k_chat_prompt_v80,
    format_gsm8k_chat_prompt_with_depth_v80,
    resolve_immutable_model_revision_v80,
    run_observatory_live_hf_v80,
    sample_nvidia_smi_v80,
    sha256_file_v80,
    share_unmodified_gdn_weights_v80,
    validate_student_topology_v80,
)
from chord_v80.reasoning_anatomy.mixer_ops import (
    prefill_full_attn_mixer_v80,
    prefill_gdn_mixer_v80,
    step_full_attn_mixer_v80,
    step_gdn_mixer_v80,
)
from chord_v80.reasoning_anatomy.pipeline import run_observatory_pipeline_v80
from chord_v80.reasoning_anatomy.stage1_eval import batched_score_prefixes_gpu_v80, batched_score_prefixes_v80
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80, chunked_greedy_argmax_v80
from chord_v80.reasoning_anatomy.subspace_geometry import (
    accumulate_masked_gram_gpu_v80,
    analyze_gdn_and_attn_at_pivots_gpu_v80,
    analyze_gdn_and_attn_at_pivots_v80,
    collect_layer_geometry_gpu_v80,
    collect_layer_geometry_v80,
    compute_gram_rank_metrics_f64,
    compute_grassmann_angles_f64,
    compute_pruned_ffn_subspace_energy_gpu_v80,
    compute_pruned_ffn_subspace_energy_v80,
    decompose_logit_flip_attribution_v80,
)
from chord_v80.reasoning_anatomy.synthetic_model import (
    MiniHybridObservatoryModelV80,
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import (
    CANONICAL_POPULATIONS_V80,
    CANONICAL_TOKEN_ROLES_V80,
    REASONING_ANATOMY_SCHEMA_V80,
    HybridLayerRefV80,
    ReasoningObservatoryConfigV80,
    StatefulHybridCacheV80,
    effective_vocab_chunk_v80,
    eval_vocab_logits_on_ids_f64_v80,
    extract_hybrid_layers_v80,
    get_vocab_affine_rows_f64_v80,
    get_vocab_rows_f64_v80,
    iter_vocab_logit_chunks_v80,
    resolve_decode_logit_dtype_v80,
    resolve_vocab_components_v80,
    unwrap_attn_mixer_v80,
)

__all__ = [
    "CANONICAL_POPULATIONS_V80", "CANONICAL_TOKEN_ROLES_V80", "REASONING_ANATOMY_SCHEMA_V80",
    "GPUMonitorThreadV80", "HybridLayerRefV80", "MiniHybridObservatoryModelV80",
    "PointerSharedHybridViewV80", "ReasoningObservatoryConfigV80", "StatefulHybridCacheV80",
    "StatefulHybridDecoderV80", "TinyObservatoryTokenizerV80", "accumulate_masked_gram_gpu_v80",
    "analyze_gdn_and_attn_at_pivots_gpu_v80", "analyze_gdn_and_attn_at_pivots_v80",
    "analyze_tail_repetition_v80",
    "batched_score_prefixes_gpu_v80", "batched_score_prefixes_v80",
    "build_arg_parser_v80", "build_pointer_shared_swap_models_v80",
    "build_synthetic_teacher_student_pair_v80", "chunked_greedy_argmax_v80",
    "classify_failure_mode_v80", "classify_token_roles_v80",
    "collect_layer_geometry_gpu_v80", "collect_layer_geometry_v80",
    "compute_gram_rank_metrics_f64", "compute_grassmann_angles_f64",
    "compute_macro_swap_interaction_v80", "compute_pruned_ffn_subspace_energy_gpu_v80",
    "compute_pruned_ffn_subspace_energy_v80", "decompose_logit_flip_attribution_v80",
    "effective_vocab_chunk_v80", "ensure_live_cuda_device_v80", "eval_vocab_logits_on_ids_f64_v80",
    "extract_gsm8k_answer_v80", "extract_hybrid_layers_v80", "first_raw_divergence_index_v80",
    "format_gsm8k_chat_prompt_v80", "format_gsm8k_chat_prompt_with_depth_v80",
    "generate_counterfactual_batch_gpu_v80",
    "get_vocab_affine_rows_f64_v80", "get_vocab_rows_f64_v80", "infer_numeric_flags_from_tokens_v80",
    "iter_vocab_logit_chunks_v80",
    "locate_fcd_pivots_batched_v80", "main", "max_ngram_repeat_v80",
    "normalize_eos_token_ids_v80", "normalize_numeric_answer_v80",
    "prefill_full_attn_mixer_v80", "prefill_gdn_mixer_v80",
    "prompt_initial_think_depth_v80", "prompt_opens_think_v80",
    "recensus_arm_records_v80", "recensus_report_file_v80", "recensus_report_v80",
    "resolve_decode_logit_dtype_v80", "resolve_eos_token_ids_v80", "resolve_immutable_model_revision_v80",
    "resolve_vocab_components_v80",
    "run_observatory_live_hf_v80", "run_observatory_pipeline_v80",
    "run_observatory_self_test_v80", "run_observatory_smoke_v80",
    "run_single_layer_causal_sweep_gpu_v80", "run_single_layer_causal_sweep_v80",
    "run_surgical_causal_patches_gpu_v80", "run_surgical_causal_patches_v80",
    "sample_nvidia_smi_v80", "score_dual_prefix_v80", "sha256_file_v80",
    "share_unmodified_gdn_weights_v80", "step_full_attn_mixer_v80", "step_gdn_mixer_v80",
    "strip_terminal_eos_ids_v80", "summarize_arm_records_v80", "summarize_role_stratified_metrics_v80",
    "truncate_at_first_eos_v80", "unwrap_attn_mixer_v80", "validate_student_topology_v80",
]
