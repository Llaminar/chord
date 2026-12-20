# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Stage 1 Empirical Cross-Architecture Skill-Transfer Mechanism Discovery."""

from __future__ import annotations

import os
import sys

# AGENTS.md Rule 5 (B26): detect pre-imported PyTorch BEFORE establishing Ozaki FP64 defaults!
_OZAKI_ALREADY_SET_V80 = (
    os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") == "1"
    and os.environ.get("CUBLAS_EMULATION_STRATEGY") == "performant"
)
_TORCH_IMPORTED_BEFORE_OZAKI_V80 = ("torch" in sys.modules) and (not _OZAKI_ALREADY_SET_V80)
os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

from chord_v80.skill_discovery.byte_align import (  # noqa: E402
    align_byte_boundary_rows_v80,
    align_packed_histories_v80,
    compute_packed_prefix_bytes_v80,
    extract_token_raw_bytes_v80,
)
from chord_v80.skill_discovery.cli import (  # noqa: E402
    build_arg_parser_v80,
    main_v80,
    run_fakecuda_skill_discovery_audit_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.skill_discovery.config import (  # noqa: E402
    ARCHIVED_MBPP_DEV_SPLIT_HASHES_V80,
    DEFAULT_NULL_SEEDS_V80,
    DEV_MANIFEST_SCHEMA_V80,
    MAX_DISCOVERY_SEED_V80,
    PRIMARY_DISCOVERY_ARMS_V80,
    SKILL_DISCOVERY_SCHEMA_V80,
    DiscoveryConfigV80,
    derive_eval_checkpoints_v80,
    select_priority_shedding_plan_v80,
    verify_ozaki_fp64_env_v80,
)
from chord_v80.skill_discovery.dev_manifest import (  # noqa: E402
    ALLOWED_MANIFEST_TOP_KEYS_V80,
    ALLOWED_SPLIT_KEYS_V80,
    FORBIDDEN_TEST_SPLIT_KEYS_V80,
    REQUIRED_DEV_TASK_SPLITS_V80,
    REQUIRED_PROSE_SPLITS_V80,
    build_synthetic_dev_manifest_v80,
    compute_dev_task_fingerprint_v80,
    export_dev_only_manifest_v80,
    format_dev_task_prompt_v80,
    load_verified_dev_manifest_v80,
    normalize_dev_test_setup_v80,
)
from chord_v80.skill_discovery.discovery_pipeline import (  # noqa: E402
    classify_discovery_outcome_v80,
    compute_seven_arm_contrasts_v80,
    evaluate_preservation_gates_v80,
    run_synthetic_discovery_end_to_end_v80,
)
from chord_v80.skill_discovery.functional_transport import (  # noqa: E402
    build_donor_independent_zero_init_v80,
    build_matched_orthogonal_null_v80,
    compute_history_twin_obstruction_v80,
    cross_lora_subspace_baseline_v80,
    decompose_fixed_feature_obstruction_v80,
    evaluate_alignment_heldout_v80,
    fit_rank_r_protected_projection_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.hf_hooks import (  # noqa: E402
    build_verified_donor_trajectories_v80,
    capture_counterfactual_branch_replay_v80,
    capture_layer_site_io_v80,
    evaluate_dev_functional_tasks_v80,
    evaluate_pathway_swap_nll_v80,
    extract_hf_backbone_hidden_v80,
    forward_with_residual_injections_v80,
    greedy_decode_zero_mv_v80,
)
from chord_v80.skill_discovery.live_helpers import (  # noqa: E402
    build_aligned_gkd_batches_v80,
    build_flat_alignment_indices_v80,
    check_monitor_and_vram_budget_v80,
    eval_completion_nll_per_byte_v80,
    extract_completion_body_for_prompt_v80,
    gather_verified_byte_aligned_rows_tensor_v80,
    gather_verified_byte_aligned_rows_v80,
    make_completion_training_batches_v80,
    pack_completion_masked_ids_v80,
    resolve_immutable_hf_revision_v80,
    scatter_aligned_gkd_targets_tensor_v80,
    slice_completion_batches_tensor_v80,
    summarize_gpu_monitor_samples_v80,
    verify_source_tokenizers_equivalent_v80,
)
from chord_v80.skill_discovery.live_runner import run_live_hf_discovery_v80  # noqa: E402
from chord_v80.skill_discovery.live_source_stage import run_source_stage_v80  # noqa: E402
from chord_v80.skill_discovery.recomputing_losses import chunked_masked_byte_gkd_loss_v80  # noqa: E402
from chord_v80.skill_discovery.sandbox_eval import (  # noqa: E402
    SANDBOX_TRUST_BOUNDARY_V80,
    extract_python_completion_v80,
    run_python_unittest_isolated_v80,
    strip_eos_and_decode_v80,
)
from chord_v80.skill_discovery.specialization import (  # noqa: E402
    compute_matrix_spectrum_metrics_v80,
    compute_module_displacement_census_v80,
    compute_monotone_layer_map_v80,
    compute_pathway_interaction_v80,
    decompose_local_vs_drift_response_v80,
    evaluate_source_eligibility_v80,
    make_causal_response_controls_v80,
    match_layers_monotone_dp_tensor_v80,
    match_layers_monotone_dp_v80,
)
from chord_v80.skill_discovery.static_graph_engine import (  # noqa: E402
    SkillPackSiteAdapterV80,
    StaticCUDAGraphDecoderV80,
    chunked_byte_probs_differentiable_v80,
    chunked_completion_ce_loss_v80,
    chunked_greedy_argmax_step_v80,
    measure_tangent_linearity_and_barrier_v80,
    train_skillpack_static_steps_v80,
)
from chord_v80.skill_discovery.stats_pure import (  # noqa: E402
    compute_seven_arm_contrasts_tensor_v80,
    exact_mcnemar_test_pure_v80,
    paired_bootstrap_ci_pure_v80,
    paired_bootstrap_ci_tensor_pure_v80,
)
from chord_v80.skill_discovery.synthetic_models import (  # noqa: E402
    SyntheticByteTokenizerV80,
    SyntheticCausalModelV80,
    SyntheticHybridBlockV80,
    assert_only_adapters_trainable_v80,
    attach_site_adapters_v80,
    detach_site_adapters_v80,
    discover_decoder_projections_v80,
    freeze_model_backbone_v80,
    select_stratified_recipient_layers_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import (  # noqa: E402
    BYTE_BUCKET_EOS_V80,
    BYTE_BUCKET_SPECIAL_V80,
    BYTE_BUCKET_UNMAPPABLE_V80,
    NUM_BYTE_BUCKETS_V80,
    SYNTAX_TOKEN_CLASSES_V80,
    TRITON_BYTE_GKD_KERNEL_SRC,
    aggregate_chunked_byte_probs_v80,
    build_token_byte_bucket_map_v80,
    classify_syntax_token_class_v80,
    compute_byte_level_divergences_v80,
    compute_chunked_greedy_margin_stability_v80,
    compute_multi_partition_chain_rule_v80,
    compute_streamed_partition_chain_rule_v80,
    compute_tiled_hidden_kl_v80,
)
from chord_v80.skill_discovery.vocab_graph_cache import (  # noqa: E402
    clear_vocab_cuda_graph_cache_v80,
    get_vocab_cuda_graph_cache_stats_v80,
    replay_or_capture_vocab_graph_v80,
)

__all__ = [
    "ALLOWED_MANIFEST_TOP_KEYS_V80", "ALLOWED_SPLIT_KEYS_V80", "ARCHIVED_MBPP_DEV_SPLIT_HASHES_V80",
    "BYTE_BUCKET_EOS_V80", "BYTE_BUCKET_SPECIAL_V80", "BYTE_BUCKET_UNMAPPABLE_V80",
    "DEFAULT_NULL_SEEDS_V80", "DEV_MANIFEST_SCHEMA_V80", "FORBIDDEN_TEST_SPLIT_KEYS_V80",
    "MAX_DISCOVERY_SEED_V80", "NUM_BYTE_BUCKETS_V80", "PRIMARY_DISCOVERY_ARMS_V80",
    "REQUIRED_DEV_TASK_SPLITS_V80", "REQUIRED_PROSE_SPLITS_V80", "SANDBOX_TRUST_BOUNDARY_V80",
    "SKILL_DISCOVERY_SCHEMA_V80", "SYNTAX_TOKEN_CLASSES_V80", "TRITON_BYTE_GKD_KERNEL_SRC",
    "DiscoveryConfigV80", "SkillPackSiteAdapterV80", "StaticCUDAGraphDecoderV80", "SyntheticByteTokenizerV80",
    "SyntheticCausalModelV80", "SyntheticHybridBlockV80", "aggregate_chunked_byte_probs_v80",
    "align_byte_boundary_rows_v80", "align_packed_histories_v80", "assert_only_adapters_trainable_v80",
    "attach_site_adapters_v80", "build_aligned_gkd_batches_v80", "build_arg_parser_v80",
    "build_donor_independent_zero_init_v80", "build_flat_alignment_indices_v80", "build_matched_orthogonal_null_v80",
    "build_synthetic_dev_manifest_v80", "build_token_byte_bucket_map_v80", "build_verified_donor_trajectories_v80",
    "capture_counterfactual_branch_replay_v80", "capture_layer_site_io_v80", "check_monitor_and_vram_budget_v80",
    "chunked_byte_probs_differentiable_v80", "chunked_completion_ce_loss_v80", "chunked_greedy_argmax_step_v80",
    "chunked_masked_byte_gkd_loss_v80", "classify_discovery_outcome_v80", "classify_syntax_token_class_v80",
    "clear_vocab_cuda_graph_cache_v80",
    "compute_byte_level_divergences_v80", "compute_chunked_greedy_margin_stability_v80",
    "compute_dev_task_fingerprint_v80", "compute_history_twin_obstruction_v80", "compute_matrix_spectrum_metrics_v80",
    "compute_module_displacement_census_v80", "compute_monotone_layer_map_v80",
    "compute_multi_partition_chain_rule_v80", "compute_packed_prefix_bytes_v80", "compute_pathway_interaction_v80",
    "compute_seven_arm_contrasts_tensor_v80", "compute_seven_arm_contrasts_v80",
    "compute_streamed_partition_chain_rule_v80", "compute_tiled_hidden_kl_v80", "cross_lora_subspace_baseline_v80",
    "decompose_fixed_feature_obstruction_v80", "decompose_local_vs_drift_response_v80",
    "derive_eval_checkpoints_v80", "detach_site_adapters_v80", "discover_decoder_projections_v80",
    "eval_completion_nll_per_byte_v80", "evaluate_alignment_heldout_v80", "evaluate_dev_functional_tasks_v80",
    "evaluate_pathway_swap_nll_v80", "evaluate_preservation_gates_v80", "evaluate_source_eligibility_v80",
    "exact_mcnemar_test_pure_v80", "export_dev_only_manifest_v80", "extract_completion_body_for_prompt_v80",
    "extract_hf_backbone_hidden_v80", "extract_python_completion_v80", "extract_token_raw_bytes_v80",
    "fit_rank_r_protected_projection_v80", "fit_uncontaminated_alignment_v80", "format_dev_task_prompt_v80",
    "forward_with_residual_injections_v80", "freeze_model_backbone_v80", "gather_verified_byte_aligned_rows_tensor_v80",
    "gather_verified_byte_aligned_rows_v80", "get_vocab_cuda_graph_cache_stats_v80", "greedy_decode_zero_mv_v80",
    "load_verified_dev_manifest_v80",
    "main_v80", "make_causal_response_controls_v80", "make_completion_training_batches_v80",
    "match_layers_monotone_dp_tensor_v80", "match_layers_monotone_dp_v80", "measure_tangent_linearity_and_barrier_v80",
    "normalize_dev_test_setup_v80", "pack_completion_masked_ids_v80", "paired_bootstrap_ci_pure_v80",
    "paired_bootstrap_ci_tensor_pure_v80", "replay_or_capture_vocab_graph_v80", "resolve_immutable_hf_revision_v80",
    "run_fakecuda_skill_discovery_audit_v80", "run_live_hf_discovery_v80", "run_python_unittest_isolated_v80",
    "run_self_test_v80", "run_smoke_v80", "run_source_stage_v80", "run_synthetic_discovery_end_to_end_v80",
    "scatter_aligned_gkd_targets_tensor_v80", "select_priority_shedding_plan_v80",
    "select_stratified_recipient_layers_v80", "slice_completion_batches_tensor_v80", "strip_eos_and_decode_v80",
    "summarize_gpu_monitor_samples_v80",
    "train_skillpack_static_steps_v80", "verify_ozaki_fp64_env_v80", "verify_source_tokenizers_equivalent_v80",
]
