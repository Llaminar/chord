# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Black-Box Output-Only Model Recreation (50% / 80% / 95%) Stage 1 Probe Package."""

from __future__ import annotations

from chord_v80.blackbox_recreation.cli import build_arg_parser_v80, main, validate_live_hf_device_v80
from chord_v80.blackbox_recreation.estimators_and_gates import (
    cluster_bootstrap_ci_v80,
    estimate_recreation_observables_v80,
    evaluate_blackbox_recreation_gates_v80,
)
from chord_v80.blackbox_recreation.evaluator import HeldOutEvaluatorV80
from chord_v80.blackbox_recreation.fact_retrieval import (
    ChordDyadicFactMemoryV80,
    IndependentFactCorpusV80,
    build_independent_fact_corpus_v80,
    verify_fact_corpus_integrity_v80,
)
from chord_v80.blackbox_recreation.fcd_and_gkd import (
    apply_on_policy_gkd_step_v80,
    causal_answer_positions_v80,
    locate_blackbox_fcd_v80,
)
from chord_v80.blackbox_recreation.ledgers import (
    L4_USABLE_VRAM_BYTES_V80,
    QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80,
    QWEN25_1P5B_EXACT_PARAMS_V80,
    QWEN25_1P5B_VOCAB_SIZE_V80,
    QWEN25_7B_EXACT_LINEAR_PARAMS_V80,
    QWEN25_7B_EXACT_PARAMS_V80,
    QWEN25_7B_VOCAB_SIZE_V80,
    CommonVocabMappingV80,
    check_l4_memory_admission_v80,
    compute_50_80_95_knee_ledger_v80,
    compute_fano_fact_bits_lower_bound_v80,
    measure_instantiated_model_ledger_v80,
    qwen25_reference_pair_ledger_v80,
)
from chord_v80.blackbox_recreation.numerics import (
    binary_entropy_bits_v80,
    coarsened_topk_kl_tv_f64_v80,
    extract_bool_v80,
    extract_float_v80,
    has_duplicate_ids_2d_v80,
    safe_norm_f64_v80,
    solve_spd_f64_v80,
    symmetric_eigh_f64_v80,
)
from chord_v80.blackbox_recreation.oracle import (
    ORACLE_CHANNELS_V80,
    BudgetExceededError,
    OracleBudgetV80,
    OracleMeterV80,
    OracleResponseV80,
    SealedTeacherOracleV80,
    compute_wire_bits_v80,
    decode_o2_prob_grid_v80,
    encode_o2_prob_grid_v80,
)
from chord_v80.blackbox_recreation.pipeline import (
    REQUIRED_PROTECTED_TIERS_V80,
    run_blackbox_recreation_probe_v80,
)
from chord_v80.blackbox_recreation.pipeline_arms import (
    run_a3_protected_closed_form_arm_v80,
    run_a6_verified_self_play_arm_v80,
    run_a7_fair_fact_comparison_arm_v80,
    run_a8_combined_arm_v80,
    run_a9_matched_random_control_v80,
    score_arm_post_freeze_v80,
    student_tiled_rollout_v80,
)
from chord_v80.blackbox_recreation.pullback_and_frozen95 import (
    compute_behavioral_fisher_pullback_v80,
    detect_frozen95_feasibility_v80,
    fit_protected_blackbox_ridge_v80,
)
from chord_v80.blackbox_recreation.self_test import (
    FakeCudaGuardV80,
    audit_four_dtype_fakecuda_v80,
    run_self_test_v80,
)
from chord_v80.blackbox_recreation.synthetic_models import (
    MiniCausalLMV80,
    SyntheticProbeSuiteV80,
    build_synthetic_probe_suite_v80,
    clone_student_from_suite_v80,
    verify_probe_suite_integrity_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import (
    effective_vocab_tile_v80,
    tiled_logsumexp_lm_head_v80,
    tiled_topk_and_tail_logp_v80,
)

__all__ = [
    "L4_USABLE_VRAM_BYTES_V80",
    "ORACLE_CHANNELS_V80",
    "QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80",
    "QWEN25_1P5B_EXACT_PARAMS_V80",
    "QWEN25_1P5B_VOCAB_SIZE_V80",
    "QWEN25_7B_EXACT_LINEAR_PARAMS_V80",
    "QWEN25_7B_EXACT_PARAMS_V80",
    "QWEN25_7B_VOCAB_SIZE_V80",
    "REQUIRED_PROTECTED_TIERS_V80",
    "BudgetExceededError",
    "ChordDyadicFactMemoryV80",
    "CommonVocabMappingV80",
    "FakeCudaGuardV80",
    "HeldOutEvaluatorV80",
    "IndependentFactCorpusV80",
    "MiniCausalLMV80",
    "OracleBudgetV80",
    "OracleMeterV80",
    "OracleResponseV80",
    "SealedTeacherOracleV80",
    "SyntheticProbeSuiteV80",
    "apply_on_policy_gkd_step_v80",
    "audit_four_dtype_fakecuda_v80",
    "binary_entropy_bits_v80",
    "build_arg_parser_v80",
    "build_independent_fact_corpus_v80",
    "build_synthetic_probe_suite_v80",
    "causal_answer_positions_v80",
    "check_l4_memory_admission_v80",
    "clone_student_from_suite_v80",
    "cluster_bootstrap_ci_v80",
    "coarsened_topk_kl_tv_f64_v80",
    "compute_50_80_95_knee_ledger_v80",
    "compute_behavioral_fisher_pullback_v80",
    "compute_fano_fact_bits_lower_bound_v80",
    "compute_wire_bits_v80",
    "decode_o2_prob_grid_v80",
    "detect_frozen95_feasibility_v80",
    "effective_vocab_tile_v80",
    "encode_o2_prob_grid_v80",
    "estimate_recreation_observables_v80",
    "evaluate_blackbox_recreation_gates_v80",
    "extract_bool_v80",
    "extract_float_v80",
    "fit_protected_blackbox_ridge_v80",
    "has_duplicate_ids_2d_v80",
    "locate_blackbox_fcd_v80",
    "main",
    "measure_instantiated_model_ledger_v80",
    "qwen25_reference_pair_ledger_v80",
    "run_a3_protected_closed_form_arm_v80",
    "run_a6_verified_self_play_arm_v80",
    "run_a7_fair_fact_comparison_arm_v80",
    "run_a8_combined_arm_v80",
    "run_a9_matched_random_control_v80",
    "run_blackbox_recreation_probe_v80",
    "run_self_test_v80",
    "safe_norm_f64_v80",
    "score_arm_post_freeze_v80",
    "solve_spd_f64_v80",
    "student_tiled_rollout_v80",
    "symmetric_eigh_f64_v80",
    "tiled_logsumexp_lm_head_v80",
    "tiled_topk_and_tail_logp_v80",
    "validate_live_hf_device_v80",
    "verify_fact_corpus_integrity_v80",
    "verify_probe_suite_integrity_v80",
]
