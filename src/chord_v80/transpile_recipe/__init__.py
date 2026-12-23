# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean-guided standard Chord v8.0 transpile recipe and zero-backprop Fisher-optimal MTP head."""

from __future__ import annotations

import os

# Rule 5: enforce Ozaki FP64 emulation BEFORE the first torch import on direct package entrypoints too!
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

from chord_v80.transpile_recipe.cli import build_arg_parser_v80, main
from chord_v80.transpile_recipe.mtp_fisher_trainer import (
    MTP_CHECKPOINT_SCHEMA_V80,
    MTPConfigV80,
    MTPFitReportV80,
    SharedBasisMTPHeadV80,
    compute_active_fisher_factor_v80,
    fit_shared_basis_mtp_zero_backprop_v80,
    kl_ridge_obj_and_grad_v80,
    load_mtp_head_v80,
    pure_cholesky_solve_f64,
    save_mtp_head_v80,
    select_active_vocab_support_v80,
    solve_mtp_fisher_ridge_v80,
    stream_active_vocab_support_v80,
    tail_factor_v80,
)
from chord_v80.transpile_recipe.mtp_numerics import kl_ridge_curvature_v80
from chord_v80.transpile_recipe.offline_hadamard_and_bridge import (
    OfflineValueHadamardHandleV80,
    Stage1BridgeHandleV80,
    ValueHadamardReportV80,
    apply_offline_value_hadamard_v80,
    build_sylvester_hadamard_v80,
    compose_hadamard_and_chord_bridge_v80,
    default_hadamard_verify_tol_v80,
    verify_h128_spike_bound_v80,
)
from chord_v80.transpile_recipe.recipe import (
    RECIPE_SCHEMA_VERSION_V80,
    TranspileRecipeArtifactV80,
    TranspileRecipeConfigV80,
    run_lean_guided_transpile_v80,
    run_live_hf_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.transpile_recipe.self_spec_decode import (
    SelfSpecDecodeConfigV80,
    SelfSpecDecodeResultV80,
    bounded_refresh_v80,
    direct_greedy_generate_v80,
    projected_q_on_support_v80,
    prompt_vocab_slice_v80,
    self_speculative_generate_v80,
    sliced_exact_metrics_v80,
    speculative_verify_probs_v80,
)
from chord_v80.transpile_recipe.spec_and_ledger import (
    CANONICAL_TARIFF_BASELINE_PRIMARY_V80,
    MODULE51_TARIFF_KEYS_V80,
    CycleLedgerV80,
    LeanRecipeSpecsV80,
    ModelGeometryV80,
    Stage0CertificationV80,
    active_fraction_threshold_v80,
    build_aligned_policy_v80,
    cap_extra_opt_v80,
    certify_model_hub_and_ledger_v80,
    crossover_iff_v80,
    default_expected_emitted_fraction_v80,
    default_expected_emitted_v80,
    extract_model_geometry_v80,
    load_lean_recipe_specs_v80,
    mtp_param_accounting_ok_v80,
    resolve_default_mtp_dims_v80,
    verify_module51_specs_parity_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import (
    MiniKVCacheV80,
    MiniQwen2ConfigV80,
    MiniQwen2ForCausalLMV80,
    build_mini_qwen2_v80,
)

__all__ = [
    "CANONICAL_TARIFF_BASELINE_PRIMARY_V80",
    "MODULE51_TARIFF_KEYS_V80",
    "MTP_CHECKPOINT_SCHEMA_V80",
    "RECIPE_SCHEMA_VERSION_V80",
    "CycleLedgerV80",
    "LeanRecipeSpecsV80",
    "MTPConfigV80",
    "MTPFitReportV80",
    "MiniKVCacheV80",
    "MiniQwen2ConfigV80",
    "MiniQwen2ForCausalLMV80",
    "ModelGeometryV80",
    "OfflineValueHadamardHandleV80",
    "SelfSpecDecodeConfigV80",
    "SelfSpecDecodeResultV80",
    "SharedBasisMTPHeadV80",
    "Stage0CertificationV80",
    "Stage1BridgeHandleV80",
    "TranspileRecipeArtifactV80",
    "TranspileRecipeConfigV80",
    "ValueHadamardReportV80",
    "active_fraction_threshold_v80",
    "apply_offline_value_hadamard_v80",
    "bounded_refresh_v80",
    "build_aligned_policy_v80",
    "build_arg_parser_v80",
    "build_mini_qwen2_v80",
    "build_sylvester_hadamard_v80",
    "cap_extra_opt_v80",
    "certify_model_hub_and_ledger_v80",
    "compose_hadamard_and_chord_bridge_v80",
    "compute_active_fisher_factor_v80",
    "crossover_iff_v80",
    "default_expected_emitted_fraction_v80",
    "default_expected_emitted_v80",
    "default_hadamard_verify_tol_v80",
    "direct_greedy_generate_v80",
    "extract_model_geometry_v80",
    "fit_shared_basis_mtp_zero_backprop_v80",
    "kl_ridge_curvature_v80",
    "kl_ridge_obj_and_grad_v80",
    "load_lean_recipe_specs_v80",
    "load_mtp_head_v80",
    "main",
    "mtp_param_accounting_ok_v80",
    "projected_q_on_support_v80",
    "prompt_vocab_slice_v80",
    "pure_cholesky_solve_f64",
    "resolve_default_mtp_dims_v80",
    "run_lean_guided_transpile_v80",
    "run_live_hf_v80",
    "run_self_test_v80",
    "run_smoke_v80",
    "save_mtp_head_v80",
    "select_active_vocab_support_v80",
    "self_speculative_generate_v80",
    "sliced_exact_metrics_v80",
    "solve_mtp_fisher_ridge_v80",
    "speculative_verify_probs_v80",
    "stream_active_vocab_support_v80",
    "tail_factor_v80",
    "verify_h128_spike_bound_v80",
    "verify_module51_specs_parity_v80",
]
