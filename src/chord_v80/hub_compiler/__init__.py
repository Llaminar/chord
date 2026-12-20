# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Universal Pareto Hub Compiler, Executable HubModel Verifier & Iso-Budget Ablations."""

from __future__ import annotations

from chord_v80.hub.derived_ledger import (
    NVIDIA_L4_PROFILE_V80,
    VALID_PROVENANCE_TAGS,
    ConstraintProvenanceV80,
    DeploymentPolicyV80,
    DerivedResourceLedgerV80,
    HardwareProfileV80,
    ParetoCandidateV80,
    PortV80,
    ProvenancedValueV80,
    ceil_ns_v80,
    derive_resource_ledger_v80,
    solve_constrained_pareto_v80,
    weakest_provenance_v80,
)
from chord_v80.hub_compiler.covariance_compiler import (
    BackboneOptionV80,
    VocabOptionV80,
    apply_compressed_embed_hook_v80,
    apply_weight_patches_v80,
    build_ffn_band_pruning_option_v80,
    build_mixer_lowrank_option_v80,
    build_vocab_compression_option_v80,
    classify_covariance_regime_v80,
    run_covariance_aware_compiler_experiment_v80,
)
from chord_v80.hub_compiler.hub_model_verifier import (
    DeltaStageV80,
    FeatureStageV80,
    HubModelV80,
    HubStageV80,
    ReadKVStageV80,
    VocabHeadV80,
    build_synthetic_hub_model_pair_v80,
    verify_hub_model_masterhub_v80,
    verify_real_layer_slice_masterhub_v80,
)
from chord_v80.hub_compiler.iso_budget_ablations import (
    run_canonical_seven_ablation_pareto_v80,
    run_hnoret_iso_budget_test_v80,
    run_hrank1_iso_budget_test_v80,
    run_htied_iso_storage_test_v80,
)
from chord_v80.hub_compiler.lean_hub_model import (
    LeanDeltaStageV80,
    LeanFeatureStageV80,
    LeanNetV80,
    LeanReadStageV80,
    LeanStageV80,
    groups_first_nine_v80,
    verify_lean_ex03_to_ex08_v80,
    verify_lean_ex12_cancellation_witnesses_v80,
)
from chord_v80.hub_compiler.triton_fisher_cov import (
    can_use_triton_fisher_cov,
    clear_triton_fisher_cov_graph_cache_v80,
    streamed_fisher_covariance_and_masterhub_cert_v80,
)

__all__ = [
    "BackboneOptionV80",
    "ConstraintProvenanceV80",
    "DeltaStageV80",
    "DeploymentPolicyV80",
    "DerivedResourceLedgerV80",
    "FeatureStageV80",
    "HardwareProfileV80",
    "HubModelV80",
    "HubStageV80",
    "LeanDeltaStageV80",
    "LeanFeatureStageV80",
    "LeanNetV80",
    "LeanReadStageV80",
    "LeanStageV80",
    "NVIDIA_L4_PROFILE_V80",
    "ParetoCandidateV80",
    "PortV80",
    "ProvenancedValueV80",
    "ReadKVStageV80",
    "VALID_PROVENANCE_TAGS",
    "VocabHeadV80",
    "VocabOptionV80",
    "apply_compressed_embed_hook_v80",
    "apply_weight_patches_v80",
    "build_ffn_band_pruning_option_v80",
    "build_mixer_lowrank_option_v80",
    "build_synthetic_hub_model_pair_v80",
    "build_vocab_compression_option_v80",
    "can_use_triton_fisher_cov",
    "ceil_ns_v80",
    "classify_covariance_regime_v80",
    "clear_triton_fisher_cov_graph_cache_v80",
    "derive_resource_ledger_v80",
    "groups_first_nine_v80",
    "run_canonical_seven_ablation_pareto_v80",
    "run_covariance_aware_compiler_experiment_v80",
    "run_hnoret_iso_budget_test_v80",
    "run_hrank1_iso_budget_test_v80",
    "run_htied_iso_storage_test_v80",
    "solve_constrained_pareto_v80",
    "streamed_fisher_covariance_and_masterhub_cert_v80",
    "verify_hub_model_masterhub_v80",
    "verify_lean_ex03_to_ex08_v80",
    "verify_lean_ex12_cancellation_witnesses_v80",
    "verify_real_layer_slice_masterhub_v80",
    "weakest_provenance_v80",
]
