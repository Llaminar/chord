# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Module #43 — Universal Calibration & Evaluation Coverage Builder package."""

# ruff: noqa: F401

from __future__ import annotations

from chord_v80.calibration.adapters import (
    accumulate_minimax_stats_v80,
    adapt_adaptive_dyadic_attention_v80,
    adapt_certified_kld_v80,
    adapt_minimax_hedge_v80,
    adapt_qwen25_v80,
    adapt_qwen35_live_v80,
    adapt_qwen35_replica_v80,
    adapt_real_code_port_bijection_v80,
    adapt_retrieval_probes_v80,
    adapt_score_complete_answer_v80,
    adapt_streaming_ooc_v80,
    adapt_weighted_vocab_plan_v80,
    evaluate_code_retention_v80,
)
from chord_v80.calibration.audit_core import _audit_parts_v80
from chord_v80.calibration.behavior_fsm import BehavioralDelimiterFSMV80, sample_next_token_tiled_gpu_v80
from chord_v80.calibration.builder import build_universal_calibration_v80
from chord_v80.calibration.catalogue import (
    CalibrationAxisSpec,
    CalibrationRecordV80,
    build_canonical_111_axes_v80,
    load_dataset_manifest_v80,
    validate_axes_catalogue_v80,
)
from chord_v80.calibration.constants import (
    _MAX_VALID_SEED,
    CANONICAL_95_MIN_CELLS_V80,
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    CANONICAL_CHAT_TOOL_MODES_V80,
    CANONICAL_CODE_FAMILIES_V80,
    CANONICAL_CODE_MODES_V80,
    CANONICAL_HUB_ORDER_V80,
    CANONICAL_HUBS_V80,
    CANONICAL_JSON_MODES_V80,
    CANONICAL_MATH_MODES_V80,
    CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80,
    CANONICAL_MAX_SELECTED_ROWS_V80,
    CANONICAL_MIN_ROWS_PER_CELL_V80,
    CANONICAL_MULTILINGUAL_FAMILIES_V80,
    CANONICAL_REGIMES_V80,
    CANONICAL_TOTAL_CELLS_V80,
    CANONICAL_TOTAL_MIN_ROWS_V80,
    CLOPPER_PEARSON_95_MIN_TASKS_V80,
    QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80,
    QWEN35_4B_FOUR_TIER_VOCAB_PARAMS_V80,
    UNIVERSAL_CALIBRATION_SCHEMA_V80,
    CanonicalHubSpecV80,
    SplitName,
    _build_1d_bool_on_device,
    _build_1d_float64_on_device,
    _build_1d_int64_on_device,
    _canonicalize_device_v80,
    _check_bool,
    _check_float,
    _check_int,
    _check_nonempty_str_v80,
    _check_optional_str_v80,
    _gram_invariants_gpu_v80,
    _is_fake_tensor_v80,
    _json_safe_float,
    _strict_bool_scalar_tensor_v80,
    _symmetrize_safe_v80,
    _validate_sha256_hex_v80,
    _validate_strict_json_value_v80,
)
from chord_v80.calibration.execution_cert import evaluate_local_execution_certificate_v80
from chord_v80.calibration.fingerprints import (
    _batch_row_fp_gpu_v80,
    _batch_row_fp_host_v80,
    _collect_batches_fp_gpu_v80,
    _fp_sets_disjoint_gpu_v80,
    _tensor_rows_fp_gpu_v80,
    _verify_split_manifest_integrity_v80,
)
from chord_v80.calibration.hf_provider import (
    _CHORD_V80_TILED_ATTN_NAME,
    _build_hf_causal_lm_feature_provider_v80,
    _chord_v80_tiled_causal_attention_fn,
    _resolve_hf_text_backbone_v80,
)
from chord_v80.calibration.histograms import (
    accumulate_masked_histograms_gpu_v80,
    evaluate_student_prob_floors_tiled_v80,
    relative_mass_ratio_v80,
)
from chord_v80.calibration.meter import MahalanobisSaturationMeterGPU
from chord_v80.calibration.packing import (
    _accumulate_normalized_gram_gpu_v80,
    _extract_feature_rows_v80,
    _pack_records_to_batch_v80,
    _pack_unpadded_doc_blocks_v80,
    _tokenize_text_strict_v80,
)
from chord_v80.calibration.reporting import (
    audit_calibration_coverage_v80,
    export_calibration_report_v80,
    summarize_functional_retention_v80,
)
from chord_v80.calibration.selection import (
    _seed_mandatory_cell_rows_gpu_v80,
    _select_exposure_floor_records_gpu_v80,
    greedy_d_optimal_select_gpu_v80,
    hedge_catalog_v80,
)
from chord_v80.calibration.splits import (
    _collect_external_eval_texts_v80,
    _encode_int_seq_bytes,
    _extract_probe_token_rows_v80,
    assign_component_split_v80,
    canonical_text_v80,
    extract_protected_identities_v80,
    partition_records_disjoint_v80,
    sha256_fields_v80,
)
from chord_v80.calibration.synthetic import (
    _build_synthetic_records_v80,
    _run_smoke,
    _TinyDeterministicTokenizerV80,
)
from chord_v80.calibration.triton_selection import (
    clear_selection_graph_caches,
    triton_dopt_downdate_argmax_f64,
    triton_dopt_downdate_f64,
)
from chord_v80.calibration.types import (
    CalibrationCoverageAuditV80,
    CalibrationTokenBatchV80,
    StageCoverageV80,
    StageFeatureProviderV80,
    TeacherRolloutProviderV80,
    UniversalCalibrationBundleV80,
    UniversalCalibrationConfigV80,
)

__all__ = [
    "CANONICAL_95_MIN_CELLS_V80",
    "CANONICAL_BEHAVIOR_STATES_V80",
    "CANONICAL_BEHAVIOR_TRANSITIONS_V80",
    "CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80",
    "CANONICAL_CHAT_TOOL_MODES_V80",
    "CANONICAL_CODE_FAMILIES_V80",
    "CANONICAL_CODE_MODES_V80",
    "CANONICAL_HUBS_V80",
    "CANONICAL_HUB_ORDER_V80",
    "CANONICAL_JSON_MODES_V80",
    "CANONICAL_MATH_MODES_V80",
    "CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80",
    "CANONICAL_MAX_SELECTED_ROWS_V80",
    "CANONICAL_MIN_ROWS_PER_CELL_V80",
    "CANONICAL_MULTILINGUAL_FAMILIES_V80",
    "CANONICAL_REGIMES_V80",
    "CANONICAL_TOTAL_CELLS_V80",
    "CANONICAL_TOTAL_MIN_ROWS_V80",
    "CLOPPER_PEARSON_95_MIN_TASKS_V80",
    "QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80",
    "QWEN35_4B_FOUR_TIER_VOCAB_PARAMS_V80",
    "UNIVERSAL_CALIBRATION_SCHEMA_V80",
    "BehavioralDelimiterFSMV80",
    "CalibrationAxisSpec",
    "CalibrationCoverageAuditV80",
    "CalibrationRecordV80",
    "CalibrationTokenBatchV80",
    "CanonicalHubSpecV80",
    "MahalanobisSaturationMeterGPU",
    "SplitName",
    "StageCoverageV80",
    "StageFeatureProviderV80",
    "TeacherRolloutProviderV80",
    "UniversalCalibrationBundleV80",
    "UniversalCalibrationConfigV80",
    "accumulate_masked_histograms_gpu_v80",
    "accumulate_minimax_stats_v80",
    "adapt_adaptive_dyadic_attention_v80",
    "adapt_certified_kld_v80",
    "adapt_minimax_hedge_v80",
    "adapt_qwen25_v80",
    "adapt_qwen35_live_v80",
    "adapt_qwen35_replica_v80",
    "adapt_real_code_port_bijection_v80",
    "adapt_retrieval_probes_v80",
    "adapt_score_complete_answer_v80",
    "adapt_streaming_ooc_v80",
    "adapt_weighted_vocab_plan_v80",
    "assign_component_split_v80",
    "audit_calibration_coverage_v80",
    "build_canonical_111_axes_v80",
    "build_universal_calibration_v80",
    "canonical_text_v80",
    "clear_selection_graph_caches",
    "evaluate_code_retention_v80",
    "evaluate_local_execution_certificate_v80",
    "evaluate_student_prob_floors_tiled_v80",
    "export_calibration_report_v80",
    "extract_protected_identities_v80",
    "greedy_d_optimal_select_gpu_v80",
    "hedge_catalog_v80",
    "load_dataset_manifest_v80",
    "partition_records_disjoint_v80",
    "relative_mass_ratio_v80",
    "sample_next_token_tiled_gpu_v80",
    "sha256_fields_v80",
    "summarize_functional_retention_v80",
    "triton_dopt_downdate_argmax_f64",
    "triton_dopt_downdate_f64",
    "validate_axes_catalogue_v80",
]
