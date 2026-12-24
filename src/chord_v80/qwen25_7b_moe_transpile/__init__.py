# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Step 1: Qwen2.5-7B-Instruct Dense (7.6B) -> ~5.9B L4-Resident Chord MoE + Lossless N-Gram Transpiler."""

from __future__ import annotations

import os

# Rule 5: enforce Ozaki FP64 emulation on direct package entrypoints.
os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import (
    BITPLANE_SCHEMES_V80,
    BITPLANE_SELECTORS_V80,
    BitPlaneSchemeSpecV80,
    BitPlaneSwiGLUConfigV80,
    BitPlaneSwiGLULayerV80,
    BitPlaneTranspileHandleV80,
    compute_bitplane_swiglu_ledger_v80,
    load_bitplane_triton_kernels_v80,
    pack_bitplane_w8_int32_v80,
    pack_w8_transposed_down_v80,
    transpile_dense_to_bitplane_swiglu_v80,
)
from chord_v80.qwen25_7b_moe_transpile.cli import build_step1_arg_parser_v80, main
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    CAUSAL_ROUTER_MODES_V80,
    DEFAULT_QWEN25_7B_MODEL_ID_V80,
    DEFAULT_QWEN25_7B_REV_V80,
    QWEN25_7B_DENSE_PARAMS_V80,
    QWEN25_7B_HEAD_DIM_V80,
    QWEN25_7B_NON_SWIGLU_PARAMS_V80,
    QWEN25_7B_NUM_KV_HEADS_V80,
    QWEN25_7B_NUM_Q_HEADS_V80,
    QWEN25_7B_VOCAB_SIZE_V80,
    STEP1_SCHEMA_VERSION_V80,
    Step1HeadBudgetManifestV80,
    Step1ParamAndVramLedgerV80,
    Step1TranspileConfigV80,
    compute_step1_param_and_vram_ledger_v80,
    validate_step1_head_budget_manifest_v80,
)
from chord_v80.qwen25_7b_moe_transpile.eval_and_runner import (
    check_ozaki_fp64_env_v80,
    compute_chunked_kl_and_top1_v80,
    evaluate_step1_student_vs_dense_v80,
    run_live_hf_step1_v80,
    run_step1_smoke_v80,
    write_strict_json_v80,
)
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import (
    build_calibrated_bridge_config_v80,
    calibrate_step1_head_budgets_v80,
    load_lean_m61_rule6_spec_v80,
    measure_per_head_sensitivities_v80,
    verify_lean_m61_witness_parity_v80,
)
from chord_v80.qwen25_7b_moe_transpile.ngram_memory import (
    NGRAM_HASH_PRIMES_A_V80,
    NGRAM_HASH_PRIMES_B_V80,
    NGRAM_HASH_PRIMES_C_V80,
    ResidentNGramConfigV80,
    ResidentNGramMemoryV80,
    compute_ngram_bucket_indices_from_triples_v80,
    compute_ngram_bucket_indices_v80,
    fit_lossless_ngram_residual_v80,
)
from chord_v80.qwen25_7b_moe_transpile.o6_healing import (
    O6HealableMoEWrapperV80,
    run_step1_o6_selective_healing_v80,
)
from chord_v80.qwen25_7b_moe_transpile.self_test import (
    FOUR_DTYPES_STEP1_V80,
    Step1FakeCudaSpyV80,
    run_fakecuda_4dtype_step1_audit_v80,
    run_step1_self_test_v80,
    verify_fakecuda_spy_positive_controls_v80,
)
from chord_v80.qwen25_7b_moe_transpile.transpiler import (
    LayerMoEConversionReportV80,
    Qwen25MoETranspileHandleV80,
    build_pruned_residual_moe_layer_v80,
    transpile_qwen25_to_chord_moe_v80,
)
from chord_v80.qwen25_7b_moe_transpile.triton_bitplane_src import (
    TRITON_BITPLANE_SWIGLU_SRC_V80,
    run_bitplane_triton_batched_v80,
    run_bitplane_triton_prefill_v80,
)

__all__ = [
    "BITPLANE_SCHEMES_V80",
    "BITPLANE_SELECTORS_V80",
    "BUDGET_POLICY_OPTIMAL_V80",
    "BUDGET_POLICY_UNIFORM_V80",
    "CAUSAL_ROUTER_MODES_V80",
    "DEFAULT_QWEN25_7B_MODEL_ID_V80",
    "DEFAULT_QWEN25_7B_REV_V80",
    "FOUR_DTYPES_STEP1_V80",
    "NGRAM_HASH_PRIMES_A_V80",
    "NGRAM_HASH_PRIMES_B_V80",
    "NGRAM_HASH_PRIMES_C_V80",
    "QWEN25_7B_DENSE_PARAMS_V80",
    "QWEN25_7B_HEAD_DIM_V80",
    "QWEN25_7B_NON_SWIGLU_PARAMS_V80",
    "QWEN25_7B_NUM_KV_HEADS_V80",
    "QWEN25_7B_NUM_Q_HEADS_V80",
    "QWEN25_7B_VOCAB_SIZE_V80",
    "STEP1_SCHEMA_VERSION_V80",
    "TRITON_BITPLANE_SWIGLU_SRC_V80",
    "BitPlaneSchemeSpecV80",
    "BitPlaneSwiGLUConfigV80",
    "BitPlaneSwiGLULayerV80",
    "BitPlaneTranspileHandleV80",
    "LayerMoEConversionReportV80",
    "O6HealableMoEWrapperV80",
    "Qwen25MoETranspileHandleV80",
    "ResidentNGramConfigV80",
    "ResidentNGramMemoryV80",
    "Step1FakeCudaSpyV80",
    "Step1HeadBudgetManifestV80",
    "Step1ParamAndVramLedgerV80",
    "Step1TranspileConfigV80",
    "build_calibrated_bridge_config_v80",
    "build_pruned_residual_moe_layer_v80",
    "build_step1_arg_parser_v80",
    "calibrate_step1_head_budgets_v80",
    "check_ozaki_fp64_env_v80",
    "compute_bitplane_swiglu_ledger_v80",
    "compute_chunked_kl_and_top1_v80",
    "compute_ngram_bucket_indices_from_triples_v80",
    "compute_ngram_bucket_indices_v80",
    "compute_step1_param_and_vram_ledger_v80",
    "evaluate_step1_student_vs_dense_v80",
    "fit_lossless_ngram_residual_v80",
    "load_bitplane_triton_kernels_v80",
    "load_lean_m61_rule6_spec_v80",
    "main",
    "measure_per_head_sensitivities_v80",
    "pack_bitplane_w8_int32_v80",
    "pack_w8_transposed_down_v80",
    "run_bitplane_triton_batched_v80",
    "run_bitplane_triton_prefill_v80",
    "run_fakecuda_4dtype_step1_audit_v80",
    "run_live_hf_step1_v80",
    "run_step1_o6_selective_healing_v80",
    "run_step1_self_test_v80",
    "run_step1_smoke_v80",
    "transpile_dense_to_bitplane_swiglu_v80",
    "transpile_qwen25_to_chord_moe_v80",
    "validate_step1_head_budget_manifest_v80",
    "verify_fakecuda_spy_positive_controls_v80",
    "verify_lean_m61_witness_parity_v80",
    "write_strict_json_v80",
]
