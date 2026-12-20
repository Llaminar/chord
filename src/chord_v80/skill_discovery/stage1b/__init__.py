# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Stage 1B two-regime empirical skill-transfer discovery package."""

from __future__ import annotations

import os
import sys

# AGENTS.md Rule 5: Set cuBLAS Ozaki FP64 Tensor-Core emulation BEFORE importing torch!
_TORCH_IMPORTED_BEFORE_OZAKI_STAGE1B_V80: bool = "torch" in sys.modules
os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "performant")

from chord_v80.skill_discovery.stage1b.batched_rollout import (  # noqa: E402
    BatchedStaticRolloutDecoderV80,
    verify_batched_vs_scalar_greedy_parity_v80,
)
from chord_v80.skill_discovery.stage1b.cli import (  # noqa: E402
    build_stage1b_arg_parser_v80,
    main_stage1b_v80,
    run_fakecuda_stage1b_audit_v80,
    run_stage1b_self_test_v80,
    run_stage1b_smoke_v80,
)
from chord_v80.skill_discovery.stage1b.config import (  # noqa: E402
    DEFAULT_DOSE_GRID_V80,
    DEFAULT_RECIP_FFN_LAYERS_V80,
    DEFAULT_SOURCE_FFN_LAYERS_V80,
    DEFAULT_TANGENT_ALPHAS_V80,
    LOCKED_DEV_MANIFEST_SHA256_V80,
    PINNED_QWEN35_TOKENIZER_SHA256_V80,
    PINNED_REVISIONS_STAGE1B_V80,
    REGIME1_ARMS_V80,
    REGIME2_ARMS_V80,
    STAGE1B_SCHEMA_V80,
    TRITON_BYTE_GKD_PINNED_SHA256_V80,
    VALID_STAGE1B_REGIMES_V80,
    Stage1BConfigV80,
    select_stage1b_admission_plan_v80,
    verify_triton_byte_gkd_digest_v80,
)
from chord_v80.skill_discovery.stage1b.evaluation import (  # noqa: E402
    assemble_stage1b_report_v80,
    classify_stage1b_outcome_v80,
    compute_paired_task_diagnostics_v80,
    evaluate_source_lora_eligibility_v80,
    evaluate_stage1b_discovery_gate_v80,
    evaluate_strong_teacher_eligibility_v80,
)
from chord_v80.skill_discovery.stage1b.full_input_adapter import (  # noqa: E402
    FullInputLoRAAdapterV80,
    assert_only_stage1b_adapters_trainable_v80,
    attach_full_input_lora_v80,
    detach_full_input_lora_v80,
    resolve_stage1b_layer_indices_v80,
    restore_lora_state_v80,
    select_stage1b_placement_sites_v80,
    snapshot_lora_state_v80,
)
from chord_v80.skill_discovery.stage1b.local_transport import (  # noqa: E402
    build_dose_matched_transport_and_nulls_v80,
    fit_per_site_alignments_v80,
    fit_sample_normalized_transport_v80,
    verify_source_identity_and_refit_v80,
)
from chord_v80.skill_discovery.stage1b.panels import (  # noqa: E402
    compute_tokenizer_digest_v80,
    make_balanced_stage1b_batches_v80,
    pack_complete_code_buckets_v80,
    subdivide_stage1b_dev_manifest_v80,
    verify_identical_tokenizers_v80,
)
from chord_v80.skill_discovery.stage1b.prose_trust_region import (  # noqa: E402
    ProseTrustRegionControllerV80,
    compute_exact_prose_trust_losses_v80,
    evaluate_selection_safeguards_v80,
)
from chord_v80.skill_discovery.stage1b.runner import (  # noqa: E402
    run_stage1b_live_discovery_v80,
    run_stage1b_synthetic_discovery_v80,
)
from chord_v80.skill_discovery.stage1b.syntax_anchor import (  # noqa: E402
    SYNTAX_CLASS_NAMES_V80,
    build_syntax_class_lut_v80,
    chunked_syntax_margin_hinge_loss_v80,
    classify_syntax_token_classes_v80,
    precompute_pristine_syntax_margins_v80,
)
from chord_v80.skill_discovery.stage1b.tangent_observatory import (  # noqa: E402
    calibrate_relative_branch_rms_dose_v80,
    compute_output_fisher_norm_v80,
    measure_fisher_tangent_and_barrier_v80,
    measure_signed_logprob_agreement_v80,
)
from chord_v80.skill_discovery.stage1b.tiled_token_kd import (  # noqa: E402
    compute_token_vs_byte_chain_decomp_v80,
    tiled_token_kd_loss_v80,
)
from chord_v80.skill_discovery.stage1b.train_engine import (  # noqa: E402
    VALID_STAGE1B_OBJECTIVES_V80,
    adamw_step_pure_v80,
    clip_grad_norm_pure_v80,
    cosine_warmup_lr_v80,
    run_preservation_ablation_v80,
    train_stage1b_adapter_v80,
)

__all__ = [
    "BatchedStaticRolloutDecoderV80",
    "DEFAULT_DOSE_GRID_V80",
    "DEFAULT_RECIP_FFN_LAYERS_V80",
    "DEFAULT_SOURCE_FFN_LAYERS_V80",
    "DEFAULT_TANGENT_ALPHAS_V80",
    "FullInputLoRAAdapterV80",
    "LOCKED_DEV_MANIFEST_SHA256_V80",
    "PINNED_QWEN35_TOKENIZER_SHA256_V80",
    "PINNED_REVISIONS_STAGE1B_V80",
    "ProseTrustRegionControllerV80",
    "REGIME1_ARMS_V80",
    "REGIME2_ARMS_V80",
    "STAGE1B_SCHEMA_V80",
    "SYNTAX_CLASS_NAMES_V80",
    "Stage1BConfigV80",
    "TRITON_BYTE_GKD_PINNED_SHA256_V80",
    "VALID_STAGE1B_OBJECTIVES_V80",
    "VALID_STAGE1B_REGIMES_V80",
    "_TORCH_IMPORTED_BEFORE_OZAKI_STAGE1B_V80",
    "adamw_step_pure_v80",
    "assemble_stage1b_report_v80",
    "assert_only_stage1b_adapters_trainable_v80",
    "attach_full_input_lora_v80",
    "build_dose_matched_transport_and_nulls_v80",
    "build_stage1b_arg_parser_v80",
    "build_syntax_class_lut_v80",
    "calibrate_relative_branch_rms_dose_v80",
    "chunked_syntax_margin_hinge_loss_v80",
    "classify_stage1b_outcome_v80",
    "classify_syntax_token_classes_v80",
    "clip_grad_norm_pure_v80",
    "compute_exact_prose_trust_losses_v80",
    "compute_output_fisher_norm_v80",
    "compute_paired_task_diagnostics_v80",
    "compute_token_vs_byte_chain_decomp_v80",
    "compute_tokenizer_digest_v80",
    "cosine_warmup_lr_v80",
    "detach_full_input_lora_v80",
    "evaluate_selection_safeguards_v80",
    "evaluate_source_lora_eligibility_v80",
    "evaluate_stage1b_discovery_gate_v80",
    "evaluate_strong_teacher_eligibility_v80",
    "fit_per_site_alignments_v80",
    "fit_sample_normalized_transport_v80",
    "main_stage1b_v80",
    "make_balanced_stage1b_batches_v80",
    "measure_fisher_tangent_and_barrier_v80",
    "measure_signed_logprob_agreement_v80",
    "pack_complete_code_buckets_v80",
    "precompute_pristine_syntax_margins_v80",
    "resolve_stage1b_layer_indices_v80",
    "restore_lora_state_v80",
    "run_fakecuda_stage1b_audit_v80",
    "run_preservation_ablation_v80",
    "run_stage1b_live_discovery_v80",
    "run_stage1b_self_test_v80",
    "run_stage1b_smoke_v80",
    "run_stage1b_synthetic_discovery_v80",
    "select_stage1b_admission_plan_v80",
    "select_stage1b_placement_sites_v80",
    "snapshot_lora_state_v80",
    "subdivide_stage1b_dev_manifest_v80",
    "tiled_token_kd_loss_v80",
    "train_stage1b_adapter_v80",
    "verify_batched_vs_scalar_greedy_parity_v80",
    "verify_identical_tokenizers_v80",
    "verify_source_identity_and_refit_v80",
    "verify_triton_byte_gkd_digest_v80",
]
