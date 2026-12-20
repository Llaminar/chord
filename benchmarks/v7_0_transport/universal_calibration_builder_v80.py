# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible facade for ``chord_v80.calibration`` (Module #43, < 250 lines).

All library implementation lives in modular ``src/chord_v80/calibration/`` submodules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._calibration_selftest import (  # noqa: E402, F401
    _run_fakecuda_purity_audit_t79,
    run_self_test,
)

from chord_v80.calibration import (  # noqa: E402, F401
    _CHORD_V80_TILED_ATTN_NAME,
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
    BehavioralDelimiterFSMV80,
    CalibrationAxisSpec,
    CalibrationCoverageAuditV80,
    CalibrationRecordV80,
    CalibrationTokenBatchV80,
    CanonicalHubSpecV80,
    MahalanobisSaturationMeterGPU,
    SplitName,
    StageCoverageV80,
    StageFeatureProviderV80,
    TeacherRolloutProviderV80,
    UniversalCalibrationBundleV80,
    UniversalCalibrationConfigV80,
    _accumulate_normalized_gram_gpu_v80,
    _audit_parts_v80,
    _batch_row_fp_gpu_v80,
    _batch_row_fp_host_v80,
    _build_1d_bool_on_device,
    _build_1d_float64_on_device,
    _build_1d_int64_on_device,
    _build_hf_causal_lm_feature_provider_v80,
    _build_synthetic_records_v80,
    _canonicalize_device_v80,
    _check_bool,
    _check_float,
    _check_int,
    _check_nonempty_str_v80,
    _check_optional_str_v80,
    _chord_v80_tiled_causal_attention_fn,
    _collect_batches_fp_gpu_v80,
    _collect_external_eval_texts_v80,
    _encode_int_seq_bytes,
    _extract_feature_rows_v80,
    _extract_probe_token_rows_v80,
    _fp_sets_disjoint_gpu_v80,
    _gram_invariants_gpu_v80,
    _is_fake_tensor_v80,
    _json_safe_float,
    _pack_records_to_batch_v80,
    _pack_unpadded_doc_blocks_v80,
    _resolve_hf_text_backbone_v80,
    _run_smoke,
    _seed_mandatory_cell_rows_gpu_v80,
    _select_exposure_floor_flags_host_v80,
    _select_exposure_floor_records_gpu_v80,
    _strict_bool_scalar_tensor_v80,
    _symmetrize_safe_v80,
    _tensor_rows_fp_gpu_v80,
    _TinyDeterministicTokenizerV80,
    _tokenize_text_strict_v80,
    _validate_sha256_hex_v80,
    _validate_strict_json_value_v80,
    _verify_split_manifest_integrity_v80,
    accumulate_masked_histograms_gpu_v80,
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
    assign_component_split_v80,
    audit_calibration_coverage_v80,
    build_canonical_111_axes_v80,
    build_universal_calibration_v80,
    canonical_text_v80,
    evaluate_code_retention_v80,
    evaluate_local_execution_certificate_v80,
    evaluate_student_prob_floors_tiled_v80,
    export_calibration_report_v80,
    extract_protected_identities_v80,
    greedy_d_optimal_select_gpu_v80,
    hedge_catalog_v80,
    load_dataset_manifest_v80,
    partition_records_disjoint_v80,
    relative_mass_ratio_v80,
    sample_next_token_tiled_gpu_v80,
    sha256_fields_v80,
    summarize_functional_retention_v80,
    validate_axes_catalogue_v80,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chord v8.0 Module #43 Universal Calibration Builder")
    ap.add_argument("--self-test", action="store_true", help="Run full 80-test suite + 4-dtype FakeCUDA audit")
    ap.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke build & audit")
    ap.add_argument("--build-hf", action="store_true", help="Build universal calibration bundle on a real HF model")
    ap.add_argument("--model", type=str, default=None, help="HF model name/path for --build-hf")
    ap.add_argument("--dataset-manifest", type=str, default=None, help="JSON/JSONL manifest path for --build-hf")
    ap.add_argument("--hub-name", type=str, default="hubQwen3508B", help="Canonical Hub name")
    ap.add_argument("--device", type=str, default="cuda", help="Target compute device (production refuses cpu)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ap.add_argument("--output-json", type=str, default=None, help="Optional output JSON path")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_self_test(
            device="cpu" if args.device == "cuda" else args.device, seed=args.seed, output_json=args.output_json
        )
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.smoke:
        rep = _run_smoke(
            device="cpu" if args.device == "cuda" else args.device, seed=args.seed, output_json=args.output_json
        )
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.build_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not args.model or not args.dataset_manifest:
            raise SystemExit("--build-hf requires both --model and --dataset-manifest")
        dev = _canonicalize_device_v80(args.device)
        if dev.type != "cuda":
            raise RuntimeError(f"Production --build-hf requires a CUDA device (`#666`), got {dev}")
        hub = CANONICAL_HUBS_V80.get(args.hub_name)
        if hub is None:
            raise SystemExit(f"Unknown canonical hub {args.hub_name!r}; expected one of {list(CANONICAL_HUBS_V80)}")
        records = load_dataset_manifest_v80(args.dataset_manifest)
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        model = (
            AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=False)
            .to(dev)
            .eval()
        )
        cfg = UniversalCalibrationConfigV80(
            hub_name=hub.name,
            hidden_size=hub.hidden_size,
            vocab_size=hub.vocab_size,
            ops_length=hub.ops_length,
            device=str(dev),
            seed=args.seed,
            self_test_only=False,
        )
        feat_prov = _build_hf_causal_lm_feature_provider_v80(model, cfg.resolved_stage_ids(), device=dev)
        bundle = build_universal_calibration_v80(records, tokenizer=tok, cfg=cfg, feature_provider=feat_prov)
        eval_aud = audit_calibration_coverage_v80(bundle, feature_provider=feat_prov, phase="frozen_eval")
        rep = export_calibration_report_v80(bundle, audit=eval_aud, output_json=args.output_json)
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
