# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible thin facade (< 250 lines) for ``chord_v80.minimax_vocab``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chord_v80.hub.json_strict import dumps_strict_rfc8259  # noqa: E402
from chord_v80.minimax_vocab import (  # noqa: E402, F401
    _INT_DTYPES,
    _MAX_VALID_SEED,
    CANONICAL_CLUSTERS_V80,
    CANONICAL_DOMAINS_V80,
    CANONICAL_SCRIPTS_V80,
    MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
    NUM_FREQ_DECILES_V80,
    NUM_JOINT_GROUPS_V80,
    PINNED_UNICODE_SCRIPT_TABLE_VERSION_V80,
    QWEN35_0P8B_CAND_A_CORE_PARAMS,
    QWEN35_0P8B_CAND_A_REMOVED_FFN_GROUPS,
    QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_FFN_GROUP_PARAMS,
    QWEN35_0P8B_HIDDEN_SIZE,
    QWEN35_0P8B_M1_CLUSTER_SIZES,
    QWEN35_0P8B_M1_HEAD_SIZES,
    QWEN35_0P8B_M1_TIED_RANKS,
    QWEN35_0P8B_M1_TOTAL_PARAMS,
    QWEN35_0P8B_M1_VOCAB_PARAMS,
    QWEN35_0P8B_M2_RESIDUAL_PARAMS,
    QWEN35_0P8B_M2_RESIDUAL_RANKS,
    QWEN35_0P8B_M2_TIED_RANKS,
    QWEN35_0P8B_TEACHER_CORE_PARAMS,
    QWEN35_0P8B_TEACHER_TOTAL_PARAMS,
    QWEN35_0P8B_TEACHER_VOCAB_PARAMS,
    QWEN35_0P8B_VOCAB_SIZE,
    ExactIntegerBudgetReductionV80,
    MinimaxVocabConfigV80,
    StratifiedMultiSubspaceVocabV80,
    StratifiedVocabPlanV80,
    StreamedMultiDomainStatsV80,
    VocabTaxonomyV80,
    _audit_deployed_model_params_v80,
    _build_live_dataset_provenance_v80,
    _build_m3_discrete_catalog_v80,
    _check_bool,
    _check_deployed_tail_embed_finite_v80,
    _check_float,
    _check_int,
    _classify_codepoint_script_v80,
    _compute_taxonomy_sha256_v80,
    _count_scored_tokens_v80,
    _effective_vocab_chunk,
    _forward_final_hidden_v80,
    _get_embed_and_head_refs_v80,
    _is_code_math_json_token_v80,
    _iter_dense_or_stratified_tiles,
    _measure_model_param_breakdown_v80,
    _normalize_domain_weights_f64,
    _pack_domain_token_streams_v80,
    _pack_domain_token_streams_with_doc_count_v80,
    _score_cluster_catalog_domain_surrogate_f64,
    _select_live_cuda_dtype,
    _split_train_cal_val_docs_v80,
    _StratifiedEmbedWrapperV80,
    _StratifiedLmHeadWrapperV80,
    _unwrap_lm_backbone_v80,
    _verified_jacobi_eigh_f64,
    build_dynamic_cluster_plan_v80,
    build_four_tier_pooled_plan_and_taxonomy_v80,
    build_qwen35_0p8b_reference_ledgers_v80,
    build_vocab_taxonomy_v80,
    check_gap1_acceptance_gates_v80,
    classify_token_string_v80,
    cluster_storage_params_v80,
    compile_stratified_vocab_from_plan_v80,
    compute_spectral_heterogeneity_diagnostics_v80,
    device_spd_metric_factors_f64,
    evaluate_four_arm_vocab_swap_v80,
    evaluate_streamed_bregman_decomposition_v80,
    fit_cluster_semitied_residuals_v80,
    fit_cluster_weighted_svd_v80,
    fit_tail_marginal_bias_minimax_v80,
    hedge_update_log_weights_v80,
    pooled_vs_multi_subspace_param_gap_v80,
    reduce_exact_integer_budget_v80,
    run_live_hf_minimax_vocab_benchmark_v80,
    run_minimax_hedge_compiler_v80,
    solve_exact_bellman_dp_device_v80,
)


def _import_selftest_module() -> Any:
    root_str = str(_REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tests import _minimax_vocab_selftest as st

    return st


def _run_smoke(output_json: str | None = None, seed: int = 20260801) -> dict[str, Any]:
    return _import_selftest_module()._run_smoke(output_json=output_json, seed=seed)


def _run_self_test(output_json: str | None = None, seed: int = 20260801) -> dict[str, Any]:
    return _import_selftest_module()._run_self_test(output_json=output_json, seed=seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Module #40 — Minimax Worst-Domain & Multi-Script Vocabulary Compression"
    )
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-test + 4-dtype FakeCUDA audit")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic multi-script Pooled/M1/M2/M3 + 4-arm smoke")
    parser.add_argument("--hf-model", type=str, default=None, help="Live HF causal LM locator (e.g. Qwen/Qwen3.5-0.8B)")
    parser.add_argument("--max-vocab-params", type=int, default=None, help="Live HF vocab parameter cap")
    parser.add_argument("--fixed-core-params", type=int, default=None, help="Live HF fixed non-vocab core param count")
    parser.add_argument("--max-total-params", type=int, default=None, help="Live HF total parameter cap")
    parser.add_argument("--n-cal-tokens", type=int, default=None, help="Total cal tokens (div by 5, default 81920)")
    parser.add_argument("--n-eval-tokens", type=int, default=None, help="Held-out eval tokens/domain (default 8192)")
    parser.add_argument("--hedge-rounds", type=int, default=None, help="Hedge outer minimax rounds (default 16)")
    parser.add_argument("--vocab-chunk-size", type=int, default=None, help="Strict < V vocab tile width (default 4096)")
    parser.add_argument("--exact-dp-max-bins", type=int, default=None, help="Max exact integer DP bins (default 65536)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional strict RFC-8259 JSON output path")
    parser.add_argument("--seed", type=int, default=20260801, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    _check_int(args.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    is_live = args.hf_model is not None
    if int(args.self_test) + int(args.smoke) + int(is_live) > 1:
        parser.error("--self-test, --smoke, and --hf-model are mutually exclusive")

    live_only = [
        f
        for f, v in (
            ("--max-vocab-params", args.max_vocab_params),
            ("--fixed-core-params", args.fixed_core_params),
            ("--max-total-params", args.max_total_params),
            ("--n-cal-tokens", args.n_cal_tokens),
            ("--n-eval-tokens", args.n_eval_tokens),
            ("--hedge-rounds", args.hedge_rounds),
            ("--vocab-chunk-size", args.vocab_chunk_size),
            ("--exact-dp-max-bins", args.exact_dp_max_bins),
        )
        if v is not None
    ]
    if live_only and not is_live:
        parser.error(f"Live-HF-only flags ({', '.join(live_only)}) require --hf-model")

    if not args.self_test and not args.smoke and not is_live:
        parser.print_help()
        return 0

    if args.self_test:
        print(dumps_strict_rfc8259(_run_self_test(output_json=args.output_json, seed=args.seed), indent=2))
        return 0
    if args.smoke:
        print(dumps_strict_rfc8259(_run_smoke(output_json=args.output_json, seed=args.seed), indent=2))
        return 0

    if not args.hf_model.strip() or "\x00" in args.hf_model:
        parser.error(f"--hf-model must be a clean non-empty locator, got {args.hf_model!r}")

    cfg = MinimaxVocabConfigV80(
        vocab_chunk_size=4096 if args.vocab_chunk_size is None else args.vocab_chunk_size,
        hedge_rounds=16 if args.hedge_rounds is None else args.hedge_rounds,
        exact_dp_max_bins=65536 if args.exact_dp_max_bins is None else args.exact_dp_max_bins,
    )
    cfg.validate()
    rep = run_live_hf_minimax_vocab_benchmark_v80(
        args.hf_model,
        cfg=cfg,
        max_vocab_params=args.max_vocab_params,
        fixed_core_params=args.fixed_core_params,
        max_total_params=args.max_total_params,
        n_cal_tokens=81920 if args.n_cal_tokens is None else args.n_cal_tokens,
        n_eval_tokens_per_domain=8192 if args.n_eval_tokens is None else args.n_eval_tokens,
        output_json=args.output_json,
        seed=args.seed,
    )
    summary = {
        "schema_version": rep["schema_version"],
        "architecture": rep["architecture"]["name"],
        "gates": rep["gates"],
    }
    print(dumps_strict_rfc8259(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
