# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible thin facade (< 250 lines) for ``chord_v80.dense_to_hybrid``.

All pure library logic lives in modular ``src/chord_v80/dense_to_hybrid/`` submodules.
Standalone ``--self-test`` / ``--smoke`` runners live in ``tests/_dense_to_hybrid_selftest.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
from tests._dense_to_hybrid_selftest import (  # noqa: E402, F401
    _require_v80,
    _run_hardened_fake_cuda_purity_audit_v80,
    run_self_test_v80,
    run_synthetic_smoke_v80,
)

from chord_v80.dense_to_hybrid import (  # noqa: E402, F401
    _DEFAULT_ANATOMY_WINDOWS,
    _DEFAULT_BETA_GRID,
    _DEFAULT_CANDIDATE_WINDOWS,
    _DEFAULT_ETA_GRID,
    _DEFAULT_MU_GRID,
    _MAX_SAFE_INT,
    _MAX_SEED_INT,
    _VALID_DEPLOYMENT_REGIMES,
    _VALID_GROUP_OPS,
    QWEN25_0P5B_FFN_DIM,
    QWEN25_0P5B_FFN_GROUP_SIZE,
    QWEN25_0P5B_HEAD_DIM,
    QWEN25_0P5B_HIDDEN_DIM,
    QWEN25_0P5B_NUM_KV_HEADS,
    QWEN25_0P5B_NUM_LAYERS,
    QWEN25_0P5B_NUM_Q_HEADS,
    QWEN25_0P5B_VOCAB_SIZE,
    QWEN25_14B_HIDDEN_DIM,
    QWEN25_14B_PARAMS_EXACT,
    AttentionAnatomyReportV80,
    BellmanCertificateV80,
    DenseToHybridRecipeConfigV80,
    DeploymentRegimeV80,
    DesignDRankPParamsV80,
    GroupOperatorModeV80,
    GroupRoutingSpecV80,
    IntraLayerSplitHFAttentionWrapperV80,
    _assert_json_str_keys_v80,
    _compact_mask_pre_hook_v80,
    _extract_key_valid_mask_2d_v80,
    _extract_model_final_hidden_v80,
    _extract_model_pre_and_post_norm_hidden_v80,
    _fixed_rank_direction_transform,
    _import_sibling_module,
    _is_fake_mode_active,
    _no_autocast_ctx,
    _pure_spd_cg_solve_device_f64,
    _pure_spd_cholesky_solve_device_f64,
    _remove_compact_mask_hook_v80,
    _resolve_hf_layers_v80,
    _run_hf_dense_to_hybrid_pipeline_v80,
    _shift_target_mask_to_pred_positions_v80,
    _validate_bool_strict,
    _validate_float_strict,
    _validate_hf_full_attn_layer_v80,
    _validate_int_strict,
    _validate_seed_strict,
    adaptive_bounded_archive_attention_v80,
    adaptive_bounded_group_bytes_v80,
    adaptive_full_bytes_v80,
    adaptive_tree_levels_v80,
    adaptive_tree_slots_v80,
    assert_strict_rfc8259_json_v80,
    build_matched_byte_split_plan_gpu_v80,
    build_matched_byte_split_plan_v80,
    build_multi_depth_retrieval_probe_batch_v80,
    calibrate_design_d_rank_p_group_v80,
    compute_control_a_four_arm_shapley_v80,
    compute_doc_starts_device_v80,
    compute_exact_gcd_byte_bins_v80,
    compute_group_storage_bytes_v80,
    compute_signed_pairwise_interaction_matrix_v80,
    coupled_protected_rollback_gate_v80,
    design_d_group_bytes_v80,
    design_d_rank_p_attention_v80,
    dyadic_frontier_live_nodes_v80,
    evaluate_protected_retrieval_em_v80,
    exact_streaming_cache_ledger_v80,
    gpu_attention_anatomy_probe_v80,
    gpu_joint_bellman_dp_certified_v80,
    gpu_pairwise_interaction_bellman_dp_v80,
    intra_layer_group_split_attention_v80,
    make_default_design_d_params_v80,
    patch_hf_model_dense_to_hybrid_v80,
    plan_out_of_core_14b_residency_v80,
    qwen25_0p5b_parameter_ledger_v80,
    qwen25_dense_params_exact_v80,
    qwen25_four_tier_vocab_params_exact_v80,
    run_frozen_mixer_counterfactuals_v80,
    run_three_probe_diagnostic_gpu_v80,
    run_three_probe_diagnostic_suite_v80,
    scale_preserving_suffix_ffn_scores_v80,
    select_design_d_params_for_grid_v80,
    sequential_eta_adaptive_protected_ridge_v80,
    static_dyadic_group_bytes_v80,
    streamed_terminal_kl_from_hidden_v80,
    streamed_terminal_rmsnorm_newton_cg_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
    wy_fused_physical_delta_step_v80,
)
from chord_v80.dense_to_hybrid import __all__ as _PKG_ALL  # noqa: E402
from chord_v80.hub.hf_unwrap import select_runtime_dtype_v80  # noqa: E402

__all__ = [
    *_PKG_ALL,
    "_require_v80",
    "_run_hardened_fake_cuda_purity_audit_v80",
    "main",
    "run_live_hf_dense_to_hybrid_v80",
    "run_self_test_v80",
    "run_synthetic_smoke_v80",
]


@torch.no_grad()
def run_live_hf_dense_to_hybrid_v80(
    *,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    deployment_regime: DeploymentRegimeV80 = "static_frontier",
    n_retained_groups: int = 12,
    seqlen_diag: int = 512,
    target_cache_seqlen: int = 8192,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Live CUDA GPU Dense-to-Hybrid 3-Probe Diagnostic + Equal-Byte Split Shootout (fails closed without CUDA)."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a nonempty string")
    if deployment_regime not in _VALID_DEPLOYMENT_REGIMES:
        raise ValueError(f"deployment_regime must be in {_VALID_DEPLOYMENT_REGIMES}, got {deployment_regime!r}")
    n_ret_i = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0)
    seq_diag_i = _validate_int_strict(seqlen_diag, "seqlen_diag", min_val=64)
    tgt_seq_i = _validate_int_strict(target_cache_seqlen, "target_cache_seqlen", min_val=64)
    seed_i = _validate_seed_strict(seed, "seed")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Live HF Dense-to-Hybrid recipe requires CUDA GPU (strict #666 hard rule — refusing CPU model eval!)"
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    run_dtype = select_runtime_dtype_v80(dev, requested="auto", compute_capability=(cc_major, cc_minor))
    gpu_name = torch.cuda.get_device_name(0)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_name, dtype=run_dtype, trust_remote_code=False, attn_implementation="sdpa"
        )
        .to(device=dev)
        .eval()
    )

    return _run_hf_dense_to_hybrid_pipeline_v80(
        model,
        tokenizer,
        model_name=model_name,
        dev=dev,
        run_dtype=run_dtype,
        gpu_name=gpu_name,
        cc_str=f"{cc_major}.{cc_minor}",
        deployment_regime=deployment_regime,
        n_retained_groups=n_ret_i,
        seqlen_diag=seq_diag_i,
        target_cache_seqlen=tgt_seq_i,
        seed=seed_i,
        synthetic_verification_only=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Dense-to-Hybrid Root-Cause Diagnostic & Optimal Transpile Recipe"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run full synthetic self-test + 4-dtype FakeCUDA audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature offline Qwen2 3-probe + split smoke test")
    mode.add_argument("--live-hf", action="store_true", help="Run live GPU diagnostic + split shootout (requires CUDA)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--regime", type=str, default="static_frontier", choices=_VALID_DEPLOYMENT_REGIMES)
    parser.add_argument("--n-retained-groups", type=int, default=12)
    parser.add_argument("--seqlen-diag", type=int, default=512)
    parser.add_argument("--target-cache-seqlen", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test_v80()
    elif args.smoke:
        res = run_synthetic_smoke_v80()
    else:
        res = run_live_hf_dense_to_hybrid_v80(
            model_name=args.model,
            deployment_regime=args.regime,
            n_retained_groups=args.n_retained_groups,
            seqlen_diag=args.seqlen_diag,
            target_cache_seqlen=args.target_cache_seqlen,
            seed=args.seed,
        )

    out_s = assert_strict_rfc8259_json_v80(res)
    if args.output_json:
        Path(args.output_json).write_text(out_s + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
