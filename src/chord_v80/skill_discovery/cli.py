# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, fail-closed live-HF gate, expanded 4-dtype FakeCUDA purity audit & --self-test/--smoke."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.skill_discovery.config import (
    DiscoveryConfigV80,
    derive_eval_checkpoints_v80,
    select_priority_shedding_plan_v80,
)
from chord_v80.skill_discovery.dev_manifest import build_synthetic_dev_manifest_v80
from chord_v80.skill_discovery.discovery_pipeline import run_synthetic_discovery_end_to_end_v80
from chord_v80.skill_discovery.functional_transport import (
    build_donor_independent_zero_init_v80,
    build_matched_orthogonal_null_v80,
    compute_history_twin_obstruction_v80,
    decompose_fixed_feature_obstruction_v80,
    fit_rank_r_protected_projection_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.live_helpers import (
    build_aligned_gkd_batches_v80,
    compute_measured_layer_sim_v80,
    gather_verified_byte_aligned_rows_tensor_v80,
    scatter_aligned_gkd_targets_tensor_v80,
    slice_completion_batches_tensor_v80,
)
from chord_v80.skill_discovery.live_runner import run_live_hf_discovery_v80
from chord_v80.skill_discovery.specialization import (
    compute_matrix_spectrum_metrics_v80,
    decompose_local_vs_drift_response_v80,
    make_causal_response_controls_v80,
    match_layers_monotone_dp_tensor_v80,
)
from chord_v80.skill_discovery.static_graph_engine import (
    chunked_completion_ce_loss_v80,
    chunked_greedy_argmax_step_v80,
)
from chord_v80.skill_discovery.stats_pure import (
    compute_seven_arm_contrasts_tensor_v80,
    paired_bootstrap_ci_tensor_pure_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import (
    NUM_BYTE_BUCKETS_V80,
    aggregate_chunked_byte_probs_v80,
    compute_byte_level_divergences_v80,
    compute_chunked_greedy_margin_stability_v80,
    compute_streamed_partition_chain_rule_v80,
    compute_tiled_hidden_kl_v80,
)


def run_fakecuda_skill_discovery_audit_v80() -> dict[str, Any]:
    """Run expanded 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA purity audit across ALL GPU kernels (B22)."""
    v_sz = 320
    chunk_sz = 64
    m_rows = 6
    d_in = 6
    d_out = 4

    def _workload(dev: torch.device, dtype: torch.dtype) -> None:
        h_b = torch.randn((m_rows, d_in), device=dev, dtype=dtype)
        h_c = torch.randn((m_rows, d_in), device=dev, dtype=dtype)
        h_r = torch.randn((m_rows, d_out), device=dev, dtype=dtype)
        x_p = torch.randn((m_rows, d_in), device=dev, dtype=dtype)
        w_lm = torch.randn((v_sz, d_out), device=dev, dtype=dtype)
        bkt = torch.arange(v_sz, device=dev, dtype=torch.int64) % 256
        tgt = torch.arange(m_rows, device=dev, dtype=torch.int64) % v_sz
        msk = torch.ones((m_rows,), device=dev, dtype=dtype)

        decompose_local_vs_drift_response_v80(h_b, h_c, h_c + h_b, f_base_on_hc=h_b, row_mask=msk)
        compute_matrix_spectrum_metrics_v80(h_b, h_c, max_gram_dim=8)
        make_causal_response_controls_v80(h_b, seed=7)
        match_layers_monotone_dp_tensor_v80(torch.randn((4, 6), device=dev, dtype=dtype), max_displacement=2)
        paired_bootstrap_ci_tensor_pure_v80(
            torch.randn((8,), device=dev, dtype=dtype), n_bootstrap=128, seed=7, chunk_size=64
        )
        compute_seven_arm_contrasts_tensor_v80(torch.ones((7, 8), device=dev, dtype=dtype), n_bootstrap=128, seed=7)
        idx_al = torch.arange(4, device=dev, dtype=torch.int64)
        gather_verified_byte_aligned_rows_tensor_v80(h_b.view(2, 3, d_in), h_r.view(2, 3, d_out), idx_al, idx_al)
        p_don_s = torch.full((2, 3, NUM_BYTE_BUCKETS_V80), 1.0 / float(NUM_BYTE_BUCKETS_V80), device=dev, dtype=dtype)
        c_m = torch.ones((2, 3), device=dev, dtype=dtype)
        a_m = torch.ones((2, 3), device=dev, dtype=torch.int64)
        scatter_aligned_gkd_targets_tensor_v80(p_don_s, c_m, a_m, idx_al, idx_al)
        # B22: Audit live GKD batch builder (even + odd-batch wraparound) & static batch slicing (0 traps!)
        gkd_ids = torch.zeros((3, 2), device=dev, dtype=torch.int64)
        gkd_cm = torch.ones((3, 2), device=dev, dtype=torch.float32)
        gkd_am = torch.ones((3, 2), device=dev, dtype=torch.int64)
        gkd_pd = torch.full((3, 2, NUM_BYTE_BUCKETS_V80), 1.0 / float(NUM_BYTE_BUCKETS_V80), device=dev, dtype=dtype)
        gkd_idx = torch.arange(4, device=dev, dtype=torch.int64)
        gkd_pk = {"input_ids": gkd_ids, "completion_mask": gkd_cm, "attention_mask": gkd_am}
        build_aligned_gkd_batches_v80(gkd_pk, gkd_pd, [], batch_size=3, flat_indices=(gkd_idx, gkd_idx))
        build_aligned_gkd_batches_v80(gkd_pk, gkd_pd, [], batch_size=2, flat_indices=(gkd_idx, gkd_idx))
        slice_completion_batches_tensor_v80(gkd_pk, batch_size=2)
        al = fit_uncontaminated_alignment_v80(h_b, h_r, method="procrustes")
        compute_measured_layer_sim_v80(
            {(0, "ffn"): h_b.view(2, 3, d_in)}, {(0, "ffn"): {"y": h_r.view(2, 3, d_out)}},
            [0], 1, al["q_mat"], idx_al, idx_al, dev,
        )
        fit_uncontaminated_alignment_v80(h_b, h_r, method="ridge")
        fit_uncontaminated_alignment_v80(h_b, h_r, method="cca_svd", cca_rank=3)
        y_tgt = h_b.to(torch.float64) @ al["q_mat"]
        fit_res = fit_rank_r_protected_projection_v80(
            h_b, y_tgt, x_p, rank=2, input_subspace_dim=4, prose_row_weights=msk, obstruction_ranks=(2, 4)
        )
        fit_rank_r_protected_projection_v80(
            h_b, y_tgt, x_p, rank=2, input_subspace_dim=4, exact_gram_dim_limit=2, obstruction_ranks=(2, 4)
        )
        decompose_fixed_feature_obstruction_v80(h_b, y_tgt, ranks=(2, 4), w_fitted=fit_res["w_full"])
        compute_history_twin_obstruction_v80(h_b, h_c, h_r, h_r + 0.1, lip_bound_l=0.5)
        build_donor_independent_zero_init_v80(4, d_out, 2, seed=9, device=dev)
        build_matched_orthogonal_null_v80(
            fit_res["factor_a"], fit_res["factor_b"], u_sub=fit_res["u_sub"], x_cal=h_b, seed=11
        )
        p_d, _ = aggregate_chunked_byte_probs_v80(h_r, w_lm, bkt, vocab_chunk_size=chunk_sz, use_triton=False)
        compute_byte_level_divergences_v80(p_d, p_d, row_mask=msk)
        compute_tiled_hidden_kl_v80(h_r, h_r + 0.01, w_lm, w_lm, row_mask=msk, vocab_chunk_size=chunk_sz)
        compute_streamed_partition_chain_rule_v80(
            h_r, h_r + 0.01, w_lm, {"byte_259": (bkt, 259)}, row_mask=msk, vocab_chunk_size=chunk_sz
        )
        compute_chunked_greedy_margin_stability_v80(
            h_r, h_r + 0.01, w_lm, w_lm, row_mask=msk, vocab_chunk_size=chunk_sz, use_triton=False
        )
        chunked_greedy_argmax_step_v80(h_r, w_lm, vocab_chunk_size=chunk_sz)
        chunked_completion_ce_loss_v80(h_r, tgt, msk, w_lm, vocab_chunk_size=chunk_sz)

    report = run_fakecuda_purity_audit_v80(_workload, mv_elem_cap=m_rows * v_sz)
    return asdict(report)


def run_self_test_v80(*, output_json: str | Path | None = None) -> dict[str, Any]:
    """Deterministic synthetic CI self-test covering all Stages 0/A/B/C + expanded FakeCUDA audit."""
    manifest = build_synthetic_dev_manifest_v80()
    discovery = run_synthetic_discovery_end_to_end_v80(manifest, device="cpu")
    fakecuda = run_fakecuda_skill_discovery_audit_v80()
    shedding = select_priority_shedding_plan_v80(
        700.0, projected_gkd_sec=120.0, projected_dense_sec=120.0, projected_exploratory_sec=100.0, max_wall_sec=1200.0
    )
    passed = (
        bool(fakecuda["passed"])
        and bool(discovery["functional_test_locked"])
        and (not bool(discovery["functional_test_touched"]))
        and (not bool(discovery["diagnosis"]["ready_for_lean_formalization"]))
        and float(discovery["stage_a_specialization"]["local_vs_drift"]["identity_err"]) < 1e-10
        and float(discovery["stage_b_functional_transport"]["alignment_procrustes_orth_err"]) < 1e-10
        and bool(discovery["stage_b_functional_transport"]["null_mixer_rms_matched"])
        and bool(discovery["stage_b_functional_transport"]["null_ffn_rms_matched"])
        and bool(discovery["lean_bridge_observables"]["greedy_syntax_margin_stability"]["preserved_cert_ok"])
        and bool(shedding["admitted"])
    )
    out = {
        "passed": bool(passed),
        "synthetic_verification_only": True,
        "fakecuda_4dtype_audit": fakecuda,
        "priority_shedding_check": shedding,
        "discovery_summary": {
            "diagnosis": discovery["diagnosis"],
            "stage0_status": discovery["stage0_source_eligibility"]["status"],
            "alignment_orth_err": discovery["stage_b_functional_transport"]["alignment_procrustes_orth_err"],
            "chain_rule_byte_err": discovery["lean_bridge_observables"]["multi_partition_chain_rule"]["byte_259"][
                "chain_identity_err_max"
            ],
            "total_wall_sec": discovery["total_wall_sec"],
        },
        "provenance": build_run_provenance_v80(
            entrypoint="chord_v80.skill_discovery.cli:run_self_test_v80",
            source_paths=["src/chord_v80/skill_discovery", "benchmarks/v7_0_transport/skill_transfer_discovery_v80.py"],
            dataset_splits=manifest["splits"],
            extra={"synthetic_verification_only": True},
        ),
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(out, indent=2) + "\n")
    return out


def run_smoke_v80(*, output_json: str | Path | None = None) -> dict[str, Any]:
    """Fast smoke test verifying dev-manifest lock + 7-arm synthetic discovery end-to-end."""
    manifest = build_synthetic_dev_manifest_v80(n_cal=4, n_int=4, n_donor=4, n_val=4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rep = run_synthetic_discovery_end_to_end_v80(manifest, device=dev)
    rep["smoke_passed"] = (
        bool(rep["functional_test_locked"])
        and (not bool(rep["functional_test_touched"]))
        and (not bool(rep["diagnosis"]["ready_for_lean_formalization"]))
    )
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(rep, indent=2) + "\n")
    return rep


def build_arg_parser_v80() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chord v8.0 Stage 1 Cross-Architecture Skill-Transfer Discovery")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--self-test", action="store_true", help="Run CI self-test + 4-dtype FakeCUDA audit.")
    mode.add_argument("--smoke", action="store_true", help="Run fast synthetic 7-arm discovery smoke test.")
    mode.add_argument("--live-hf", action="store_true", help="Run live NVIDIA L4 discovery (fail-closed on CPU).")
    parser.add_argument("--dev-manifest", type=str, default=None, help="Path to verified dev-only MBPP+WT2 manifest.")
    parser.add_argument(
        "--expected-manifest-sha256", type=str, default=None, help="Pinned raw SHA-256 of dev manifest."
    )
    parser.add_argument("--base-hf", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--coder-hf", type=str, default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--recipient-hf", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--n-train-steps", type=int, default=48)
    parser.add_argument("--max-wall-sec", type=float, default=5400.0)
    parser.add_argument("--max-census-gram-dim", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def main_v80(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    n_steps = int(args.n_train_steps)
    cfg = DiscoveryConfigV80(
        n_train_steps=n_steps,
        eval_checkpoints=derive_eval_checkpoints_v80(n_steps),
        max_wall_sec=float(args.max_wall_sec),
        seed=int(args.seed),
    )
    cfg.validate()

    if args.self_test:
        res = run_self_test_v80(output_json=args.output_json)
        print(dumps_strict_rfc8259(res["discovery_summary"]))
        return 0 if bool(res["passed"]) else 1

    if args.smoke:
        res = run_smoke_v80(output_json=args.output_json)
        print(dumps_strict_rfc8259({"smoke_passed": res["smoke_passed"], "diagnosis": res["diagnosis"]}))
        return 0 if bool(res["smoke_passed"]) else 1

    if args.live_hf:
        if not args.dev_manifest:
            raise ValueError("--live-hf requires --dev-manifest pointing to a verified dev-only manifest")
        rep = run_live_hf_discovery_v80(
            dev_manifest_path=args.dev_manifest,
            expected_manifest_sha256=args.expected_manifest_sha256,
            base_hf=args.base_hf,
            coder_hf=args.coder_hf,
            recipient_hf=args.recipient_hf,
            cfg=cfg,
            output_json=args.output_json,
            max_census_gram_dim=int(args.max_census_gram_dim),
        )
        print(dumps_strict_rfc8259({"diagnosis": rep["diagnosis"], "total_wall_sec": rep["total_wall_sec"]}))
        return 0

    parser.print_help()
    return 2
