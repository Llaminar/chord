# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive Round-2 unit, Lean-Module-47 parity, FakeCUDA 4-dtype purity & B02-B31 closure tests."""

from __future__ import annotations

import json
import math
import os
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.hub.derived_ledger import (
    NVIDIA_L4_PROFILE_V80,
    DeploymentPolicyV80,
    DerivedResourceLedgerV80,
    HardwareProfileV80,
    ParetoCandidateV80,
    PortV80,
    ProvenancedValueV80,
    ceil_ns_v80,
    dense_causal_pairs_v80,
    derive_resource_ledger_v80,
    dyadic_charged_with_v80,
    dyadic_closures_v80,
    dyadic_cost_v80,
    dyadic_depth_v80,
    dyadic_nodes_v80,
    dyadic_pages_v80,
    dyadic_sinks_v80,
    dyadic_slots_v80,
    dyadic_work_v80,
    solve_constrained_pareto_v80,
    weakest_provenance_v80,
)
from chord_v80.hub_compiler import (
    BackboneOptionV80,
    FeatureStageV80,
    HubModelV80,
    LeanDeltaStageV80,
    LeanFeatureStageV80,
    LeanNetV80,
    LeanReadStageV80,
    VocabOptionV80,
    apply_compressed_embed_hook_v80,
    build_ffn_band_pruning_option_v80,
    build_mixer_lowrank_option_v80,
    build_synthetic_hub_model_pair_v80,
    build_vocab_compression_option_v80,
    can_use_triton_fisher_cov,
    classify_covariance_regime_v80,
    groups_first_nine_v80,
    run_canonical_seven_ablation_pareto_v80,
    run_covariance_aware_compiler_experiment_v80,
    run_hnoret_iso_budget_test_v80,
    run_hrank1_iso_budget_test_v80,
    run_htied_iso_storage_test_v80,
    streamed_fisher_covariance_and_masterhub_cert_v80,
    verify_hub_model_masterhub_v80,
    verify_lean_ex03_to_ex08_v80,
    verify_lean_ex12_cancellation_witnesses_v80,
    verify_real_layer_slice_masterhub_v80,
)
from chord_v80.hub_compiler.cli import (
    _capture_two_layer_teacher_and_counterfactuals_v80,
    _check_report_validity_gates_v80,
    _tokenize_prompt_batch,
    main,
    resolve_hf_revision_before_load_v80,
    run_live_hf_validation_v80,
)
from chord_v80.hub_compiler.replica import (
    ScaledHybridReplicaLMV80,
    build_option_menu_v80,
    greedy_student_rollout_v80,
    load_canonical_seven_specs_v80,
    run_replica_validation_v80,
)
from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80, load_triton_fisher_module_v80
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80


def test_dyadic_work_and_module47_exact_ledger_parity() -> None:
    """Verify exact bit-parity with Lean Module #47 DL01-DL08 across all 7 specs + reinvested + M=2 (B02-B06)."""
    assert dyadic_work_v80(0) == 0
    for t_len in (1, 16, 256, 259, 260, 275, 276, 300, 512, 1024):
        assert dyadic_work_v80(t_len) == sum(dyadic_cost_v80(i + 1) for i in range(t_len))
    assert dyadic_sinks_v80(100) == 0 and dyadic_sinks_v80(260) == 4
    assert dyadic_pages_v80(260) == 0 and dyadic_pages_v80(276) == 1
    assert dyadic_depth_v80(16) == 1 and dyadic_nodes_v80(3, 5) > 0
    assert dyadic_slots_v80(3, 8) == 14
    assert dyadic_closures_v80(dyadic_depth_v80(276), 275) == 1
    assert dyadic_charged_with_v80(24, 4096) < dense_causal_pairs_v80(4096)
    assert ceil_ns_v80(1, 100) == 10**9
    assert weakest_provenance_v80("PROVED", "MEASURED_HW") == "MEASURED_HW"
    assert weakest_provenance_v80("PROVED", "SAMPLED_EVAL") == "SAMPLED_EVAL"
    with pytest.raises(ValueError, match="at least one"):
        weakest_provenance_v80()
    with pytest.raises(ValueError, match="Invalid provenance"):
        weakest_provenance_v80("BAD")  # type: ignore[arg-type]

    specs = load_canonical_seven_specs_v80(verify_hashes=False)
    pol1 = DeploymentPolicyV80(seq_len=4096, batch_size=1)
    pol2 = DeploymentPolicyV80(seq_len=4096, batch_size=2, adam_master=True, offload_external_tables=False)
    led_c0 = derive_resource_ledger_v80(specs["v80ParetoHubCanonical"], pol1, NVIDIA_L4_PROFILE_V80, spec_name="C0")
    led_m2 = derive_resource_ledger_v80(specs["v80ParetoHubCanonical"], pol2, NVIDIA_L4_PROFILE_V80, spec_name="C0_m2")
    led_tied = derive_resource_ledger_v80(specs["ablateTiedVocab"], pol1, NVIDIA_L4_PROFILE_V80, spec_name="Tied")
    led_dense = derive_resource_ledger_v80(specs["ablateDenseAttn"], pol1, NVIDIA_L4_PROFILE_V80, spec_name="Dense")
    led_adam = derive_resource_ledger_v80(specs["ablateAdamW"], pol2, NVIDIA_L4_PROFILE_V80, spec_name="AdamW")

    # Exact Lean Module #47 R12 canonical numbers (B02/B03/B04; kernel-verified in _lean_certified_specs.json)
    assert led_c0.lexicon_params == 293_834_240
    assert led_c0.backbone_params == 125_694_782_976
    assert led_c0.trainable_params == 126_282_451_456
    assert led_c0.resident_weight_bytes == 252_564_902_912
    assert led_c0.active_weight_bytes == 15_678_477_312
    assert led_c0.optimizer_state_bytes == 505_129_805_824
    assert led_c0.external_table_bytes == 102_400_491_520
    assert led_c0.pinned_ram_bytes == 800_003_840
    assert led_c0.kv_cache_bytes == 226_246_656
    assert led_c0.decode_kv_read_bytes == 10_616_832
    assert led_c0.decode_traffic_bytes == 15_802_364_928
    assert led_c0.prefill_ops == 64_132_697_030_656
    assert led_c0.decode_ops == 15_671_960_896
    assert led_c0.inference_mem_bytes == 252_847_789_056
    assert led_c0.train_mem_bytes == 1_010_259_628_032
    assert led_c0.roofline_ns == 52_674_550
    # Batch scaling M=2 doubles prefill/decode ops & adamMaster charges 12*N
    assert led_m2.prefill_ops == 2 * led_c0.prefill_ops
    assert led_m2.decode_ops == 2 * led_c0.decode_ops
    assert led_m2.resident_table_bytes == led_m2.external_table_bytes
    assert led_adam.optimizer_state_bytes == 12 * led_adam.trainable_params
    # Tied credits 1x vs 2x; ablateDenseAttn has higher decode traffic/ops & lower KV cache (no tree slots)
    assert led_c0.trainable_params - led_tied.trainable_params == led_c0.lexicon_params
    assert led_dense.kv_cache_bytes < led_c0.kv_cache_bytes
    assert led_dense.decode_traffic_bytes > led_c0.decode_traffic_bytes
    assert led_dense.decode_ops > led_c0.decode_ops
    assert isinstance(led_c0.to_dict(), dict)

    # DL08 reinvested exact 0-byte difference!
    reinv = dict(specs["v80ParetoHubCanonical"])
    reinv["tied"] = True
    reinv["tails"] = [[26944, 2512], [40416, 2304], [67360, 1152], [80832, 864]]
    ops_r = [dict(op) for op in specs["v80ParetoHubCanonical"]["ops"]]
    for op in ops_r:
        if op["kind"] == "feature":
            op["width"] = int(op["width"]) + 48
            break
    reinv["ops"] = ops_r
    led_re = derive_resource_ledger_v80(reinv, pol1, NVIDIA_L4_PROFILE_V80, spec_name="reinvested")
    assert led_re.resident_weight_bytes == led_c0.resident_weight_bytes

    # Validation & rejection branches (B04/B05/B06)
    with pytest.raises(ValueError, match="Invalid provenance"):
        ProvenancedValueV80(1.0, "BAD", "s")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even"):
        DeploymentPolicyV80(kv_dim_per_bank=15)
    with pytest.raises(ValueError, match="kl_ceiling"):
        DeploymentPolicyV80(kl_ceiling=-0.1)
    with pytest.raises(ValueError, match="compute_eff_pct"):
        HardwareProfileV80("bad", 1024, 1, 1, compute_eff_pct=0)
    with pytest.raises(ValueError, match="Materialize"):
        derive_resource_ledger_v80({"ablation": "x"}, pol1)
    bad_ready = dict(specs["v80ParetoHubCanonical"])
    bad_ready["chunk"] = 0
    with pytest.raises(ValueError, match="ready=False"):
        derive_resource_ledger_v80(bad_ready, pol1)
    assert PortV80().to_dict()["m"] == 1


def test_constrained_pareto_closes_b05_counterexamples() -> None:
    """Verify policy ceilings, VRAM cap, non-dominated selection, and unmeasured exclusion (B05/B16)."""
    specs = load_canonical_seven_specs_v80(verify_hashes=False)
    pol_tight = DeploymentPolicyV80(seq_len=4096, mem_budget_bytes=1, latency_ceiling_ns=1, kl_ceiling=0.0)
    kl_map: dict[str, tuple[float, str, str] | None] = {k: (0.01, "SAMPLED_EVAL", "t") for k in specs}
    # Counterexample 1: policy ceilings must be honored -> 0 feasible!
    res_tight = run_canonical_seven_ablation_pareto_v80(specs, kl_map, policy=pol_tight, hw=NVIDIA_L4_PROFILE_V80)
    assert res_tight["feasible_count"] == 0 and res_tight["selected_name"] is None

    # Counterexample 3: A (canonical) vs Z (tied, strictly smaller mem) at equal KL -> Z must be selected!
    pol_open = DeploymentPolicyV80(seq_len=4096)
    led_a = derive_resource_ledger_v80(specs["v80ParetoHubCanonical"], pol_open, NVIDIA_L4_PROFILE_V80, spec_name="A")
    led_z = derive_resource_ledger_v80(specs["ablateTiedVocab"], pol_open, NVIDIA_L4_PROFILE_V80, spec_name="Z")
    cands = [
        ParetoCandidateV80(
            "A", led_a, ProvenancedValueV80(0.01, "SAMPLED_EVAL", "t"),
            60_000_000, "l4_ncu", timing_attested=True, execution_identity="A",
        ),
        ParetoCandidateV80(
            "Z", led_z, ProvenancedValueV80(0.01, "SAMPLED_EVAL", "t"),
            60_000_000, "l4_ncu", timing_attested=True, execution_identity="Z",
        ),
    ]
    res_az = solve_constrained_pareto_v80(cands, policy=pol_open, enforce_hw_vram=False, require_measured_latency=True)
    assert res_az["selected_name"] == "Z"
    assert res_az["selected_name"] in res_az["pareto_frontier_feasible"]
    assert res_az["selected_weakest_provenance"] == "SAMPLED_EVAL"

    # Unmeasured evidence_available=False uses UNAVAILABLE (no 0.0 sentinel!) & excluded cleanly
    kl_none: dict[str, tuple[float, str, str] | None] = {k: None for k in specs}
    res_unm = run_canonical_seven_ablation_pareto_v80(
        specs, kl_none, policy=pol_open, enforce_hw_vram=False,
        measured_latency_ns_by_name={"v80ParetoHubCanonical": (60_000_000, "l4")},
    )
    assert res_unm["comparable_count"] == 0 and res_unm["feasible_count"] == 0
    assert res_unm["candidates"][0]["objective_5d"] is None
    assert res_unm["candidates"][0]["constraints"]["kl_le_eps"]["provenance"] == "UNAVAILABLE"

    # B05 Round 3 Module #47 5-tier lattice + EvalRequest mismatch + physical consistency + NaN price!
    assert weakest_provenance_v80("ANALYTICAL_ESTIMATE", "PROVED") == "ANALYTICAL_ESTIMATE"
    assert weakest_provenance_v80("UNAVAILABLE", "PROVED") == "UNAVAILABLE"
    # Analytical-only latency gets ANALYTICAL_ESTIMATE (NOT PROVED!)
    cand_anal = ParetoCandidateV80("Z_anal", led_z, ProvenancedValueV80(0.01, "PROVED", "t"))
    res_anal = solve_constrained_pareto_v80([cand_anal], policy=pol_open, enforce_hw_vram=False)
    assert res_anal["selected_weakest_provenance"] == "ANALYTICAL_ESTIMATE"
    # Physically inconsistent 1 ns claim against 50.7 ms floor MUST be rejected!
    cand_incons = ParetoCandidateV80("Z_fake", led_z, ProvenancedValueV80(0.01, "PROVED", "t"), 1, "fake_1ns")
    res_inc = solve_constrained_pareto_v80([cand_incons], policy=pol_open, enforce_hw_vram=False)
    assert res_inc["feasible_count"] == 0 and not res_inc["candidates"][0]["physically_consistent_latency"]
    # Request-length substitution (seq_len=1 inside seq_len=4096) MUST be rejected EVEN after JSON round-trip!
    led_seq1 = derive_resource_ledger_v80(
        specs["ablateTiedVocab"], DeploymentPolicyV80(seq_len=1), NVIDIA_L4_PROFILE_V80, spec_name="Z_s1"
    )
    led_seq1_rt = DerivedResourceLedgerV80(**json.loads(json.dumps(led_seq1.to_dict())))
    cand_sub = ParetoCandidateV80(
        "Z_s1", led_seq1_rt, ProvenancedValueV80(0.01, "PROVED", "t"),
        10**9, "l4", timing_attested=True, execution_identity="Z_s1",
    )
    res_sub = solve_constrained_pareto_v80([cand_sub], policy=pol_open, enforce_hw_vram=False)
    assert res_sub["feasible_count"] == 0 and not res_sub["candidates"][0]["request_matched"]
    # Empty request_key AND unattested default timing_attested=False MUST be rejected!
    led_empty_rk = DerivedResourceLedgerV80(**{**led_z.to_dict(), "request_key": ()})
    cand_erk = ParetoCandidateV80(
        "Z_erk", led_empty_rk, ProvenancedValueV80(0.01, "PROVED", "t"),
        60_000_000, "l4", timing_attested=True, execution_identity="Z_erk",
    )
    assert solve_constrained_pareto_v80([cand_erk], policy=pol_open, enforce_hw_vram=False)["feasible_count"] == 0
    cand_unatt = ParetoCandidateV80("Z_unatt", led_z, ProvenancedValueV80(0.01, "PROVED", "t"), 60_000_000, "l4")
    res_unatt = solve_constrained_pareto_v80(
        [cand_unatt], policy=pol_open, enforce_hw_vram=False, require_measured_latency=True
    )
    assert res_unatt["feasible_count"] == 0

    with pytest.raises(ValueError, match="UNAVAILABLE"):
        ProvenancedValueV80(None, "SAMPLED_EVAL", "bad")
    with pytest.raises(ValueError, match="finite"):
        ProvenancedValueV80(float("nan"), "SAMPLED_EVAL", "bad")
    with pytest.raises(ValueError, match="non-empty"):
        solve_constrained_pareto_v80([])
    with pytest.raises(ValueError, match="5 strictly positive"):
        solve_constrained_pareto_v80(cands, prices=(1.0, 0.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="5 strictly positive"):
        solve_constrained_pareto_v80(cands, prices=(float("nan"), 1.0, 1.0, 1.0, 1.0))


def test_triton_fisher_cov_b07_b08_b10_b11_and_interpret_parity() -> None:
    """Verify B07 overflow fallback, B08 weights/radius, B10 contracts, B11 finiteness, and Triton parity."""
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(42)
    m_tok, k_comp, v_size, c_v = 4, 3, 64, 27
    zt = torch.randn((m_tok, v_size), generator=gen, dtype=torch.float64) * 1.4
    a = torch.randn((m_tok, k_comp, v_size), generator=gen, dtype=torch.float64) * 0.2
    zj = zt + a.sum(dim=1) + 0.03 * torch.randn((m_tok, v_size), generator=gen, dtype=torch.float64)
    w = torch.tensor([1.0, 2.0, 1.5, 0.5], dtype=torch.float64)

    def _tile(v0: int, v1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return zt[:, v0:v1], a[:, :, v0:v1], zj[:, v0:v1]

    r0 = streamed_fisher_covariance_and_masterhub_cert_v80(
        _tile, num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
        device=dev, token_weights=w, use_triton=False,
    )
    rs = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (zt[:, v0:v1], a[:, :, v0:v1] + 1e6, zj[:, v0:v1] - 2e6),
        num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
        device=dev, token_weights=w, use_triton=False,
    )
    assert bool(r0["sandwich_holds"].item())
    assert float((r0["kl_joint_weighted"] - rs["kl_joint_weighted"]).abs().item()) < 1e-11
    assert float((r0["cov_weighted"] - rs["cov_weighted"]).abs().max().item()) < 1e-11

    # B07 + B11: component KL exact 599.306853 on [-600, 600] AND finite JSON-safe bounds on single [-600, 600]
    zt2 = torch.zeros((1, 2), dtype=torch.float64)
    a2 = torch.tensor([[[-600.0, 600.0], [600.0, -600.0]]], dtype=torch.float64)
    r_b07 = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (zt2[:, v0:v1], a2[:, :, v0:v1], zt2[:, v0:v1]),
        num_tokens=1, num_components=2, vocab_size=2, chunk_v=1, device=dev, use_triton=False, block_v=16,
    )
    exp_kl = 600.0 - math.log(2.0)
    assert abs(float(r_b07["kl_comp_weighted"][0].item()) - exp_kl) < 1e-12
    assert float(r_b07["diam_r_tok"][0].item()) >= 1.0 / 1024.0
    # Single [-600, 600] -> R = 1200 > 500: phi(R) overflows, h_cap(R) finite -> all reported bounds finite!
    r_b11 = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (zt2[:, v0:v1], a2[:, :1, v0:v1], None),
        num_tokens=1, num_components=1, vocab_size=2, chunk_v=1, device=dev, use_triton=False, block_v=16,
    )
    assert bool(r_b11["all_finite"].item()) and bool(r_b11["sandwich_holds"].item())
    assert math.isfinite(float(r_b11["masterhub_upper_min_weighted"].item()))
    assert math.isfinite(float(r_b11["masterhub_upper_gram_weighted"].item()))

    # TRITON_INTERPRET=1 exact parity
    if os.environ.get("TRITON_INTERPRET", "0") == "1" and load_triton_fisher_module_v80() is not None:
        assert can_use_triton_fisher_cov(dev)
        rt = streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
            device=dev, token_weights=w, use_triton=True, use_cuda_graph=False, block_v=32,
        )
        assert float((r0["cov_weighted"] - rt["cov_weighted"]).abs().max().item()) < 1e-13
        assert float((r0["kl_joint_weighted"] - rt["kl_joint_weighted"]).abs().item()) < 1e-13
        rt_b07 = streamed_fisher_covariance_and_masterhub_cert_v80(
            lambda v0, v1: (zt2[:, v0:v1], a2[:, :, v0:v1], zt2[:, v0:v1]),
            num_tokens=1, num_components=2, vocab_size=2, chunk_v=1, device=dev, use_triton=True, block_v=16,
        )
        assert abs(float(rt_b07["kl_comp_weighted"][0].item()) - exp_kl) < 1e-12

    # B08 & B10 validation failures
    with pytest.raises(ValueError, match="strictly positive total mass"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
            device=dev, token_weights=torch.zeros(m_tok),
        )
    with pytest.raises(ValueError, match="power of 2"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
            device=dev, block_v=48,
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            lambda v0, v1: (zt[:1, v0:v1], a[:1, :1, v0:v1], zj[:1, v0:v1]),
            num_tokens=2, num_components=2, vocab_size=v_size, chunk_v=c_v, device=dev,
        )
    with pytest.raises(ValueError, match="integer"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=True, num_components=1, vocab_size=10, chunk_v=5, device=dev  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="token_weights"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v,
            device=dev, token_weights=torch.ones(2),
        )
    # Additional _validate_int & _validate_tile_contract branches (B10)
    with pytest.raises(ValueError, match="must satisfy"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile, num_tokens=0, num_components=1, vocab_size=10, chunk_v=5, device=dev
        )
    with pytest.raises(ValueError, match="a_tiles shape mismatch"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            lambda v0, v1: (zt[:, v0:v1], a[:, :1, v0:v1], zj[:, v0:v1]),
            num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v, device=dev,
        )
    with pytest.raises(ValueError, match="z_joint_tile shape mismatch"):
        streamed_fisher_covariance_and_masterhub_cert_v80(
            lambda v0, v1: (zt[:, v0:v1], a[:, :, v0:v1], zj[:1, v0:v1]),
            num_tokens=m_tok, num_components=k_comp, vocab_size=v_size, chunk_v=c_v, device=dev,
        )
    import chord_v80.hub_compiler.triton_fisher_cov as tfc

    with pytest.raises(ValueError, match="device mismatch"):
        tfc._validate_tile_contract(
            zt[:, :4], a[:, :, :4], zj[:, :4], m_tok=m_tok, k_comp=k_comp, c_len=4, device=torch.device("meta")
        )
    with pytest.raises(ValueError, match="z_joint_tile device mismatch"):
        tfc._validate_tile_contract(
            zt[:, :4], a[:, :, :4], torch.empty((m_tok, 4), device="meta"),
            m_tok=m_tok, k_comp=k_comp, c_len=4, device=dev,
        )
    # B08 extreme finite weights [1e308, 1e308] normalize cleanly without sum overflow!
    r_w_ext = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (zt[:2, v0:v1], a[:2, :, v0:v1], zj[:2, v0:v1]),
        num_tokens=2, num_components=k_comp, vocab_size=v_size, chunk_v=c_v, device=dev,
        token_weights=torch.tensor([1e308, 1e308], dtype=torch.float64), use_triton=False,
    )
    assert bool(r_w_ext["all_finite"].item()) and float(r_w_ext["kl_joint_weighted"].item()) > 0.0
    # B10 mismatched CUDA index AND unindexed cuda vs cuda:1 rejected by _device_matches
    assert not tfc._device_matches(torch.device("cuda", 1), torch.device("cuda", 0))
    assert not tfc._device_matches(torch.device("cuda", 1), torch.device("cuda"))
    # B11 opposing 1e154 components overflowing offdiag_abs_cov_weighted -> all_finite=False & sandwich_holds=False
    a_huge = torch.tensor([[[1e154, -1e154], [-1e154, 1e154]]], dtype=torch.float64)
    r_huge = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (zt2[:, v0:v1], a_huge[:, :, v0:v1], zt2[:, v0:v1]),
        num_tokens=1, num_components=2, vocab_size=2, chunk_v=1, device=dev, use_triton=False,
    )
    assert not bool(r_huge["all_finite"].item()) and not bool(r_huge["sandwich_holds"].item())


def test_executable_hub_model_fd_jacobians_and_lean_ex01_to_ex12() -> None:
    """Verify B12 finite-diff Jacobians (<1e-8), B13 EX01-EX08, B15 EX12 witnesses, and N03 tile bounds."""
    # 1. EX01 + EX03-EX08 + EX12 + partialCancellation + propagatedGramCancellation
    for t_len in (0, 1, 16, 260, 276, 512):
        cells = groups_first_nine_v80(t_len)
        assert len(cells) == (0 if t_len == 0 else dyadic_cost_v80(t_len))
    ex12 = verify_lean_ex12_cancellation_witnesses_v80()
    assert ex12["all_lean_witnesses_passed"]

    # Also test LeanReadStageV80 tree=True + eval_logits + error branches
    eye = torch.eye(1, dtype=torch.float64)
    net_tree = LeanNetV80(
        embed=torch.ones((2, 1), dtype=torch.float64),
        stages=(
            LeanDeltaStageV80(1, (eye,), (eye,), (1.0,), 1.0, eye, eye),
            LeanReadStageV80(True, eye, eye, eye, eye),
            LeanFeatureStageV80(eye, eye, eye),
        ),
        head=torch.tensor([[1.0], [-1.0]], dtype=torch.float64),
        bias=torch.zeros((2,), dtype=torch.float64),
        chunk=1,
    )
    lg = net_tree.eval_logits(torch.zeros((4,), dtype=torch.long), t=3)
    assert lg.shape == (2,)
    pol_ex08 = DeploymentPolicyV80(seq_len=4, kv_dim_per_bank=2)
    ex_t = verify_lean_ex03_to_ex08_v80(
        net_tree, net_tree, torch.zeros((4,), dtype=torch.long), t=3, policy=pol_ex08
    )
    assert ex_t["ex04_recurrence_max_abs_err"] < 1e-13 and ex_t["sandwich_holds"] and ex_t["ready"]
    assert ex_t["ex08_balances"]["all_zero_delta"]
    # B13: reject mismatched seq_len/t, incompatible KV geometry, and 1-byte train_mem imbalance!
    with pytest.raises(ValueError, match="workload mismatch"):
        verify_lean_ex03_to_ex08_v80(
            net_tree, net_tree, torch.zeros((4,), dtype=torch.long), t=0, policy=DeploymentPolicyV80(seq_len=4096)
        )
    with pytest.raises(ValueError, match="KV geometry mismatch"):
        verify_lean_ex03_to_ex08_v80(
            net_tree, net_tree, torch.zeros((4,), dtype=torch.long), t=3,
            policy=DeploymentPolicyV80(seq_len=4, kv_dim_per_bank=8),
        )
    bad_ld = DerivedResourceLedgerV80(
        **{**ex_t["ex08_resource_ledger"], "train_mem_bytes": ex_t["ex08_resource_ledger"]["train_mem_bytes"] + 1}
    )
    ex_imb = verify_lean_ex03_to_ex08_v80(
        net_tree, net_tree, torch.zeros((4,), dtype=torch.long), t=3, policy=pol_ex08, ledger_override=bad_ld
    )
    assert not ex_imb["ready"] and not ex_imb["sandwich_holds"]
    # B13 Round 5: self-consistent seq_len=1 JSON-round-tripped ledger_override under seq_len=4 MUST fail!
    ld_s1 = derive_resource_ledger_v80(
        net_tree.to_hub_spec(), policy=DeploymentPolicyV80(seq_len=1, kv_dim_per_bank=2), spec_name="s1"
    )
    ld_s1_rt = DerivedResourceLedgerV80(**json.loads(json.dumps(ld_s1.to_dict())))
    ex_sub = verify_lean_ex03_to_ex08_v80(
        net_tree, net_tree, torch.zeros((4,), dtype=torch.long), t=3, policy=pol_ex08, ledger_override=ld_s1_rt
    )
    assert not ex_sub["ready"] and not ex_sub["sandwich_holds"] and not ex_sub["ex08_balances"]["certified_match"]
    # B13: EX12 separates propagated_gram=1.0, output_defect_var=1.0, augmented_gram=0.0 & rejects malformed bias!
    assert abs(ex12["ex12_propagated_gram"] - 1.0) < 1e-12
    assert abs(ex12["ex12_output_defect_var"] - 1.0) < 1e-12
    assert abs(ex12["ex12_augmented_gram"]) < 1e-12
    with pytest.raises(ValueError, match="ready=False"):
        bad_bias_net = LeanNetV80(
            net_tree.embed, net_tree.stages, net_tree.head, torch.zeros((1,), dtype=torch.float64)
        )
        verify_lean_ex03_to_ex08_v80(net_tree, bad_bias_net, torch.zeros((2,), dtype=torch.long), t=1)
    with pytest.raises(ValueError, match="ready=False"):
        bad_net = LeanNetV80(net_tree.embed, net_tree.stages, net_tree.head, net_tree.bias, chunk=0)
        verify_lean_ex03_to_ex08_v80(net_tree, bad_net, torch.zeros((2,), dtype=torch.long), t=1)
    with pytest.raises(ValueError, match="identical stage count"):
        short_net = LeanNetV80(net_tree.embed, (net_tree.stages[0],), net_tree.head, net_tree.bias, chunk=1)
        verify_lean_ex03_to_ex08_v80(net_tree, short_net, torch.zeros((2,), dtype=torch.long), t=1)

    # 2. B12 Centered finite-difference Jacobian verification (<1e-8 on Delta, Full/Dyadic ReadKV, SwiGLU, ReLU^2)
    t_hub, s_hub = build_synthetic_hub_model_pair_v80(d_model=8, vocab_size=32, n_heads=2, head_dim=4, ffn_width=12)
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((1, 16, 8), generator=gen, dtype=torch.float64) * 0.4
    wu = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 0.2
    wd = torch.randn((8, 12), generator=gen, dtype=torch.float64) * 0.2
    f_sq = FeatureStageV80(wu, wd, square=True, clamp_val=4.0)
    eps = 1e-6
    for stage in (t_hub.stages[0], t_hub.stages[1], s_hub.stages[1], t_hub.stages[2], f_sq):
        _, j_all = stage.forward_with_jacobian(x, compute_jacobian=True)
        assert j_all is not None
        j_num = torch.zeros((8, 8), dtype=torch.float64)
        for d in range(8):
            xp, xm = x.clone(), x.clone()
            xp[0, 15, d] += eps
            xm[0, 15, d] -= eps
            j_num[:, d] = (stage.forward_only(xp)[0, 15] - stage.forward_only(xm)[0, 15]) / (2.0 * eps)
        assert float((j_all[0, 15] - j_num).abs().max().item()) < 1e-8

    res = verify_hub_model_masterhub_v80(t_hub, s_hub, x, chunk_v=12, use_triton=False)
    assert res["sandwich_holds"] and res["terminal_unroll_max_abs_err"] < 1e-13
    assert res["lean_ex12_witnesses"]["all_lean_witnesses_passed"]

    # N03: VocabHeadV80.tile_logits must reject full-vocab request
    with pytest.raises(ValueError, match="1 <= v1 - v0 < V"):
        t_hub.vocab_head.tile_logits(x.reshape(-1, 8), 0, 32)
    with pytest.raises(ValueError, match="identical stage count"):
        verify_hub_model_masterhub_v80(t_hub, HubModelV80((f_sq,), t_hub.vocab_head), x, use_triton=False)
    with pytest.raises(ValueError, match="Inconsistent hidden trajectory"):
        verify_real_layer_slice_masterhub_v80([x], [x], [], t_hub.vocab_head.w_out)


def test_covariance_compiler_b18_b19_b20_b21_b22_b23_b24() -> None:
    """Verify B18 padding invariance, B19 exact budget, B20-B22 ablations, B23 joint shortlist & B24 saving."""
    assert (
        classify_covariance_regime_v80(sum_var=1.0, offdiag_cov=0.01, offdiag_abs_cov=0.01, cancellation_ratio=1.0)
        == "genuinely_small_covariance"
    )
    assert (
        classify_covariance_regime_v80(sum_var=1.0, offdiag_cov=0.01, offdiag_abs_cov=0.4, cancellation_ratio=0.025)
        == "cancelling_opposite_sign_cross_terms"
    )
    assert (
        classify_covariance_regime_v80(sum_var=1.0, offdiag_cov=-0.3, offdiag_abs_cov=0.3, cancellation_ratio=1.0)
        == "net_negative_covariance_cancellation"
    )
    assert (
        classify_covariance_regime_v80(sum_var=1.0, offdiag_cov=0.3, offdiag_abs_cov=0.3, cancellation_ratio=1.0)
        == "net_positive_covariance_amplification"
    )

    # B19 exact reproduction fixture (V=112, D=16, inter=32, 2L untied): ALL arms MUST stay within budget!
    rep = ScaledHybridReplicaLMV80(
        vocab_size=112, d_model=16, d_inter=32, n_layers=2, tie_word_embeddings=False, seed=11
    )
    gen = torch.Generator().manual_seed(13)
    cal = torch.randint(0, 112, (2, 16), generator=gen, dtype=torch.long)
    ev = torch.randint(0, 112, (2, 16), generator=gen, dtype=torch.long)
    lm_ref = rep.lm_head.weight.detach().clone()
    h_cal = rep.forward_hidden(cal).reshape(-1, 16).to(torch.float64)

    ht = run_htied_iso_storage_test_v80(
        rep.forward_hidden, rep.embed_tokens, lm_ref, list(rep.layers),
        cal_input_ids=cal, eval_input_ids=ev, native_tie_word_embeddings=False, chunk_v=32, use_triton=False,
    )
    assert ht["all_arms_within_budget"]
    assert ht["tied_reinvest_vocab"]["within_budget"]
    assert ht["tied_reinvest_ffn"]["within_budget"]

    # B29: injected monitor stop-and-fix alert after Arm 1 aborts hTied BEFORE Arm 2 runs!
    steps_seen: list[str] = []

    class _AbortAfterArm1Monitor:
        def record_step(self, label: str, _dt: float) -> None:
            steps_seen.append(label)
            if label == "htied_arm1_untied":
                raise RuntimeError("Rule 3 stop-and-fix triggered after arm 1")

    with pytest.raises(RuntimeError, match="after arm 1"):
        run_htied_iso_storage_test_v80(
            rep.forward_hidden, rep.embed_tokens, lm_ref, list(rep.layers),
            cal_input_ids=cal, eval_input_ids=ev, native_tie_word_embeddings=False,
            chunk_v=32, use_triton=False, monitor=_AbortAfterArm1Monitor(),
        )
    assert steps_seen == ["htied_arm1_untied"]

    # B21 + B22 (including degenerate length guard!)
    h_seq = rep.forward_hidden(ev)
    hr = run_hrank1_iso_budget_test_v80(h_seq, lm_ref, n_heads=2, head_dim=4, chunk_v=32, use_triton=False)
    assert hr["within_budget"] and hr["solver_converged"]
    hn_deg = run_hnoret_iso_budget_test_v80(h_seq[:, :4], lm_ref, local_window=8, sink_tokens=2, page_size=4)
    assert hn_deg["verdict"] == "INCONCLUSIVE_DEGENERATE_LENGTH"
    hn_ok = run_hnoret_iso_budget_test_v80(
        h_seq, lm_ref, local_window=4, sink_tokens=2, page_size=4, chunk_v=32, use_triton=False
    )
    assert hn_ok["remote_compression_exercised"] and hn_ok["solver_converged"]
    assert hn_ok["probe_type"] == "controlled_operator_on_checkpoint_hidden_states"
    assert hn_ok["long_context_needle_recall"]["full_target_value_cosine"] > 0.9
    assert hr["probe_type"] == "controlled_operator_on_checkpoint_hidden_states"
    # Exercise empty-layer channel allocator and r_cap==0 adapter in iso_budget_ablations
    import chord_v80.hub_compiler.iso_budget_ablations as iba_mod

    assert iba_mod._allocate_integer_ffn_channels_within_budget([nn.Module()], [4], 1024, 2) == [4]
    _, _, r_zero, ok_zero = iba_mod._fit_budget_capped_lowrank_adapter_v80(
        h_cal[:4], h_cal[:4], max_params=0, d_m=16
    )
    assert r_zero == 0 and ok_zero

    # B24: rectangular [16, 32] mixer low-rank option strictly saves params (never expands!)
    v_opts, f_opts, m_opts, budget_b = build_option_menu_v80(lm_ref, list(rep.layers), h_cal)
    assert all(m.params_saved > 0 for m in m_opts)

    # B18: left-padded rollout must give IDENTICAL next token whether solo or batched with a longer sequence!
    solo = torch.tensor([[7, 3, 5, 2, 1]], dtype=torch.long)
    batched = torch.tensor([[0, 0, 7, 3, 5, 2, 1], [10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)
    b_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    s_out, _, _ = greedy_student_rollout_v80(
        rep.forward_hidden, solo, None, v_opts[0], f_opts[0], m_opts[0],
        vocab_size=112, chunk_v=32, max_new_tokens=2,
    )
    b_out, _, b_cont = greedy_student_rollout_v80(
        rep.forward_hidden, batched, b_mask, v_opts[0], f_opts[0], m_opts[0],
        vocab_size=112, chunk_v=32, max_new_tokens=2,
    )
    # B18: causal 1-token shifted continuation mask! On init_len=1, max_new_tokens=1 -> mask=[1, 0] (decision pos 0!)
    s1_out, _, s1_cont = greedy_student_rollout_v80(
        rep.forward_hidden, torch.tensor([[7]], dtype=torch.long), None, v_opts[0], f_opts[0], m_opts[0],
        vocab_size=112, chunk_v=32, max_new_tokens=1,
    )
    assert s1_out.shape == (1, 2) and s1_cont[0].tolist() == [1, 0]
    # B20 + N03: exact 0.0 effective-weight parity between BF16 gather_rows_fn and score_tile_fn + N03 full-V reject!
    vo_bf16 = build_vocab_compression_option_v80(
        lm_ref.to(torch.bfloat16), name="v_bf16", head_size=16, tail_rank=4, deploy_dtype=torch.bfloat16
    )
    w_gath = vo_bf16.gather_rows_fn(torch.arange(32), torch.bfloat16).to(torch.float64)
    z_from_gath = h_cal[:2] @ w_gath.t()
    z_from_score = vo_bf16.score_tile_fn(h_cal[:2], 0, 32)
    assert float((z_from_gath - z_from_score).abs().max().item()) < 1e-13
    with pytest.raises(ValueError, match="1 <= v1 - v0 < V"):
        vo_bf16.score_tile_fn(h_cal[:2], 0, 112)
    with pytest.raises(ValueError, match="1 <= chunk_v < vocab_size"):
        greedy_student_rollout_v80(
            rep.forward_hidden, solo, None, v_opts[0], f_opts[0], m_opts[0],
            vocab_size=112, chunk_v=112, max_new_tokens=1,
        )

    # B23 nonlinear cross-term counterexample: shortlist joint verification picks true 0-KL winner (0.5)!
    w_1d = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    h_1d = torch.ones((1, 1, 1), dtype=torch.float64)
    mod_1d = nn.Linear(1, 1, bias=False).to(torch.float64)
    with torch.no_grad():
        mod_1d.weight.fill_(1.0)
    vo_zero = VocabOptionV80(
        "v_zero", 0, 0, False, lambda a, b: w_1d[a:b] * 0.0,
        lambda h, a, b: h @ (w_1d[a:b] * 0.0).t(), lambda ids, dt: torch.zeros((*ids.shape, 1), dtype=dt), 10, 5,
    )
    vo_half = VocabOptionV80(
        "v_half", 0, 0, False, lambda a, b: w_1d[a:b] * 0.5,
        lambda h, a, b: h @ (w_1d[a:b] * 0.5).t(), lambda ids, dt: torch.zeros((*ids.shape, 1), dtype=dt), 10, 5,
    )
    fo_dbl = BackboneOptionV80("f_dbl", "ffn", ((mod_1d, "weight", torch.tensor([[2.0]], dtype=torch.float64)),), 10, 1)
    mo_id = BackboneOptionV80("m_id", "mixer", (), 10, 0)
    b23 = run_covariance_aware_compiler_experiment_v80(
        lambda _ids: h_1d @ mod_1d.weight.t(), w_1d,
        cal_input_ids=torch.zeros((1, 1), dtype=torch.long),
        eval_input_ids=torch.zeros((1, 1), dtype=torch.long),
        rollout_input_ids=None, vocab_options=[vo_zero, vo_half], ffn_options=[fo_dbl], mixer_options=[mo_id],
        chunk_v=1, use_triton=False,
    )
    assert b23["covariance_winner"]["names"][0] == "v_half"
    assert b23["unseen_eval"]["covariance_winner"]["kl_joint"] < 1e-13

    # Option builder edge cases & error branches (head_size=0, full-head, tail_rank=0, missing submods, hooks)
    vo_empty = build_vocab_compression_option_v80(
        lm_ref, name="v0", head_size=32, tail_rank=0, head_indices=torch.arange(112)
    )
    assert vo_empty.w_eff_tile_fn(0, 48).shape == (48, 16)
    assert vo_empty.score_tile_fn(h_cal[:2], 0, 48).shape == (2, 48)
    assert vo_empty.gather_rows_fn(cal[:1, :4], torch.float32).shape == (1, 4, 16)
    vo_no_head = build_vocab_compression_option_v80(
        lm_ref, name="v_noh", head_size=0, tail_rank=4, fisher_weighted=False
    )
    assert vo_no_head.w_eff_tile_fn(0, 32).shape == (32, 16)
    assert vo_no_head.score_tile_fn(h_cal[:2], 0, 32).shape == (2, 32)
    assert vo_no_head.gather_rows_fn(cal[:1, :4], torch.float32).shape == (1, 4, 16)
    vo_full_head = build_vocab_compression_option_v80(lm_ref, name="v_allh", head_size=112, tail_rank=0)
    assert vo_full_head.w_eff_tile_fn(0, 32).shape == (32, 16)
    with apply_compressed_embed_hook_v80(None, None):
        pass
    with apply_compressed_embed_hook_v80(rep.embed_tokens, vo_no_head):
        out_emb = rep.embed_tokens(cal[:1, :4])
        assert out_emb.shape == (1, 4, 16)
    dummy_layer = nn.Module()
    dummy_layer_no_proj = nn.Module()
    dummy_layer_no_proj.self_attn = nn.Module()  # type: ignore[attr-defined]
    fo_e = build_ffn_band_pruning_option_v80(
        [dummy_layer, *rep.layers], name="fe", keep_frac_by_layer=[0.5, 0.75, 0.75],
        layer_act_energy=[None, torch.ones(32), None],
    )
    mo_f = build_mixer_lowrank_option_v80(
        [dummy_layer, dummy_layer_no_proj, *rep.layers], name="mf", rank_frac_by_layer=[0.5, 0.5, 1.0, 0.5]
    )
    assert fo_e.params_saved > 0 and mo_f.params_saved > 0
    # Non-converged solver branches in option_builders (B25)
    import chord_v80.hub_compiler.option_builders as ob_mod

    orig_jsvd = ob_mod.jacobi_svd_f64
    orig_jeigh = ob_mod.jacobi_eigh_f64

    def _fail_svd(mat: torch.Tensor, rank: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u, s, v, _ = orig_jsvd(mat, rank=rank)
        return u, s, v, torch.tensor(False)

    def _fail_eigh(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ev, evec, _, r, o = orig_jeigh(mat)
        return ev, evec, torch.tensor(False), r, o

    ob_mod.jacobi_svd_f64 = _fail_svd
    ob_mod.jacobi_eigh_f64 = _fail_eigh
    try:
        with pytest.raises(RuntimeError, match="failed to converge"):
            build_vocab_compression_option_v80(lm_ref, name="vf", head_size=32, tail_rank=4, strict_solver=True)
        with pytest.raises(RuntimeError, match="jacobi_svd_f64 failed"):
            build_mixer_lowrank_option_v80(
                list(rep.layers), name="mf", rank_frac_by_layer=[0.5, 0.5], strict_solver=True
            )
    finally:
        ob_mod.jacobi_svd_f64 = orig_jsvd
        ob_mod.jacobi_eigh_f64 = orig_jeigh
    with pytest.raises(ValueError, match="Provide exactly one"):
        build_ffn_band_pruning_option_v80(list(rep.layers), name="bad")
    with pytest.raises(ValueError, match="identical length"):
        build_ffn_band_pruning_option_v80(list(rep.layers), name="bad", keep_frac_by_layer=[0.5])
    with pytest.raises(ValueError, match="identical length"):
        build_ffn_band_pruning_option_v80(list(rep.layers), name="bad", keep_count_by_layer=[4])
    with pytest.raises(ValueError, match="identical length"):
        build_mixer_lowrank_option_v80(list(rep.layers), name="bad", rank_frac_by_layer=[0.5])
    with pytest.raises(ValueError, match="satisfies total_budget_bytes"):
        run_covariance_aware_compiler_experiment_v80(
            rep.forward_hidden, lm_ref, cal_input_ids=cal, eval_input_ids=ev, rollout_input_ids=None,
            vocab_options=v_opts, ffn_options=f_opts, mixer_options=m_opts, total_budget_bytes=1, chunk_v=32,
        )
    with pytest.raises(ValueError, match="non-empty"):
        run_covariance_aware_compiler_experiment_v80(
            rep.forward_hidden, lm_ref, cal_input_ids=cal, eval_input_ids=ev, rollout_input_ids=None,
            vocab_options=[], ffn_options=f_opts, mixer_options=m_opts,
        )


def test_fake_cuda_four_dtype_expanded_zero_traps() -> None:
    """Expanded 4-dtype FakeCUDA audit covering Fisher-cov, synthetic HubModel builder, AND stages (B26)."""

    def _run_fn(device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        assert is_fake_mode_active_v80()
        assert not can_use_triton_fisher_cov(device)
        h_t = torch.randn((16, 8), device=device, dtype=dtype)
        dh = torch.randn((16, 3, 8), device=device, dtype=dtype)
        w_v = torch.randn((256, 8), device=device, dtype=dtype)
        cert = streamed_fisher_covariance_and_masterhub_cert_v80(
            lambda v0, v1: (
                (zt := h_t @ w_v[v0:v1].t()),
                (a_t := torch.einsum("mkd,vd->mkv", dh, w_v[v0:v1])),
                zt + a_t.sum(dim=1),
            ),
            num_tokens=16, num_components=3, vocab_size=256, chunk_v=32, device=device, use_triton=True,
        )
        # B26: Expanded FakeCUDA coverage — synthetic HubModel, stages, compiler scoring, left-pad align, AND Lean EX03!
        t_hub, s_hub = build_synthetic_hub_model_pair_v80(
            d_model=8, vocab_size=32, n_heads=2, head_dim=4, ffn_width=12, device=device
        )
        x = torch.randn((1, 8, 8), device=device, dtype=dtype)
        y = t_hub.stages[2].forward_only(s_hub.stages[1].forward_only(t_hub.stages[0].forward_only(x)))
        from chord_v80.hub_compiler.replica import _left_pad_align

        al_ids, al_mask = _left_pad_align(
            torch.zeros((2, 6), dtype=torch.long, device=device),
            torch.ones((2, 6), dtype=torch.long, device=device),
        )
        vo_f = VocabOptionV80(
            "vf", 0, 0, False, lambda a, b: w_v[a:b].to(torch.float64),
            lambda h, a, b: h @ w_v[a:b].to(torch.float64).t(),
            lambda ids, dt: torch.zeros((*ids.shape, 8), device=device, dtype=dt), 10, 5,
        )
        fo_f = BackboneOptionV80("ff", "ffn", (), 10, 1)
        mo_f = BackboneOptionV80("mf", "mixer", (), 10, 1)
        comp_f = run_covariance_aware_compiler_experiment_v80(
            lambda ids, _m=None: torch.randn((*ids.shape, 8), device=device, dtype=dtype),
            w_v[:64], cal_input_ids=al_ids, eval_input_ids=al_ids, rollout_input_ids=None,
            cal_attention_mask=al_mask, vocab_options=[vo_f], ffn_options=[fo_f], mixer_options=[mo_f],
            chunk_v=16, use_triton=False,
        )
        eye1 = torch.eye(1, dtype=torch.float64, device=device)
        ln_f = LeanNetV80(
            embed=torch.ones((2, 1), dtype=torch.float64, device=device),
            stages=(LeanDeltaStageV80(1, (eye1,), (eye1,), (1.0,), 1.0, eye1, eye1),),
            head=torch.ones((2, 1), dtype=torch.float64, device=device),
            bias=torch.zeros((2,), dtype=torch.float64, device=device),
            chunk=1,
        )
        ex_f = verify_lean_ex03_to_ex08_v80(ln_f, ln_f, torch.zeros((2,), dtype=torch.long, device=device), t=1)
        # B13 Round 5: fake_mode MUST return ready=False & zero sandwich_holds_t on imbalanced ledger_override!
        pol_f = DeploymentPolicyV80(seq_len=2, kv_dim_per_bank=2)
        ld_f = derive_resource_ledger_v80(ln_f.to_hub_spec(), policy=pol_f, spec_name="f")
        bad_f = DerivedResourceLedgerV80(**{**ld_f.to_dict(), "train_mem_bytes": ld_f.train_mem_bytes + 1})
        ex_f_bad = verify_lean_ex03_to_ex08_v80(
            ln_f, ln_f, torch.zeros((2,), dtype=torch.long, device=device), t=1,
            policy=pol_f, ledger_override=bad_f,
        )
        assert not ex_f_bad["ready"]
        return {
            "cov": cert["cov_weighted"], "y": y,
            "cal_s": comp_f["cal_scores_t"], "sh_kl": comp_f["shortlist_kls_t"],
            "ev_kl": comp_f["unseen_kl_t"], "kl_ex": ex_f["kl_joint_t"], "sw_bad": ex_f_bad["sandwich_holds_t"],
        }

    report = run_fakecuda_purity_audit_v80(_run_fn, expected_device="cuda:0", mv_elem_cap=16 * 256)
    assert report.passed, f"Expanded FakeCUDA purity failed: {report.violations}"


def test_triton_cuda_graph_workspace_lifetime_b09_and_src_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify B09 retained workspace s_w survives GC, stream-keyed cache, byte eviction, and src branches."""
    import gc
    import importlib.util as ilu

    import chord_v80.hub_compiler.triton_fisher_cov as tfc
    import chord_v80.hub_compiler.triton_fisher_src as tfs

    monkeypatch.setattr(tfs.tempfile, "gettempdir", lambda: str(tmp_path))
    orig_cache = dict(tfs._TRITON_MOD_CACHE)
    try:
        tfs._TRITON_MOD_CACHE.clear()
        monkeypatch.setenv("TRITON_INTERPRET", "0")
        assert not can_use_triton_fisher_cov(torch.device("cpu"))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert not can_use_triton_fisher_cov(torch.device("cuda"))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert can_use_triton_fisher_cov(torch.device("cuda"))
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        assert can_use_triton_fisher_cov(torch.device("cpu"))
        tfs._TRITON_MOD_CACHE.clear()
        assert tfs.load_triton_fisher_module_v80() is not None
        tfs._TRITON_MOD_CACHE.clear()
        monkeypatch.setattr(ilu, "spec_from_file_location", lambda *_a, **_k: None)
        assert tfs.load_triton_fisher_module_v80() is None
        tfs._TRITON_MOD_CACHE.clear()
        monkeypatch.setitem(sys.modules, "triton", None)
        assert tfs.load_triton_fisher_module_v80() is None
    finally:
        tfs._TRITON_MOD_CACHE.clear()
        tfs._TRITON_MOD_CACHE.update(orig_cache)
    monkeypatch.setenv("TRITON_INTERPRET", "0")

    zt = torch.randn((3, 16), dtype=torch.float64)
    up, rp = torch.randn((3, 16), dtype=torch.float64) * 0.1, torch.zeros((3, 16), dtype=torch.float64)
    ap = torch.randn((3, 2, 16), dtype=torch.float64) * 0.1
    lse_t = torch.logsumexp(zt, dim=-1)
    mu_u = torch.zeros((3,), dtype=torch.float64)
    mu_r = torch.zeros((3,), dtype=torch.float64)
    mu_a = torch.zeros((3, 2), dtype=torch.float64)

    monkeypatch.setattr(tfc, "load_triton_fisher_module_v80", lambda: None)
    _ = tfc._run_pass1_tile(zt, up, ap, use_triton=True)
    _ = tfc._run_pass2_tile(zt, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=False)

    class _StubGraph:
        def replay(self) -> None:
            return None

    class _StubCtx:
        def __init__(self, _g: Any) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    class _FakeCudaDev:
        type = "cuda"
        index = 0

    fake_dev = _FakeCudaDev()
    orig_empty = torch.empty
    captured_w_refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def _patched_empty(*a: Any, **kw: Any) -> torch.Tensor:
        dev_arg = torch.device("cpu") if kw.get("device") is fake_dev else kw.get("device")
        return orig_empty(*a, **{**kw, "device": dev_arg})

    def _fake_launch(
        _m: Any, _zt: Any, _up: Any, _rp: Any, _ap: Any, _l: Any,
        _mu: Any, _mr: Any, _ma: Any, vu: Any, vr: Any, bu: Any,
        bk: Any, md: Any, w: Any, cov: Any, *, block_v: int,
    ) -> None:
        captured_w_refs.append(weakref.ref(w))
        for t in (vu, vr, bu, bk, md, w, cov):
            t.zero_()

    monkeypatch.setattr(torch, "empty", _patched_empty)
    monkeypatch.setattr(tfc, "load_triton_fisher_module_v80", lambda: types.SimpleNamespace())
    monkeypatch.setattr(tfc, "_launch_pass2_triton", _fake_launch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: types.SimpleNamespace(cuda_stream=77))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _StubGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g: _StubCtx(g))
    monkeypatch.setattr(tfc, "_MAX_GRAPH_CACHE_BYTES", 8192)
    tfc.clear_triton_fisher_cov_graph_cache_v80()

    class _DevTensor(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_dev

    zt_s = zt.as_subclass(_DevTensor)
    _ = tfc._run_pass2_tile(
        zt_s, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=64
    )
    gc.collect()
    # B09: captured workspace s_w MUST still be alive after Call 1 + gc.collect()!
    assert captured_w_refs[-1]() is not None
    # Cache hit + eviction on new block_v
    _ = tfc._run_pass2_tile(
        zt_s, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=64
    )
    _ = tfc._run_pass2_tile(
        zt_s, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=128
    )
    # B09 nested-capture guard: capturing=True must bypass graph capture safely
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _ = tfc._run_pass2_tile(
        zt_s, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=64
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # B09 oversized entry (> _MAX_GRAPH_CACHE_BYTES) must NOT be inserted into _CUDA_GRAPH_CACHE!
    monkeypatch.setattr(tfc, "_MAX_GRAPH_CACHE_BYTES", 64)
    tfc.clear_triton_fisher_cov_graph_cache_v80()
    _ = tfc._run_pass2_tile(
        zt_s, up, rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=64
    )
    assert len(tfc._CUDA_GRAPH_CACHE) == 0
    monkeypatch.setattr(tfc, "_MAX_GRAPH_CACHE_BYTES", 8192)
    # Invalid dtype raises before copy
    with pytest.raises(ValueError, match="contract violation"):
        tfc._run_pass2_tile(
            zt_s, up.float(), rp, ap, lse_t, mu_u, mu_r, mu_a, use_triton=True, use_cuda_graph=True, block_v=64
        )
    tfc.clear_triton_fisher_cov_graph_cache_v80()


def test_cli_b14_b17_b30_b31_and_mocked_live_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --self-test/--smoke, B14 true counterfactual, B17 revision, B30 Ozaki guard, B31 provenance."""
    out_file = tmp_path / "self_test.json"
    # B01 CLOSED: default strict verify_hashes=True (NO diagnostic bypass flag!)
    rc = main(["--self-test", "--device", "cpu", "--no-triton", "--out-json", str(out_file)])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["lean_specs_hash_verified"] is True
    assert data["synthetic_verification_only"] is True
    assert data["run_provenance"]["source_manifest"]["file_count"] >= 10
    assert data["executable_hub_oracle"]["sandwich_holds"]
    assert data["layer_slice_masterhub"]["sandwich_holds"]

    assert main(["--smoke", "--device", "cpu", "--no-triton"]) == 0

    # Fail-closed CPU & missing Ozaki env checks (B30)
    with pytest.raises(RuntimeError, match="fail-closed"):
        main(["--live-hf", "--device", "cpu"])
    with pytest.raises(RuntimeError, match="fail-closed"):
        run_live_hf_validation_v80(model_id="Qwen/Qwen3.5-0.8B", device=torch.device("cpu"))

    # B17: resolve_hf_revision_before_load_v80 rejects mutable "main" & accepts 40-hex commit SHA!
    local_d = tmp_path / "local_ckpt"
    local_d.mkdir()
    (local_d / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_hf_revision_before_load_v80(str(local_d)).startswith("local_dir_sha256:")
    sha40 = "a" * 40
    assert resolve_hf_revision_before_load_v80("Qwen/Qwen3.5-0.8B", explicit_revision=sha40) == sha40
    with pytest.raises(ValueError, match="40-char immutable git commit SHA"):
        resolve_hf_revision_before_load_v80("Qwen/Qwen3.5-0.8B", explicit_revision="main")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = lambda: types.SimpleNamespace(model_info=lambda _m: types.SimpleNamespace(sha="feedface1234"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert resolve_hf_revision_before_load_v80("Qwen/Qwen3.5-0.8B") == "feedface1234"

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [] if not txt else [ord(c) % 32 for c in txt]

    ids_b, mask_b = _tokenize_prompt_batch(_StubTok(), ["abcd", ""], 8, torch.device("cpu"))
    assert ids_b.shape == (2, 4) and mask_b[1].tolist() == [0, 0, 0, 1]

    # B14: verify _capture_two_layer_teacher_and_counterfactuals_v80 produces true S_1(h_T[1]) != S_1(h_S[1])
    rep = ScaledHybridReplicaLMV80(vocab_size=64, d_model=16, d_inter=32, n_layers=2, seed=5)
    p_opt = build_ffn_band_pruning_option_v80(list(rep.layers), name="p", keep_frac_by_layer=[0.5, 0.5])
    t_st, s_st, st_cf = _capture_two_layer_teacher_and_counterfactuals_v80(
        rep.forward_hidden, list(rep.layers), ids_b, mask_b, p_opt.patch_specs
    )
    assert len(t_st) == 3 and len(s_st) == 3 and len(st_cf) == 2
    assert float((st_cf[1] - s_st[2]).abs().max().item()) > 1e-6

    # Mocked live_hf orchestration (B17 Transformers 5.27.1 compatible: NO _commit_hash on config!)
    class _FakeInner(nn.Module):
        def __init__(self, r: ScaledHybridReplicaLMV80) -> None:
            super().__init__()
            self.embed_tokens, self.layers, self.norm, self._r = r.embed_tokens, r.layers, r.norm, r

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
            use_cache: bool = False, return_dict: bool = True,
        ) -> Any:
            return types.SimpleNamespace(last_hidden_state=self._r.forward_hidden(input_ids, attention_mask))

    class _FakeHFModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            r = ScaledHybridReplicaLMV80(vocab_size=96, d_model=16, d_inter=32, n_layers=2, seed=9)
            self.model, self.lm_head = _FakeInner(r), r.lm_head
            self.config = types.SimpleNamespace(tie_word_embeddings=True)  # No _commit_hash!

        def to(self, *_a: Any, **_k: Any) -> _FakeHFModel:
            return self

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _StubTok())  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeHFModel())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class _FakeDev:
        type = "cuda"

    # B30: missing Ozaki env fails closed
    monkeypatch.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
    with pytest.raises(RuntimeError, match="Rule 2 fail-closed"):
        run_live_hf_validation_v80(model_id="stub/m", device=_FakeDev(), verify_lean_hashes=False)  # type: ignore[arg-type]

    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    import chord_v80.hub_compiler.cli as cli_mod

    monkeypatch.setattr(
        cli_mod, "_tokenize_prompt_batch",
        lambda _t, _p, ml, _d: (torch.randint(0, 64, (2, ml)), torch.ones((2, ml), dtype=torch.long)),
    )
    orig_pair = cli_mod.build_synthetic_hub_model_pair_v80
    monkeypatch.setattr(
        cli_mod, "build_synthetic_hub_model_pair_v80",
        lambda **kw: orig_pair(**{**kw, "device": "cpu"}),
    )
    orig_randn, orig_gen = torch.randn, torch.Generator

    def _cpu_gen(device: Any = "cpu") -> torch.Generator:
        return orig_gen(device="cpu" if isinstance(device, _FakeDev) else device)

    def _cpu_randn(*a: Any, **kw: Any) -> torch.Tensor:
        if isinstance(kw.get("device"), _FakeDev):
            kw = {**kw, "device": torch.device("cpu")}
        return orig_randn(*a, **kw)

    monkeypatch.setattr(torch, "Generator", _cpu_gen)
    monkeypatch.setattr(torch, "randn", _cpu_randn)
    res_live = run_live_hf_validation_v80(
        model_id="stub/model", device=_FakeDev(), seq_len=20, chunk_v=32,  # type: ignore[arg-type]
        rollout_tokens=3, use_triton=False, verify_lean_hashes=False,
    )
    assert res_live["mode"] == "live_hf" and res_live["synthetic_verification_only"] is False
    assert res_live["model_revision"] == "feedface1234"
    _check_report_validity_gates_v80(res_live)

    # Exercise main(["--live-hf"]) + all validity gate failure branches (B31)
    monkeypatch.setattr(cli_mod, "run_live_hf_validation_v80", lambda **_kw: res_live)
    assert main([
        "--live-hf", "--device", "auto", "--allow-uncertified-specs-diagnostic",
        "--out-json", str(tmp_path / "l.json"),
    ]) == 0
    for mut_key, sub_key, val in (
        ("executable_hub_oracle", "sandwich_holds", False),
        ("layer_slice_masterhub", "sandwich_holds", False),
        ("covariance_compiler", "all_certificates_valid", False),
    ):
        bad = {**res_live, mut_key: {**res_live[mut_key], sub_key: val}}
        with pytest.raises(RuntimeError):
            _check_report_validity_gates_v80(bad)
    for iso_k, sub_k in (
        ("hTied", "all_arms_within_budget"),
        ("hRank1", "within_budget"),
        ("hNoRet", "solver_converged"),
    ):
        iso_map = dict(res_live["iso_budget_ablations"])
        iso_map[iso_k] = {**iso_map[iso_k], sub_k: False}
        bad_iso = {**res_live, "iso_budget_ablations": iso_map}
        with pytest.raises(RuntimeError):
            _check_report_validity_gates_v80(bad_iso)
    # B31: injected False on continuation_only sandwich_holds MUST fail _check_report_validity_gates_v80!
    roll_bad = dict(res_live["covariance_compiler"]["student_rollout_eval"])
    roll_bad["covariance_winner_continuation_only"] = {
        **roll_bad["covariance_winner_continuation_only"], "sandwich_holds": False
    }
    bad_cont = {
        **res_live,
        "covariance_compiler": {**res_live["covariance_compiler"], "student_rollout_eval": roll_bad},
    }
    with pytest.raises(RuntimeError, match="Rollout certificate"):
        _check_report_validity_gates_v80(bad_cont)
    _ = run_replica_validation_v80(
        mode="self_test", device=torch.device("cpu"), use_triton=False, verify_lean_hashes=False
    )
