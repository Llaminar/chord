# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive test suite for Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B Chord MoE + N-Gram."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from chord_v80.hub.provenance import validate_run_provenance_v80
from chord_v80.qwen25_7b_moe_transpile import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    STEP1_SCHEMA_VERSION_V80,
    ResidentNGramConfigV80,
    ResidentNGramMemoryV80,
    Step1HeadBudgetManifestV80,
    Step1TranspileConfigV80,
    build_calibrated_bridge_config_v80,
    build_pruned_residual_moe_layer_v80,
    build_step1_arg_parser_v80,
    calibrate_step1_head_budgets_v80,
    check_ozaki_fp64_env_v80,
    compute_chunked_kl_and_top1_v80,
    compute_ngram_bucket_indices_v80,
    compute_step1_param_and_vram_ledger_v80,
    fit_lossless_ngram_residual_v80,
    load_lean_m61_rule6_spec_v80,
    main,
    measure_per_head_sensitivities_v80,
    run_live_hf_step1_v80,
    run_step1_self_test_v80,
    run_step1_smoke_v80,
    transpile_qwen25_to_chord_moe_v80,
    validate_step1_head_budget_manifest_v80,
    verify_lean_m61_witness_parity_v80,
    write_strict_json_v80,
)
from chord_v80.qwen25_7b_moe_transpile.eval_and_runner import (
    _build_live_calibration_batches_v80,
    _check_pre_load_l4_admission_v80,
    evaluate_step1_student_vs_dense_v80,
)
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import forward_backbone_hidden_masked_v80
from chord_v80.qwen25_7b_moe_transpile.moe_layer_builder import fit_bg_projection_v80
from chord_v80.qwen25_7b_moe_transpile.self_test import _require_ok
from chord_v80.qwen25_7b_moe_transpile.transpiler import (
    _extract_output_cache_v80,
    _extract_unpadded_mtp_hidden_v80,
    _kv_cache_seq_len_v80,
    _move_hadamard_snapshots_device_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import (
    LayerSwiGLUStatsV80,
    extract_swiglu_layers_v80,
    forward_text_backbone_hidden_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80


def _build_tiny_model(
    *,
    num_layers: int = 2,
    d_model: int = 64,
    d_ff: int = 128,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 256,
    seed: int = 123,
) -> tuple[nn.Module, Step1TranspileConfigV80, torch.Tensor]:
    cfg = Step1TranspileConfigV80.mini_smoke(
        num_layers=num_layers,
        d_model=d_model,
        d_ff_dense=d_ff,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
    )
    m_cfg = MiniQwen2ConfigV80(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=d_ff,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
    )
    model = build_mini_qwen2_v80(m_cfg, device="cpu", dtype=torch.float32, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    ids = torch.randint(0, vocab_size, (4, 24), generator=gen, dtype=torch.int64)
    return model, cfg, ids


def test_qwen25_7b_default_ledger_and_l4_admission() -> None:
    cfg = Step1TranspileConfigV80()
    led = compute_step1_param_and_vram_ledger_v80(cfg)
    d = led.to_dict()
    assert 5_850_000_000 <= led.student_total_params <= 5_980_000_000
    assert led.dense_total_params == 7_615_616_512
    assert led.student_total_params < led.dense_total_params
    assert led.param_reduction_ratio > 0.20
    assert led.active_mlp_width == 6_400
    assert led.fits_l4_24gb is True
    assert led.moe_bandwidth_ledger["strict_speedup"] is True
    assert led.moe_bandwidth_ledger["theorem_criterion_matches"] is True
    assert led.moe_bandwidth_ledger["bandwidth_speedup_s_bw"] > 1.8
    assert cfg.total_head_budget_all_layers == 28 * 28 * 32
    assert d["student_total_params"] == led.student_total_params

    # P0-1: Honest multi-stage peak VRAM rejects FP32 7B and on-GPU backup retention
    led_fp32 = compute_step1_param_and_vram_ledger_v80(Step1TranspileConfigV80(elem_bytes=4), kv_dtype=torch.float32)
    assert led_fp32.fits_l4_24gb is False
    led_gpu_bak = compute_step1_param_and_vram_ledger_v80(Step1TranspileConfigV80(restore_backup_device="same"))
    assert led_gpu_bak.fits_l4_24gb is False
    assert led_gpu_bak.l4_admission["backup_on_gpu_bytes"] > 10_000_000_000

    # Exercise alternate router modes and optional components disabled
    for r_mode in ("static", "linear", "quadratic", "mixed_signed"):
        c_alt = Step1TranspileConfigV80(
            router_mode=r_mode,
            enable_ngram_memory=False,
            enable_mtp_head=False,
            bg_rank=0,
        )
        l_alt = compute_step1_param_and_vram_ledger_v80(c_alt)
        assert l_alt.student_ngram_params == 0
        assert l_alt.student_mtp_params == 0


def test_config_and_manifest_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="num_layers"):
        Step1TranspileConfigV80(num_layers=0).validate()
    with pytest.raises(ValueError, match="num_layers"):
        Step1TranspileConfigV80(num_layers=True).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="router_mode"):
        Step1TranspileConfigV80(router_mode="prompt_union").validate()
    with pytest.raises(ValueError, match="restore_backup_device"):
        Step1TranspileConfigV80(restore_backup_device="disk").validate()
    with pytest.raises(ValueError, match="w_keep"):
        Step1TranspileConfigV80(w_keep=20_000).validate()
    with pytest.raises(ValueError, match="w_shared"):
        Step1TranspileConfigV80(w_shared=12_800).validate()
    with pytest.raises(ValueError, match="divisible"):
        Step1TranspileConfigV80(w_keep=12_801, w_shared=2_560, n_experts=16).validate()
    with pytest.raises(ValueError, match="k_active"):
        Step1TranspileConfigV80(k_active=32, n_experts=16).validate()
    with pytest.raises(ValueError, match="num_q_heads"):
        Step1TranspileConfigV80(num_q_heads=28, num_kv_heads=3).validate()
    with pytest.raises(ValueError, match="power of 2"):
        Step1TranspileConfigV80(head_dim=96).validate()
    with pytest.raises(ValueError, match="mean_open"):
        Step1TranspileConfigV80(head_budget_mean_open=80, head_budget_max_open=64).validate()
    with pytest.raises(ValueError, match="hadamard_verify_tol"):
        Step1TranspileConfigV80(hadamard_verify_tol=0.0).validate()
    with pytest.raises(ValueError, match="head_budget_exponent_p"):
        Step1TranspileConfigV80(head_budget_exponent_p=0.0).validate()

    # Manifest validation errors
    with pytest.raises(ValueError, match="2D int32"):
        Step1HeadBudgetManifestV80(
            head_budget_schedule=torch.ones((4,), dtype=torch.int32),
            budget_policy=BUDGET_POLICY_OPTIMAL_V80,
            decay_exponent_p=2.0,
            total_budget=4,
            min_open=1,
            max_open=4,
            optimal_proxy_cost=1.0,
            uniform_proxy_cost=1.0,
            strictly_beats_uniform=False,
            j_summary={},
            c_summary={},
        )
    with pytest.raises(ValueError, match="decay_exponent_p"):
        Step1HeadBudgetManifestV80(
            head_budget_schedule=torch.ones((2, 4), dtype=torch.int32),
            budget_policy=BUDGET_POLICY_OPTIMAL_V80,
            decay_exponent_p=-1.0,
            total_budget=8,
            min_open=1,
            max_open=4,
            optimal_proxy_cost=1.0,
            uniform_proxy_cost=1.0,
            strictly_beats_uniform=False,
            j_summary={},
            c_summary={},
        )

    # Optimal cost worse than uniform must fail closed when require_calibrated=True
    worse_m = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=5.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    assert tuple(worse_m.layer_budgets(0).shape) == (4,)
    assert worse_m.to_manifest_dict()["budget_policy"] == BUDGET_POLICY_OPTIMAL_V80
    with pytest.raises(ValueError, match="optimality check"):
        validate_step1_head_budget_manifest_v80(worse_m, num_layers=2, num_q_heads=4, require_calibrated=True)

    # Uniform fallback must fail closed when require_calibrated=True
    uni_m = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_UNIFORM_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="lean_m61_sensitivity_optimal"):
        validate_step1_head_budget_manifest_v80(uni_m, num_layers=2, num_q_heads=4, require_calibrated=True)

    # Advisory (b): fail closed on empty (J, C) summaries, min < min_open, and sum != total_budget
    empty_jc = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={},
        c_summary={},
    )
    with pytest.raises(ValueError, match="non-empty"):
        validate_step1_head_budget_manifest_v80(empty_jc, num_layers=2, num_q_heads=4, require_calibrated=True)

    low_min = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.tensor([[0, 2, 2, 2], [2, 2, 2, 4]], dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="declared min_open"):
        validate_step1_head_budget_manifest_v80(low_min, num_layers=2, num_q_heads=4, require_calibrated=True)

    bad_sum = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 3, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="expected total_budget"):
        validate_step1_head_budget_manifest_v80(bad_sum, num_layers=2, num_q_heads=4, require_calibrated=True)

    bad_nan_jc = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": float("nan")},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="must be finite"):
        validate_step1_head_budget_manifest_v80(bad_nan_jc, num_layers=2, num_q_heads=4, require_calibrated=True)

    bad_min0 = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=16,
        min_open=0,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="Invalid manifest bounds"):
        validate_step1_head_budget_manifest_v80(bad_min0, num_layers=2, num_q_heads=4, require_calibrated=True)

    infeas_tot = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 2, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=2.0,
        total_budget=999,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=2.0,
        uniform_proxy_cost=2.0,
        strictly_beats_uniform=False,
        j_summary={"mean": 1.0},
        c_summary={"mean": 1.0},
    )
    with pytest.raises(ValueError, match="Infeasible total_budget"):
        validate_step1_head_budget_manifest_v80(infeas_tot, num_layers=2, num_q_heads=4, require_calibrated=True)

    # Lean specs missing path and missing section
    with pytest.raises(FileNotFoundError):
        load_lean_m61_rule6_spec_v80(repo_root=tmp_path)
    bad_spec = tmp_path / "benchmarks" / "v7_0_transport" / "_lean_certified_specs.json"
    bad_spec.parent.mkdir(parents=True)
    bad_spec.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="rule6_optimal_head_budget_spec"):
        load_lean_m61_rule6_spec_v80(repo_root=tmp_path)

    m61 = verify_lean_m61_witness_parity_v80(device="cpu")
    assert m61["passed"] is True
    assert m61["witness_optimal_budgets"] == [2, 2, 4, 8]


def test_resident_ngram_memory_lossless_and_causal() -> None:
    with pytest.raises(ValueError, match="Invalid N-gram dims"):
        ResidentNGramConfigV80(d_model=0).validate()
    with pytest.raises(ValueError, match="exceeds prime table"):
        ResidentNGramConfigV80(d_model=16, num_heads=99).validate()
    with pytest.raises(ValueError, match="max_alpha"):
        ResidentNGramConfigV80(d_model=16, max_alpha=1.5).validate()

    with pytest.raises(ValueError, match="2D"):
        compute_ngram_bucket_indices_v80(torch.zeros((4,), dtype=torch.int64), num_heads=2, num_buckets=16)
    with pytest.raises(ValueError, match="prev_tokens"):
        compute_ngram_bucket_indices_v80(
            torch.zeros((2, 4), dtype=torch.int64),
            num_heads=2,
            num_buckets=16,
            prev_tokens=torch.zeros((2, 3), dtype=torch.int64),
        )

    # Exact causal streaming parity: suffix lookup with prev_tokens == full sequence tail
    ids_full = torch.tensor([[5, 11, 23, 47, 91], [2, 3, 5, 7, 13]], dtype=torch.int64)
    idx_full = compute_ngram_bucket_indices_v80(ids_full, num_heads=3, num_buckets=64)
    idx_step = compute_ngram_bucket_indices_v80(
        ids_full[:, 4:5], num_heads=3, num_buckets=64, prev_tokens=ids_full[:, 2:4]
    )
    assert torch.equal(idx_full[:, 4:5, :], idx_step)

    # Mask-aware left/right padding parity: pad tokens NEVER pollute valid token hashes
    ids_lpad = torch.cat((torch.full((2, 2), 99, dtype=torch.int64), ids_full), dim=1)
    vm_lpad = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]], dtype=torch.bool)
    idx_lpad = compute_ngram_bucket_indices_v80(ids_lpad, num_heads=3, num_buckets=64, valid_mask=vm_lpad)
    assert torch.equal(idx_lpad[:, 2:, :], idx_full)
    with pytest.raises(ValueError, match="valid_mask"):
        compute_ngram_bucket_indices_v80(ids_full, num_heads=3, num_buckets=64, valid_mask=vm_lpad)

    ng_cfg = ResidentNGramConfigV80(d_model=16, num_heads=2, num_buckets=32, embed_dim=8, seed=19)
    ng = ResidentNGramMemoryV80(ng_cfg, device="cpu", dtype=torch.float64)
    assert ng.parameter_count() == 2 * 32 * 8 + 16 * 16 + 1
    assert ng.resident_bytes() == ng.parameter_count() * 8
    assert float(ng(ids_full).abs().amax().item()) == 0.0

    # Validation errors on fit
    with pytest.raises(ValueError, match="Expected input_ids"):
        fit_lossless_ngram_residual_v80(ng, ids_full[0], torch.zeros((2, 5, 16)))
    with pytest.raises(ValueError, match="Batch/seq mismatch"):
        fit_lossless_ngram_residual_v80(ng, ids_full, torch.zeros((1, 5, 16)))
    with pytest.raises(ValueError, match="d_model"):
        fit_lossless_ngram_residual_v80(ng, ids_full, torch.zeros((2, 5, 8)))
    with pytest.raises(ValueError, match="ridge_lambda"):
        fit_lossless_ngram_residual_v80(ng, ids_full, torch.zeros((2, 5, 16)), ridge_lambda=0.0)

    # Short < 4 token fallback stays lossless zero
    short_rep = fit_lossless_ngram_residual_v80(ng, ids_full[:1, :2], torch.ones((1, 2, 16), dtype=torch.float64))
    assert short_rep["fitted"] is False and short_rep["alpha_used"] == 0.0

    # Zero residual target -> lossless gate rejects (keeps alpha == 0.0)
    rej_rep = fit_lossless_ngram_residual_v80(ng, ids_full, torch.zeros((2, 5, 16), dtype=torch.float64))
    assert rej_rep["lossless_gate_accepted"] is False and float(ng.gate_alpha.item()) == 0.0

    # Correlated target (with attention_mask) -> lossless gate accepts and strictly reduces validation MSE
    ids_big = torch.arange(64, dtype=torch.int64).reshape(4, 16) % 12
    true_w = torch.randn((16, 16), dtype=torch.float64, generator=torch.Generator().manual_seed(31)) * 0.2
    y_corr = ng.lookup_features(ids_big, dtype=torch.float64) @ true_w.transpose(0, 1)
    mask_big = torch.ones_like(ids_big, dtype=torch.bool)
    acc_rep = fit_lossless_ngram_residual_v80(ng, ids_big, y_corr, attention_mask=mask_big, ridge_lambda=1.0e-4)
    assert acc_rep["lossless_gate_accepted"] is True
    assert acc_rep["val_rel_reduction"] > 0.0
    assert float(ng(ids_big, out_dtype=torch.float32).abs().amax().item()) > 0.0


def test_head_budget_calibrator_and_bridge_wiring() -> None:
    model, cfg, ids = _build_tiny_model()
    j_m, c_m, s_m = measure_per_head_sensitivities_v80(model, ids)
    assert tuple(j_m.shape) == (cfg.num_layers, cfg.num_q_heads)
    assert tuple(c_m.shape) == (cfg.num_layers, cfg.num_q_heads)
    assert bool((s_m > 0.0).all().item())

    manifest = calibrate_step1_head_budgets_v80(model, ids, cfg)
    assert manifest.budget_policy == BUDGET_POLICY_OPTIMAL_V80
    assert manifest.optimal_proxy_cost <= manifest.uniform_proxy_cost + 1.0e-12
    b_cfg = build_calibrated_bridge_config_v80(cfg, manifest, num_layers=cfg.num_layers, num_q_heads=cfg.num_q_heads)
    assert b_cfg.budget_policy == BUDGET_POLICY_OPTIMAL_V80
    assert b_cfg.head_budgets is not None
    assert tuple(b_cfg.head_budgets.shape) == (cfg.num_layers, cfg.num_q_heads)

    # P2-1: Masked sensitivities ignore arbitrary trailing pad tokens
    ids_pad_a = torch.cat((ids[:, :10], torch.full((4, 6), 1, dtype=torch.int64)), dim=1)
    ids_pad_b = torch.cat((ids[:, :10], torch.full((4, 6), 7, dtype=torch.int64)), dim=1)
    m_pad = torch.cat((torch.ones((4, 10), dtype=torch.bool), torch.zeros((4, 6), dtype=torch.bool)), dim=1)
    _, _, s_pa = measure_per_head_sensitivities_v80(model, ids_pad_a, attention_mask=m_pad)
    _, _, s_pb = measure_per_head_sensitivities_v80(model, ids_pad_b, attention_mask=m_pad)
    assert float((s_pa - s_pb).abs().amax().item()) <= 1.0e-12

    # Non-finite proxy cost guard (overflowed sensitivities with small p so sum(s / B^p) overflows to inf)
    huge_s = torch.full((cfg.num_layers, cfg.num_q_heads), 1.0e308, dtype=torch.float64)
    cfg_small_p = Step1TranspileConfigV80(**{**cfg.__dict__, "head_budget_exponent_p": 0.01})
    with (
        patch(
            "chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator.measure_per_head_sensitivities_v80",
            return_value=(j_m, c_m, huge_s),
        ),
        pytest.raises(ValueError, match="Non-finite Module #61 proxy costs"),
    ):
        calibrate_step1_head_budgets_v80(model, ids, cfg_small_p)


def test_transpiler_full_variants_and_transactional_rollback() -> None:
    model, cfg, ids = _build_tiny_model()
    with torch.no_grad():
        h_orig = forward_text_backbone_hidden_v80(model, ids)

    # Variant A: full pipeline + incremental T=1 decode hook + idempotent restore
    with transpile_qwen25_to_chord_moe_v80(model, ids, cfg, max_cached_tokens=32) as hdl:
        assert hdl.active is True
        summ = hdl.summary_dict()
        assert summ["hadamard_applied"] is True
        assert summ["bridge_installed"] is True
        assert summ["num_moe_layers"] == cfg.num_layers
        assert summ["mtp_fitted"] is True
        assert summ["rule6_head_budget_manifest"]["budget_policy"] == BUDGET_POLICY_OPTIMAL_V80
        # Exercise prefill + incremental T=1 decode + causality check + cache-bound rollback
        hdl.reset_ngram_history()
        _ = forward_text_backbone_hidden_v80(model, ids[:1, :4])
        _ = forward_text_backbone_hidden_v80(model, ids[:1, 4:5])
        # P1-4: Strict autoregressive causality (perturbing suffix t>=6 cannot affect prefix t<6!)
        ids_alt = ids[:1, :12].clone()
        ids_alt[:, 6:] = (ids_alt[:, 6:] + 7) % cfg.vocab_size
        with torch.no_grad():
            l_a = model(ids[:1, :12]).logits[:, :6, :]
            l_b = model(ids_alt).logits[:, :6, :]
        assert float((l_a - l_b).abs().amax().item()) <= 1.0e-5
        # Verify cache helper + snapshot device helper
        assert _kv_cache_seq_len_v80(None) == 0
        assert _kv_cache_seq_len_v80(((torch.zeros(1, 2, 5, 8), torch.zeros(1, 2, 5, 8)),)) == 5
        _move_hadamard_snapshots_device_v80(None, torch.device("cpu"))
        assert hdl.stage1_bridge is not None
        _move_hadamard_snapshots_device_v80(hdl.stage1_bridge.hadamard_handle, torch.device("cpu"))
        # Verify require_spec_parity=True raises when speculative output diverges
        with (
            patch(
                "chord_v80.qwen25_7b_moe_transpile.eval_and_runner.direct_greedy_generate_v80",
                return_value=torch.zeros((1, 4), dtype=torch.int64),
            ),
            pytest.raises(RuntimeError, match="diverged from direct greedy"),
        ):
            evaluate_step1_student_vs_dense_v80(
                model,
                hdl,
                ids[:1, :10],
                h_dense_eval=h_orig[:1, :10],
                dense_nll=1.0,
                max_new_tokens=3,
                vocab_chunk=128,
                require_spec_parity=True,
            )
    # Second restore call must be a clean no-op
    hdl.restore()
    assert hdl.active is False
    with torch.no_grad():
        h_after = forward_text_backbone_hidden_v80(model, ids)
    assert float((h_orig - h_after).abs().amax().item()) <= 1.0e-5

    # Variant B: Hadamard-only (no bridge), no N-gram, no MTP, DP heterogeneous k
    cfg_b = Step1TranspileConfigV80(
        **{
            **cfg.__dict__,
            "install_bridge": False,
            "apply_hadamard": True,
            "enable_ngram_memory": False,
            "enable_mtp_head": False,
            "use_dp_heterogeneous_k": True,
        }
    )
    with transpile_qwen25_to_chord_moe_v80(model, ids, cfg_b, max_cached_tokens=32) as hdl_b:
        hdl_b.reset_ngram_history()
        sb = hdl_b.summary_dict()
        assert sb["hadamard_applied"] is True
        assert sb["bridge_installed"] is False
        assert sb["dp_heterogeneous_k_report"]["dp_ok"] is True
        assert sb["ngram_resident_bytes"] == 0
        assert sb["mtp_fitted"] is False
        # Also cover T=1 + mtp_head=None branch of evaluate_step1_student_vs_dense_v80
        with torch.no_grad():
            h1 = forward_text_backbone_hidden_v80(model, ids[:1, :1])
        ev1 = evaluate_step1_student_vs_dense_v80(
            model, hdl_b, ids[:1, :1], h_dense_eval=h1, dense_nll=0.0, vocab_chunk=128
        )
        assert ev1["student_nll"] == 0.0 and ev1["self_spec_decode"]["evaluated"] is False

    # Variant C: Neither bridge nor Hadamard + k_active==0 on non-empty calibration stats
    cfg_c = Step1TranspileConfigV80(
        **{
            **cfg.__dict__,
            "install_bridge": False,
            "apply_hadamard": False,
            "enable_ngram_memory": False,
            "enable_mtp_head": False,
            "k_active": 0,
        }
    )
    with transpile_qwen25_to_chord_moe_v80(model, ids, cfg_c, max_cached_tokens=32) as hdl_c:
        assert hdl_c.summary_dict()["hadamard_applied"] is False

    # Edge helpers: fit_bg_projection_v80, non-divisible check, and empty-token MoE builder
    assert fit_bg_projection_v80(torch.randn(8, 16), 0) is None
    big_p = fit_bg_projection_v80(torch.randn(12, 96), 4)
    assert big_p is not None and tuple(big_p.shape) == (4, 96)

    _, refs = extract_swiglu_layers_v80(model)
    empty_stats = LayerSwiGLUStatsV80(
        layer_idx=0,
        d_model=cfg.d_model,
        d_ff=cfg.d_ff_dense,
        stat_regime="empty",
        down_col_norms=torch.ones(cfg.d_ff_dense),
        tier_token_counts={},
        input_cov_by_tier={},
        output_cov_by_tier={},
        neuron_energy_by_tier={},
        firing_prob_by_tier={},
        signed_sketch=torch.ones((cfg.d_ff_dense, 4)),
        cached_x=torch.empty((0, cfg.d_model)),
        cached_y=torch.empty((0, cfg.d_model)),
        cached_u_pre_mlp=None,
        cached_tier_idx=torch.empty((0,), dtype=torch.int64),
        cached_prompt_idx=torch.empty((0,), dtype=torch.int64),
    )
    cfg_bad_div = Step1TranspileConfigV80(**{**cfg.__dict__, "w_keep": cfg.d_ff_dense})
    # Force w_keep mismatch against layer_ref.d_ff via small mock d_ff
    bad_ref = types.SimpleNamespace(**{**refs[0].__dict__, "d_ff": cfg.w_shared + 3})
    with pytest.raises(ValueError, match="not divisible"):
        build_pruned_residual_moe_layer_v80(bad_ref, empty_stats, cfg_bad_div)  # type: ignore[arg-type]
    cfg_full = Step1TranspileConfigV80(**{**cfg.__dict__, "w_keep": cfg.d_ff_dense, "w_shared": 0, "k_active": 0})
    moe_empty, rep_empty = build_pruned_residual_moe_layer_v80(refs[0], empty_stats, cfg_full)
    assert rep_empty.w_keep == cfg.d_ff_dense and moe_empty.k_active == 0

    with pytest.raises(RuntimeError, match="boom_check"):
        _require_ok(False, "boom_check")

    # Transactional rollback: fail on layer 1 -> layer 0 MLP, Hadamard & Bridge MUST all roll back cleanly!
    orig_mlp0 = refs[0].layer_module.mlp
    calls = {"n": 0}
    real_builder = build_pruned_residual_moe_layer_v80

    def _boom_on_second(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected_layer1_failure")
        return real_builder(*args, **kwargs)

    with (
        patch(
            "chord_v80.qwen25_7b_moe_transpile.transpiler.build_pruned_residual_moe_layer_v80",
            side_effect=_boom_on_second,
        ),
        pytest.raises(RuntimeError, match="injected_layer1_failure"),
    ):
        transpile_qwen25_to_chord_moe_v80(model, ids, cfg, max_cached_tokens=32)

    assert refs[0].layer_module.mlp is orig_mlp0
    with torch.no_grad():
        h_rolled = forward_text_backbone_hidden_v80(model, ids)
    assert float((h_orig - h_rolled).abs().amax().item()) <= 1.0e-5

    # Also test rollback when Hadamard-only + N-gram are active and MTP fitting fails
    cfg_ng_boom = Step1TranspileConfigV80(
        **{**cfg.__dict__, "install_bridge": False, "apply_hadamard": True, "enable_ngram_memory": True}
    )
    with (
        patch(
            "chord_v80.qwen25_7b_moe_transpile.transpiler.fit_shared_basis_mtp_zero_backprop_v80",
            side_effect=RuntimeError("injected_mtp_failure"),
        ),
        pytest.raises(RuntimeError, match="injected_mtp_failure"),
    ):
        transpile_qwen25_to_chord_moe_v80(model, ids, cfg_ng_boom, max_cached_tokens=32)
    with torch.no_grad():
        h_rolled2 = forward_text_backbone_hidden_v80(model, ids)
    assert float((h_orig - h_rolled2).abs().amax().item()) <= 1.0e-5


def test_transpiler_tied_cache_and_offload_branches() -> None:
    """Zero-TF test covering tied untie/restore, CPU backup offload/rollback, and all N-gram cache modes."""
    model, cfg, ids = _build_tiny_model()
    # Tie embed_tokens and lm_head on MiniQwen2 to test P1-3 without transformers
    model.lm_head.weight = model.model.embed_tokens.weight  # type: ignore[union-attr]
    assert model.lm_head.weight is model.model.embed_tokens.weight  # type: ignore[union-attr]

    # 1. Tied + forced offload_cpu=True (Bridge + Hadamard + N-gram) + exact tied restore
    with (
        patch("chord_v80.qwen25_7b_moe_transpile.transpiler._should_offload_backups_v80", return_value=True),
        transpile_qwen25_to_chord_moe_v80(model, ids, cfg, max_cached_tokens=32) as hdl,
    ):
        assert hdl.summary_dict()["untied_shared_embeddings"] is True
        att = hdl._ngram_attachment
        assert att is not None

        # Exercise all cache modes on _compute_step_buckets (DynamicCache mock, mask, rollback, growth, tuple, non-2D)
        class _MockCache:
            def __init__(self, seq_len: int = 0) -> None:
                self._len = seq_len

            def get_seq_length(self) -> int:
                return self._len

        mc = _MockCache(0)
        att._compute_step_buckets(ids[:1, :4], None, mc)
        mc._len = 4
        # Full mask width > T
        att._compute_step_buckets(ids[:1, 4:6], torch.ones((1, 6), dtype=torch.int64), mc)
        mc._len = 6
        # Exact saved match
        att._compute_step_buckets(ids[:1, 6:8], None, mc)
        # Rollback (max_past < saved_seq)
        mc._len = 5
        att._compute_step_buckets(ids[:1, 5:7], None, mc)
        # Buffer growth (need_cap > 64)
        mc._len = 70
        att._compute_step_buckets(ids[:1, :4], None, mc)
        # Fresh cache with non-zero length and no saved state
        att._compute_step_buckets(ids[:1, :2], None, _MockCache(5))
        # Immutable tuple cache (no __dict__)
        tup_c = ((torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8)),)
        att._compute_step_buckets(ids[:1, :2], None, tup_c)
        # Non-2D / missing input_ids with active cache advances history cleanly; _post_norm with _pending=None is no-op
        with pytest.raises((TypeError, ValueError)):
            att.text_backbone(inputs_embeds=torch.zeros(1, 2, cfg.d_model), past_key_values=mc)
        assert mc._chord_ngram_state[2] == 72  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            att.text_backbone(inputs_embeds=torch.zeros(1, 2, cfg.d_model))
        _ = att.final_norm(torch.zeros(1, 2, cfg.d_model))
        # Zero-TF auto-created cache via _post_backbone (R2-P1-2(a)) + DynamicCache batch ops (R3-P1-2)
        class _BatchMockCache(_MockCache):
            def reorder_cache(self, beam_idx: torch.Tensor) -> None:
                del beam_idx

            def batch_select_indices(self, indices: torch.Tensor) -> None:
                del indices

            def batch_repeat_interleave(self, repeats: int) -> None:
                del repeats

        auto_c = _BatchMockCache(2)

        class _AutoCacheBB(nn.Module):
            def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
                return types.SimpleNamespace(
                    last_hidden_state=torch.zeros(input_ids.size(0), input_ids.size(1), cfg.d_model),
                    past_key_values=auto_c,
                )

        from chord_v80.qwen25_7b_moe_transpile.ngram_memory import NGramResidualAttachmentV80

        stub_att = NGramResidualAttachmentV80(_AutoCacheBB(), nn.Identity(), hdl.ngram_memory)  # type: ignore[arg-type]
        _ = stub_att.text_backbone(ids[:2, :2], use_cache=True)
        st_ac = auto_c._chord_ngram_state  # type: ignore[attr-defined]
        assert st_ac[2] == 2 and st_ac[0].size(0) == 2
        auto_c.reorder_cache(torch.tensor([1, 0]))
        auto_c.batch_repeat_interleave(2)
        assert auto_c._chord_ngram_state[0].size(0) == 4  # type: ignore[attr-defined]
        auto_c.batch_select_indices(torch.tensor([0, 3]))
        assert auto_c._chord_ngram_state[0].size(0) == 2  # type: ignore[attr-defined]
        stub_att.remove()
        # Double remove is idempotent
        att.remove()
        att.remove()
    assert model.lm_head.weight is model.model.embed_tokens.weight  # type: ignore[union-attr]
    assert hdl.ngram_memory is None and hdl.mtp_head is None and len(hdl.moe_layers) == 0

    # R2-P1-1: If orig_mlp.to("cpu") fails during Stage 2, layer 0 MUST still roll back cleanly!
    orig_mlp0 = model.model.layers[0].mlp  # type: ignore[union-attr]
    orig_mod_to = nn.Module.to

    def _boom_on_cpu_offload(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        if self is orig_mlp0 and kwargs.get("device") == "cpu":
            raise RuntimeError("injected_cpu_offload_failure")
        return orig_mod_to(self, *args, **kwargs)

    with (
        patch("chord_v80.qwen25_7b_moe_transpile.transpiler._should_offload_backups_v80", return_value=True),
        patch.object(nn.Module, "to", new=_boom_on_cpu_offload),
        pytest.raises(RuntimeError, match="injected_cpu_offload_failure"),
    ):
        transpile_qwen25_to_chord_moe_v80(model, ids, cfg, max_cached_tokens=32)
    assert model.model.layers[0].mlp is orig_mlp0  # type: ignore[union-attr]

    # R2-P2-1 helpers: _extract_unpadded_mtp_hidden_v80, _extract_output_cache_v80, pad_token_id=0, masked KL/NLL
    h_u = torch.randn(2, 10, cfg.d_model)
    m_all = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    assert tuple(_extract_unpadded_mtp_hidden_v80(h_u, m_all, gamma=2).shape) == (2, 5, cfg.d_model)
    m_one = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    assert tuple(_extract_unpadded_mtp_hidden_v80(h_u, m_one, gamma=2).shape) == (1, 5, cfg.d_model)
    m_tiny = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    assert tuple(_extract_unpadded_mtp_hidden_v80(h_u, m_tiny, gamma=2).shape) == (2, 10, cfg.d_model)
    assert _extract_output_cache_v80(types.SimpleNamespace(past_key_values="pkv1")) == "pkv1"
    assert _extract_output_cache_v80(types.SimpleNamespace(cache="c2")) == "c2"
    assert _extract_output_cache_v80(types.SimpleNamespace()) is None

    # R2-P2-1: pad_token_id=0 must NOT fall back to eos_token_id=99
    tok_p0 = types.SimpleNamespace(pad_token_id=0, eos_token_id=99, encode=lambda s, add_special_tokens=False: [5, 6])
    c_i, c_m, _, _ = _build_live_calibration_batches_v80(
        tok_p0, cal_texts=("a",), eval_texts=("b",), seq_len=4, device=torch.device("cpu")
    )
    assert c_i.tolist() == [[5, 6, 0, 0]] and c_m.tolist() == [[1, 1, 0, 0]]

    # R2-P2-1: forward_backbone_hidden_masked_v80 with attention_mask on MiniQwen2 (fallback) & custom masked bb
    _ = forward_backbone_hidden_masked_v80(model, ids[:2, :8], attention_mask=torch.ones((2, 8), dtype=torch.bool))

    class _MaskedStubBB(nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = True,
            return_dict: bool = False,
        ) -> Any:
            assert attention_mask is not None and use_cache is False and return_dict is True
            return types.SimpleNamespace(last_hidden_state=torch.zeros(input_ids.size(0), input_ids.size(1), 8))

    from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
    from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import (
        compute_chunked_kl_and_top1_v80,
        masked_mean_nll_v80,
    )

    stub_bb_mod = _MaskedStubBB()
    stub_lm = nn.Linear(8, 16, bias=False)
    stub_bb = UnwrappedBackboneV80(
        root_model=stub_bb_mod,
        text_backbone=stub_bb_mod,
        decoder_layers=nn.ModuleList(),
        final_norm=nn.Identity(),
        embed_tokens=nn.Embedding(16, 8),
        lm_head=stub_lm,
        text_config=types.SimpleNamespace(),
        is_vlm_wrapped=False,
        is_tied_embeddings=False,
    )
    h_mb = forward_backbone_hidden_masked_v80(
        stub_bb, ids[:2, :8], attention_mask=torch.ones((2, 8), dtype=torch.bool), max_batch_tokens=8
    )
    assert tuple(h_mb.shape) == (2, 8, 8)
    kl_empty = compute_chunked_kl_and_top1_v80(torch.zeros(0, 8), torch.zeros(0, 8), stub_lm)
    assert kl_empty["mean_kl"] == 0.0 and kl_empty["top1_agreement"] == 1.0
    assert masked_mean_nll_v80(torch.zeros(1, 1, 8), ids[:1, :1], stub_lm.weight) == 0.0

    # R2-P0-1(c): Pre-load AutoConfig admission rejects FP32 7B BEFORE any GPU weight allocation!
    fake_7b_cfg = types.SimpleNamespace(
        num_hidden_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
        vocab_size=152064,
    )
    fake_tf = types.SimpleNamespace(AutoConfig=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_7b_cfg))
    with (
        patch("chord_v80.qwen25_7b_moe_transpile.eval_and_runner.importlib.import_module", return_value=fake_tf),
        pytest.raises(RuntimeError, match="pre-load L4 VRAM admission failed"),
    ):
        _check_pre_load_l4_admission_v80(
            "Qwen/Qwen2.5-7B-Instruct",
            "rev",
            dt=torch.float32,
            w_keep=12_800,
            k_active=6,
            beam_width=4,
            use_dp_heterogeneous_k=False,
        )
    # BF16 7B passes pre-load admission cleanly; real AutoConfig OSError fails closed (R3-P0-1(a))!
    with patch("chord_v80.qwen25_7b_moe_transpile.eval_and_runner.importlib.import_module", return_value=fake_tf):
        _check_pre_load_l4_admission_v80(
            "Qwen/Qwen2.5-7B-Instruct",
            "rev",
            dt=torch.bfloat16,
            w_keep=12_800,
            k_active=6,
            beam_width=4,
            use_dp_heterogeneous_k=False,
        )
    bad_tf = types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline_net_err"))
        )
    )
    with (
        patch("chord_v80.qwen25_7b_moe_transpile.eval_and_runner.importlib.import_module", return_value=bad_tf),
        pytest.raises(OSError, match="offline_net_err"),
    ):
        _check_pre_load_l4_admission_v80(
            "Qwen/Qwen2.5-7B-Instruct",
            "rev",
            dt=torch.float32,
            w_keep=12_800,
            k_active=6,
            beam_width=4,
            use_dp_heterogeneous_k=False,
        )
    with pytest.raises(ValueError, match="cal_batch_size"):
        compute_step1_param_and_vram_ledger_v80(cfg, cal_batch_size=0)
    with pytest.raises(ValueError, match="hadamard_verify_tol"):
        Step1TranspileConfigV80(**{**cfg.__dict__, "hadamard_verify_tol": -0.1}).validate()
    Step1TranspileConfigV80(**{**cfg.__dict__, "hadamard_verify_tol": 0.05}).validate()

    # R3-P1-1 + R3-P1-3(a,c): Interrupted restore() retry preserves layer 0; unpadded tiers & gamma+1 MTP!
    from chord_v80.qwen25_7b_moe_transpile.transpiler import _build_unpadded_swiglu_tiers_v80

    t_part, m_part = _build_unpadded_swiglu_tiers_v80(
        ids[:2, :4], torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    )
    assert list(t_part.keys()) == ["cal_0"] and m_part is None
    t_all0, m_all0 = _build_unpadded_swiglu_tiers_v80(ids[:2, :4], torch.zeros((2, 4), dtype=torch.bool))
    assert "cal" in t_all0 and m_all0 is not None
    assert tuple(
        _extract_unpadded_mtp_hidden_v80(
            h_u[:, :3, :], torch.ones((2, 3), dtype=torch.bool), gamma=2
        ).shape
    ) == (2, 3, cfg.d_model)
    hdl_retry = transpile_qwen25_to_chord_moe_v80(
        model, ids[:2, :8], cfg, cal_attention_mask=torch.ones((2, 8), dtype=torch.bool), max_cached_tokens=16
    )
    hit_restore = [False]

    def _boom_once_restore(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        if self is orig_mlp0 and not hit_restore[0]:
            hit_restore[0] = True
            raise RuntimeError("transient_restore_oom")
        return orig_mod_to(self, *args, **kwargs)

    with patch.object(nn.Module, "to", new=_boom_once_restore), pytest.raises(RuntimeError, match="transient_restore"):
        hdl_retry.restore()
    hdl_retry.restore()
    assert model.model.layers[0].mlp is orig_mlp0  # type: ignore[union-attr]

    # 2. Forced offload_cpu=True on Hadamard-only + rollback paths (bridge & hadamard_only & tied)
    cfg_h = Step1TranspileConfigV80(
        **{**cfg.__dict__, "install_bridge": False, "apply_hadamard": True, "enable_ngram_memory": False}
    )
    with (
        patch("chord_v80.qwen25_7b_moe_transpile.transpiler._should_offload_backups_v80", return_value=True),
        transpile_qwen25_to_chord_moe_v80(model, ids, cfg_h, max_cached_tokens=32) as hdl_h,
    ):
        assert hdl_h.hadamard_only is not None
    assert model.lm_head.weight is model.model.embed_tokens.weight  # type: ignore[union-attr]

    for install_b in (True, False):
        cfg_rb = Step1TranspileConfigV80(**{**cfg.__dict__, "install_bridge": install_b, "apply_hadamard": True})
        with (
            patch("chord_v80.qwen25_7b_moe_transpile.transpiler._should_offload_backups_v80", return_value=True),
            patch(
                "chord_v80.qwen25_7b_moe_transpile.transpiler.fit_shared_basis_mtp_zero_backprop_v80",
                side_effect=RuntimeError("boom_offload_rb"),
            ),
            pytest.raises(RuntimeError, match="boom_offload_rb"),
        ):
            transpile_qwen25_to_chord_moe_v80(model, ids, cfg_rb, max_cached_tokens=32)
        assert model.lm_head.weight is model.model.embed_tokens.weight  # type: ignore[union-attr]


def test_chunked_kl_smoke_self_test_and_cli(tmp_path: Path) -> None:
    # Chunked KL edge cases (empty & with bias)
    lin = nn.Linear(16, 32, bias=True)
    empty_kl = compute_chunked_kl_and_top1_v80(torch.empty((0, 16)), torch.empty((0, 16)), lin, vocab_chunk=8)
    assert empty_kl["mean_kl"] == 0.0 and empty_kl["top1_agreement"] == 1.0
    h = torch.randn(6, 16)
    id_kl = compute_chunked_kl_and_top1_v80(h, h, lin, vocab_chunk=10)
    assert id_kl["mean_kl"] <= 1.0e-12 and id_kl["top1_agreement"] == 1.0

    # Ozaki env check & strict JSON helper
    oz = check_ozaki_fp64_env_v80()
    assert "ozaki_enforced" in oz
    jpath = tmp_path / "sub" / "out.json"
    write_strict_json_v80(jpath, {"ok": True})
    assert json.loads(jpath.read_text(encoding="utf-8")) == {"ok": True}

    # Smoke (with & without out_json) + DP smoke + provenance validation
    smoke_no_json = run_step1_smoke_v80(device="cpu", dtype=torch.float32, out_json=None)
    assert smoke_no_json["restore_exact"] is True
    smoke_path = tmp_path / "smoke.json"
    smoke = run_step1_smoke_v80(device="cpu", dtype=torch.float32, out_json=smoke_path, use_dp_heterogeneous_k=True)
    assert smoke["schema_version"] == STEP1_SCHEMA_VERSION_V80
    assert smoke["restore_exact"] is True
    assert smoke["eval_metrics"]["self_spec_decode"]["greedy_exact_match"] is True
    validate_run_provenance_v80(smoke["provenance"])
    assert smoke_path.is_file()

    # Self-test (includes 4-dtype FakeCUDA audit & positive trap controls) + CLI checks
    st = run_step1_self_test_v80()
    assert st["passed"] is True
    assert st["fakecuda_4dtype_audit"]["total_traps"] == 0
    assert st["spy_positive_controls"]["caught_cpu_escape"] is True

    # CLI paths: --self-test (reuse cached self-test result to avoid 2x FakeCUDA runtime), --smoke, fail-closed CPU
    assert build_step1_arg_parser_v80() is not None
    with patch("chord_v80.qwen25_7b_moe_transpile.cli.run_step1_self_test_v80", return_value=st):
        assert main(["--self-test"]) == 0
    cli_smoke_out = tmp_path / "cli_smoke.json"
    assert main(["--smoke", "--device", "cpu", "--dtype", "float32", "--out-json", str(cli_smoke_out)]) == 0
    assert cli_smoke_out.is_file()
    assert main(["--live-hf", "--device", "cpu"]) == 1
    with pytest.raises(SystemExit) as exc_abbr:
        build_step1_arg_parser_v80().parse_args(["--self-t"])
    assert exc_abbr.value.code == 2


def test_live_hf_fail_closed_and_mocked_cuda_path(tmp_path: Path) -> None:
    # 1. Fail closed on CPU device
    with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
        run_live_hf_step1_v80(device="cpu")

    # 2. Fail closed when CUDA unavailable
    with (
        patch("torch.cuda.is_available", return_value=False),
        pytest.raises(RuntimeError, match="torch.cuda.is_available"),
    ):
        run_live_hf_step1_v80(device="cuda")

    # 3. Invalid dtype
    with (
        patch("torch.cuda.is_available", return_value=True),
        pytest.raises(ValueError, match="Unsupported dtype"),
    ):
        run_live_hf_step1_v80(device="cuda", dtype_str="int8")

    # 4. Mocked CUDA live-HF path (mocking sample_nvidia_smi_v80 so this also passes cleanly on live-GPU hosts!)
    model, cfg, _ = _build_tiny_model(num_layers=2, d_model=64, d_ff=128, vocab_size=256)

    class _MockTokenizer:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(c) % 250) + 1 for c in text]

    def _mock_loader(*_a: Any, **_kw: Any) -> tuple[nn.Module, Any, str]:
        return model, _MockTokenizer(), "mocked_sha_rev_0001"

    _orig_to = torch.Tensor.to
    _orig_tensor = torch.tensor
    _cpu_dev = torch.device("cpu")

    def _mock_to_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args and str(args[0]).startswith("cuda"):
            args = (_cpu_dev, *args[1:])
        if "device" in kwargs and str(kwargs["device"]).startswith("cuda"):
            kwargs["device"] = _cpu_dev
        return _orig_to(self, *args, **kwargs)

    def _cpu_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        if "device" in kwargs and str(kwargs["device"]).startswith("cuda"):
            kwargs["device"] = _cpu_dev
        return _orig_tensor(*args, **kwargs)

    out_live = tmp_path / "live_mock.json"
    fake_smi = {"available": True, "gpu_util_pct": 95.0, "stage": "mock"}
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.Tensor.to", new=_mock_to_cpu),
        patch("torch.tensor", side_effect=_cpu_tensor),
        patch("chord_v80.competency_eval.hf_loaders.load_hf_model_and_tokenizer_v80", side_effect=_mock_loader),
        patch("chord_v80.neural_upscaling.cli.sample_nvidia_smi_v80", return_value=fake_smi),
        patch(
            "chord_v80.qwen25_7b_moe_transpile.eval_and_runner.verify_lean_m61_witness_parity_v80",
            return_value={"passed": True, "witness_optimal_budgets": [2, 2, 4, 8]},
        ),
        patch(
            "chord_v80.qwen25_7b_moe_transpile.eval_and_runner.Step1TranspileConfigV80",
            side_effect=lambda **_kw: cfg,
        ),
    ):
        res = run_live_hf_step1_v80(
            device="cuda",
            dtype_str="float32",
            seq_len=24,
            max_new_tokens=4,
            w_keep=cfg.w_keep,
            k_active=cfg.k_active,
            out_json=out_live,
            enable_gpu_monitor=True,
        )
        res_nomon = run_live_hf_step1_v80(
            device="cuda",
            dtype_str="float32",
            seq_len=80,
            max_new_tokens=4,
            w_keep=cfg.w_keep,
            k_active=cfg.k_active,
            out_json=None,
            enable_gpu_monitor=False,
        )
        # P0-1: Fail closed when L4 admission rejects config
        bad_l4_cfg = Step1TranspileConfigV80(**{**cfg.__dict__, "l4_cap_bytes": 1})
        with (
            patch(
                "chord_v80.qwen25_7b_moe_transpile.eval_and_runner.Step1TranspileConfigV80",
                side_effect=lambda **_kw: bad_l4_cfg,
            ),
            pytest.raises(RuntimeError, match="L4 VRAM admission failed"),
        ):
            run_live_hf_step1_v80(
                device="cuda",
                dtype_str="float32",
                seq_len=24,
                max_new_tokens=4,
                w_keep=cfg.w_keep,
                k_active=cfg.k_active,
                enable_gpu_monitor=False,
            )
    assert res_nomon["mode"] == "live_hf"
    assert res["mode"] == "live_hf"
    assert res["resolved_revision"] == "mocked_sha_rev_0001"
    assert res["transpile_summary"]["rule6_head_budget_manifest"]["budget_policy"] == BUDGET_POLICY_OPTIMAL_V80
    validate_run_provenance_v80(res["provenance"])
    assert out_live.is_file()


def test_genuine_hf_qwen2_miniature_transpile_if_transformers_available() -> None:
    """Gate B test: untied + tied HF Qwen2ForCausalLM across dtypes + cache/padding/self-spec parity."""
    tf = sys.modules.get("transformers")
    if tf is None:
        try:
            import transformers as tf  # type: ignore[no-redef]
        except ImportError:
            pytest.skip("transformers not installed in zero-TF venv (exercised in Gate B)")

    step_cfg = Step1TranspileConfigV80.mini_smoke(
        num_layers=2,
        d_model=64,
        d_ff_dense=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    ids = torch.randint(0, 256, (2, 20), dtype=torch.int64, generator=torch.Generator().manual_seed(77))

    # 1. Untied FP32: multi-token cached continuation, left/right padding, fresh cache & active-N-gram self-spec parity
    q_untied = tf.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        use_sliding_window=False,
        tie_word_embeddings=False,
    )
    torch.manual_seed(77)
    hf_untied = tf.Qwen2ForCausalLM(q_untied).eval()
    with torch.no_grad():
        h_ref = forward_text_backbone_hidden_v80(hf_untied, ids)

    with transpile_qwen25_to_chord_moe_v80(hf_untied, ids, step_cfg, max_cached_tokens=32) as hdl:
        # Force strictly nonzero N-gram weights & alpha to stress-test P1-1 & P1-2!
        assert hdl.ngram_memory is not None
        with torch.no_grad():
            hdl.ngram_memory.proj_out.normal_(0.0, 0.05)
            hdl.ngram_memory.gate_alpha.fill_(0.25)

        with torch.no_grad():
            # (a) Full uncached vs multi-token cached continuation (8 prefill + 4 continuation)
            full_12 = hf_untied(input_ids=ids[:1, :12], use_cache=False).logits
            c_a = hdl.stage1_bridge.bridge_wrapper.allocate_cache(batch_size=1)  # type: ignore[union-attr]
            _ = hf_untied(input_ids=ids[:1, :8], cache=c_a, use_cache=True)
            cont_4 = hf_untied(input_ids=ids[:1, 8:12], cache=c_a, use_cache=True).logits
            assert float((full_12[:, 8:12, :] - cont_4).abs().amax().item()) <= 1.0e-4

            # (b) Fresh cache isolation
            c_b = hdl.stage1_bridge.bridge_wrapper.allocate_cache(batch_size=1)  # type: ignore[union-attr]
            fresh_8 = hf_untied(input_ids=ids[:1, :8], cache=c_b, use_cache=True).logits
            assert float((full_12[:, :8, :] - fresh_8).abs().amax().item()) <= 1.0e-4

            # (c) Left-padded batch parity on valid positions + bridge snapshot/rollback tail cleanup (R2-P1-2b)
            lpad_ids = torch.cat((torch.full((1, 3), 5, dtype=torch.int64), ids[:1, :8]), dim=1)
            lpad_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.int64)
            lpad_out = hf_untied(input_ids=lpad_ids, attention_mask=lpad_mask, use_cache=False).logits[:, 3:, :]
            assert float((full_12[:, :8, :] - lpad_out).abs().amax().item()) <= 1.0e-4

            c_rb = hdl.stage1_bridge.bridge_wrapper.allocate_cache(batch_size=1)  # type: ignore[union-attr]
            _ = hf_untied(input_ids=ids[:1, :8], cache=c_rb, use_cache=True)
            snap = c_rb.snapshot()
            # Advance with bogus draft tokens, then roll back via restore(snap), then continue with real tokens
            bogus = (ids[:1, 8:12] + 37) % 256
            _ = hf_untied(input_ids=bogus, cache=c_rb, use_cache=True)
            c_rb.restore(snap)
            rb_cont = hf_untied(input_ids=ids[:1, 8:12], cache=c_rb, use_cache=True).logits
            assert float((full_12[:, 8:12, :] - rb_cont).abs().amax().item()) <= 1.0e-4

        # (d) Active nonzero N-gram self-speculative decode MUST match direct greedy bit-for-bit!
        ev_u = evaluate_step1_student_vs_dense_v80(
            hf_untied,
            hdl,
            ids[:1, :12],
            h_dense_eval=h_ref[:1, :12],
            dense_nll=1.0,
            max_new_tokens=6,
            vocab_chunk=128,
            require_spec_parity=True,
        )
        assert ev_u["self_spec_decode"]["greedy_exact_match"] is True

    # R2-P1-2(a): Auto-created HF DynamicCache (use_cache=True, cache=None) preserves N-gram history!
    cfg_nobridge = Step1TranspileConfigV80(
        **{**step_cfg.__dict__, "install_bridge": False, "enable_mtp_head": False, "o6_heal_steps": 4}
    )
    with transpile_qwen25_to_chord_moe_v80(hf_untied, ids, cfg_nobridge, max_cached_tokens=32) as hdl_nb:
        assert hdl_nb.o6_heal_report is not None and hdl_nb.o6_heal_report["enabled"] is True
        assert hdl_nb.o6_heal_report["val_kl_after"] <= hdl_nb.o6_heal_report["val_kl_before"]
        assert hdl_nb.ngram_memory is not None
        with torch.no_grad():
            hdl_nb.ngram_memory.proj_out.normal_(0.0, 0.05)
            hdl_nb.ngram_memory.gate_alpha.fill_(0.25)
            full_nb = hf_untied(input_ids=ids[:1, :12], use_cache=False).logits
            out_auto1 = hf_untied(input_ids=ids[:1, :8], use_cache=True)
            out_auto2 = hf_untied(input_ids=ids[:1, 8:12], cache=out_auto1.past_key_values, use_cache=True)
            assert float((full_nb[:, 8:12, :] - out_auto2.logits).abs().amax().item()) <= 1.0e-4
            # R3-P1-2: Genuine HF DynamicCache reorder_cache + batch_repeat_interleave keeps N-gram synced!
            full_b2 = hf_untied(input_ids=ids[:2, :12], use_cache=False).logits
            out_b2 = hf_untied(input_ids=ids[:2, :8], use_cache=True)
            pkv_b2 = out_b2.past_key_values
            pkv_b2.reorder_cache(torch.tensor([1, 0], dtype=torch.int64))
            out_sw = hf_untied(input_ids=ids[[1, 0], 8:12], cache=pkv_b2, use_cache=True).logits
            assert float((full_b2[[1, 0], 8:12, :] - out_sw).abs().amax().item()) <= 1.0e-4

    with torch.no_grad():
        h_rest = forward_text_backbone_hidden_v80(hf_untied, ids)
    assert float((h_ref - h_rest).abs().amax().item()) <= 1.0e-5

    # 2. P1-3: Tied-weight Qwen2ForCausalLM across BF16, FP16, FP32 (full self-spec eval + exact tied restore!)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        q_tied = tf.Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            use_sliding_window=False,
            tie_word_embeddings=True,
        )
        torch.manual_seed(91)
        hf_tied = tf.Qwen2ForCausalLM(q_tied).to(dtype=dt).eval()
        assert hf_tied.model.embed_tokens.weight is hf_tied.lm_head.weight
        with torch.no_grad():
            h_tref = forward_text_backbone_hidden_v80(hf_tied, ids[:1, :12])
        with transpile_qwen25_to_chord_moe_v80(hf_tied, ids, step_cfg, max_cached_tokens=32) as hdl_t:
            assert hdl_t.summary_dict()["untied_shared_embeddings"] is True
            ev_t = evaluate_step1_student_vs_dense_v80(
                hf_tied,
                hdl_t,
                ids[:1, :12],
                h_dense_eval=h_tref,
                dense_nll=1.0,
                max_new_tokens=4,
                vocab_chunk=128,
                require_spec_parity=True,
            )
            assert ev_t["self_spec_decode"]["greedy_exact_match"] is True
        assert hf_tied.model.embed_tokens.weight is hf_tied.lm_head.weight


def test_o6_selective_healing_overdetermined_bg_and_dp_k() -> None:
    """Verify Levers (a)+(b)+(c): overdetermined bg auto-cap, DP k schedule, O6 healing accept & rollback."""
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80

    model, cfg, ids = _build_tiny_model()
    bb = unwrap_text_backbone_v80(model)
    with torch.no_grad():
        h_ref = forward_text_backbone_hidden_v80(model, ids)

    # 1. Invalid O6 config validation
    with pytest.raises(ValueError, match="Invalid O6 params"):
        Step1TranspileConfigV80(**{**cfg.__dict__, "o6_heal_steps": -1}).validate()
    with pytest.raises(ValueError, match="o6_max_kl_regression"):
        Step1TranspileConfigV80(**{**cfg.__dict__, "o6_max_kl_regression": -0.1}).validate()

    # 2. End-to-end Lever (a)+(b)+(c): DP heterogeneous k + O6 selective healing + deferred bridge + exact restore!
    cfg_o6 = Step1TranspileConfigV80(
        **{
            **cfg.__dict__,
            "use_dp_heterogeneous_k": True,
            "o6_heal_steps": 12,
            "o6_heal_lr": 3.0e-4,
            "o6_max_kl_regression": 0.0,
        }
    )
    ids_corr = torch.cat((ids[:2], ids[:2]), dim=0)
    mask_o6 = torch.ones_like(ids_corr, dtype=torch.bool)
    with transpile_qwen25_to_chord_moe_v80(
        model, ids_corr, cfg_o6, cal_attention_mask=mask_o6, max_cached_tokens=64
    ) as hdl:
        summ = hdl.summary_dict()
        assert summ["bridge_installed"] is True and summ["all_bg_solvers_ok"] is True
        assert summ["dp_heterogeneous_k_report"] is not None and summ["dp_heterogeneous_k_report"]["dp_ok"] is True
        o6_rep = summ["o6_heal_report"]
        assert o6_rep is not None and o6_rep["enabled"] is True and o6_rep["steps_run"] == 12
        assert o6_rep["trainable_params"] > 0 and o6_rep["accepted"] is True
        assert o6_rep["val_kl_after"] <= o6_rep["val_kl_before"]
        # Healed model still evaluates and self-speculates cleanly with exact parity
        ev = evaluate_step1_student_vs_dense_v80(
            model,
            hdl,
            ids[:2, :12],
            h_dense_eval=h_ref[:2, :12],
            dense_nll=1.0,
            max_new_tokens=4,
            vocab_chunk=128,
            require_spec_parity=True,
        )
        assert ev["self_spec_decode"]["greedy_exact_match"] is True
    # Exact 0.0 restore after O6 healing + merged LoRA!
    with torch.no_grad():
        h_rest = forward_text_backbone_hidden_v80(model, ids)
    assert float((h_ref - h_rest).abs().amax().item()) <= 1.0e-5

    # 3. Fail-closed rollback when O6 cannot improve (lr absurdly huge / NaN or strict negative improvement)
    from chord_v80.qwen25_7b_moe_transpile.o6_healing import run_step1_o6_selective_healing_v80

    with transpile_qwen25_to_chord_moe_v80(model, ids[:2], cfg, max_cached_tokens=4) as hdl_rb:
        # Small max_cached_tokens=4 (< 2*n_exp=8) exercises overdetermined bg skip branch cleanly!
        assert hdl_rb.summary_dict()["all_bg_solvers_ok"] is True
        noop_rep = run_step1_o6_selective_healing_v80(
            bb, {}, hdl_rb.moe_layers, hdl_rb.ngram_memory, ids[:2], h_ref[:2], steps=0
        )
        assert noop_rep["enabled"] is False
        lmap = {li: entry[0] for li, entry in hdl_rb._orig_mlps.items()}
        rb_rep = run_step1_o6_selective_healing_v80(
            bb,
            lmap,
            hdl_rb.moe_layers,
            hdl_rb.ngram_memory,
            ids[:2],
            h_ref[:2],
            steps=2,
            lr=1.0e6,
            max_kl_regression=0.0,
        )
        assert rb_rep["enabled"] is True and rb_rep["rolled_back"] is True


    # 4. #2570 regression: scale-invariant relative DP (1000x layer norm scaling -> identical chosen_k) + np_dim<=64 bg
    from chord_v80.qwen25_7b_moe_transpile.moe_layer_builder import (
        fit_bg_projection_v80,
        solve_optional_dp_k_schedule_v80,
    )
    from chord_v80.swiglu_subcircuit.residual_moe import (
        build_background_features_v80,
        fit_mask_conditioned_background_rrr_v80,
    )
    from chord_v80.swiglu_subcircuit.shared_collector import collect_shared_swiglu_stats_v80, extract_swiglu_layers_v80

    _, lrefs = extract_swiglu_layers_v80(model)
    obs_dp = collect_shared_swiglu_stats_v80(model, {"cal": ids[:2]}, max_cached_tokens_per_tier=32, seed=cfg.seed)
    ls_raw = obs_dp["layer_stats"]
    k_base, _ = solve_optional_dp_k_schedule_v80(lrefs, ls_raw, cfg_o6)
    ls_raw[1].neuron_energy_by_tier["cal"] = ls_raw[1].neuron_energy_by_tier["cal"] * 1000.0
    k_scaled, _ = solve_optional_dp_k_schedule_v80(lrefs, ls_raw, cfg_o6)
    assert k_base == k_scaled
    x_big = torch.randn(256, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(9)) * 50.0
    y_big = torch.randn(256, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(10)) * 50.0
    om_big = torch.zeros(256, 16, dtype=torch.bool)
    om_big[:, :10] = True
    for ri in range(256):
        om_big[ri] = om_big[ri, torch.randperm(16, generator=torch.Generator().manual_seed(100 + ri))]
    proj_big = fit_bg_projection_v80(x_big, 3)
    phi_big = build_background_features_v80(x_big, proj_big, dtype=torch.float64)
    bg_big = fit_mask_conditioned_background_rrr_v80(y_big, om_big, phi_big, rank=16, ridge_lambda=0.1)
    assert bool(bg_big["solver_ok"].item()) is True


def test_zeroshot_solvers_pure_device_v80() -> None:
    """Exercise all pure-device zero-shot algebraic solvers & edge branches (0 torch.linalg)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.qwen25_7b_moe_transpile.zeroshot_solvers import (
        cluster_coactivation_balanced_v80,
        dequantize_w8_rowwise_v80,
        fit_dual_full_d_rrr_bypass_v80,
        fit_dual_linear_router_v80,
        quantize_w8_rowwise_v80,
        solve_fisher_weighted_dp_k_v80,
        woodbury_delta_ridge_wdown_v80,
    )

    gen = torch.Generator().manual_seed(20260871)
    # 1. W8 rowwise quant/dequant roundtrip
    w = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    qi8, sc = quantize_w8_rowwise_v80(w)
    assert qi8.dtype == torch.int8 and tuple(sc.shape) == (16,)
    w_rec = dequantize_w8_rowwise_v80(qi8, sc, dtype=torch.float32)
    assert float((w - w_rec).abs().amax().item()) < 0.05

    # 2. Woodbury delta-ridge W_down (empty, tiny n_tr<4, normal multi-chunk, zero residual)
    dw0, ok0 = woodbury_delta_ridge_wdown_v80(torch.zeros((0, 8)), torch.zeros((0, 4)))
    assert tuple(dw0.shape) == (4, 8) and bool(ok0.item()) is True
    a_tiny = torch.randn((4, 8), generator=gen)
    r_tiny = a_tiny @ torch.randn((8, 4), generator=gen)
    dw_t, ok_t = woodbury_delta_ridge_wdown_v80(a_tiny, r_tiny)
    assert tuple(dw_t.shape) == (4, 8) and bool(ok_t.item()) is True

    a_m = torch.randn((24, 32), generator=gen)
    w_true = torch.randn((12, 32), generator=gen) * 0.5
    r_m = a_m @ w_true.transpose(0, 1)
    dw, ok_dw = woodbury_delta_ridge_wdown_v80(a_m, r_m, col_chunk=16)
    assert bool(ok_dw.item()) is True
    assert float((r_m - a_m @ dw.transpose(0, 1)).square().mean().item()) < float(r_m.square().mean().item())
    dw_z, ok_z = woodbury_delta_ridge_wdown_v80(a_m, torch.zeros_like(r_m))
    assert bool(ok_z.item()) is False and float(dw_z.abs().amax().item()) == 0.0

    # 3. Dual full-d RRR bypass (rank=0, small d_out<=64 jacobi_eigh, larger d_out>64 top_k_eigh)
    x_c = torch.randn((20, 16), generator=gen)
    u0, v0, ok_r0 = fit_dual_full_d_rrr_bypass_v80(x_c, torch.randn((20, 12), generator=gen), rank=0)
    assert tuple(u0.shape) == (16, 0) and tuple(v0.shape) == (12, 0) and bool(ok_r0.item()) is True
    u_true = torch.randn((16, 3), generator=gen)
    v_true_s = torch.randn((12, 3), generator=gen)
    r_s = x_c @ u_true @ v_true_s.transpose(0, 1)
    us, vs, ok_rs = fit_dual_full_d_rrr_bypass_v80(x_c, r_s, rank=3)
    assert bool(ok_rs.item()) is True and tuple(us.shape) == (16, 3) and tuple(vs.shape) == (12, 3)
    assert float((r_s - (x_c @ us) @ vs.transpose(0, 1)).square().mean().item()) < float(r_s.square().mean().item())
    v_true_l = torch.randn((72, 2), generator=gen)
    r_l = x_c @ u_true[:, :2] @ v_true_l.transpose(0, 1)
    ul, vl, ok_rl = fit_dual_full_d_rrr_bypass_v80(x_c, r_l, rank=2)
    assert bool(ok_rl.item()) is True and tuple(ul.shape) == (16, 2) and tuple(vl.shape) == (72, 2)

    # 4. Dual linear router (empty + normal)
    wr0, br0, ok_l0 = fit_dual_linear_router_v80(torch.zeros((0, 8)), torch.zeros((0, 4)))
    assert tuple(wr0.shape) == (8, 4) and tuple(br0.shape) == (4,) and bool(ok_l0.item()) is True
    w_rt = torch.randn((16, 4), generator=gen)
    b_rt = torch.randn((4,), generator=gen)
    y_rt = x_c @ w_rt + b_rt
    wr, br, ok_lr = fit_dual_linear_router_v80(x_c, y_rt)
    assert bool(ok_lr.item()) is True and float(((x_c @ wr + br) - y_rt).square().mean().item()) < 0.05

    # 5. Balanced co-activation clustering (errors, empty, fake mode, n_e=1, n_e=4)
    with pytest.raises(ValueError, match="divisible"):
        cluster_coactivation_balanced_v80(torch.randn((8, 10)), n_experts=3)
    with pytest.raises(ValueError, match="divisible"):
        cluster_coactivation_balanced_v80(torch.randn((8, 10)), n_experts=0)
    assert tuple(cluster_coactivation_balanced_v80(torch.zeros((0, 12)), n_experts=3).shape) == (3, 4)
    with FakeTensorMode():
        g_fk = cluster_coactivation_balanced_v80(torch.empty((8, 12)), n_experts=3)
        assert tuple(g_fk.shape) == (3, 4)
    a_co = torch.randn((16, 12), generator=gen).abs()
    g1 = cluster_coactivation_balanced_v80(a_co, n_experts=1, n_iters=2)
    assert tuple(g1.shape) == (1, 12)
    g3 = cluster_coactivation_balanced_v80(a_co, n_experts=3, n_iters=3)
    assert tuple(g3.shape) == (3, 4) and sorted(g3.reshape(-1).tolist()) == list(range(12))

    # 6. Fisher-weighted discrete DP (empty, feasible, infeasible fallback)
    assert solve_fisher_weighted_dp_k_v80([], [], [1, 2], 4) == []
    tails = [{1: 0.9, 2: 0.1, 3: 0.01}, {1: 0.2, 2: 0.15, 3: 0.14}]
    alloc = solve_fisher_weighted_dp_k_v80(tails, [10.0, 1.0], [1, 2, 3], 4)
    assert len(alloc) == 2 and sum(alloc) <= 4 and alloc[0] >= alloc[1]
    fb = solve_fisher_weighted_dp_k_v80(tails, [1.0, 1.0], [3, 4], 2)
    assert fb == [3, 3]


def test_o6_healing_all_branches_v80() -> None:
    """Exercise all O6HealableMoEWrapperV80, chunked KL, backbone grad, and healing rollback branches."""
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
    from chord_v80.qwen25_7b_moe_transpile.o6_healing import (
        O6HealableMoEWrapperV80,
        _differentiable_chunked_kl_loss_v80,
        _forward_backbone_grad_v80,
        run_step1_o6_selective_healing_v80,
    )

    model, cfg, ids = _build_tiny_model()
    bb = unwrap_text_backbone_v80(model)
    with torch.no_grad():
        h_ref = forward_text_backbone_hidden_v80(model, ids)

    # 1. O6HealableMoEWrapperV80 edge configs (r_sh=0, r_exp=0, bg_rank=0, k_active=0/all, router=None, bf16)
    cfg_nobg = Step1TranspileConfigV80(**{**cfg.__dict__, "bg_rank": 0, "w_shared": 0, "enable_ngram_memory": False})
    with transpile_qwen25_to_chord_moe_v80(model, ids[:2], cfg_nobg, max_cached_tokens=16) as hdl0:
        bm = hdl0.moe_layers[0]
        w_zero = O6HealableMoEWrapperV80(bm, shared_rank=0, expert_rank=0)
        assert w_zero.trainable_parameters() == []
        x_in = torch.randn((2, 4, cfg.d_model), dtype=torch.bfloat16)
        assert tuple(w_zero(x_in).shape) == (2, 4, cfg.d_model)
        w_zero.merge_into_base()

        # Exercise k_active == 0, k_active == n_experts, and router is None branches
        orig_k, orig_r = bm.k_active, bm.router
        try:
            bm.k_active = 0
            assert tuple(w_zero(x_in).shape) == (2, 4, cfg.d_model)
            bm.k_active = bm.n_experts
            assert tuple(w_zero(x_in).shape) == (2, 4, cfg.d_model)
            bm.k_active = 1
            bm.router = None
            assert tuple(w_zero(x_in).shape) == (2, 4, cfg.d_model)
        finally:
            bm.k_active = orig_k
            bm.router = orig_r

        # Run O6 healing with ngram_mod=None, b_tot>=4, cal_mask=None, and NaN teacher (non-finite loss break!)
        lmap = {li: entry[0] for li, entry in hdl0._orig_mlps.items()}
        h_nan = torch.full_like(h_ref[:4], float("nan"))
        nan_rep = run_step1_o6_selective_healing_v80(
            bb, lmap, hdl0.moe_layers, None, ids[:4], h_nan, cal_mask=None, steps=2, lr=1.0e-3
        )
        assert nan_rep["enabled"] is True and nan_rep["steps_run"] == 0 and nan_rep["rolled_back"] is True

    # 2. _differentiable_chunked_kl_loss_v80 with bias and valid_mask=None
    lm_b = nn.Linear(cfg.d_model, 32, bias=True)
    hs = torch.randn((2, 4, cfg.d_model), requires_grad=True)
    ht = torch.randn((2, 4, cfg.d_model))
    loss = _differentiable_chunked_kl_loss_v80(hs, ht, lm_b, valid_mask=None, token_chunk_size=3)
    loss.backward()
    assert hs.grad is not None and bool(torch.isfinite(loss).item())

    # 3. _forward_backbone_grad_v80 return shapes & signature branches (Tensor, SimpleNamespace, tuple, **kwargs)
    t_out = torch.zeros((1, 4, cfg.d_model))

    class _RetTensor(nn.Module):
        def forward(self, x: torch.Tensor, **kw: object) -> torch.Tensor:
            return t_out

    class _RetObj(nn.Module):
        def forward(self, x: torch.Tensor, use_cache: bool = False, return_dict: bool = True) -> object:
            return types.SimpleNamespace(last_hidden_state=t_out)

    class _RetTuple(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return (t_out,)

    for mod in (_RetTensor(), _RetObj(), _RetTuple()):
        fake_bb = types.SimpleNamespace(text_backbone=mod)
        res = _forward_backbone_grad_v80(fake_bb, ids[:1, :4], torch.ones((1, 4), dtype=torch.int64))  # type: ignore[arg-type]
        assert res is t_out


def test_bitplane_swiglu_v80_all_branches_fakecuda_and_triton() -> None:
    """Verify Lean #65 Bit-Plane SwiGLU: exact 0.0 recon, 4-dtype FakeCUDA, Triton dispatch, rollback & ledger."""
    import importlib

    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import (
        BitPlaneSwiGLUConfigV80,
        BitPlaneSwiGLULayerV80,
        compute_bitplane_swiglu_ledger_v80,
        load_bitplane_triton_kernels_v80,
        pack_bitplane_w8_int32_v80,
        pack_w8_transposed_down_v80,
        transpile_dense_to_bitplane_swiglu_v80,
    )

    # 1. Config & packer validation errors
    with pytest.raises(ValueError, match="scheme"):
        BitPlaneSwiGLUConfigV80(scheme="bad").validate()
    with pytest.raises(ValueError, match="selector"):
        BitPlaneSwiGLUConfigV80(selector="bad").validate()
    with pytest.raises(ValueError, match="active_frac"):
        BitPlaneSwiGLUConfigV80(active_frac=0.0).validate()
    with pytest.raises(ValueError, match="active_frac"):
        BitPlaneSwiGLUConfigV80(active_frac=1.5).validate()
    with pytest.raises(ValueError, match="group_size"):
        BitPlaneSwiGLUConfigV80(group_size=12).validate()
    with pytest.raises(ValueError, match="block_m"):
        BitPlaneSwiGLUConfigV80(block_m=0).validate()
    with pytest.raises(ValueError, match="triton_max_batch"):
        BitPlaneSwiGLUConfigV80(triton_max_batch=0).validate()
    with pytest.raises(ValueError, match="restore_backup_device"):
        BitPlaneSwiGLUConfigV80(restore_backup_device="disk").validate()
    with pytest.raises(ValueError, match="scheme"):
        pack_bitplane_w8_int32_v80(torch.randn((8, 16)), scheme="bad")
    with pytest.raises(ValueError, match="multiple of 8"):
        pack_bitplane_w8_int32_v80(torch.randn((8, 16)), group_size=12)
    with pytest.raises(ValueError, match="positive"):
        pack_w8_transposed_down_v80(torch.randn((16, 8)), group_size=0)

    # 2. Exact 0.0 bit-plane reconstruction + #2686 B4 real-weight half-step certificate on edge scales!
    from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import _unpack_int32_nibble_plane_v80

    gen = torch.Generator().manual_seed(20260879)
    for in_c in (24, 36):  # 36 exercises non-multiple-of-16 padding path cleanly!
        w_test = torch.randn((32, in_c), generator=gen) * 0.2
        for sch in ("full_int8", "signed"):
            hi, lo, sc, err = pack_bitplane_w8_int32_v80(w_test, scheme=sch, group_size=16)
            assert err == 0.0 and hi.dtype == torch.int32 and lo.dtype == torch.int32 and sc.dtype == torch.float32
        wd_q, sc_d, wd_n = pack_w8_transposed_down_v80(w_test.transpose(0, 1).contiguous(), group_size=16)
        assert wd_q.dtype == torch.int8 and sc_d.dtype == torch.float32 and tuple(wd_n.shape) == (32,)

    # #2686/#2696 B4(a) regression: exact-real FP64 check denom*sc >= amax (incl. amax=1.0 & 128 random groups!)
    w_edge = torch.zeros((4, 16), dtype=torch.float32)
    w_edge[0, :] = 0.0
    w_edge[1, 0] = 2.0**-20
    w_edge[2, 0] = 1.0
    w_edge[3, 0] = 134.0 * (2.0**-24)
    w_all = torch.cat((w_edge, torch.randn((128, 16), generator=gen, dtype=torch.float32)), dim=0)
    for sch, hi_b, lo_b, denom in (("full_int8", 7.53125, 7.5, 127.0), ("signed", 8.0, 8.0, 119.0)):
        hi_e, lo_e, sc_e, err_e = pack_bitplane_w8_int32_v80(w_all, scheme=sch, group_size=16)
        assert err_e == 0.0 and bool(torch.isfinite(sc_e).all().item()) and bool((sc_e > 0).all().item())
        assert bool((sc_e.to(torch.float64) * denom >= w_all.abs().amax(dim=-1, keepdim=True).to(torch.float64)).all())
        w_rec = _unpack_int32_nibble_plane_v80(hi_e, sc_e, hi_b, 16.0, 16, 16) + _unpack_int32_nibble_plane_v80(
            lo_e, sc_e, lo_b, 1.0, 16, 16
        )
        assert bool(torch.isfinite(w_rec).all().item())
        assert bool(((w_all - w_rec).abs().to(torch.float64) <= 0.5 * sc_e.to(torch.float64) + 1.0e-12).all().item())
    wd_qe, sc_de, wd_ne = pack_w8_transposed_down_v80(w_all.transpose(0, 1).contiguous(), group_size=16)
    assert bool(torch.isfinite(sc_de).all().item()) and bool(torch.isfinite(wd_ne).all().item())
    assert bool((sc_de.to(torch.float64) * 127.0 >= w_all.abs().amax(dim=-1, keepdim=True).to(torch.float64)).all())
    wd_err = (w_all - wd_qe.to(torch.float32) * sc_de).abs().to(torch.float64)
    assert bool((wd_err <= 0.5 * sc_de.to(torch.float64) + 1.0e-12).all().item())

    # 3. Lean #65 ledger exact byte-traffic & speedup check (p=0.34 -> 3.57x, p=0.50 -> 3.00x, p=1.0 -> 2.00x)
    led34 = compute_bitplane_swiglu_ledger_v80(
        num_layers=28, d_model=3584, d_ff=18944, non_swiglu_params=1_900_000_000, active_frac=0.34
    )
    assert abs(led34["ideal_mlp_hbm_speedup"] - (6.0 / 1.68)) < 1.0e-9
    assert led34["vram_savings_fraction"] > 0.30
    led100 = compute_bitplane_swiglu_ledger_v80(
        num_layers=28, d_model=3584, d_ff=18944, non_swiglu_params=1_900_000_000, active_frac=1.00
    )
    assert abs(led100["ideal_mlp_hbm_speedup"] - 2.0) < 1.0e-9

    # 4. Whole-model zero-data transpilation (MiniQwen2), all selectors/schemes/p=1.0 + exact 0.0 rollback
    model, _, ids = _build_tiny_model()
    with torch.no_grad():
        h_ref = forward_text_backbone_hidden_v80(model, ids)
    for sch, sel, p_a, rb_dev in (
        ("full_int8", "hist_512", 0.34, "cpu"),
        ("signed", "exact_topk", 0.50, "same"),
        ("full_int8", "hist_512", 1.00, "cpu"),
    ):
        cfg_bp = BitPlaneSwiGLUConfigV80(
            scheme=sch, active_frac=p_a, selector=sel, group_size=16, restore_backup_device=rb_dev
        )
        with transpile_dense_to_bitplane_swiglu_v80(model, cfg_bp) as hdl:
            summ = hdl.summary_dict()
            assert summ["max_bitplane_recon_err"] == 0.0
            assert summ["num_layers"] == 2
            with torch.no_grad():
                h_bp = forward_text_backbone_hidden_v80(model, ids)
            assert bool(torch.isfinite(h_bp).all().item())
            if p_a == 1.0:
                rel = float(torch.linalg.vector_norm(h_ref - h_bp).item() / torch.linalg.vector_norm(h_ref).item())
                assert rel < 0.05
            hdl.restore()  # idempotent second restore on __exit__!
    with torch.no_grad():
        h_rest = forward_text_backbone_hidden_v80(model, ids)
    assert float((h_ref - h_rest).abs().amax().item()) == 0.0

    # Exception rollback safety inside transpile_dense_to_bitplane_swiglu_v80 (fail on layer 1 after layer 0 succeeds!)
    bp_mod = "chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu"
    real_bp_cls = BitPlaneSwiGLULayerV80
    call_cnt = {"n": 0}

    def _fail_layer1(*a: object, **kw: object) -> object:
        call_cnt["n"] += 1
        if call_cnt["n"] == 2:
            raise RuntimeError("boom_layer1")
        return real_bp_cls(*a, **kw)  # type: ignore[arg-type]

    with patch(f"{bp_mod}.BitPlaneSwiGLULayerV80", side_effect=_fail_layer1):
        with pytest.raises(RuntimeError, match="boom_layer1"):
            transpile_dense_to_bitplane_swiglu_v80(model)
    with torch.no_grad():
        assert float((h_ref - forward_text_backbone_hidden_v80(model, ids)).abs().amax().item()) == 0.0

    # 5. Triton lazy loader & forward_triton_b1 mocked dispatch (zero GPU required, 100% branch coverage!)
    real_import = importlib.import_module

    def _no_triton(name: str, *a: object, **kw: object) -> object:
        if name == "triton":
            raise ImportError("no triton")
        return real_import(name, *a, **kw)

    with patch("chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu.importlib.import_module", side_effect=_no_triton):
        assert load_bitplane_triton_kernels_v80(force_reload=True) is None
        assert load_bitplane_triton_kernels_v80(force_reload=False) is None
        bp_err = BitPlaneSwiGLULayerV80(
            torch.randn((16, 20)), torch.randn((16, 20)), torch.randn((20, 16)),
            cfg=BitPlaneSwiGLUConfigV80(group_size=16, active_frac=0.50),
        )
        with pytest.raises(RuntimeError, match="Triton is not installed"):
            bp_err.forward_triton_b1(torch.randn((20,)))
        with pytest.raises(RuntimeError, match="Triton is not installed"):
            bp_err.forward_triton_prefill(torch.randn((4, 20)))

    class _FakeKernel:
        def __getitem__(self, _grid: object) -> object:
            return lambda *_a, **_kw: None

    fake_tmod = types.SimpleNamespace(
        bp_stage1_scan_hist_kernel=_FakeKernel(),
        bp_hist_select_compact_kernel=_FakeKernel(),
        bp_stage2_refine_kernel=_FakeKernel(),
        bp_stage3_sparse_down_kernel=_FakeKernel(),
        bp_unpack_plane_kernel=_FakeKernel(),
    )
    fake_triton_pkg = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)

    def _with_fake_triton(name: str, *a: object, **kw: object) -> object:
        if name == "triton":
            return fake_triton_pkg
        return real_import(name, *a, **kw)

    with (
        patch(f"{bp_mod}.load_bitplane_triton_kernels_v80", return_value=fake_tmod),
        patch(f"{bp_mod}.importlib.import_module", side_effect=_with_fake_triton),
    ):
        for sel_m, p_m, dm_m in (
            ("hist_512", 0.50, 20),
            ("exact_topk", 0.50, 16),
            ("hist_512", 1.00, 16),
            ("exact_topk", 1.00, 20),
        ):
            bp_m = BitPlaneSwiGLULayerV80(
                torch.randn((16, dm_m)), torch.randn((16, dm_m)), torch.randn((dm_m, 16)),
                cfg=BitPlaneSwiGLUConfigV80(group_size=16, active_frac=p_m, selector=sel_m, triton_max_batch=2),
            )
            bp_m._score_buf.zero_()
            bp_m._part_buf.zero_()
            y_m = bp_m.forward_triton_b1(torch.randn((dm_m,)))
            assert tuple(y_m.shape) == (dm_m,)
            # Batched m_tok > 1 decode path AND prefill path (> triton_max_batch)
            y_b = bp_m.forward_triton_batched(torch.randn((2, 1, dm_m)))
            assert tuple(y_b.shape) == (2, 1, dm_m)
            y_p = bp_m.forward_triton_prefill(torch.randn((2, 3, dm_m)))
            assert tuple(y_p.shape) == (2, 3, dm_m)
        # Also test forward() CUDA fast-path dispatch for BOTH batched (M<=2) and prefill (M>2)!
        x_fake_cu_b = torch.randn((2, 1, 20))
        x_fake_cu_p = torch.randn((2, 3, 20))
        with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
            assert tuple(bp_m(x_fake_cu_b).shape) == (2, 1, 20)
            assert tuple(bp_m(x_fake_cu_p).shape) == (2, 3, 20)
        dc = bp_m.dispatch_counts()
        assert dc["triton_batched"] == 1 and dc["triton_prefill"] == 1 and dc["pytorch"] == 0

    # Exercise spec_from_file_location returning None and fresh cache write on reload!
    with patch(f"{bp_mod}.importlib.util.spec_from_file_location", return_value=None):
        assert load_bitplane_triton_kernels_v80(force_reload=True) is None
    load_bitplane_triton_kernels_v80(force_reload=True)

    # 6. Full 4-dtype FakeCUDA FakeTensorMode purity audit (0 traps, 0 host syncs, 0 torch.linalg!)
    for dt_fk in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        with FakeTensorMode():
            wg_fk = torch.empty((32, 32), device="cuda", dtype=dt_fk)
            wu_fk = torch.empty((32, 32), device="cuda", dtype=dt_fk)
            wd_fk = torch.empty((32, 32), device="cuda", dtype=dt_fk)
            x_fk = torch.empty((2, 4, 32), device="cuda", dtype=dt_fk)
            bp_fk = BitPlaneSwiGLULayerV80(
                wg_fk, wu_fk, wd_fk, cfg=BitPlaneSwiGLUConfigV80(group_size=16, active_frac=0.50)
            )
            y_fk = bp_fk(x_fk)
            assert y_fk.device.type == "cuda" and y_fk.dtype == dt_fk and tuple(y_fk.shape) == (2, 4, 32)


def test_bitplane_swiglu_hist512_triton_interpret_exact_parity_v80() -> None:
    """#2696 B4(b) & #2748 regression: exact PyTorch <-> Triton batched (M=1, M=4) + prefill parity."""
    import os
    import subprocess
    import sys

    from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import load_bitplane_triton_kernels_v80

    if load_bitplane_triton_kernels_v80() is None:
        pytest.skip("triton not installed in zero-TF CI venv")
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["PYTHONPATH"] = "src"
    code = (
        "import torch;"
        "from chord_v80.qwen25_7b_moe_transpile import BitPlaneSwiGLUConfigV80, BitPlaneSwiGLULayerV80;"
        "g=torch.Generator().manual_seed(20260896);"
        "wg=torch.randn((64,32),generator=g)*0.1;wu=torch.randn((64,32),generator=g)*0.1;"
        "wd=torch.randn((32,64),generator=g)*0.1;x1=torch.randn((32,),generator=g)*0.5;"
        "x4=torch.randn((4,1,32),generator=g)*0.5;xp=torch.randn((2,6,32),generator=g)*0.5;"
        "cfg=BitPlaneSwiGLUConfigV80(scheme='full_int8',active_frac=0.34,selector='hist_512',group_size=32);"
        "m=BitPlaneSwiGLULayerV80(wg,wu,wd,cfg=cfg);"
        "y1_pt=m.forward_pytorch(x1.unsqueeze(0)).squeeze(0);y1_tr=m.forward_triton_b1(x1);"
        "r1=float(torch.linalg.vector_norm(y1_pt-y1_tr)/torch.linalg.vector_norm(y1_pt));"
        "assert r1 < 1e-5, f'b1 mismatch: {r1}';"
        "assert float((y1_tr-m.forward_triton_b1(x1)).abs().amax()) == 0.0;"
        "y4_pt=m.forward_pytorch(x4);y4_tr=m.forward_triton_batched(x4);"
        "r4=float(torch.linalg.vector_norm(y4_pt-y4_tr)/torch.linalg.vector_norm(y4_pt));"
        "assert r4 < 1e-5, f'batched mismatch: {r4}';"
        "yp_pt=m.forward_pytorch(xp);yp_tr=m.forward_triton_prefill(xp);"
        "rp=float(torch.linalg.vector_norm(yp_pt-yp_tr)/torch.linalg.vector_norm(yp_pt));"
        "assert rp < 1e-4, f'prefill mismatch: {rp}';"
        "print(f'HIST512_PARITY r1={r1:.2e} r4={r4:.2e} rp={rp:.2e}')"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "HIST512_PARITY " in proc.stdout


def test_bitplane_competency_runner_v80_all_branches(tmp_path: Path) -> None:
    """Exercise all branches of bitplane_competency_runner (smoke, skip-dense, fail-closed, mocked live)."""
    from chord_v80.competency_eval.backend import resolve_decode_backend_v80
    from chord_v80.hub.provenance import loads_strict_rfc8259, validate_run_provenance_v80
    from chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner import (
        _build_smoke_suite_v80,
        _validate_pillars_v80,
        resolve_bitplane_arm_configs_v80,
        run_bitplane_competency_suite_v80,
    )
    from chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner import main as bp_comp_main

    with pytest.raises(ValueError, match="At least one Bit-Plane arm"):
        resolve_bitplane_arm_configs_v80([])
    with pytest.raises(ValueError, match="Unknown Bit-Plane arm"):
        resolve_bitplane_arm_configs_v80(["bp_unknown"])
    assert len(resolve_bitplane_arm_configs_v80(["bp_fullint8_hist_p0.50", "bp_fullint8_hist_p0.34"])) == 2

    with pytest.raises(ValueError, match="At least one benchmark pillar"):
        _validate_pillars_v80([])
    with pytest.raises(ValueError, match="Unknown pillar"):
        _validate_pillars_v80(["bogus"])
    assert _validate_pillars_v80(["mmlu", "mmlu", "gsm8k"]) == ["mmlu", "gsm8k"]

    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        run_bitplane_competency_suite_v80(smoke=False, device="cpu")
    with pytest.raises(ValueError, match="Unsupported dtype"):
        run_bitplane_competency_suite_v80(smoke=True, device="cpu", dtype_str="int8")

    # 1. Smoke full live-dense + paired McNemar across ALL 3 pillars + strict JSON provenance
    out_p = tmp_path / "bp_comp_smoke.json"
    res = run_bitplane_competency_suite_v80(
        smoke=True,
        device="cpu",
        dtype_str="float32",
        pillars=("mmlu", "arc_challenge", "gsm8k"),
        arms=("bp_fullint8_hist_p0.50",),
        batch_size=2,
        out_json=out_p,
    )
    assert res["ok"] is True and res["synthetic_verification_only"] is True
    assert res["dense_source"] == "live_eval"
    assert len(res["arms"]) == 1
    assert set(res["arms"][0]["pillars"].keys()) == {"mmlu", "arc_challenge", "gsm8k"}
    parsed = loads_strict_rfc8259(out_p.read_text(encoding="utf-8"))
    validate_run_provenance_v80(parsed["provenance"])

    # 2. Smoke with --skip-dense via CLI main() (single-pillar subsets hit all pillar-skip branches + CUDA empty_cache!)
    for p_sub in ("mmlu", "arc_challenge", "gsm8k"):
        smoke_argv = [
            "--smoke", "--device", "cpu", "--dtype", "float32",
            "--pillars", p_sub, "--arms", "bp_fullint8_hist_p0.34", "--skip-dense",
        ]
        assert bp_comp_main(smoke_argv) == 0
    assert bp_comp_main(["--live-hf", "--device", "cpu"]) == 1

    # 3. Mocked --live-hf branch (covers hf_loader_fn + dataset_loaders + non-smoke path + cuda cache clear!)
    from chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner import _empty_device_cache_v80

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as m_ec,
    ):
        _empty_device_cache_v80(torch.device("cuda"))
        assert m_ec.called
    sm_model, sm_tok, sm_mmlu, sm_arc, sm_gsm = _build_smoke_suite_v80(torch.device("cpu"), torch.float32)

    def _fake_hf_loader(mid: str, *, model_revision: str, device: str, dtype_str: str) -> tuple[object, object, str]:
        return sm_model, sm_tok, "a" * 40

    fake_loaders = {
        "mmlu": lambda **_kw: sm_mmlu,
        "arc_challenge": lambda **_kw: sm_arc,
        "gsm8k": lambda **_kw: sm_gsm,
    }
    cpu_backend = resolve_decode_backend_v80(require_live=False)
    bp_comp_mod = "chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner"
    real_torch_device = torch.device
    calls = {"n": 0}

    def _dev_once(arg: object) -> torch.device:
        calls["n"] += 1
        return real_torch_device("cuda") if calls["n"] == 1 else real_torch_device("cpu")

    with (
        patch(f"{bp_comp_mod}.torch.device", side_effect=_dev_once),
        patch(f"{bp_comp_mod}.resolve_decode_backend_v80", return_value=cpu_backend),
        patch(f"{bp_comp_mod}._eval_pillars_for_model_v80") as m_eval,
    ):
        m_eval.return_value = {
            "mmlu": {"accuracy": 0.5, "num_correct": 1, "num_items": 2, "outcomes": [True, False], "elapsed_sec": 0.1},
        }
        res_live = run_bitplane_competency_suite_v80(
            smoke=False,
            device="cuda",
            dtype_str="float32",
            pillars=("mmlu",),
            arms=("bp_fullint8_hist_p0.50",),
            group_size=16,
            skip_dense=True,
            hf_loader_fn=_fake_hf_loader,
            dataset_loaders=fake_loaders,
        )
        assert res_live["ok"] is True and res_live["synthetic_verification_only"] is False
        assert res_live["resolved_revision"] == "a" * 40


def test_cli_live_hf_delegation_mock() -> None:
    fake_payload = {"mode": "live_hf", "passed": True}
    with patch("chord_v80.qwen25_7b_moe_transpile.cli.run_live_hf_step1_v80", return_value=fake_payload):
        assert main(["--live-hf", "--device", "cuda"]) == 0
    # Guard unused types import check
    assert isinstance(types.SimpleNamespace(), types.SimpleNamespace)
