# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive Lean-parity, mutation-resistant, FakeCUDA purity, & coverage tests for transpile_recipe."""

from __future__ import annotations

import math
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.hub.citations import extract_static_lean_citations
from chord_v80.hub.specs_schema import load_lean_certified_specs
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.transpile_recipe import (
    MODULE51_TARIFF_KEYS_V80,
    MTP_CHECKPOINT_SCHEMA_V80,
    CycleLedgerV80,
    MiniKVCacheV80,
    MiniQwen2ConfigV80,
    MiniQwen2ForCausalLMV80,
    ModelGeometryV80,
    MTPConfigV80,
    SelfSpecDecodeConfigV80,
    SharedBasisMTPHeadV80,
    TranspileRecipeConfigV80,
    active_fraction_threshold_v80,
    apply_offline_value_hadamard_v80,
    bounded_refresh_v80,
    build_aligned_policy_v80,
    build_mini_qwen2_v80,
    build_sylvester_hadamard_v80,
    cap_extra_opt_v80,
    certify_model_hub_and_ledger_v80,
    compose_hadamard_and_chord_bridge_v80,
    compute_active_fisher_factor_v80,
    crossover_iff_v80,
    default_expected_emitted_fraction_v80,
    default_expected_emitted_v80,
    default_hadamard_verify_tol_v80,
    direct_greedy_generate_v80,
    extract_model_geometry_v80,
    fit_shared_basis_mtp_zero_backprop_v80,
    kl_ridge_curvature_v80,
    kl_ridge_obj_and_grad_v80,
    load_lean_recipe_specs_v80,
    load_mtp_head_v80,
    mtp_param_accounting_ok_v80,
    projected_q_on_support_v80,
    prompt_vocab_slice_v80,
    pure_cholesky_solve_f64,
    resolve_default_mtp_dims_v80,
    run_lean_guided_transpile_v80,
    save_mtp_head_v80,
    select_active_vocab_support_v80,
    self_speculative_generate_v80,
    sliced_exact_metrics_v80,
    solve_mtp_fisher_ridge_v80,
    speculative_verify_probs_v80,
    stream_active_vocab_support_v80,
    tail_factor_v80,
    verify_h128_spike_bound_v80,
    verify_module51_specs_parity_v80,
)
from chord_v80.transpile_recipe.mtp_fisher_trainer import _extract_lm_head_and_hidden_v80
from chord_v80.transpile_recipe.self_spec_decode import _forward_step_v80


def test_stage0_module51_specs_parity_canonical_ledger_and_rational_crossover() -> None:
    specs = load_lean_recipe_specs_v80()
    assert specs.module_count >= 51
    parity = verify_module51_specs_parity_v80(specs)
    assert parity["passed"] is True
    assert parity["checked_invariants"] == 5 * len(MODULE51_TARIFF_KEYS_V80)

    # Tariff cross-row swap attack MUST fail closed (P2 tariff integrity)
    swapped_rows = dict(specs.prompt_subcircuit_mtp["six_tariff_thresholds_and_speeds"])
    swapped_rows["seven_dense"] = dict(swapped_rows["four_phys_dense"])
    swapped_specs = type(specs)(
        specs.schema_version,
        specs.module_count,
        specs.hub_specs,
        specs.dense_attention_bridge,
        specs.bridge_tail_tightening,
        specs.decode_regime_optimization,
        {**specs.prompt_subcircuit_mtp, "six_tariff_thresholds_and_speeds": swapped_rows},
    )
    with pytest.raises(ValueError, match="anchor"):
        verify_module51_specs_parity_v80(swapped_specs)

    # Lean exact capExtraOpt: speed_num == 0 -> None, infeasible -> None, exact positive -> 4
    assert cap_extra_opt_v80(100, 100, 1, 1, 0, 1) is None
    assert cap_extra_opt_v80(100, 100, 1, 1, 2, 1) is None
    assert cap_extra_opt_v80(208, 208, 40951, 10000, 4, 1) == 4

    # Exact rational crossover_iff_v80 boundary counterexamples (P1-2)
    assert crossover_iff_v80(34000, 40951, 4.0951, 3.4)["passes"] is False
    assert crossover_iff_v80(2**53 + 1, 2**53, 1.0, 1.0)["passes"] is True
    big_gate = crossover_iff_v80(100, 100, 1e200, 1e199)
    assert big_gate["passes"] is True and math.isfinite(big_gate["realized_speedup"])
    gate = crossover_iff_v80(208, 208, 4.0951, 4.0)
    assert gate["passes"] is True and gate["realized_speedup"] > 4.0

    # Exact numerical check on active_fraction_threshold_v80 (kills doubling mutant!)
    # Signature: (full_backbone_bytes, baseline_bytes, non_draft_cycle_bytes, expected_emitted, target_speedup, gamma)
    f_max = active_fraction_threshold_v80(1000, 1500, 1200, 4.0951, 3.4, gamma=4)
    expected_f_max = (1500.0 * 4.0951 / 3.4 - 1200.0) / (4.0 * 1000.0)
    assert abs(f_max - expected_f_max) < 1e-12

    ok_mtp, used_b, cap_b = mtp_param_accounting_ok_v80(256, 256, 4, 128)
    assert ok_mtp is True and used_b == 2 * (256 * 256 + 4 * 256 * 128) and cap_b == 2 * (4 * 256 * 256)

    # Canonical 21-field CycleLedgerV80 + exact 4-proposal Lean ValidCycleTrace (P0-1 + kills mutant #1!)
    valid_l = CycleLedgerV80(
        draft_backbone=1,
        draft_mtp=96,
        draft_input=16,
        draft_output=32,
        verify_backbone=1,
        verify_input=20,
        verify_output=12,
        support_traffic=4,
    )
    assert valid_l.valid_cycle_trace(2, 3, 2, 1, 2) is True
    assert valid_l.valid_cycle_trace_gamma(2, 3, 2, 1, 2, gamma=4) is True
    assert valid_l.draft_traffic == 145
    assert valid_l.verify_traffic == 33
    assert valid_l.aux_traffic == 4
    assert valid_l.primary_traffic == 178
    assert valid_l.total_traffic == 182
    d_led = valid_l.to_dict()
    assert len(d_led) == 26 and d_led["total_traffic"] == 182

    # Invalid witness from R1 Astra P0-1 MUST return False!
    invalid_r1 = CycleLedgerV80(
        draft_backbone=0, draft_mtp=24, draft_output=12, verify_backbone=1, verify_input=20, verify_output=12
    )
    assert invalid_r1.valid_cycle_trace(2, 3, 2, 1, 2) is False
    # Each of the 7 individual Lean inequalities must fail when violated by 1
    for field_name, bad_val in (
        ("draft_backbone", 0),
        ("draft_mtp", 95),
        ("draft_input", 15),
        ("draft_output", 31),
        ("verify_backbone", 0),
        ("verify_input", 19),
        ("verify_output", 11),
    ):
        kw = {
            "draft_backbone": 1,
            "draft_mtp": 96,
            "draft_input": 16,
            "draft_output": 32,
            "verify_backbone": 1,
            "verify_input": 20,
            "verify_output": 12,
            field_name: bad_val,
        }
        assert CycleLedgerV80(**kw).valid_cycle_trace(2, 3, 2, 1, 2) is False
    with pytest.raises(ValueError, match="gamma"):
        valid_l.valid_cycle_trace_gamma(2, 3, 2, 1, 2, gamma=0)

    # Verify all @lean_theorem citations across all 11 package modules resolve in declared_theorems
    declared = set(load_lean_certified_specs()["declared_theorems"])
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "chord_v80" / "transpile_recipe"
    cites = []
    for fpath in sorted(pkg_dir.glob("*.py")):
        cites.extend(extract_static_lean_citations(fpath))
    assert len(cites) >= 20
    for c in cites:
        assert c["theorem"] in declared, f"Citation {c['theorem']} not in declared_theorems"


def test_stage0_aligned_policy_geometry_matching_and_guards() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelGeometryV80(1, 32, 3, 2, 8, 64, 64, False)
    with pytest.raises(ValueError, match="expected_emitted"):
        crossover_iff_v80(100, 100, 0.0, 1.0)
    with pytest.raises(ValueError, match="target_speedup"):
        crossover_iff_v80(100, 100, 2.0, -1.0)
    with pytest.raises(ValueError, match="must be > 0"):
        active_fraction_threshold_v80(100, 100, 10, 0.0, 2.0)
    with pytest.raises(ValueError, match="must be >= 0"):
        CycleLedgerV80(draft_backbone=-1)
    with pytest.raises(ValueError, match="gamma"):
        default_expected_emitted_v80(0)
    with pytest.raises(ValueError, match="alpha"):
        default_expected_emitted_v80(4, alpha=1.5)
    assert default_expected_emitted_v80(4, alpha=1.0) == 5.0
    assert abs(default_expected_emitted_v80(4) - 4.0951) < 1e-12
    assert abs(default_expected_emitted_v80(1) - 1.9) < 1e-12
    # Exact rational default_expected_emitted_fraction_v80 at gamma=7 (P0-F: zero float drift!)
    f7 = default_expected_emitted_fraction_v80(7)
    assert f7 == Fraction(56953279, 10000000)
    assert crossover_iff_v80(10000000, 56953279, f7, 1)["passes"] is False
    assert default_expected_emitted_fraction_v80(2, alpha=1) == Fraction(3, 1)
    with pytest.raises(ValueError, match="bool"):
        default_expected_emitted_fraction_v80(2, alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        default_expected_emitted_fraction_v80(2, alpha=float("nan"))
    with pytest.raises(ValueError, match="numeric"):
        default_expected_emitted_fraction_v80(2, alpha="0.9")  # type: ignore[arg-type]
    # Exercise Fraction, int, bool, inf, non-numeric, and float64-overflow paths of crossover_iff_v80
    assert crossover_iff_v80(100, 100, Fraction(40951, 10000), 2)["passes"] is True
    with pytest.raises(ValueError, match="bool"):
        crossover_iff_v80(100, 100, True, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        crossover_iff_v80(100, 100, float("inf"), 1.0)
    with pytest.raises(ValueError, match="numeric"):
        crossover_iff_v80(100, 100, "bad", 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflowed"):
        crossover_iff_v80(100, 100, Fraction(10**400, 1), 1)

    specs = load_lean_recipe_specs_v80()
    # Every canonical HubSpec satisfies Module #47 Aligned under build_aligned_policy_v80 (P1-1)
    from chord_v80.hub.derived_ledger import is_policy_aligned_v80

    for hname, hdict in specs.hub_specs.items():
        pol = build_aligned_policy_v80(hdict, seq_len=4096)
        assert is_policy_aligned_v80(hdict, pol) is True, hname

    # Corrupted specs parity check must fail closed
    bad_psm = {
        **specs.prompt_subcircuit_mtp,
        "six_tariff_thresholds_and_speeds": {
            **specs.prompt_subcircuit_mtp["six_tariff_thresholds_and_speeds"],
            "seven_dense": {
                **specs.prompt_subcircuit_mtp["six_tariff_thresholds_and_speeds"]["seven_dense"],
                "aux_cap_3p4x": 1,
                "speed_512mib_scaled_1e6": 1,
            },
        },
    }
    bad_specs = type(specs)(
        specs.schema_version,
        specs.module_count,
        specs.hub_specs,
        specs.dense_attention_bridge,
        specs.bridge_tail_tightening,
        specs.decode_regime_optimization,
        bad_psm,
    )
    with pytest.raises(ValueError, match="parity check failed"):
        verify_module51_specs_parity_v80(bad_specs)

    model = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=5)
    geom = extract_model_geometry_v80(model)
    assert geom.to_dict()["d_model"] == 32
    cert = certify_model_hub_and_ledger_v80(geom, specs, hub_spec_name="hubQwen2505B", context_len=64, gamma=3)
    assert cert.policy_aligned is True
    assert cert.hub_geometry_match is False
    assert cert.mtp_budget_ok is True
    assert abs(cert.expected_emitted - default_expected_emitted_v80(3)) < 1e-12
    assert cert.to_dict()["hub_spec_name"] == "hubQwen2505B"

    # Strict hub match rejects untied, degenerate, AND non-canonical head geometry (14,14,64), (7,1,128), (448,448,2)!
    for bad_g in (
        geom,
        ModelGeometryV80(24, 896, 14, 2, 64, 151936, 4864, False),
        ModelGeometryV80(24, 896, 1, 1, 896, 151936, 1, True),
        ModelGeometryV80(24, 896, 14, 14, 64, 151936, 4864, True),
        ModelGeometryV80(24, 896, 7, 1, 128, 151936, 4864, True),
        ModelGeometryV80(24, 896, 448, 448, 2, 151936, 4864, True),
    ):
        with pytest.raises(ValueError, match="does not match"):
            certify_model_hub_and_ledger_v80(bad_g, specs, hub_spec_name="hubQwen2505B", strict_hub_match=True)
    q05_geom = ModelGeometryV80(24, 896, 14, 2, 64, 151936, 4864, True)
    q05_cert = certify_model_hub_and_ledger_v80(
        q05_geom, specs, hub_spec_name="hubQwen2505B", gamma=4, strict_hub_match=True
    )
    assert q05_cert.hub_geometry_match is True and q05_cert.policy_aligned is True
    assert certify_model_hub_and_ledger_v80(
        q05_geom, specs, hub_spec_name="hubQwen2505B", gamma=4, expected_emitted=Fraction(40951, 10000)
    ).policy_aligned is True
    with pytest.raises(ValueError, match="bool"):
        certify_model_hub_and_ledger_v80(q05_geom, specs, gamma=4, expected_emitted=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gamma \\+ 1"):
        certify_model_hub_and_ledger_v80(q05_geom, specs, gamma=4, expected_emitted=float("inf"))
    r_def, n_def = resolve_default_mtp_dims_v80(896)
    assert q05_cert.mtp_rank_r == r_def and q05_cert.mtp_feat_n == n_def

    # Impossible expected_emitted > gamma + 1 MUST fail closed (P1-1)
    with pytest.raises(ValueError, match="gamma \\+ 1"):
        certify_model_hub_and_ledger_v80(geom, specs, gamma=1, expected_emitted=4.0951)
    with pytest.raises(ValueError, match="Unknown hub_spec_name"):
        certify_model_hub_and_ledger_v80(geom, specs, hub_spec_name="unknown_arch")
    with pytest.raises(ValueError, match="active_draft_fraction"):
        certify_model_hub_and_ledger_v80(geom, specs, active_draft_fraction=0.0)
    with pytest.raises(ValueError, match="gamma"):
        certify_model_hub_and_ledger_v80(geom, specs, gamma=0)

    # FakeTensorMode geometry extraction under -Werror: untied stays False, tied stays True (P1-7)
    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda:0"):
        m_fk = MiniQwen2ForCausalLMV80(MiniQwen2ConfigV80())
        assert extract_model_geometry_v80(m_fk).tied_embeddings is False
        m_fk.lm_head.weight = m_fk.model.embed_tokens.weight
        assert extract_model_geometry_v80(m_fk).tied_embeddings is True

    _ns = types.SimpleNamespace
    with pytest.raises(ValueError, match="non-empty"):
        extract_model_geometry_v80(_ns())
    with pytest.raises(ValueError, match="self_attn"):
        extract_model_geometry_v80(_ns(layers=[_ns()]))
    with pytest.raises(ValueError, match="q_proj"):
        extract_model_geometry_v80(_ns(layers=[_ns(self_attn=_ns())]))

    q_lin = nn.Linear(16, 16, bias=False)
    k_lin = nn.Linear(16, 8, bias=False)
    v_lin = nn.Linear(16, 8, bias=False)
    o_lin = nn.Linear(16, 16, bias=False)
    mlp_ok = types.SimpleNamespace(
        gate_proj=nn.Linear(16, 48, bias=False),
        up_proj=nn.Linear(16, 48, bias=False),
        down_proj=nn.Linear(48, 16, bias=False),
    )
    emb = nn.Embedding(32, 16)
    attn_h = types.SimpleNamespace(q_proj=q_lin, k_proj=k_lin, v_proj=v_lin, o_proj=o_lin, num_heads=2)
    m_emb = types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=attn_h, mlp=mlp_ok)], embed_tokens=emb)
    assert extract_model_geometry_v80(m_emb).head_dim == 8
    attn_d = types.SimpleNamespace(q_proj=q_lin, k_proj=k_lin, v_proj=v_lin, o_proj=o_lin, head_dim=8)
    m_cfg = types.SimpleNamespace(
        layers=[types.SimpleNamespace(self_attn=attn_d, mlp=mlp_ok)],
        config=types.SimpleNamespace(vocab_size=32, intermediate_size=48),
    )
    assert extract_model_geometry_v80(m_cfg).num_q_heads == 2
    attn_bad = types.SimpleNamespace(q_proj=q_lin, k_proj=k_lin)
    with pytest.raises(ValueError, match="Unable to infer"):
        extract_model_geometry_v80(types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=attn_bad)]))


def test_stage1_hadamard_postcast_certification_and_transactional_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h128_res = verify_h128_spike_bound_v80()
    assert h128_res["passed"] is True
    assert h128_res["orth_err_linf"] < 1e-14
    assert h128_res["flat_err_linf"] < 1e-15
    assert h128_res["spike_peak"] < 4100.0

    with FakeTensorMode(allow_non_fake_inputs=False):
        assert verify_h128_spike_bound_v80(device="cuda:0")["fake_mode"] is True

    for d in (1, 2, 8, 64, 128):
        h = build_sylvester_hadamard_v80(d, dtype=torch.float64)
        assert float((h.T @ h - torch.eye(d, dtype=torch.float64)).abs().amax().item()) < 1e-13
    with pytest.raises(ValueError, match="power of 2"):
        build_sylvester_hadamard_v80(12)

    assert default_hadamard_verify_tol_v80(torch.float64) < default_hadamard_verify_tol_v80(torch.float32)
    assert default_hadamard_verify_tol_v80(torch.float32) < default_hadamard_verify_tol_v80(torch.float16)
    assert default_hadamard_verify_tol_v80(torch.float16) < default_hadamard_verify_tol_v80(torch.bfloat16)

    # Full-column post-cast stored-weight verification AND 0.0 bit-exact snapshot restore across dtypes (P0-5)
    for dt in (torch.float64, torch.float32, torch.bfloat16):
        m_dt = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=19, dtype=dt)
        with torch.no_grad():
            m_dt.model.layers[0].self_attn.v_proj.bias.fill_(0.35)
            orig_v0 = m_dt.model.layers[0].self_attn.v_proj.weight.clone()
            orig_b0 = m_dt.model.layers[0].self_attn.v_proj.bias.clone()
            orig_o0 = m_dt.model.layers[0].self_attn.o_proj.weight.clone()
        with apply_offline_value_hadamard_v80(m_dt) as h_dt:
            assert h_dt.report.fp64_precast_readout_max_err < 1e-13
            if dt == torch.bfloat16:
                # Post-cast BF16 stored error MUST reflect real BF16 quantization, NOT ~1e-17!
                assert h_dt.report.offline_readout_max_err > 1e-6
            assert h_dt.report.offline_readout_max_err <= h_dt.report.verify_tol_used
        # Exact 0.0 bit-exact restoration from original-weight snapshot (even in BF16!)
        assert float((m_dt.model.layers[0].self_attn.v_proj.weight - orig_v0).abs().amax().item()) == 0.0
        assert float((m_dt.model.layers[0].self_attn.v_proj.bias - orig_b0).abs().amax().item()) == 0.0
        assert float((m_dt.model.layers[0].self_attn.o_proj.weight - orig_o0).abs().amax().item()) == 0.0

    # Spike compression & forward equivalence on FP64
    model = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=19, dtype=torch.float64)
    with torch.no_grad():
        model.model.layers[0].self_attn.v_proj.weight[0, :].mul_(25.0)
        w_v_orig = model.model.layers[0].self_attn.v_proj.weight.clone()
        w_o_orig = model.model.layers[0].self_attn.o_proj.weight.clone()
        w_v1_orig = model.model.layers[1].self_attn.v_proj.weight.clone()
    ids = torch.tensor([[2, 4, 6, 8, 10, 12]], dtype=torch.int64)
    with torch.no_grad():
        logits_ref = model(ids).logits.clone()

    with apply_offline_value_hadamard_v80(model, verify_tol=1e-10) as handle:
        assert handle.active is True
        assert handle.report.offline_readout_max_err < 1e-12
        assert handle.report.peak_compression_ratio > 1.5
        with pytest.raises(ValueError, match="already has an active"):
            apply_offline_value_hadamard_v80(model)
        with torch.no_grad():
            logits_rot = model(ids).logits.clone()
        assert float((logits_rot - logits_ref).abs().amax().item()) < 1e-12
    assert handle.active is False
    handle.restore()  # idempotent
    assert float((model.model.layers[0].self_attn.v_proj.weight - w_v_orig).abs().amax().item()) == 0.0

    # NaN weight guard MUST reject before mutating any layer — including o_proj.bias! (P0-A / P0-5)
    m_nan = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=21, dtype=torch.float32)
    with torch.no_grad():
        m_nan.model.layers[1].self_attn.v_proj.weight[0, 0].fill_(float("nan"))
        nan_v0 = m_nan.model.layers[0].self_attn.v_proj.weight.clone()
    with pytest.raises(ValueError, match="Non-finite"):
        apply_offline_value_hadamard_v80(m_nan)
    assert float((m_nan.model.layers[0].self_attn.v_proj.weight - nan_v0).abs().amax().item()) == 0.0

    m_ob = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=22, dtype=torch.float64)
    m_ob.model.layers[0].self_attn.o_proj.bias = nn.Parameter(torch.full((32,), float("nan"), dtype=torch.float64))
    with pytest.raises(ValueError, match="Non-finite"):
        apply_offline_value_hadamard_v80(m_ob)

    # P0-A FP64 non-aliasing witness: v_proj[-1, -1] = 1e8 produces real > 1e-10 FP64 readout error & MUST fail tol!
    m_big64 = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=19, dtype=torch.float64)
    with torch.no_grad():
        m_big64.model.layers[0].self_attn.v_proj.weight[-1, -1].fill_(1e8)
        big64_v0 = m_big64.model.layers[0].self_attn.v_proj.weight.clone()
    with pytest.raises(RuntimeError, match="exceeded verify_tol"):
        apply_offline_value_hadamard_v80(m_big64)
    assert float((m_big64.model.layers[0].self_attn.v_proj.weight - big64_v0).abs().amax().item()) == 0.0

    # P0-D handle-publication failure MUST restore all layers bit-exact!
    class _LockedModel(MiniQwen2ForCausalLMV80):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_chord_hadamard_handle":
                raise RuntimeError("handle publication blocked")
            super().__setattr__(name, value)

    m_lock = _LockedModel(MiniQwen2ConfigV80(), dtype=torch.float64)
    with torch.no_grad():
        lock_v0 = m_lock.model.layers[0].self_attn.v_proj.weight.clone()
    with pytest.raises(RuntimeError, match="handle publication blocked"):
        apply_offline_value_hadamard_v80(m_lock)
    assert float((m_lock.model.layers[0].self_attn.v_proj.weight - lock_v0).abs().amax().item()) == 0.0

    # Transactional rollback on injected mid-layer exception (P0-4!)
    import chord_v80.transpile_recipe.offline_hadamard_and_bridge as had_mod

    orig_verify = had_mod._full_column_readout_err_v80
    call_ctr = {"n": 0}

    def _boom_layer1(*args: Any, **kwargs: Any) -> torch.Tensor:
        call_ctr["n"] += 1
        # Calls 1 & 2 finish layer 0 (pre-cast & post-cast); call 4 runs after layer 1 weights are mutated!
        if call_ctr["n"] == 4:
            raise RuntimeError("injected mid-layer copy failure")
        return orig_verify(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(had_mod, "_full_column_readout_err_v80", _boom_layer1)
        with pytest.raises(RuntimeError, match="injected mid-layer"):
            apply_offline_value_hadamard_v80(model)
    assert getattr(model, "_chord_hadamard_handle", None) is None
    assert float((model.model.layers[0].self_attn.v_proj.weight - w_v_orig).abs().amax().item()) == 0.0
    assert float((model.model.layers[0].self_attn.o_proj.weight - w_o_orig).abs().amax().item()) == 0.0
    assert float((model.model.layers[1].self_attn.v_proj.weight - w_v1_orig).abs().amax().item()) == 0.0

    # Verify rollback on verify_tol failure on FP32 model (bit-exact 0.0!)
    m_f32_tol = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=19, dtype=torch.float32)
    with torch.no_grad():
        f32_v0_orig = m_f32_tol.model.layers[0].self_attn.v_proj.weight.clone()
    with pytest.raises(RuntimeError, match="exceeded verify_tol"):
        apply_offline_value_hadamard_v80(m_f32_tol, verify_tol=1e-30)
    assert float((m_f32_tol.model.layers[0].self_attn.v_proj.weight - f32_v0_orig).abs().amax().item()) == 0.0

    # Transactional rollback on partial bridge installation failure (P0-4!)
    orig_fwd_l0 = model.model.layers[0].self_attn.forward
    orig_inner_fwd = model.model.forward

    def _partial_bridge_fail(m: nn.Module, *, config: Any) -> Any:
        del config
        m.model.layers[0].self_attn.forward = lambda *a, **kw: None  # type: ignore[assignment]
        m.model.forward = lambda *a, **kw: None  # type: ignore[assignment]
        raise RuntimeError("injected partial bridge install failure")

    with monkeypatch.context() as mp:
        mp.setattr(had_mod, "transpile_qwen2_to_chord_bridge_v80", _partial_bridge_fail)
        with pytest.raises(RuntimeError, match="injected partial bridge"):
            compose_hadamard_and_chord_bridge_v80(model, BridgeDecodeConfigV80(arm="A7"), apply_hadamard=True)
    assert model.model.layers[0].self_attn.forward == orig_fwd_l0
    assert model.model.forward == orig_inner_fwd
    assert getattr(model, "_chord_hadamard_handle", None) is None
    assert float((model.model.layers[0].self_attn.v_proj.weight - w_v_orig).abs().amax().item()) == 0.0

    # P0-D: Stage1BridgeHandleV80 constructor failure MUST restore weights & forward bindings bit-exact!
    def _boom_handle(*a: Any, **kw: Any) -> Any:
        del a, kw
        raise RuntimeError("combined handle constructor failed")

    with monkeypatch.context() as mp:
        mp.setattr(had_mod, "Stage1BridgeHandleV80", _boom_handle)
        with pytest.raises(RuntimeError, match="combined handle constructor failed"):
            compose_hadamard_and_chord_bridge_v80(
                model,
                BridgeDecodeConfigV80(
                    arm="A7", max_seq_len=64, sink_len=2, local_window=4, page_size=4, use_cuda_graph=False
                ),
                apply_hadamard=True,
            )
    assert model.model.layers[0].self_attn.forward == orig_fwd_l0
    assert model.model.forward == orig_inner_fwd
    assert getattr(model, "_chord_hadamard_handle", None) is None
    assert float((model.model.layers[0].self_attn.v_proj.weight - w_v_orig).abs().amax().item()) == 0.0

    # Bias-free layer, invalid tol, non-power-of-2, inconsistent head_dim, compose with/without Hadamard
    model_nb = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=23, dtype=torch.float64)
    for lyr in model_nb.model.layers:
        lyr.self_attn.v_proj.bias = None
    with apply_offline_value_hadamard_v80(model_nb) as h_nb:
        assert h_nb.report.applied is True
    with pytest.raises(ValueError, match="verify_tol"):
        apply_offline_value_hadamard_v80(model_nb, verify_tol=0.0)
    m_bad_d = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(hidden_size=24, num_attention_heads=4, num_key_value_heads=2, head_dim=6)
    )
    with pytest.raises(ValueError, match="power-of-2"):
        apply_offline_value_hadamard_v80(m_bad_d)
    model_inc = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=31)
    model_inc.model.layers[1].self_attn.head_dim = 4
    model_inc.model.layers[1].self_attn.num_heads = 8
    model_inc.model.layers[1].self_attn.num_key_value_heads = 4
    with pytest.raises(ValueError, match="Inconsistent head_dim"):
        apply_offline_value_hadamard_v80(model_inc)

    b_cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=2, local_window=4, page_size=4, use_cuda_graph=False
    )
    with compose_hadamard_and_chord_bridge_v80(model, b_cfg, apply_hadamard=True) as s1:
        assert s1.active is True
    assert s1.active is False
    s1.restore()
    with compose_hadamard_and_chord_bridge_v80(model, b_cfg, apply_hadamard=False) as s1_nh:
        assert s1_nh.hadamard_handle is None

    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda:0"):
        m_fk = MiniQwen2ForCausalLMV80(MiniQwen2ConfigV80())
        h_fk = apply_offline_value_hadamard_v80(m_fk)
        assert h_fk.report.applied is True
        h_fk.restore()


def test_stage2_lean_tail_factor_fisher_ridge_damped_decrease_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact Lean tailFactor(eta) = (1 - eta)*b^2 + eta*(1 - b)^2 with b = min(eta, 1/2) (P0-2!)
    etas = torch.tensor([0.0, 0.1, 0.5, 0.8, 0.9, 1.0], dtype=torch.float64)
    tf = tail_factor_v80(etas)
    expected_tf = torch.tensor([0.0, 0.09, 0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    assert torch.allclose(tf, expected_tf, atol=1e-15, rtol=0.0)

    # Astra R1 20-token counterexample: uniform p over 20 tokens, 2 active with x=0, 10 tail with x=1 (D=1)
    p20 = torch.full((20,), 1.0 / 20.0, dtype=torch.float64)
    x20 = torch.zeros((20,), dtype=torch.float64)
    x20[2:12].fill_(1.0)
    full_var = float(((p20 * (x20 - (p20 * x20).sum()) ** 2).sum()).item())
    active_energy = 0.0  # x20[0:2] == 0
    eta_20 = torch.tensor(1.0 - float(p20[:2].sum().item()), dtype=torch.float64)
    assert abs(full_var - 0.25) < 1e-15
    assert full_var - active_energy <= float(tail_factor_v80(eta_20).item()) * (1.0**2) + 1e-15

    # Pure Cholesky solver unit checks (n=0, non-SPD, extreme 1e200/1e-100 scale, & ill-conditioned original residual!)
    sol_e, ok_e = pure_cholesky_solve_f64(
        torch.zeros((0, 0), dtype=torch.float64), torch.zeros((0, 1), dtype=torch.float64)
    )
    assert sol_e.shape == (0, 1) and bool(ok_e.item()) is True
    _, ok_bad = pure_cholesky_solve_f64(
        torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64), torch.ones((2, 1), dtype=torch.float64)
    )
    assert bool(ok_bad.item()) is False
    # P0-B Witness 1: diag(1e200, 1e-100), b=[0, 1e-150] -> exact [0, 1e-50] without underflow!
    sol_ext, ok_ext = pure_cholesky_solve_f64(
        torch.tensor([[1e200, 0.0], [0.0, 1e-100]], dtype=torch.float64),
        torch.tensor([[0.0], [1e-150]], dtype=torch.float64),
    )
    assert bool(ok_ext.item()) is True
    assert abs(float(sol_ext[0, 0].item())) == 0.0 and abs(float(sol_ext[1, 0].item()) - 1e-50) < 1e-62
    # P0-B Witness 2: well-conditioned non-diagonal SPD system passes with exact residual!
    a_ok = torch.tensor([[100.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    b_ok = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    sol_ok, ok_ok = pure_cholesky_solve_f64(a_ok, b_ok)
    assert bool(ok_ok.item()) is True
    assert float(((a_ok @ sol_ok - b_ok).norm() / b_ok.norm()).item()) < 1e-12
    # P0-B Witness 3 (Astra R4): [[1e14, 0.99], [0.99, 1e-14]] has exact rational residual 0.162 despite FP64
    # cancellation -> Higham/Skeel cancellation-aware bound MUST reject (ok=False)!
    _, ok_w2 = pure_cholesky_solve_f64(
        torch.tensor([[1e14, 0.99], [0.99, 1e-14]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    )
    assert bool(ok_w2.item()) is False
    # P0-B Witness 4 (Astra R4 exact-binary): [[2**84, 0.625], [0.625, 2**-84]] -> exact residual 1.07e9 MUST fail!
    _, ok_w2b = pure_cholesky_solve_f64(
        torch.tensor([[2.0**84, 0.625], [0.625, 2.0**-84]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    )
    assert bool(ok_w2b.item()) is False
    # P0-B Witness 5: [[1e25, 0.99], [0.99, 1e-25]], b=[0, 1] -> catastrophic cancellation MUST fail!
    _, ok_w3 = pure_cholesky_solve_f64(
        torch.tensor([[1e25, 0.99], [0.99, 1e-25]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    )
    assert bool(ok_w3.item()) is False
    # P0-B Witness 6 & 7 (Astra R5 subnormal underflow): h=2^-1074 (exact res 0.25) & 1e-320 (exact res 1.24e-4) FAIL!
    a_sub = torch.tensor([[1.0, 0.25], [0.25, 1.0]], dtype=torch.float64)
    _, ok_sub1 = pure_cholesky_solve_f64(a_sub, torch.tensor([[2.0**-1074], [0.0]], dtype=torch.float64))
    assert bool(ok_sub1.item()) is False
    _, ok_sub2 = pure_cholesky_solve_f64(a_sub, torch.tensor([[1e-320], [0.0]], dtype=torch.float64))
    assert bool(ok_sub2.item()) is False
    # Zero RHS still succeeds cleanly with exact zero solution!
    x_z, ok_z = pure_cholesky_solve_f64(a_sub, torch.zeros((2, 1), dtype=torch.float64))
    assert bool(ok_z.item()) is True and float(x_z.abs().max().item()) == 0.0
    # P0-B Mutation Killer (kills BOTH R5 surviving mutants: dropping |b| AND replacing (n+1)*2^-52 with 2^-52)!
    # A=I_2, b=[1,0], rel_tol=1e-15: true cert = 3*2^-52*(1+1) = 1.332e-15 > 1e-15 (False), while BOTH mutants <= 1e-15!
    _, ok_mut = pure_cholesky_solve_f64(
        torch.eye(2, dtype=torch.float64),
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        rel_tol=1e-15,
    )
    assert bool(ok_mut.item()) is False
    # P0-B R7 Multi-RHS per-column certification: mixed normal+subnormal MUST fail; mixed normal+normal MUST pass!
    _, ok_mr_bad = pure_cholesky_solve_f64(
        torch.eye(2, dtype=torch.float64),
        torch.tensor([[1e300, 0.0], [0.0, 2.0**-1074]], dtype=torch.float64),
    )
    assert bool(ok_mr_bad.item()) is False
    x_mr_ok, ok_mr_ok = pure_cholesky_solve_f64(
        torch.eye(2, dtype=torch.float64),
        torch.tensor([[1e300, 0.0], [0.0, 1e-100]], dtype=torch.float64),
    )
    assert bool(ok_mr_ok.item()) is True
    assert float(x_mr_ok[0, 0].item()) == 1e300 and abs(float(x_mr_ok[1, 1].item()) - 1e-100) < 1e-112
    # P0-B R7 FTZ/DAZ guard: fail closed when hardware denormal-flushing disables gradual underflow!
    try:
        torch.set_flush_denormal(True)
        _, ok_ftz_n = pure_cholesky_solve_f64(a_sub, torch.tensor([[2.0**-1022], [0.0]], dtype=torch.float64))
        _, ok_ftz_h = pure_cholesky_solve_f64(a_sub, torch.tensor([[2.0**-1074], [0.0]], dtype=torch.float64))
        assert bool(ok_ftz_n.item()) is False and bool(ok_ftz_h.item()) is False
    finally:
        torch.set_flush_denormal(False)
    # P0-B R8 Mutation Killers:
    # (1) Kills BOTH underflow-order mutants (float(n)*(eta/safe_bs) & max(float(n)*(eta/safe_bs), eta))!
    h_u = 2.0**-1074
    _, ok_uf_ord = pure_cholesky_solve_f64(
        torch.eye(3, dtype=torch.float64),
        torch.tensor([[5196100 * h_u], [0.0], [0.0]], dtype=torch.float64),
        rel_tol=1.000010089881959e-6,
    )
    assert not bool(ok_uf_ord.item())
    # (2) Kills global-residual-norm-with-column-scales mutant!
    _, ok_gn = pure_cholesky_solve_f64(
        torch.eye(2, dtype=torch.float64),
        torch.diag(torch.tensor([1.0, 2300000 * h_u], dtype=torch.float64)),
    )
    assert not bool(ok_gn.item())
    with pytest.raises(ValueError, match="square 2D"):
        pure_cholesky_solve_f64(torch.zeros((2, 3)), torch.zeros((2, 1)))
    with pytest.raises(ValueError, match="rhs must be 2D"):
        pure_cholesky_solve_f64(torch.eye(2), torch.zeros((3, 1)))

    # Astra R1 +1e18 common logit shift numerical stability witness (P1-4)
    z_huge = torch.full((2, 4), 1e18, dtype=torch.float64)
    _, p_huge, eta_huge, _ = select_active_vocab_support_v80(z_huge, active_m=2)
    assert torch.allclose(p_huge, torch.full((2, 2), 0.25, dtype=torch.float64), atol=1e-14, rtol=0.0)
    assert torch.allclose(eta_huge, torch.full((2,), 0.5, dtype=torch.float64), atol=1e-14, rtol=0.0)
    # Streamed top-m matches dense top-m exactly on distinct logits AND under +1e18 common shift
    w_s = torch.randn((12, 4), dtype=torch.float64) * 0.5
    h_s = torch.randn((3, 4), dtype=torch.float64)
    idx_st, p_st, eta_st, tf_st, _ = stream_active_vocab_support_v80(h_s, w_s, None, active_m=5, vocab_chunk_size=4)
    idx_dn, p_dn, eta_dn, tf_dn = select_active_vocab_support_v80(h_s @ w_s.T, active_m=5)
    assert torch.equal(idx_st, idx_dn)
    assert torch.allclose(p_st, p_dn, atol=1e-13, rtol=0.0)
    assert torch.allclose(eta_st, eta_dn, atol=1e-13, rtol=0.0)
    assert torch.allclose(tf_st, tf_dn, atol=1e-13, rtol=0.0)
    b_huge = torch.full((12,), 1e18, dtype=torch.float64)
    _, p_sh, eta_sh, tf_sh, _ = stream_active_vocab_support_v80(h_s, w_s, b_huge, active_m=5, vocab_chunk_size=4)
    _, p_dh, eta_dh, tf_dh = select_active_vocab_support_v80(h_s @ w_s.T + b_huge, active_m=5)
    assert torch.allclose(p_sh, p_dh, atol=1e-13, rtol=0.0)
    assert torch.allclose(eta_sh, eta_dh, atol=1e-13, rtol=0.0)
    assert torch.allclose(tf_sh, tf_dh, atol=1e-13, rtol=0.0)

    # Equal-distribution KL under +1e18 shift MUST be 0.0 with 0.0 gradient!
    p_eq = torch.full((2, 4), 0.25, dtype=torch.float64)
    o_eq, g_eq, _ = kl_ridge_obj_and_grad_v80(
        torch.zeros((2, 2), dtype=torch.float64),
        torch.eye(4, 2, dtype=torch.float64),
        torch.zeros((2, 4), dtype=torch.float64),
        torch.ones((2, 2), dtype=torch.float64),
        p_eq,
        torch.zeros((2, 4, 4), dtype=torch.float64),
        torch.full((2, 4), 1e18, dtype=torch.float64),
        ridge_lambda=0.0,
    )
    assert abs(float(o_eq.item())) < 1e-14 and float(g_eq.abs().amax().item()) < 1e-14

    # Full rectangular 2x3 analytical gradient & Hessian vs PyTorch autograd + activeFisherRank
    gen = torch.Generator(device="cpu")
    gen.manual_seed(77)
    logits = torch.randn((4, 20), generator=gen, dtype=torch.float64)
    w_lm = torch.randn((20, 12), generator=gen, dtype=torch.float64) * 0.3
    idx, p_act, _, _ = select_active_vocab_support_v80(logits, active_m=6)
    w_act = w_lm.index_select(0, idx.reshape(-1)).reshape(4, 6, 12)
    b_fac = compute_active_fisher_factor_v80(p_act, w_act)
    assert float((b_fac[0].T @ torch.sqrt(p_act[0])).abs().amax().item()) < 1e-14

    u_mat = torch.eye(12, 2, dtype=torch.float64)
    b_rect = torch.randn((2, 3), generator=gen, dtype=torch.float64) * 0.1
    h_b = torch.randn((4, 12), generator=gen, dtype=torch.float64)
    x_b = h_b[:, :3]
    b_act = torch.randn((4, 6), generator=gen, dtype=torch.float64) * 0.1
    obj0, grad0, hess0 = kl_ridge_obj_and_grad_v80(b_rect, u_mat, h_b, x_b, p_act, w_act, b_act, ridge_lambda=0.1)
    assert hess0 is not None and hess0.shape == (6, 6)
    assert obj0.grad_fn is None and grad0.grad_fn is None

    def _ag_obj(b_var: torch.Tensor) -> torch.Tensor:
        p_cond = p_act / p_act.sum(dim=1, keepdim=True)
        dh = (x_b @ b_var.T) @ u_mat.T
        zp = torch.einsum("cd,cmd->cm", h_b + dh, w_act) + b_act
        lq = torch.log_softmax(zp, dim=1)
        return (p_cond * (torch.log(p_cond.clamp_min(1e-300)) - lq)).sum(dim=1).mean() + 0.05 * (b_var * b_var).sum()

    b_var = b_rect.clone().requires_grad_(True)
    ag_g = torch.autograd.grad(_ag_obj(b_var), b_var)[0]
    ag_h = torch.autograd.functional.hessian(_ag_obj, b_rect).reshape(6, 6)
    assert float((grad0 - ag_g).abs().amax().item()) < 1e-13
    assert float((hess0 - ag_h).abs().amax().item()) < 1e-13
    assert float(kl_ridge_curvature_v80(grad0, u_mat, x_b, w_act).item()) >= 0.0

    # Exact Lean mtpCompressedFit (m=4 < V=9) & mtpMultiFit (m=V=9) FP64 normal-equation oracle (P0-3!)
    h_seq_r = torch.randn((2, 6, 6), generator=gen, dtype=torch.float64)
    w_r = torch.randn((9, 6), generator=gen, dtype=torch.float64) * 0.4
    for m_act in (4, 9):
        cfg_r = MTPConfigV80(gamma=1, rank_r=3, feat_dim_n=2, active_vocab_m=m_act, ridge_lambda=0.2, damped_steps=0)
        head_r, _ = fit_shared_basis_mtp_zero_backprop_v80(h_seq_r, w_r, None, config=cfg_r)
        # Independently construct Lean activeEnergy normal equations with head_r.basis_u
        h_base = h_seq_r[:, :-1, :].reshape(-1, 6)
        h_tgt = h_seq_r[:, 1:, :].reshape(-1, 6)
        feat = h_base[:, :2]
        idx_o, p_o, _, _ = select_active_vocab_support_v80(h_tgt @ w_r.T, active_m=m_act)
        b_direct, ok_d = solve_mtp_fisher_ridge_v80(
            head_r.basis_u, h_base, h_tgt, feat, idx_o, p_o, w_r, ridge_lambda=0.2
        )
        assert bool(ok_d.item()) is True
        assert float((head_r.projectors_b[0] - b_direct).abs().amax().item()) < 1e-12
        # Verify against explicit numpy-free torch.linalg.solve oracle on raw normal equations
        u64 = head_r.basis_u.to(torch.float64)
        rows_a, rows_y = [], []
        n_rows = int(h_base.shape[0])
        for i in range(n_rows):
            wi = w_r[idx_o[i]]  # [m, d]
            pi = p_o[i]  # [m]
            mi = pi.sum()
            mu_w = (pi[:, None] * wi).sum(dim=0, keepdim=True) / mi
            yi = wi @ (h_tgt[i] - h_base[i])
            mu_y = (pi * yi).sum() / mi
            a_i = torch.einsum("md,dr,n->mrn", torch.sqrt(pi)[:, None] * (wi - mu_w), u64, feat[i]).reshape(m_act, 6)
            rows_a.append(a_i)
            rows_y.append(torch.sqrt(pi) * (yi - mu_y))
        a_all = torch.cat(rows_a, dim=0)
        y_all = torch.cat(rows_y, dim=0)
        h_ora = (a_all.T @ a_all) / float(n_rows) + 0.2 * torch.eye(6, dtype=torch.float64)
        rhs_ora = (a_all.T @ y_all) / float(n_rows)
        b_ora = torch.linalg.solve(h_ora, rhs_ora).reshape(3, 2)
        assert float((head_r.projectors_b[0] - b_ora).abs().amax().item()) < 1e-12

    # Astra R1 stagnation witness: h=[1, -1], W=[5, -5], gamma=1 MUST converge (NOT stagnate at B=0!) (P0-3!)
    h_stag = torch.tensor([[[1.0], [-1.0]]], dtype=torch.float64)
    w_stag = torch.tensor([[5.0], [-5.0]], dtype=torch.float64)
    head_st, rep_st = fit_shared_basis_mtp_zero_backprop_v80(
        h_stag,
        w_stag,
        None,
        config=MTPConfigV80(gamma=1, rank_r=1, feat_dim_n=1, active_vocab_m=2, ridge_lambda=1e-2, damped_steps=20),
    )
    assert rep_st.all_horizons_monotone is True
    assert rep_st.horizon_final_obj[0] < 0.05
    assert rep_st.horizon_grad_norm[0] < 1e-10
    assert abs(float(head_st.projectors_b[0, 0, 0].item())) > 1.0

    # BF16 post-cast stored metrics MUST match independent re-evaluation of stored BF16 weights (P1-4!)
    h_bf = torch.randn((2, 8, 12), generator=gen, dtype=torch.float32)
    head_bf, rep_bf = fit_shared_basis_mtp_zero_backprop_v80(
        h_bf,
        w_lm.to(torch.float32),
        None,
        config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=8, ridge_lambda=5e-2, damped_steps=4),
        output_dtype=torch.bfloat16,
    )
    u_bf64 = head_bf.basis_u.to(torch.float64)
    orth_ind = float((u_bf64.T @ u_bf64 - torch.eye(4, dtype=torch.float64)).abs().amax().item())
    assert abs(rep_bf.stored_basis_orth_err_linf - orth_ind) < 1e-12
    assert rep_bf.stored_basis_orth_err_linf > rep_bf.basis_orth_err_linf
    assert rep_bf.stored_horizon_grad_norm[0] > rep_bf.horizon_grad_norm[0]

    # Zero per-horizon .item() host syncs: count is O(1) (2 pre-loop guards only), invariant across gamma=1 vs gamma=3!
    orig_item = torch.Tensor.item
    counts_by_gamma: dict[int, int] = {}
    for g_val in (1, 3):
        ctr = {"n": 0}

        def _counting_item(self: torch.Tensor, _c: dict[str, int] = ctr) -> Any:
            _c["n"] += 1
            return orig_item(self)

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _counting_item)
            _, _ = fit_shared_basis_mtp_zero_backprop_v80(
                h_bf,
                w_lm.to(torch.float32),
                None,
                config=MTPConfigV80(
                    gamma=g_val, rank_r=4, feat_dim_n=4, active_vocab_m=8, ridge_lambda=5e-2, damped_steps=3
                ),
            )
        counts_by_gamma[g_val] = ctr["n"]
    assert counts_by_gamma[1] == counts_by_gamma[3] <= 2

    # Large-vocab V=151,936 FakeCUDA purity audit: d=2, micro_batch=4 -> W_lm=303,872 < cap=450,000 < [4, V]=607,744!
    # Kills BOTH mutant #3 (disable vocab streaming for V>4096) AND mutant #4 (torch.linalg.vector_norm)!
    from torch.utils._python_dispatch import TorchDispatchMode

    seen_linalg_ops: list[str] = []

    class _NoLinalgSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            del types
            name = str(func)
            if "linalg" in name or "cholesky" in name:
                seen_linalg_ops.append(name)
            return func(*args, **(kwargs or {}))

    def _large_v_kernel(dev: torch.device, dt: torch.dtype) -> None:
        h_lv = torch.randn((2, 6, 2), device=dev, dtype=dt)
        w_lv = torch.randn((151936, 2), device=dev, dtype=dt)
        cfg_lv = MTPConfigV80(
            gamma=1,
            rank_r=2,
            feat_dim_n=2,
            active_vocab_m=16,
            vocab_chunk_size=4096,
            ridge_lambda=0.1,
            damped_steps=1,
            micro_batch_size=4,
            krylov_steps=2,
        )
        with _NoLinalgSpy():
            _ = fit_shared_basis_mtp_zero_backprop_v80(h_lv, w_lv, None, config=cfg_lv, output_dtype=dt)

    lv_purity = run_fakecuda_purity_audit_v80(
        _large_v_kernel,
        mv_elem_cap=450_000,
        forbidden_sq_dims=(151936,),
    )
    assert lv_purity.passed is True, lv_purity.violations
    assert seen_linalg_ops == [], f"Forbidden linalg ops detected: {seen_linalg_ops}"

    # P0-B: Astra disparate-scale Fisher ridge witness (1e7 scale, default ridge=0.01) solves to [-1, 0], NOT [0, 0]!
    h_big_r = torch.tensor([[[1e7, 0.0], [0.0, 0.0]]], dtype=torch.float64)
    w_big_r = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    head_br, rep_br = fit_shared_basis_mtp_zero_backprop_v80(
        h_big_r,
        w_big_r,
        None,
        config=MTPConfigV80(gamma=1, rank_r=1, feat_dim_n=2, active_vocab_m=2, ridge_lambda=0.01, damped_steps=0),
    )
    assert rep_br.horizon_grad_norm[0] <= 0.011
    assert abs(abs(float(head_br.projectors_b[0, 0, 0].item())) - 1.0) < 1e-12
    assert abs(float(head_br.projectors_b[0, 0, 1].item())) < 1e-12

    # P0-B fail-closed: when ridge_ok=False at damped_steps=0, MUST raise RuntimeError (never silently return 0)!
    import chord_v80.transpile_recipe.mtp_fisher_trainer as mtp_mod

    with monkeypatch.context() as mp:
        mp.setattr(
            mtp_mod,
            "solve_mtp_fisher_ridge_v80",
            lambda *a, **kw: (torch.zeros((4, 4), dtype=torch.float64), torch.tensor(False)),
        )
        with pytest.raises(RuntimeError, match="Closed-form Fisher ridge solve failed"):
            fit_shared_basis_mtp_zero_backprop_v80(
                h_bf,
                w_lm.to(torch.float32),
                config=MTPConfigV80(gamma=1, rank_r=4, feat_dim_n=4, active_vocab_m=8, damped_steps=0),
            )

    # P0-C fail-closed: FP16 cast overflow to inf/nan MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="non-finite"):
        fit_shared_basis_mtp_zero_backprop_v80(
            torch.tensor([[[1e-6], [1.0]]], dtype=torch.float64),
            torch.tensor([[1.0], [-1.0]], dtype=torch.float64),
            None,
            config=MTPConfigV80(gamma=1, rank_r=1, feat_dim_n=1, active_vocab_m=2, ridge_lambda=1e-18, damped_steps=0),
            output_dtype=torch.float16,
        )
    # P2 fail-closed: non-floating-point output_dtype (torch.int64) MUST be rejected before fitting!
    with pytest.raises(ValueError, match="floating-point"):
        fit_shared_basis_mtp_zero_backprop_v80(
            h_bf, w_lm.to(torch.float32), config=MTPConfigV80(gamma=1, rank_r=2, feat_dim_n=2), output_dtype=torch.int64
        )

    # Fail-closed on empty batch, NaN inputs, and top_k_eigh_f64 ok=False (P1-4 / P2!)
    with pytest.raises(ValueError, match="batch size B"):
        fit_shared_basis_mtp_zero_backprop_v80(torch.zeros((0, 4, 12)), w_lm)
    h_nan = h_bf.clone()
    h_nan[0, 0, 0].fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        fit_shared_basis_mtp_zero_backprop_v80(h_nan, w_lm.to(torch.float32))
    w_inf = w_lm.clone()
    w_inf[0, 0].fill_(float("inf"))
    with pytest.raises(ValueError, match="Non-finite"):
        fit_shared_basis_mtp_zero_backprop_v80(h_bf, w_inf)

    with monkeypatch.context() as mp:
        mp.setattr(
            mtp_mod,
            "top_k_eigh_f64",
            lambda *a, **kw: (
                torch.zeros((4,), dtype=torch.float64),
                torch.eye(12, 4, dtype=torch.float64),
                torch.tensor(False),
                torch.tensor(0.5, dtype=torch.float64),
                torch.tensor(0.0, dtype=torch.float64),
            ),
        )
        with pytest.raises(RuntimeError, match="top_k_eigh_f64 failed"):
            fit_shared_basis_mtp_zero_backprop_v80(
                h_bf,
                w_lm.to(torch.float32),
                config=MTPConfigV80(gamma=1, rank_r=4, feat_dim_n=4, active_vocab_m=8, damped_steps=1),
            )

    # Full fit + distinct horizons check + save/load strict checkpoint validation (P2!)
    h_seq = torch.randn((2, 10, 12), generator=gen, dtype=torch.float64)
    cfg = MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=10, ridge_lambda=5e-2, damped_steps=8)
    head, rep = fit_shared_basis_mtp_zero_backprop_v80(h_seq, w_lm, None, config=cfg)
    assert rep.zero_backprop_certified is True and rep.all_horizons_monotone is True
    assert max(rep.horizon_grad_norm) < 1e-11
    assert rep.to_dict()["gamma"] == 2
    lm_b = torch.randn((20,), generator=gen, dtype=torch.float64)
    z0 = head.predict_logits(h_seq[0, 0], 0, w_lm, lm_b)
    z1 = head.predict_logits(h_seq[0, 0], 1, w_lm, lm_b)
    assert float((z0 - z1).abs().amax().item()) > 1e-5
    sup = torch.tensor([0, 3, 7], dtype=torch.int64)
    assert torch.allclose(head.predict_logits(h_seq[0, 0], 0, w_lm, lm_b, support_indices=sup), z0.index_select(0, sup))
    assert torch.allclose(
        head.predict_logits(h_seq[0, 0], 0, w_lm, None, support_indices=sup),
        head.predict_logits(h_seq[0, 0], 0, w_lm, None).index_select(0, sup),
    )

    ckpt = tmp_path / "mtp_head.pt"
    meta = save_mtp_head_v80(head, ckpt)
    loaded = load_mtp_head_v80(ckpt, expected_sha256=meta["sha256"])
    assert torch.equal(loaded.basis_u, head.basis_u) and torch.equal(loaded.projectors_b, head.projectors_b)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_mtp_head_v80(ckpt, expected_sha256="0" * 64)

    # Malformed checkpoints MUST fail closed even WITHOUT expected_sha256 (P2!)
    bad_schema = tmp_path / "bad_schema.pt"
    torch.save({"schema_version": "wrong"}, bad_schema)
    with pytest.raises(ValueError, match="Unsupported MTP checkpoint schema"):
        load_mtp_head_v80(bad_schema)
    bad_shape = tmp_path / "bad_shape.pt"
    torch.save(
        {
            "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
            "d_model": 12,
            "rank_r": 4,
            "feat_dim_n": 4,
            "gamma": 2,
            "dtype": "torch.float64",
            "basis_u": torch.ones((1, 1), dtype=torch.float64),
            "projectors_b": torch.ones((2, 4, 4), dtype=torch.float64),
        },
        bad_shape,
    )
    with pytest.raises(ValueError, match="basis_u shape"):
        load_mtp_head_v80(bad_shape)
    bad_nan_ck = tmp_path / "bad_nan.pt"
    u_nan_ck = torch.zeros((12, 4), dtype=torch.float64)
    u_nan_ck[0, 0].fill_(float("nan"))
    torch.save(
        {
            "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
            "d_model": 12,
            "rank_r": 4,
            "feat_dim_n": 4,
            "gamma": 2,
            "dtype": "torch.float64",
            "basis_u": u_nan_ck,
            "projectors_b": torch.zeros((2, 4, 4), dtype=torch.float64),
        },
        bad_nan_ck,
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_mtp_head_v80(bad_nan_ck)
    bad_dt_ck = tmp_path / "bad_dt.pt"
    torch.save(
        {
            "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
            "d_model": 12,
            "rank_r": 4,
            "feat_dim_n": 4,
            "gamma": 2,
            "dtype": "torch.float32",
            "basis_u": torch.zeros((12, 4), dtype=torch.float64),
            "projectors_b": torch.zeros((2, 4, 4), dtype=torch.float64),
        },
        bad_dt_ck,
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_mtp_head_v80(bad_dt_ck)
    grad_ck = tmp_path / "grad_ck.pt"
    torch.save(
        {
            "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
            "d_model": 12,
            "rank_r": 4,
            "feat_dim_n": 4,
            "gamma": 2,
            "dtype": "torch.float64",
            "basis_u": torch.zeros((12, 4), dtype=torch.float64, requires_grad=True),
            "projectors_b": torch.zeros((2, 4, 4), dtype=torch.float64, requires_grad=True),
        },
        grad_ck,
    )
    loaded_g = load_mtp_head_v80(grad_ck)
    assert loaded_g.basis_u.requires_grad is False and loaded_g.basis_u.grad_fn is None
    # P2 checkpoint loader: reject integer dtype & non-dict root with ValueError (not AttributeError!)
    bad_int_ck = tmp_path / "bad_int.pt"
    torch.save(
        {
            "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
            "d_model": 12,
            "rank_r": 4,
            "feat_dim_n": 4,
            "gamma": 2,
            "dtype": "torch.int64",
            "basis_u": torch.zeros((12, 4), dtype=torch.int64),
            "projectors_b": torch.zeros((2, 4, 4), dtype=torch.int64),
        },
        bad_int_ck,
    )
    with pytest.raises(ValueError, match="floating-point"):
        load_mtp_head_v80(bad_int_ck)
    bad_list_ck = tmp_path / "bad_list.pt"
    torch.save([1, 2, 3], bad_list_ck)
    with pytest.raises(ValueError, match="must be a dict"):
        load_mtp_head_v80(bad_list_ck)

    # Config & helper validation guards
    with pytest.raises(ValueError, match="ridge_lambda"):
        MTPConfigV80(ridge_lambda=0.0)
    with pytest.raises(ValueError, match="vocab_chunk_size"):
        MTPConfigV80(vocab_chunk_size=0)
    with pytest.raises(ValueError, match="rank_r"):
        SharedBasisMTPHeadV80(8, 12, 4, 2)
    with pytest.raises(ValueError, match="feat_dim_n"):
        SharedBasisMTPHeadV80(8, 4, 12, 2)
    with pytest.raises(ValueError, match="horizon_idx"):
        head.predict_hidden(h_seq[0, 0], 5)
    with pytest.raises(ValueError, match="2D"):
        select_active_vocab_support_v80(torch.zeros((4,)), 2)
    with pytest.raises(ValueError, match="active_m"):
        select_active_vocab_support_v80(torch.zeros((2, 4)), 0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_active_fisher_factor_v80(torch.zeros((2, 3)), torch.zeros((2, 4, 5)))
    with pytest.raises(ValueError, match="3D"):
        fit_shared_basis_mtp_zero_backprop_v80(torch.zeros((2, 12)), w_lm)
    with pytest.raises(ValueError, match="2D"):
        fit_shared_basis_mtp_zero_backprop_v80(h_seq, torch.zeros((12,)))
    with pytest.raises(ValueError, match="hidden dim"):
        fit_shared_basis_mtp_zero_backprop_v80(h_seq, torch.zeros((20, 8)))
    with pytest.raises(ValueError, match="must be > gamma"):
        fit_shared_basis_mtp_zero_backprop_v80(torch.zeros((1, 2, 12)), w_lm, config=MTPConfigV80(gamma=2))

    class _DirectHiddenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(8, 16, bias=True)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            h = torch.zeros((input_ids.shape[0], input_ids.shape[1], 8))
            return types.SimpleNamespace(logits=self.lm_head(h), hidden_states=(h,) if output_hidden_states else None)

    h_d, w_d, b_d = _extract_lm_head_and_hidden_v80(_DirectHiddenModel(), torch.zeros((1, 4), dtype=torch.int64))
    assert h_d.shape == (1, 4, 8) and w_d.shape == (16, 8) and b_d is not None
    with pytest.raises(ValueError, match="lm_head"):
        _extract_lm_head_and_hidden_v80(nn.Linear(4, 4), torch.zeros((1, 4), dtype=torch.int64))

    class _NoHiddenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(8, 16)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del input_ids, output_hidden_states, use_cache
            return types.SimpleNamespace(logits=torch.zeros((1, 4, 16)), hidden_states=None)

    with pytest.raises(ValueError, match="output_hidden_states"):
        _extract_lm_head_and_hidden_v80(_NoHiddenModel(), torch.zeros((1, 4), dtype=torch.int64))


def test_stage3_exact_law_persistent_cache_eos_batch_and_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bounded refresh & slicedExact
    s0 = torch.tensor([True, False, False], dtype=torch.bool)
    s1 = bounded_refresh_v80(s0, torch.tensor([1], dtype=torch.int64), cap=2, rejected=True)
    assert s1.tolist() == [True, True, False]
    assert bounded_refresh_v80(s1, torch.tensor([2], dtype=torch.int64), cap=2, rejected=True).tolist() == [
        True,
        True,
        False,
    ]
    assert bounded_refresh_v80(s0, torch.tensor([1], dtype=torch.int64), cap=2, rejected=False).tolist() == [
        True,
        False,
        False,
    ]
    assert bounded_refresh_v80(
        s0, torch.empty((0,), dtype=torch.int64), cap=2, rejected=torch.tensor(True)
    ).tolist() == [True, False, False]

    z = torch.tensor([2.5, 0.3, -1.0, 0.7, -0.4], dtype=torch.float64)
    mask = prompt_vocab_slice_v80(torch.tensor([0, 3], dtype=torch.int64), z, cap=3)
    assert int(mask.to(torch.int64).sum().item()) == 3 and bool(mask[0].item()) and bool(mask[3].item())
    m_empty = prompt_vocab_slice_v80(torch.empty((0,), dtype=torch.int64), z, cap=3, init_cap=2)
    assert int(m_empty.to(torch.int64).sum().item()) == 2
    sm = sliced_exact_metrics_v80(z, mask)
    assert abs(float((sm["tv"] - sm["eta"]).item())) < 1e-14
    assert abs(float((sm["overlap"] - (1.0 - sm["eta"])).item())) < 1e-14

    # Tight atol=1e-14, rtol=0.0 on speculative_verify_probs_v80 & interior acc_p (kills mutant #4!)
    p_tgt = torch.tensor([0.55, 0.25, 0.15, 0.05], dtype=torch.float64)
    q_drf = torch.tensor([0.80, 0.10, 0.10, 0.00], dtype=torch.float64)
    emitted_law = torch.zeros_like(p_tgt)
    for tok_i in range(4):
        acc_p, ov, resid = speculative_verify_probs_v80(p_tgt, q_drf, torch.tensor(tok_i, dtype=torch.int64))
        expected_acc = min(1.0, float(p_tgt[tok_i].item()) / float(q_drf[tok_i].item())) if q_drf[tok_i] > 0 else 0.0
        assert abs(float(acc_p.item()) - expected_acc) < 1e-14
        emitted_law = emitted_law + q_drf[tok_i] * (1.0 - acc_p) * resid
        emitted_law[tok_i].fill_(float((emitted_law[tok_i] + q_drf[tok_i] * acc_p).item()))
    assert torch.allclose(emitted_law, p_tgt, atol=1e-14, rtol=0.0)

    # Lean exact residDist == 0 at full overlap (p == q), AND tiny positive residual mass 1e-35 preserved (P2!)
    acc_eq, ov_eq, resid_eq = speculative_verify_probs_v80(p_tgt, p_tgt, torch.tensor(0, dtype=torch.int64))
    assert float(acc_eq.item()) == 1.0 and abs(float(ov_eq.item()) - 1.0) < 1e-14
    assert torch.equal(resid_eq, torch.zeros_like(p_tgt))
    p_tiny = torch.tensor([1.0 - 1e-35, 1e-35], dtype=torch.float64)
    q_tiny = torch.tensor([1.0, 0.0], dtype=torch.float64)
    _, _, resid_tiny = speculative_verify_probs_v80(p_tiny, q_tiny, torch.tensor(0, dtype=torch.int64))
    assert torch.allclose(resid_tiny, torch.tensor([0.0, 1.0], dtype=torch.float64), atol=1e-14, rtol=0.0)

    # Strict u_draw < acc_p: injected u_draw == 0.0 with acc_p == 0.0 MUST reject! (P2!)
    class _ZeroProbModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 3, bias=True)
            with torch.no_grad():
                self.lm_head.weight.fill_(0.0)
                self.lm_head.bias.copy_(torch.tensor([1000.0, 0.0, 0.0]))  # draft proposes token 0 with q[0]=1

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            # Target assigns probability 0 to token 0 (logit -1000) -> acc_p[0] == 0.0!
            h = torch.ones((b_sz, t_len, 4))
            tgt_l = self.lm_head(h) + torch.tensor([-2000.0, 0.0, 0.0]).view(1, 1, 3)
            return types.SimpleNamespace(logits=tgt_l, hidden_states=(h,) if output_hidden_states else None)

    zp_mod = _ZeroProbModel()
    zp_head = SharedBasisMTPHeadV80(4, 2, 2, 1)
    with monkeypatch.context() as mp:
        mp.setattr(
            torch, "rand", lambda shape, **kw: torch.zeros(shape, device=kw.get("device"), dtype=kw.get("dtype"))
        )
        zp_res = self_speculative_generate_v80(
            zp_mod,
            zp_head,
            torch.tensor([[0, 1]], dtype=torch.int64),
            config=SelfSpecDecodeConfigV80(max_new_tokens=2, gamma=1, vocab_cap=3, init_vocab_cap=3, temperature=1.0),
        )
        # If u==0 had wrongly accepted token 0 (p[0]==0), token 0 would have been emitted!
        assert int(zp_res.output_ids[0, -1].item()) != 0
        assert zp_res.total_accepted == 0

    # Kill R2 mutant #1 (perturbing vectorized generation acceptance prob by 1e-8!):
    # Target p = [0.5, 0.5, 0.0], draft q = [1.0, 0.0, 0.0] -> exact acc_p = 0.5!
    class _HalfProbModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 3, bias=True)
            with torch.no_grad():
                self.lm_head.weight.fill_(0.0)
                self.lm_head.bias.copy_(torch.tensor([1000.0, 0.0, 0.0]))

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            h = torch.ones((b_sz, t_len, 4))
            tgt_l = self.lm_head(h) + torch.tensor([-1000.0, 0.0, -1000.0]).view(1, 1, 3)
            return types.SimpleNamespace(logits=tgt_l, hidden_states=(h,) if output_hidden_states else None)

    hp_mod = _HalfProbModel()
    hp_head = SharedBasisMTPHeadV80(4, 2, 2, 1)
    for u_val, expect_acc in ((0.5 - 5e-9, 1), (0.5 + 5e-9, 0)):
        with monkeypatch.context() as mp:
            mp.setattr(
                torch,
                "rand",
                lambda shape, _u=u_val, **kw: torch.full(shape, _u, device=kw.get("device"), dtype=kw.get("dtype")),
            )
            hp_res = self_speculative_generate_v80(
                hp_mod,
                hp_head,
                torch.tensor([[0, 1]], dtype=torch.int64),
                config=SelfSpecDecodeConfigV80(
                    max_new_tokens=2, gamma=1, vocab_cap=3, init_vocab_cap=3, temperature=1.0
                ),
            )
            assert hp_res.total_accepted == expect_acc

    # Persistent KV cache incremental verify_input_lengths + genuine sliced projection + B=2 batch parity (P1-5/P1-6!)
    model = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(vocab_size=32, hidden_size=16, intermediate_size=32, head_dim=4), seed=9
    )
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
    calib = torch.randint(0, 32, (2, 12), dtype=torch.int64)
    h_cal, w_lm, b_lm = _extract_lm_head_and_hidden_v80(model, calib)
    head, _ = fit_shared_basis_mtp_zero_backprop_v80(
        h_cal, w_lm, b_lm, config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=3)
    )
    # Spy on predict_logits to prove genuine sliced projection (support_indices ALWAYS passed!)
    seen_sups: list[Any] = []
    orig_pred = head.predict_logits

    def _spy_pred(*args: Any, **kwargs: Any) -> torch.Tensor:
        seen_sups.append(kwargs.get("support_indices"))
        return orig_pred(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(head, "predict_logits", _spy_pred)
        ref_greedy = direct_greedy_generate_v80(model, prompt, max_new_tokens=6)
        res_greedy = self_speculative_generate_v80(
            model,
            head,
            prompt,
            config=SelfSpecDecodeConfigV80(max_new_tokens=6, gamma=2, vocab_cap=16, init_vocab_cap=8, temperature=0.0),
        )
    assert torch.equal(res_greedy.output_ids, ref_greedy)
    assert res_greedy.used_persistent_cache is True
    assert res_greedy.used_sliced_draft_projection is True
    assert max(res_greedy.verify_input_lengths) <= 3  # gamma + 1 == 3 (NOT growing prefix 8, 9, 10!)
    assert len(seen_sups) > 0 and all(s is not None and tuple(s.shape) == (16,) for s in seen_sups)
    assert res_greedy.support_size_final <= 16 and res_greedy.to_dict()["generated_tokens"] == 6

    # Multi-horizon distinct draft kill test (kills mutant #3: forcing all horizons to use horizon 0!)
    mh_head = SharedBasisMTPHeadV80(16, 4, 4, 2)
    with torch.no_grad():
        mh_head.basis_u[:4, :].copy_(torch.eye(4))
        mh_head.projectors_b[0].fill_(20.0)
        mh_head.projectors_b[1].fill_(-20.0)
    h_probe = torch.ones((16,), dtype=w_lm.dtype)
    draft_logits_h0 = mh_head.predict_logits(h_probe, 0, w_lm, b_lm)
    draft_logits_h1 = mh_head.predict_logits(h_probe, 1, w_lm, b_lm)
    assert int(draft_logits_h0.argmax().item()) != int(draft_logits_h1.argmax().item())
    seen_horizons: list[int] = []
    seen_draft_argmax: dict[int, int] = {}
    orig_mh_pred = mh_head.predict_logits

    def _spy_mh(h_cur: torch.Tensor, horizon_idx: int, *a: Any, **kw: Any) -> torch.Tensor:
        seen_horizons.append(horizon_idx)
        out_z = orig_mh_pred(h_cur, horizon_idx, *a, **kw)
        seen_draft_argmax[horizon_idx] = int(out_z.argmax().item())
        return out_z

    with monkeypatch.context() as mp:
        mp.setattr(mh_head, "predict_logits", _spy_mh)
        _ = self_speculative_generate_v80(
            model,
            mh_head,
            prompt,
            config=SelfSpecDecodeConfigV80(max_new_tokens=4, gamma=2, vocab_cap=16, temperature=0.0),
        )
    assert 0 in seen_horizons and 1 in seen_horizons
    assert seen_draft_argmax[0] != seen_draft_argmax[1]

    # Batch size B = 2 parity on BOTH direct_greedy_generate_v80 and self_speculative_generate_v80 (P1-6!)
    prompt_b2 = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64)
    ref_b2 = direct_greedy_generate_v80(model, prompt_b2, max_new_tokens=5)
    spec_b2 = self_speculative_generate_v80(
        model,
        head,
        prompt_b2,
        config=SelfSpecDecodeConfigV80(max_new_tokens=5, gamma=2, vocab_cap=16, init_vocab_cap=8, temperature=0.0),
    )
    assert spec_b2.output_ids.shape == (2, 9) and torch.equal(spec_b2.output_ids, ref_b2)
    assert spec_b2.per_row_generated_tokens == (5, 5)

    # Zero verification cycles (max_new_tokens=1) MUST fail crossover & set used_sliced_draft_projection=False (P1-8!)
    res_1 = self_speculative_generate_v80(
        model, head, prompt, config=SelfSpecDecodeConfigV80(max_new_tokens=1, gamma=2, vocab_cap=16, temperature=0.0)
    )
    assert res_1.verify_cycles == 0
    assert res_1.used_sliced_draft_projection is False
    assert res_1.valid_cycle_trace is False
    assert res_1.crossover_gate["passes"] is False
    assert res_1.crossover_gate["reason"] == "no_verification_cycles"

    # UNCONDITIONAL P0-F exact Fraction(5, 3) runtime crossover kill (kills R3 mutant #1: float emission!)
    # AND kills R3 mutants #2 (charge configured gamma), #3 (zero support_traffic), & #4 (zero sampling_traffic)!
    class _ThreeCycleFiveEmitModel(nn.Module):
        """Accepts 1 of 2 drafts on cycles 1 & 2 (2 tokens each), then 1 token on cycle 3 -> ALWAYS 5/3 exact!"""

        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 5, bias=True)
            with torch.no_grad():
                self.lm_head.weight.fill_(0.0)
                self.lm_head.bias.fill_(-50.0)
                self.lm_head.bias[2].fill_(50.0)  # draft always proposes 2

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            # Pos 1: first tok=2; cycle 1 (pos 2->2 acc, pos 3->3 rej -> 2 emitted);
            # cycle 2 (pos 4->2 acc, pos 5->3 rej -> 2 emitted); cycle 3 (pos 6->2 acc -> 1 emitted) => 5/3!
            tok_map = {1: 2, 2: 2, 3: 3, 4: 2, 5: 3, 6: 2}
            h = torch.ones((b_sz, t_len, 4), dtype=torch.float32)
            delta = torch.zeros((b_sz, t_len, 5), dtype=torch.float32)
            for pos in range(t_len):
                tok_p = tok_map.get(pos, 2)
                if tok_p != 2:
                    delta[:, pos, 2] = -100.0
                    delta[:, pos, tok_p] = 100.0
            logits = self.lm_head(h) + delta
            return types.SimpleNamespace(logits=logits, hidden_states=(h,) if output_hidden_states else None)

    m_53 = _ThreeCycleFiveEmitModel()
    h_53 = SharedBasisMTPHeadV80(4, 2, 2, 2)
    p_53 = torch.tensor([[0, 0]], dtype=torch.int64)
    r_53_0 = self_speculative_generate_v80(
        m_53,
        h_53,
        p_53,
        config=SelfSpecDecodeConfigV80(max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=0.0),
        verify_backbone_bytes=100,
    )
    assert r_53_0.generated_tokens == 6 and r_53_0.verify_cycles == 3 and r_53_0.total_drafted == 5
    # Kills R3 mutant #2 (actual 5 proposals) AND R13 P1 (includes lm_head.bias=4*5 B/prop)!
    assert r_53_0.executed_totals.draft_output == 5 * (4 * 5 * 4 + 4 * 5)
    assert r_53_0.executed_totals.draft_input == 0 and r_53_0.executed_totals.draft_backbone == 0
    assert r_53_0.valid_self_draft_cycle_trace is True and r_53_0.valid_cycle_trace is False
    # Kills R3 mutant #3 (support_traffic=0) AND R4 mutant #1 (reducing refresh tariff)!
    assert r_53_0.refresh_count > 0
    exp_sup_53 = (
        (114 * 5 + 26 * 5 + 64) + 2 * 40 + 3 * (17 * 5 + 25 * 5) + r_53_0.refresh_count * (32 * 5 + 80)
    )
    exp_samp_53 = 3 * 48 + 5 * ((4 + 248) * 5 + 160 + 4 * 5 + 64) + r_53_0.bonus_emitted * (4 * 5 + 32)
    assert r_53_0.executed_totals.support_traffic == exp_sup_53
    assert r_53_0.runtime_ledger.support_traffic == (exp_sup_53 + 2) // 3
    assert r_53_0.traffic_accounting_mode == "logical_operand_tariff"
    assert r_53_0.executed_totals.sampling_traffic == exp_samp_53 and exp_samp_53 > 0
    assert r_53_0.runtime_ledger.sampling_traffic == (exp_samp_53 + 2) // 3
    # Pick verify_backbone_bytes so runtime_ledger.total_traffic is divisible by 5 -> exact 5/3 == 1.0 boundary!
    rem5 = r_53_0.runtime_ledger.total_traffic % 5
    vb_adj = 100 + ((5 - rem5) % 5)
    r_53_eq_probe = self_speculative_generate_v80(
        m_53,
        h_53,
        p_53,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=0.0, target_speedup=1.0
        ),
        verify_backbone_bytes=vb_adj,
    )
    cyc_53 = r_53_eq_probe.runtime_ledger.total_traffic
    assert cyc_53 % 5 == 0
    eq_base_53 = (cyc_53 * 3) // 5
    r_53_eq = self_speculative_generate_v80(
        m_53,
        h_53,
        p_53,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=0.0, target_speedup=1.0
        ),
        baseline_cycle_bytes=eq_base_53,
        verify_backbone_bytes=vb_adj,
    )
    r_53_above = self_speculative_generate_v80(
        m_53,
        h_53,
        p_53,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=0.0, target_speedup=1.0
        ),
        baseline_cycle_bytes=eq_base_53 + 1,
        verify_backbone_bytes=vb_adj,
    )
    assert r_53_eq.crossover_gate["passes"] is False
    assert r_53_above.crossover_gate["passes"] is True

    # Verify prefill slices h[:, -1:, :] BEFORE lm_head when slice_prefill_logits=True, and full when False!
    seen_lm_shapes: list[tuple[int, ...]] = []
    orig_lm_fwd = model.lm_head.forward

    def _spy_lm(x: torch.Tensor) -> torch.Tensor:
        seen_lm_shapes.append(tuple(x.shape))
        return orig_lm_fwd(x)

    with monkeypatch.context() as mp:
        mp.setattr(model.lm_head, "forward", _spy_lm)
        _ = self_speculative_generate_v80(
            model,
            head,
            prompt,
            config=SelfSpecDecodeConfigV80(max_new_tokens=1, gamma=2, vocab_cap=16, temperature=0.0),
        )
    assert seen_lm_shapes == [(1, 1, 16)]  # T=6 prompt projected ONLY last token [1, 1, 16]!
    ref_full_prefill = direct_greedy_generate_v80(model, prompt, 3, slice_prefill_logits=False)
    spec_full_prefill = self_speculative_generate_v80(
        model,
        head,
        prompt,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=3, gamma=2, vocab_cap=16, temperature=0.0, slice_prefill_logits=False
        ),
    )
    assert torch.equal(spec_full_prefill.output_ids, ref_full_prefill)

    # EOS termination at ALL 4 events in BOTH greedy (T=0) and stochastic (T=1) modes (P1-6!)
    class _SeqTargetModel(nn.Module):
        def __init__(self, tok_by_pos: dict[int, int], draft_tok: int = 2) -> None:
            super().__init__()
            self.tok_by_pos, self.draft_tok = tok_by_pos, draft_tok
            self.lm_head = nn.Linear(4, 5, bias=True)
            with torch.no_grad():
                self.lm_head.weight.fill_(0.0)
                self.lm_head.bias.fill_(-50.0)
                self.lm_head.bias[draft_tok].fill_(50.0)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            h = torch.ones((b_sz, t_len, 4), dtype=torch.float32)
            delta = torch.zeros((b_sz, t_len, 5), dtype=torch.float32)
            for pos in range(t_len):
                tok = self.tok_by_pos.get(pos, 3)
                if tok != self.draft_tok:
                    delta[:, pos, self.draft_tok] = -100.0
                    delta[:, pos, tok] = 100.0
            logits = self.lm_head(h) + delta
            return types.SimpleNamespace(logits=logits, hidden_states=(h,) if output_hidden_states else None)

    eos_head = SharedBasisMTPHeadV80(4, 2, 2, 2)
    eos_prompt = torch.tensor([[0, 0]], dtype=torch.int64)  # len=2 -> pos 1 is first target token
    for temp in (0.0, 1.0):
        # Event 1: First target token is EOS (1) -> continuation [1]
        m_e1 = _SeqTargetModel({1: 1})
        r_e1 = self_speculative_generate_v80(
            m_e1, eos_head, eos_prompt,
            config=SelfSpecDecodeConfigV80(max_new_tokens=6, gamma=2, vocab_cap=5, temperature=temp, eos_token_id=1),
        )
        assert r_e1.output_ids[0, 2:].tolist() == [1]
        assert direct_greedy_generate_v80(m_e1, eos_prompt, 6, eos_token_id=1)[0, 2:].tolist() == [1]

        # Event 2: Accepted draft token is EOS (1) — init_vocab_cap=5 ensures token 1 IS genuinely proposed & accepted!
        # Kills R2 mutant #2 (disabling accepted-draft EOS termination)!
        m_e2 = _SeqTargetModel({1: 2, 2: 1, 3: 3}, draft_tok=1)
        r_e2 = self_speculative_generate_v80(
            m_e2,
            eos_head,
            eos_prompt,
            config=SelfSpecDecodeConfigV80(
                max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=temp, eos_token_id=1
            ),
        )
        assert r_e2.total_accepted >= 1
        assert r_e2.output_ids[0, 2:].tolist() == [2, 1]

        # Event 3: Rejection correction token is EOS (1) (draft proposes 2, target wants 1) -> continuation [2, 1]
        m_e3 = _SeqTargetModel({1: 2, 2: 1, 3: 3})
        r_e3 = self_speculative_generate_v80(
            m_e3,
            eos_head,
            eos_prompt,
            config=SelfSpecDecodeConfigV80(
                max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=temp, eos_token_id=1
            ),
        )
        assert r_e3.total_accepted == 0
        assert r_e3.output_ids[0, 2:].tolist() == [2, 1]

        # Event 4: Bonus token is EOS (1) (all 2 drafts of token 2 accepted, bonus at pos 4 is 1) -> [2, 2, 2, 1]
        m_e4 = _SeqTargetModel({1: 2, 2: 2, 3: 2, 4: 1, 5: 3})
        r_e4 = self_speculative_generate_v80(
            m_e4,
            eos_head,
            eos_prompt,
            config=SelfSpecDecodeConfigV80(
                max_new_tokens=6, gamma=2, vocab_cap=5, init_vocab_cap=5, temperature=temp, eos_token_id=1
            ),
        )
        assert r_e4.bonus_emitted >= 1
        assert r_e4.output_ids[0, 2:].tolist() == [2, 2, 2, 1]

    # Ragged batch padding preserves configured pad_token_id=4 even when eos_token_id=1! (P1-6!)
    class _RaggedBatchModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 6, bias=True)
            with torch.no_grad():
                self.lm_head.weight.fill_(0.0)
                self.lm_head.bias.fill_(-50.0)
                self.lm_head.bias[2].fill_(50.0)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, use_cache: bool = False) -> Any:
            del use_cache
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            h = torch.ones((b_sz, t_len, 4), dtype=torch.float32)
            delta = torch.zeros((b_sz, t_len, 6), dtype=torch.float32)
            for b_i in range(b_sz):
                if int(input_ids[b_i, 0].item()) == 0:
                    delta[b_i, :, 2], delta[b_i, :, 1] = -100.0, 100.0
            logits = self.lm_head(h) + delta
            return types.SimpleNamespace(logits=logits, hidden_states=(h,) if output_hidden_states else None)

    rb_mod = _RaggedBatchModel()
    rb_prompt = torch.tensor([[0, 0], [3, 3], [0, 0]], dtype=torch.int64)
    rb_dir = direct_greedy_generate_v80(rb_mod, rb_prompt, 4, eos_token_id=1, pad_token_id=4)
    rb_spec = self_speculative_generate_v80(
        rb_mod,
        eos_head,
        rb_prompt,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=4, gamma=2, vocab_cap=6, init_vocab_cap=6, temperature=0.0, eos_token_id=1, pad_token_id=4
        ),
    )
    assert torch.equal(rb_spec.output_ids, rb_dir)
    assert rb_dir[0, 2:].tolist() == [1, 4, 4, 4] and rb_dir[1, 2:].tolist() == [2, 2, 2, 2]
    assert rb_spec.per_row_generated_tokens == (1, 4, 1)

    # Stochastic decode + bonus emission + MiniKVCacheV80 edge cases
    res_stoch = self_speculative_generate_v80(
        model,
        head,
        prompt,
        config=SelfSpecDecodeConfigV80(
            max_new_tokens=6, gamma=2, vocab_cap=32, init_vocab_cap=16, temperature=1.0, seed=7
        ),
    )
    assert res_stoch.output_ids.shape == (1, 12) and res_stoch.used_persistent_cache is True
    # Kills R3 mutant #4 (sampling_traffic=0) AND R4 mutant #2 (reducing stochastic proposal tariff)!
    lm_b_st = int(model.lm_head.weight.element_size())
    proj_st = (lm_b_st + 248) * 32 + 160
    exp_samp = (
        res_stoch.verify_cycles * 64
        + res_stoch.total_drafted * (proj_st + (lm_b_st + 128) * 32 + 320)
        + res_stoch.refresh_count * (160 * 32 + 256)
        + res_stoch.bonus_emitted * ((lm_b_st + 96) * 32 + 64)
    )
    exp_sup = (
        ((lm_b_st + 110) * 32 + 26 * 32 + 64)
        + int(prompt.shape[1]) * 40
        + res_stoch.verify_cycles * (17 * 32 + 25 * 32)
        + res_stoch.refresh_count * (32 * 32 + 80)
    )
    assert res_stoch.executed_totals.sampling_traffic == exp_samp and exp_samp > 0
    assert res_stoch.executed_totals.support_traffic == exp_sup and exp_sup > 0
    cyc_st = res_stoch.verify_cycles
    assert res_stoch.runtime_ledger.sampling_traffic == (exp_samp + cyc_st - 1) // cyc_st

    kv_c = MiniKVCacheV80(1)
    assert kv_c.get_seq_length(0) == 0
    k0 = torch.zeros((1, 2, 4, 4))
    kv_c.update(k0, k0, 0)
    assert kv_c.get_seq_length(0) == 4
    kv_c.crop(2)
    assert kv_c.get_seq_length(0) == 2

    # Exercise Transformers 5.27+ negative tokens_to_remove crop & cache kwarg in zero-transformers mode
    from chord_v80.transpile_recipe.spec_decode_ops import _crop_cache_to_length_v80

    class _V5CacheStub:
        def __init__(self, n: int) -> None:
            self.n = n

        def get_seq_length(self, layer_idx: int = 0) -> int:
            del layer_idx
            return self.n

        def crop(self, tokens_to_remove: int) -> None:
            self.n += tokens_to_remove

    c5 = _V5CacheStub(5)
    _crop_cache_to_length_v80(c5, 5)  # no-op branch
    assert c5.n == 5
    _crop_cache_to_length_v80(c5, 3)  # negative tokens_to_remove branch
    assert c5.n == 3

    class _V5CacheModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 4)

        def forward(
            self, input_ids: torch.Tensor, cache: Any = None, output_hidden_states: bool = False, use_cache: bool = True
        ) -> Any:
            del use_cache
            h = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4))
            return types.SimpleNamespace(
                logits=self.lm_head(h), hidden_states=(h,) if output_hidden_states else None, cache=cache
            )

    _, _, c_out = _forward_step_v80(_V5CacheModel(), torch.zeros((1, 2), dtype=torch.int64), past_key_values=c5)
    assert c_out is c5
    from chord_v80.transpile_recipe.spec_decode_ops import _forward_cache_replay_v80

    assert (
        _forward_cache_replay_v80(_V5CacheModel(), torch.zeros((1, 2), dtype=torch.int64), past_key_values=c5) is True
    )
    assert _forward_cache_replay_v80(model, torch.zeros((1, 2), dtype=torch.int64), past_key_values=None) is False

    # Validation guard coverage
    with pytest.raises(ValueError, match="init_vocab_cap"):
        SelfSpecDecodeConfigV80(vocab_cap=4, init_vocab_cap=8)
    with pytest.raises(ValueError, match="temperature"):
        SelfSpecDecodeConfigV80(temperature=-0.1)
    with pytest.raises(ValueError, match="target_speedup"):
        SelfSpecDecodeConfigV80(target_speedup=0.0)
    with pytest.raises(ValueError, match="1D"):
        prompt_vocab_slice_v80(prompt, torch.zeros((2, 4)), cap=2)
    with pytest.raises(ValueError, match="1D bool"):
        bounded_refresh_v80(torch.zeros((4,), dtype=torch.float32), prompt, cap=2, rejected=True)
    with pytest.raises(ValueError, match="Shape mismatch"):
        projected_q_on_support_v80(torch.zeros((4,)), torch.zeros((5,), dtype=torch.bool))
    with pytest.raises(ValueError, match="shape \\[B >= 1"):
        direct_greedy_generate_v80(model, torch.zeros((0, 4), dtype=torch.int64), 2)
    with pytest.raises(ValueError, match="shape \\[B >= 1"):
        self_speculative_generate_v80(model, head, torch.zeros((0, 4), dtype=torch.int64))
    with pytest.raises(ValueError, match="exceeds mtp_head.gamma"):
        self_speculative_generate_v80(model, head, prompt, config=SelfSpecDecodeConfigV80(gamma=4))
    with pytest.raises(ValueError, match="lm_head"):
        self_speculative_generate_v80(nn.Linear(4, 4), head, prompt, config=SelfSpecDecodeConfigV80(gamma=2))

    class _NoHiddenCallable:
        def __call__(self, **kw: Any) -> Any:
            del kw
            return types.SimpleNamespace(logits=torch.zeros((1, 2, 4)), hidden_states=None)

    with pytest.raises(ValueError, match="output_hidden_states"):
        _forward_step_v80(_NoHiddenCallable(), prompt)  # type: ignore[arg-type]


def test_genuine_transformers_qwen2_transpile_recipe_under_werror() -> None:
    """When transformers is installed, verify full Stages 0->3 + DynamicCache incremental decode on Qwen2ForCausalLM."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(42)
    qcfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = transformers.Qwen2ForCausalLM(qcfg).eval()
    calib = torch.randint(0, 64, (2, 14), dtype=torch.int64)
    prompt = torch.randint(0, 64, (1, 6), dtype=torch.int64)

    # First verify persistent DynamicCache incremental decode directly on unmodified Qwen2ForCausalLM!
    h_cal, w_lm, b_lm = _extract_lm_head_and_hidden_v80(model, calib)
    raw_head, _ = fit_shared_basis_mtp_zero_backprop_v80(
        h_cal, w_lm, b_lm, config=MTPConfigV80(gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=24, damped_steps=2)
    )
    raw_ref = direct_greedy_generate_v80(model, prompt, max_new_tokens=5)
    raw_spec = self_speculative_generate_v80(
        model,
        raw_head,
        prompt,
        config=SelfSpecDecodeConfigV80(max_new_tokens=5, gamma=2, vocab_cap=32, init_vocab_cap=16, temperature=0.0),
    )
    assert torch.equal(raw_spec.output_ids, raw_ref)
    assert raw_spec.used_persistent_cache is True
    assert max(raw_spec.verify_input_lengths) <= 3  # exact DynamicCache incremental verify length <= gamma + 1!
    # R13 P0-E.3: Qwen2 rotary inv_freq buffer (+16 B) AND sibling alias parity on genuine Qwen2ForCausalLM!
    assert raw_spec.runtime_ledger.verify_backbone == 74880 + 16
    assert raw_spec.valid_self_draft_cycle_trace is True
    m_q_sh = transformers.Qwen2ForCausalLM(qcfg).eval()
    m_q_cl = transformers.Qwen2ForCausalLM(qcfg).eval()
    m_q_cl.load_state_dict(m_q_sh.state_dict())
    with torch.no_grad():
        m_q_cl.model.layers[0].mlp.gate_proj.weight.copy_(m_q_cl.model.layers[0].mlp.up_proj.weight)
    m_q_sh.model.layers[0].mlp.gate_proj = m_q_sh.model.layers[0].mlp.up_proj
    q_scfg = SelfSpecDecodeConfigV80(max_new_tokens=4, gamma=2, vocab_cap=32, init_vocab_cap=16, temperature=0.0)
    rq_sh = self_speculative_generate_v80(m_q_sh, raw_head, prompt, config=q_scfg)
    rq_cl = self_speculative_generate_v80(m_q_cl, raw_head, prompt, config=q_scfg)
    assert rq_sh.runtime_ledger.verify_backbone == rq_cl.runtime_ledger.verify_backbone == 74880 + 16
    assert rq_sh.executed_totals.total_traffic == rq_cl.executed_totals.total_traffic

    # Now full Stages 0->3 transpile recipe checking BOTH spec parity AND original dense parity!
    cfg = TranspileRecipeConfigV80(
        hub_spec_name="hubQwen2505B",
        context_len=64,
        apply_hadamard=True,
        bridge_config=BridgeDecodeConfigV80(
            arm="A7",
            max_seq_len=64,
            sink_len=2,
            local_window=4,
            page_size=4,
            middle_b_open=2,
            anchor_b_open=2,
            use_cuda_graph=False,
        ),
        mtp_config=MTPConfigV80(
            gamma=3, rank_r=8, feat_dim_n=8, active_vocab_m=24, ridge_lambda=5e-2, damped_steps=4, micro_batch_size=8
        ),
        decode_config=SelfSpecDecodeConfigV80(
            max_new_tokens=6, gamma=3, vocab_cap=32, init_vocab_cap=16, temperature=0.0
        ),
        verify_greedy_parity=True,
        require_original_dense_parity=True,
        restore_model_after_run=True,
    )
    art = run_lean_guided_transpile_v80(model, calib, prompt, config=cfg, model_id="genuine-qwen2-tiny")
    assert art.spec_vs_installed_target_parity_exact is True
    assert art.original_dense_parity_exact is True
    assert art.stage3_result.used_persistent_cache is True
    assert max(art.stage3_result.verify_input_lengths) <= 4
    assert art.stage2_report.zero_backprop_certified is True
    assert art.stage2_report.all_horizons_monotone is True
    assert max(art.stage2_report.horizon_grad_norm) < 1e-10
    assert art.stage1_handle.hadamard_handle is not None
    assert art.stage1_handle.hadamard_handle.report.offline_readout_max_err < 1e-6
    # P1-R25-08: Genuine TIED Qwen2ForCausalLM full installed recipe (aux KV bool metadata lineage)!
    qcfg_t = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True,
    )
    art_t = run_lean_guided_transpile_v80(
        transformers.Qwen2ForCausalLM(qcfg_t).eval(), calib, prompt, config=cfg, model_id="genuine-qwen2-tied"
    )
    assert art_t.spec_vs_installed_target_parity_exact is True and art_t.original_dense_parity_exact is True


