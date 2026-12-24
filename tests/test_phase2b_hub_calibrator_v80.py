# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive zero-TF verification suite for Lean #69 Universal Hub UCB-KKT Calibrator (#2845)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.competency_eval import SyntheticByteTokenizerV80
from chord_v80.hub import DEFAULT_SPECS_PATH
from chord_v80.hub.json_strict import dumps_strict_rfc8259, loads_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80, validate_run_provenance_v80
from chord_v80.phase2b_megakernel import observatory_adapter as _oa
from chord_v80.phase2b_megakernel import observatory_probe as _op
from chord_v80.phase2b_megakernel.hub_calibrator import (
    CALIBRATION_POLICY_NAME_V80,
    AttentionHubProfileV80,
    M69CalibrationPolicyV80,
    _build_calibration_probes_v80,
    _compute_layer_needle_mass_gpu_v80,
    _measure_probe_head_sensitivities_v80,
    allocate_m69_ucb_kkt_v80,
    calibrate_hub_heads_m69,
    extract_attention_hub_profile,
    load_m69_calibration_policy_v80,
    select_m69_iso_payload_key_mask_v80,
    verify_schedule_band_69_v80,
)
from chord_v80.phase2b_megakernel.observatory_adapter import (
    VALID_OBSERVATORY_ARMS_V80,
    Phase2BObservatoryAdapterV80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80


def _make_mini_model(*, vocab_size: int = 260, n_layers: int = 2, seed: int = 69) -> torch.nn.Module:
    return build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_theta=1_000_000.0,
        ),
        seed=seed,
    ).eval()


def test_load_m69_policy_and_fail_closed_mutations_v80(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify exact policyLedger69=(8,2,8,2,16,8,4,0) loads cleanly and rejects corrupted specs."""
    pol = load_m69_calibration_policy_v80()
    assert isinstance(pol, M69CalibrationPolicyV80)
    assert pol.as_tuple() == (8, 2, 8, 2, 16, 8, 4, 0)
    assert pol.prec_hi_bits + 2 * pol.prec_lo_bits == 3 * pol.prec_mid_bits
    assert len(pol.specs_sha256) == 64
    assert "eightCalibrationBridge" in pol.master_theorem

    raw = loads_strict_rfc8259(Path(DEFAULT_SPECS_PATH).read_text(encoding="utf-8"))

    # Schema-level rejection on disk-mutated spec
    bad_tup = json.loads(dumps_strict_rfc8259(raw))
    bad_tup["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"]["prec_hi_bits"] = 32
    p_tup = tmp_path / "bad_tuple_m69.json"
    p_tup.write_text(dumps_strict_rfc8259(bad_tup), encoding="utf-8")
    with pytest.raises(ValueError, match="prec_hi_bits"):
        load_m69_calibration_policy_v80(p_tup)

    # Direct loader defense-in-depth guards (missing section, unverified flag, mutated policyLedger69)
    from chord_v80.phase2b_megakernel import hub_calibrator as _hc

    monkeypatch.setattr(_hc, "load_lean_certified_specs", lambda p: {})
    with pytest.raises(ValueError, match="universal_hub_calibration_m69_spec"):
        load_m69_calibration_policy_v80(DEFAULT_SPECS_PATH)

    bad_flag = json.loads(dumps_strict_rfc8259(raw))
    bad_flag["attention_accuracy_scaling_law_ledgers"]["universal_hub_calibration_m69_spec"][
        "all_m69_core_theorems_verified"
    ] = False
    monkeypatch.setattr(_hc, "load_lean_certified_specs", lambda p: bad_flag)
    with pytest.raises(ValueError, match="all_m69_core_theorems_verified"):
        load_m69_calibration_policy_v80(DEFAULT_SPECS_PATH)

    monkeypatch.setattr(_hc, "load_lean_certified_specs", lambda p: bad_tup)
    with pytest.raises(ValueError, match="policyLedger69 mismatch"):
        load_m69_calibration_policy_v80(DEFAULT_SPECS_PATH)


def test_extract_attention_hub_profile_model_agnostic_v80() -> None:
    """Verify generic AttentionHubProfile extraction across GQA, partial-RoPE, NoPE, YaRN, and invalid configs."""
    cfg_1m = SimpleNamespace(
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        hidden_size=3584,
        head_dim=128,
        vocab_size=152064,
        max_position_embeddings=1_010_000,
        rope_theta=10_000_000.0,
    )
    prof_1m = extract_attention_hub_profile(cfg_1m)
    assert isinstance(prof_1m, AttentionHubProfileV80)
    assert prof_1m.total_heads == 784
    assert prof_1m.total_kv_heads == 112
    assert prof_1m.gqa_group_size == 7
    assert prof_1m.rotary_pairs == 64
    assert prof_1m.q_proj_dim == 3584
    assert prof_1m.to_dict()["total_heads"] == 784
    assert prof_1m.rope_frequencies().shape == (64,)

    # Partial RoPE + rope_parameters scaling + inferred head_dim
    cfg_part = SimpleNamespace(
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        hidden_size=512,
        vocab_size=32000,
        partial_rotary_factor=0.5,
        rope_parameters={"rope_theta": 1_000_000.0, "factor": 4.0},
    )
    prof_part = extract_attention_hub_profile(cfg_part)
    assert prof_part.head_dim == 64 and prof_part.rotary_pairs == 16 and prof_part.rope_scaling_factor == 4.0

    # NoPE + legacy rope_scaling + explicit head_dim=None fallback
    cfg_nope = SimpleNamespace(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        hidden_size=128,
        head_dim=None,
        vocab_size=1024,
        partial_rotary_factor=0.0,
        rope_scaling={"factor": 2.0},
    )
    prof_nope = extract_attention_hub_profile(cfg_nope)
    assert prof_nope.head_dim == 32 and prof_nope.rotary_pairs == 0 and prof_nope.rope_scaling_factor == 2.0
    assert _oa.inspect_hf_long_context_config_v80(cfg_nope).head_dim == 32

    # Fail-closed validation cases
    for bad_cfg, msg in (
        (SimpleNamespace(num_hidden_layers=0, num_attention_heads=4, head_dim=8, vocab_size=10), "Invalid"),
        (SimpleNamespace(num_hidden_layers=2, num_attention_heads=5, num_key_value_heads=2, head_dim=8, vocab_size=10),
         "divisibility"),
        (SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, head_dim=8, vocab_size=0), "vocab_size"),
        (SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, head_dim=8, vocab_size=10,
                         partial_rotary_factor=1.5), "partial_rotary_factor"),
        (SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, head_dim=8, vocab_size=10, rope_theta=0.5),
         "rope_theta"),
        (SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, head_dim=8, vocab_size=10,
                         rope_scaling={"factor": 0.0}), "rope_scaling_factor"),
    ):
        with pytest.raises(ValueError, match=msg):
            extract_attention_hub_profile(bad_cfg)


def test_ucb_kkt_allocation_schedule_band_69_and_iso_payload_mask_v80() -> None:
    """Verify Hoeffding UCB radius, zero-starvation KKT, ScheduleBand69 conservation, and 16+4+4 iso-payload."""
    prof = extract_attention_hub_profile(
        SimpleNamespace(
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_size=256,
            head_dim=64,
            vocab_size=1024,
            rope_theta=1_000_000.0,
        )
    )
    # 12 heads (divisible by 3 -> exact 16+4+4 equality: 4*16 + 8*4 = 96 == 12*8!)
    s_hat_2d = [
        [0.95, 0.90, 0.05, 0.02],
        [0.85, 0.80, 0.04, 0.01],
        [0.10, 0.08, 0.03, 0.00],
    ]
    n_cal, delta = 16, 0.05
    alloc = allocate_m69_ucb_kkt_v80(
        prof, s_hat_2d, n_cal=n_cal, delta=delta, target_mean_b_open=12, b_min=4, b_max=32, band_half_span=2048.0
    )
    expected_r = math.sqrt(math.log(2.0 * 12.0 / delta) / (2.0 * n_cal))
    assert math.isclose(alloc.r_ucb, expected_r, rel_tol=1e-12)
    assert alloc.total_budget == 12 * 12
    flat_b = [b for row in alloc.budgets_2d for b in row]
    assert sum(flat_b) == 144
    assert all(4 <= b <= 32 for b in flat_b)
    # Zero-starvation ranking: high-sensitivity heads strictly dominate low-sensitivity heads
    assert alloc.budgets_2d[0][0] > alloc.budgets_2d[2][3]
    assert alloc.budgets_2d[0][1] >= alloc.budgets_2d[1][0] >= alloc.budgets_2d[2][0] >= alloc.budgets_2d[2][3]
    # ScheduleBand69 conservation on mixed RoPE spectrum
    sb = alloc.schedule_band_check
    assert sb.conservation_ok is True
    assert sb.has_mixed_slow_band is True
    assert sb.sum_mid + sb.sum_low + sb.sum_rest == sb.total_budget
    assert sb.sum_low == sb.expected_low_slots == 12
    assert sb.to_dict()["conservation_ok"] is True

    # Verify flat sequence & Tensor inputs match 2D input identically
    flat_in = [v for row in s_hat_2d for v in row]
    alloc_flat = allocate_m69_ucb_kkt_v80(
        prof, flat_in, n_cal=n_cal, delta=delta, target_mean_b_open=12, b_min=4, b_max=32, band_half_span=2048.0
    )
    alloc_t = allocate_m69_ucb_kkt_v80(
        prof, torch.tensor(s_hat_2d), n_cal=n_cal, delta=delta, target_mean_b_open=12, b_min=4, b_max=32,
        band_half_span=2048.0,
    )
    assert alloc_flat.budgets_2d == alloc.budgets_2d == alloc_t.budgets_2d

    # Lean #71 Empirical-Bernstein tightening: low variance strictly shrinks UCB radius vs uniform Hoeffding!
    alloc_eb = allocate_m69_ucb_kkt_v80(
        prof, s_hat_2d, n_cal=n_cal, delta=delta, target_mean_b_open=12, b_min=4, b_max=32,
        band_half_span=2048.0, var_hat=[[0.001] * 4 for _ in range(3)],
    )
    assert alloc_eb.s_ucb_2d[0][0] < alloc.s_ucb_2d[0][0]
    with pytest.raises(ValueError, match="variances"):
        allocate_m69_ucb_kkt_v80(prof, s_hat_2d, n_cal=n_cal, var_hat=[0.01, 0.02])

    # ScheduleBand69 on NoPE (partial_rotary_factor=0.0 -> sum_low == 0) + {0, 1, >=2} coverage
    prof_nope = extract_attention_hub_profile(
        SimpleNamespace(
            num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=1,
            head_dim=16, vocab_size=128, partial_rotary_factor=0.0,
        )
    )
    sb_nope = verify_schedule_band_69_v80(prof_nope, [0, 1, 6], half_span=1024.0)
    assert sb_nope.conservation_ok is True and sb_nope.has_mixed_slow_band is False and sb_nope.sum_low == 0
    assert sb_nope.sum_mid == 4 and sb_nope.sum_rest == 3

    with pytest.raises(ValueError, match="head budgets"):
        verify_schedule_band_69_v80(prof_nope, [1, 2])
    with pytest.raises(ValueError, match="Negative"):
        verify_schedule_band_69_v80(prof_nope, [-1, 1, 2])

    # Selective top-k 16+4+4 iso-payload key mask
    iso = select_m69_iso_payload_key_mask_v80(prof, alloc.s_ucb_2d, r_ucb=alloc.r_ucb)
    assert iso.k_hi == 4 and iso.n_heads == 12
    assert iso.total_bits == 4 * 16 + 8 * 4 == 96 == iso.uniform_mid_bits
    assert iso.iso_payload_ok is True
    assert math.isclose(iso.topk_regret_upper_bound, 2.0 * 4.0 * alloc.r_ucb, rel_tol=1e-12)
    # Exact top-4 recovery: (0,0), (0,1), (1,0), (1,1)
    assert iso.hi_mask_2d[0] == (True, True, False, False)
    assert iso.hi_mask_2d[1] == (True, True, False, False)
    assert iso.hi_mask_2d[2] == (False, False, False, False)
    assert iso.to_dict()["iso_payload_ok"] is True

    # Invalid argument guards
    with pytest.raises(ValueError, match="n_cal"):
        allocate_m69_ucb_kkt_v80(prof, flat_in, n_cal=0)
    with pytest.raises(ValueError, match="delta"):
        allocate_m69_ucb_kkt_v80(prof, flat_in, n_cal=4, delta=1.0)
    with pytest.raises(ValueError, match="sens_range"):
        allocate_m69_ucb_kkt_v80(prof, flat_in, n_cal=4, sens_range=0.0)
    with pytest.raises(ValueError, match="sensitivities"):
        allocate_m69_ucb_kkt_v80(prof, [0.5, 0.5], n_cal=4)
    with pytest.raises(ValueError, match="r_ucb"):
        select_m69_iso_payload_key_mask_v80(prof, alloc.s_ucb_2d, r_ucb=-0.1)
    with pytest.raises(ValueError, match="head scores"):
        select_m69_iso_payload_key_mask_v80(prof, [[0.1, 0.2]], r_ucb=0.1)


def test_fake_tensor_mode_zero_traps_gpu_sensitivity_v80() -> None:
    """Verify M69 sensitivity & streaming probe kernels have 0 FakeTensorMode traps across 4 dtypes."""
    for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        for g_rep in (1, 2):
            with FakeTensorMode():
                h_kv = 2
                h_q = h_kv * g_rep
                q = torch.empty((h_q, 16), dtype=dt)
                k = torch.empty((h_kv, 64, 16), dtype=dt)
                mask = torch.ones((64,), dtype=torch.bool)
                out = _compute_layer_needle_mass_gpu_v80(q, k, mask, g_rep)
                assert out.shape == (h_q,) and out.dtype == torch.float32
                m0 = torch.full((h_q,), -float("inf"), dtype=torch.float64)
                l0 = torch.zeros((h_q,), dtype=torch.float64)
                y0 = torch.zeros((h_q, 16), dtype=torch.float64)
                sc = torch.empty((h_q, 32), dtype=dt)
                v = torch.empty((h_kv, 32, 16), dtype=dt)
                m1, l1, y1 = _op._online_softmax_update_f64_v80(m0, l0, y0, sc, v, h_kv, g_rep)
                assert m1.shape == (h_q,) and l1.shape == (h_q,) and y1.shape == (h_q, 16)
                st_fake = SimpleNamespace(
                    k_buf=torch.empty((1, h_kv, 64, 16), dtype=torch.int8),
                    v_buf=torch.empty((1, h_kv, 64, 16), dtype=torch.int8),
                    k_scale=torch.empty((1, h_kv, 64), dtype=torch.float32),
                    v_scale=torch.empty((1, h_kv, 64), dtype=torch.float32),
                    kv_quant="int8", head_dim=16,
                )
                gk, gv = _op._gather_kv_tokens_f32_v80(st_fake, 0, torch.zeros((4, 8), dtype=torch.int64))
                assert gk.shape == (4, 8, 16) and gv.shape == (4, 8, 16)


def test_streaming_probe_chunk_parity_and_pre_probe_flush_v80(tmp_path: Path) -> None:
    """Verify 64-tok streaming probe matches single-chunk exact probe & pre-probe flush survives probe OOM."""
    from chord_v80.competency_eval import run_retrieval_observatory_v80

    tok = SyntheticByteTokenizerV80()
    m = _make_mini_model(vocab_size=260, n_layers=2, seed=83)
    ad = Phase2BObservatoryAdapterV80(
        m, tok, max_seq_len=448, kv_quant="int8", b_open=2, beam_width=2, max_splits=8, t_cross=400,
        min_cross_level=0, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False, envelope_mode="m67_m68",
    )
    runner = ad.ensure_phase2b_runner(envelope_mode="m67_m68")
    ids = torch.randint(4, 200, (1, 160), dtype=torch.int64, generator=torch.Generator().manual_seed(41))
    p_full = _op.collect_phase2b_whitebox_probe_v80(
        runner, ids, needle_token_spans=[(24, 30)], decoy_token_spans=[(80, 86)],
        probe_layers=[0, 1], kv_chunk_size=8192,
    )
    p_chunk = _op.collect_phase2b_whitebox_probe_v80(
        runner, ids, needle_token_spans=[(24, 30)], decoy_token_spans=[(80, 86)],
        probe_layers=[0, 1], kv_chunk_size=64,
    )
    assert p_chunk["total_envelope_soundness_violations"] == 0
    assert math.isclose(
        p_full["weighted_needle_mass_recall_vs_bf16"], p_chunk["weighted_needle_mass_recall_vs_bf16"], abs_tol=1e-9
    )
    assert math.isclose(
        p_full["mean_attn_out_rel_l2_vs_bf16"], p_chunk["mean_attn_out_rel_l2_vs_bf16"], abs_tol=1e-9
    )

    # Pre-probe flush: even if diagnostic_fn throws OOM, arm generation results are already persisted to disk!
    out_j = tmp_path / "pre_probe_flush.json"

    def _boom(_item: Any) -> dict[str, Any]:
        raise RuntimeError("simulated probe OOM")

    with pytest.raises(RuntimeError, match="simulated probe OOM"):
        run_retrieval_observatory_v80(
            ad.make_arm_runners(["phase2b_sparse"]), tok, context_lengths=[384], regimes=("s_niah",),
            n_per_regime=1, max_new_tokens=2, device="cpu", diagnostic_fn=_boom, output_json=out_j,
            provenance_kwargs={"model_id": "synthetic-flush-test", "entrypoint": "test_pre_probe_flush"},
            synthetic_verification_only=True,
        )
    assert out_j.is_file()
    persisted = loads_strict_rfc8259(out_j.read_text(encoding="utf-8"))
    validate_run_provenance_v80(persisted["run_provenance"])
    assert "384" in persisted["results_by_length"]
    assert "phase2b_sparse" in persisted["results_by_length"]["384"]["arms"]


def test_calibrate_hub_heads_m69_and_adapter_invariance_v80(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify end-to-end zero-backprop calibration, provenance stamping, and bit-exact #66/#67/#68 invariance."""
    tok = SyntheticByteTokenizerV80()
    # Cover fallback filler branch when tokenizer returns empty list
    empty_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: [] if "telemetry" in text else [5, 6, 7])
    probes_fb = _build_calibration_probes_v80(empty_tok, n_cal=1, cal_context_len=96, seed=1)
    assert len(probes_fb) == 1 and len(probes_fb[0][0]) >= 32

    m = _make_mini_model(vocab_size=260, n_layers=2, seed=71)
    ad = Phase2BObservatoryAdapterV80(
        m, tok, max_seq_len=384, kv_quant="int8", b_open=4, beam_width=2, max_splits=16, t_cross=97,
        min_cross_level=0, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False, cal_n_probes=3, cal_context_len=192, cal_delta=0.05, cal_b_min=2, cal_b_max=8,
    )
    prompt = torch.randint(4, 200, (1, 96), dtype=torch.int64, generator=torch.Generator().manual_seed(17))

    # Capture bit-exact baselines BEFORE running phase2b_m69_calibrated
    out_m66_before = ad.generate_phase2b_sparse(prompt, None, max_new_tokens=3)
    out_m67_before = ad.generate_phase2b_m67_m68(prompt, None, max_new_tokens=3)

    # Probe length fail-closed guard
    with pytest.raises(ValueError, match="T >= 2"):
        _measure_probe_head_sensitivities_v80(ad.ensure_phase2b_runner(), torch.tensor([[5]], dtype=torch.int64), ())

    # Run phase2b_m69_calibrated (triggers zero-backprop calibration once & caches report)
    out_m69_1 = ad.generate_phase2b_m69_calibrated(prompt, None, max_new_tokens=3)
    assert out_m69_1["gen_lengths"].tolist() == [3]
    rep = ad.ensure_m69_calibration()
    prov_extra = rep.to_provenance_dict()
    assert prov_extra["calibration_policy"] == CALIBRATION_POLICY_NAME_V80
    assert prov_extra["policy_ledger_69"] == [8, 2, 8, 2, 16, 8, 4, 0]
    assert prov_extra["schedule_band_69"]["conservation_ok"] is True
    assert prov_extra["iso_payload_key_mask"]["iso_payload_ok"] is True
    assert prov_extra["total_budget"] == 2 * 4 * 4  # L=2, H=4, mean b_open=4

    # Validate provenance compatibility with repo run_provenance validator
    full_prov = build_run_provenance_v80(
        model_id="synthetic-mini-qwen2-m69",
        entrypoint="test_phase2b_hub_calibrator_v80",
        extra={"calibration_policy": CALIBRATION_POLICY_NAME_V80, "m69_calibration": prov_extra},
    )
    validate_run_provenance_v80(full_prov)

    # Bit-exact invariance: phase2b_sparse & phase2b_m67_m68 MUST match pre-calibration outputs bit-for-bit!
    out_m66_after = ad.generate_phase2b_sparse(prompt, None, max_new_tokens=3)
    out_m67_after = ad.generate_phase2b_m67_m68(prompt, None, max_new_tokens=3)
    assert torch.equal(out_m66_before["generated_ids"], out_m66_after["generated_ids"])
    assert torch.equal(out_m67_before["generated_ids"], out_m67_after["generated_ids"])

    # Re-entering phase2b_m69_calibrated re-applies cached budgets cleanly without recalibrating
    out_m69_2 = ad.generate_phase2b_m69_calibrated(prompt, None, max_new_tokens=3)
    assert torch.equal(out_m69_1["generated_ids"], out_m69_2["generated_ids"])

    # Standalone calibrate_hub_heads_m69 with apply_to_runner=False
    rep_no_apply = calibrate_hub_heads_m69(
        ad.ensure_phase2b_runner(), tok, n_cal=2, cal_context_len=160, b_min=2, b_max=8, apply_to_runner=False
    )
    assert rep_no_apply.allocation.n_cal == 2
    assert "phase2b_m69_calibrated" in VALID_OBSERVATORY_ARMS_V80

    # CLI main() integration with phase2b_m69_calibrated provenance stamping
    spec = _oa.inspect_hf_long_context_config_v80(m.config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_oa, "load_hf_model_for_observatory_v80", lambda model_id, **kw: (m, tok, spec))
    orig_obs = __import__("chord_v80.competency_eval.retrieval_observatory", fromlist=["run_retrieval_observatory_v80"])
    orig_run = orig_obs.run_retrieval_observatory_v80

    def _cpu_run(arm_runners: Any, tokenizer: Any, **kw: Any) -> dict[str, Any]:
        kw["device"] = "cpu"
        kw["max_new_tokens"] = 2
        return orig_run(arm_runners, tokenizer, **kw)

    monkeypatch.setattr(orig_obs, "run_retrieval_observatory_v80", _cpu_run)
    orig_init = _oa.Phase2BObservatoryAdapterV80.__init__

    def _cpu_init(self: Any, *a: Any, **kw: Any) -> None:
        kw["use_cuda_megakernel"] = False
        kw["use_cuda_graph"] = False
        kw["force_sparse"] = False
        orig_init(self, *a, **kw)

    monkeypatch.setattr(_oa.Phase2BObservatoryAdapterV80, "__init__", _cpu_init)
    out_cli = tmp_path / "cli_m69.json"
    rc = _oa.main(
        [
            "--model-id", "synthetic-m69-cli",
            "--context-lens", "384",
            "--arms", "phase2b_m69_calibrated",
            "--regimes", "s_niah",
            "--n-per-regime", "1",
            "--b-open", "4", "--beam-width", "2", "--max-splits", "8",
            "--cal-n-probes", "2", "--cal-context-len", "160", "--cal-b-min", "2", "--cal-b-max", "8",
            "--output-json", str(out_cli),
        ]
    )
    assert rc == 0
    saved = loads_strict_rfc8259(out_cli.read_text(encoding="utf-8"))
    validate_run_provenance_v80(saved["run_provenance"])
    assert saved["run_provenance"]["extra"]["calibration_policy"] == CALIBRATION_POLICY_NAME_V80
    assert saved["run_provenance"]["extra"]["m69_calibration"]["policy_ledger_69"] == [8, 2, 8, 2, 16, 8, 4, 0]
