# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive Round 2 unit, adversarial, FakeCUDA, mutation-killing & CLI tests for blackbox_recreation."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.blackbox_recreation import (
    L4_USABLE_VRAM_BYTES_V80,
    QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80,
    QWEN25_1P5B_EXACT_PARAMS_V80,
    QWEN25_7B_EXACT_LINEAR_PARAMS_V80,
    QWEN25_7B_EXACT_PARAMS_V80,
    REQUIRED_PROTECTED_TIERS_V80,
    BudgetExceededError,
    ChordDyadicFactMemoryV80,
    CommonVocabMappingV80,
    FakeCudaGuardV80,
    HeldOutEvaluatorV80,
    MiniCausalLMV80,
    OracleBudgetV80,
    OracleMeterV80,
    SealedTeacherOracleV80,
    apply_on_policy_gkd_step_v80,
    binary_entropy_bits_v80,
    build_arg_parser_v80,
    build_independent_fact_corpus_v80,
    build_synthetic_probe_suite_v80,
    causal_answer_positions_v80,
    check_l4_memory_admission_v80,
    clone_student_from_suite_v80,
    cluster_bootstrap_ci_v80,
    coarsened_topk_kl_tv_f64_v80,
    compute_50_80_95_knee_ledger_v80,
    compute_behavioral_fisher_pullback_v80,
    compute_fano_fact_bits_lower_bound_v80,
    compute_wire_bits_v80,
    decode_o2_prob_grid_v80,
    detect_frozen95_feasibility_v80,
    effective_vocab_tile_v80,
    encode_o2_prob_grid_v80,
    estimate_recreation_observables_v80,
    evaluate_blackbox_recreation_gates_v80,
    extract_bool_v80,
    extract_float_v80,
    fit_protected_blackbox_ridge_v80,
    has_duplicate_ids_2d_v80,
    locate_blackbox_fcd_v80,
    main,
    measure_instantiated_model_ledger_v80,
    qwen25_reference_pair_ledger_v80,
    run_a3_protected_closed_form_arm_v80,
    run_blackbox_recreation_probe_v80,
    run_self_test_v80,
    safe_norm_f64_v80,
    solve_spd_f64_v80,
    student_tiled_rollout_v80,
    symmetric_eigh_f64_v80,
    tiled_logsumexp_lm_head_v80,
    tiled_topk_and_tail_logp_v80,
    validate_live_hf_device_v80,
    verify_fact_corpus_integrity_v80,
    verify_probe_suite_integrity_v80,
)
from chord_v80.hub.run_provenance import build_run_provenance_v80, validate_run_provenance_v80

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLI_SCRIPT = _REPO_ROOT / "benchmarks" / "v7_0_transport" / "blackbox_recreation_v80.py"


def _make_auth_live_prov_v80(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> dict[str, Any]:
    """Build a schema-valid live provenance dict bound to a mocked active CUDA runtime."""
    cuda_rt = overrides.pop("runtime_cuda_live", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(cuda_rt))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1 if cuda_rt else 0)
    extra_d: dict[str, Any] = {
        "mode": "live_capability_eval",
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "integrity_verified": True,
        "splits_disjoint": True,
        "live_eval_attestation_token": "unminted_token",
    }
    if "extra" in overrides:
        extra_v = overrides.pop("extra")
    else:
        extra_v = extra_d
    rt_overrides = overrides.pop("runtime_overrides", {})
    kw: dict[str, Any] = {
        "source_paths": [_CLI_SCRIPT],
        "model_id": "Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        "model_revision": "a" * 40,
        "dataset_splits": {
            "heldout_eval": "0123456789abcdef" * 4,
            "protected_eval": "fedcba9876543210" * 4,
        },
        "argv": ["--live-hf", "--device", "cuda:0"],
        "entrypoint": "chord_v80.blackbox_recreation.cli",
        "seeds": {"live_seed": 2026},
        "extra": extra_v,
        "probe_packages": False,
    }
    kw.update(overrides)
    prov = build_run_provenance_v80(**kw)
    prov["runtime"]["cuda_available"] = True
    prov["runtime"]["gpu_count"] = 1
    prov["runtime"]["gpu_name"] = "NVIDIA L4"
    prov["runtime"]["gpu_total_vram_bytes"] = 24_000_000_000
    prov["runtime"].update(rt_overrides)
    return prov


def _sign_live_ev_v80(ev: dict[str, Any]) -> dict[str, Any]:
    from chord_v80.blackbox_recreation.estimators_and_gates import _mint_live_eval_attestation_token_v80

    out = dict(ev)
    prov = dict(out["run_provenance"])
    prov["extra"] = dict(prov["extra"])
    out["run_provenance"] = prov
    prov["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(out)
    return out


def test_numerics_p0_01_p0_02_p1_01_and_kl_data_processing_v80() -> None:
    """Close P0-01, P0-02, P1-01 and kill R1 mutants #1, #2, #3, #4."""
    assert binary_entropy_bits_v80(0.0) == 0.0
    assert binary_entropy_bits_v80(1.0) == 0.0
    assert abs(binary_entropy_bits_v80(0.5) - 1.0) < 1.0e-12
    for bad_p in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError):
            binary_entropy_bits_v80(bad_p)  # type: ignore[arg-type]

    # P1-01: safe_norm preserves NaN -> NaN, +inf -> +inf, extreme 2**500 / 2**-500, empty/zero -> 0.
    assert float(safe_norm_f64_v80(torch.empty((0,), dtype=torch.float64)).item()) == 0.0
    assert float(safe_norm_f64_v80(torch.zeros((4,), dtype=torch.float64)).item()) == 0.0
    assert math.isnan(float(safe_norm_f64_v80(torch.tensor([1.0, float("nan")], dtype=torch.float64)).item()))
    assert math.isinf(float(safe_norm_f64_v80(torch.tensor([1.0, float("inf")], dtype=torch.float64)).item()))
    n_big = float(safe_norm_f64_v80(torch.tensor([3.0 * (2.0**500), 4.0 * (2.0**500)], dtype=torch.float64)).item())
    assert abs(n_big / (5.0 * (2.0**500)) - 1.0) < 1.0e-12
    n_sml = float(safe_norm_f64_v80(torch.tensor([3.0 * (2.0**-500), 4.0 * (2.0**-500)], dtype=torch.float64)).item())
    assert abs(n_sml / (5.0 * (2.0**-500)) - 1.0) < 1.0e-12

    # P0-01: Default SPD solver MUST reject asymmetric 1e308 matrix with accurate sym_defect (~0.0706)!
    a_big_asym = 1.0e308 * torch.tensor(
        [[1.0, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    b_big = 1.0e308 * torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float64)
    res_ba = solve_spd_f64_v80(a_big_asym, b_big)
    assert res_ba["ok"] is False and abs(res_ba["sym_defect"] - 0.07062268) < 1.0e-4

    # P1-01: Unconverged Jacobi (max_sweeps=1 on indefinite [[1,0.71,0.71],...]) MUST be rejected!
    g_indef = torch.tensor([[1.0, 0.71, 0.71], [0.71, 1.0, 0.0], [0.71, 0.0, 1.0]], dtype=torch.float64)
    assert solve_spd_f64_v80(g_indef, torch.empty((3, 0), dtype=torch.float64), max_sweeps=1)["ok"] is False
    assert solve_spd_f64_v80(g_indef, torch.empty((3, 0), dtype=torch.float64))["ok"] is False

    # Spectral reconstruction + rank-1 singular + empty-RHS negative-definite + arg validation.
    ev0, vec0, ok0 = symmetric_eigh_f64_v80(torch.empty((0, 0), dtype=torch.float64))
    assert ev0.shape == (0,) and vec0.shape == (0, 0) and bool(ok0.item())
    ev1, vec1, ok1 = symmetric_eigh_f64_v80(torch.tensor([[7.5]], dtype=torch.float64))
    assert float(ev1[0].item()) == 7.5 and float(vec1[0, 0].item()) == 1.0 and bool(ok1.item())
    torch.manual_seed(17)
    x5 = torch.randn((5, 5), dtype=torch.float64)
    a5 = x5 @ x5.transpose(0, 1)
    ev5, vec5, ok5 = symmetric_eigh_f64_v80(a5)
    assert bool(ok5.item())
    assert float((vec5 @ torch.diag(ev5) @ vec5.transpose(0, 1) - a5).abs().max().item()) < 1.0e-11
    assert (
        solve_spd_f64_v80(
            torch.tensor([[16.0, 12.0], [12.0, 9.0]], dtype=torch.float64),
            torch.tensor([[16.0], [12.0]], dtype=torch.float64),
        )["ok"]
        is False
    )
    assert (
        solve_spd_f64_v80(-torch.eye(2, dtype=torch.float64), torch.empty((2, 0), dtype=torch.float64))["ok"] is False
    )
    assert solve_spd_f64_v80(torch.eye(2, dtype=torch.float64), torch.empty((2, 0), dtype=torch.float64))["ok"] is True
    assert solve_spd_f64_v80(torch.empty((0, 0)), torch.empty((0, 1)))["ok"] is False
    for bad_s in (
        lambda: symmetric_eigh_f64_v80(torch.zeros((2, 3))),
        lambda: symmetric_eigh_f64_v80(torch.eye(2), max_sweeps=0),
        lambda: symmetric_eigh_f64_v80(torch.eye(2), conv_tol=0.0),
        lambda: solve_spd_f64_v80(torch.zeros((2, 3)), torch.zeros((2, 1))),
        lambda: solve_spd_f64_v80(torch.eye(2), torch.zeros((3, 1))),
        lambda: solve_spd_f64_v80(torch.eye(2), torch.ones((2, 1)), rel_spd_tol=0.0),
        lambda: solve_spd_f64_v80(torch.eye(2), torch.ones((2, 1)), max_rel_residual=0.0),
        lambda: has_duplicate_ids_2d_v80(torch.zeros((2,))),
    ):
        with pytest.raises(ValueError):
            bad_s()

    # P0-02: Coarsened KL exactness on +1e16 shift, [0,-2] vs [0,-40] K=1 (4.402783), 1e-10 perturbation,
    # strict negative/>1 tail rejection, duplicate ID rejection, exact +inf on zero support, AND kills mutants #3 & #4!
    # Case A: teacher [0, -2] vs student [0, -40], K=1 via tiled_topk_and_tail_logp_v80
    h0 = torch.zeros((1, 2), dtype=torch.float64)
    w0 = torch.zeros((2, 2), dtype=torch.float64)
    t_tea = tiled_topk_and_tail_logp_v80(
        h0, w0, torch.tensor([[0]], dtype=torch.int64), lm_bias=torch.tensor([0.0, -2.0], dtype=torch.float64), tile_v=1
    )
    t_stu = tiled_topk_and_tail_logp_v80(
        h0,
        w0,
        torch.tensor([[0]], dtype=torch.int64),
        lm_bias=torch.tensor([0.0, -40.0], dtype=torch.float64),
        tile_v=1,
    )
    kl_dp = coarsened_topk_kl_tv_f64_v80(
        t_tea["topk_logp"],
        torch.exp(t_tea["tail_logp"]),
        t_stu["topk_logits"],
        t_stu["logz"],
        student_tail_logp=t_stu["tail_logp"],
    )
    assert bool(kl_dp["valid"][0].item()) is True
    assert abs(float(kl_dp["kl_forward"][0].item()) - 4.40278349) < 1.0e-5
    # Reverse KL != forward KL (kills mutant #4) AND forward OTHER contributes > 4.0 (kills mutant #3)!
    assert abs(float(kl_dp["kl_forward"][0].item()) - float(kl_dp["kl_reverse"][0].item())) > 1.0

    # Case B: 1e-10 logit perturbation (exact forward KL ~= 1.248e-21, zero cancellation!).
    t_p0 = tiled_topk_and_tail_logp_v80(
        h0, w0, torch.tensor([[0]], dtype=torch.int64), lm_bias=torch.tensor([0.0, 0.0], dtype=torch.float64), tile_v=1
    )
    t_p1 = tiled_topk_and_tail_logp_v80(
        h0,
        w0,
        torch.tensor([[0]], dtype=torch.int64),
        lm_bias=torch.tensor([0.0, 1.0e-10], dtype=torch.float64),
        tile_v=1,
    )
    kl_tiny = coarsened_topk_kl_tv_f64_v80(
        t_p0["topk_logp"],
        torch.exp(t_p0["tail_logp"]),
        t_p1["topk_logits"],
        t_p1["logz"],
        student_tail_logp=t_p1["tail_logp"],
    )
    assert abs(float(kl_tiny["kl_forward"][0].item()) - 1.25e-21) < 1.0e-22

    # Case C: Reject negative/gt-1 tail mass, duplicate IDs, and return exact +inf on zero support!
    lp_u = torch.log(torch.tensor([[0.5]], dtype=torch.float64))
    bad_neg = coarsened_topk_kl_tv_f64_v80(
        lp_u, torch.tensor([-1.0e-9], dtype=torch.float64), lp_u, torch.zeros((1,), dtype=torch.float64)
    )
    assert bad_neg["valid"].tolist() == [False]
    # Exact +inf when teacher tail=0.5 > 0 and student tail_logp=-inf (zero support)
    inf_kl = coarsened_topk_kl_tv_f64_v80(
        lp_u,
        torch.tensor([0.5], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros((1,), dtype=torch.float64),
        student_tail_logp=torch.tensor([-float("inf")], dtype=torch.float64),
    )
    assert math.isinf(float(inf_kl["kl_forward"][0].item())) and not bool(inf_kl["finite_kl"][0].item())
    with pytest.raises(ValueError, match="duplicate"):
        coarsened_topk_kl_tv_f64_v80(
            torch.log(torch.tensor([[0.4, 0.4]], dtype=torch.float64)),
            torch.tensor([0.2], dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((1,), dtype=torch.float64),
            topk_ids=torch.tensor([[3, 3]], dtype=torch.int64),
        )
    for bad_kl in (
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((2,)), torch.zeros((2,)), torch.zeros((2, 2)), torch.zeros((2,))
        ),
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((2, 2)), torch.zeros((2,)), torch.zeros((2, 3)), torch.zeros((2,))
        ),
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((0, 2)), torch.zeros((0,)), torch.zeros((0, 2)), torch.zeros((0,))
        ),
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((2, 2)), torch.zeros((3,)), torch.zeros((2, 2)), torch.zeros((2,))
        ),
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((2, 2)),
            torch.zeros((2,)),
            torch.zeros((2, 2)),
            torch.zeros((2,)),
            student_tail_logp=torch.zeros((3,)),
        ),
        lambda: coarsened_topk_kl_tv_f64_v80(
            torch.zeros((2, 2)),
            torch.zeros((2,)),
            torch.zeros((2, 2)),
            torch.zeros((2,)),
            topk_ids=torch.zeros((2, 3), dtype=torch.int64),
        ),
    ):
        with pytest.raises(ValueError):
            bad_kl()

    assert extract_bool_v80(torch.tensor(True)) is True and extract_float_v80(torch.tensor(2.5)) == 2.5


def test_ledgers_p0_04_p1_04_p1_05_and_mutants_5_6_v80() -> None:
    """Close P1-04, P1-05, P0-04 vocab disjointness, and kill R1 mutants #5 & #6."""
    ref = qwen25_reference_pair_ledger_v80()
    assert ref["teacher_params"] == QWEN25_7B_EXACT_PARAMS_V80
    assert ref["teacher_linear_params"] == QWEN25_7B_EXACT_LINEAR_PARAMS_V80
    assert ref["teacher_decode_flops_per_token"] == 2 * QWEN25_7B_EXACT_LINEAR_PARAMS_V80  # kills mutant #5!
    assert ref["student_params"] == QWEN25_1P5B_EXACT_PARAMS_V80
    assert ref["student_linear_params"] == QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80
    assert ref["student_decode_flops_per_token"] == 2 * QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80
    assert ref["l4_usable_vram_bytes"] == L4_USABLE_VRAM_BYTES_V80

    # P1-04: Overlapping storage views charged exact merged byte footprint (42 B, NOT 78 B!).
    class _OverlapMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            buf = torch.zeros(21, dtype=torch.bfloat16)  # 42 bytes total
            self.p1 = torch.nn.Parameter(buf[:20])  # 40 bytes
            self.p2 = torch.nn.Parameter(buf[2:])  # 38 bytes overlapping
            self.empty = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
            self.lin = torch.nn.Linear(4, 3, bias=True).to(torch.bfloat16)

    om = _OverlapMod()
    led = measure_instantiated_model_ledger_v80(om)
    # 42 B (merged p1+p2) + 24 B (lin.weight) + 6 B (lin.bias) = 72 B; linear FLOPs = 2 * 12 = 24
    assert led["weight_bytes"] == 72 and led["decode_flops_per_token"] == 24
    with pytest.raises(ValueError):
        measure_instantiated_model_ledger_v80("not_a_module")  # type: ignore[arg-type]

    # Exact VRAM equality (peak == budget) MUST be admitted (kills mutant #6)!
    adm_eq = check_l4_memory_admission_v80(
        teacher_bytes=100, student_bytes=50, workspace_bytes=20, mode="phase_separated", vram_budget_bytes=120
    )
    assert adm_eq["admitted"] is True and adm_eq["headroom_bytes"] == 0
    for bad_adm in (
        lambda: check_l4_memory_admission_v80(teacher_bytes=0, student_bytes=10, workspace_bytes=0),
        lambda: check_l4_memory_admission_v80(teacher_bytes=10, student_bytes=10, workspace_bytes=-1),
        lambda: check_l4_memory_admission_v80(
            teacher_bytes=10,
            student_bytes=10,
            workspace_bytes=0,
            mode="coresident_inference",
            optimizer_state_multiplier=2,
        ),
        lambda: check_l4_memory_admission_v80(
            teacher_bytes=10,
            student_bytes=10,
            workspace_bytes=0,
            mode="coresident_dense_optimizer",
            optimizer_state_multiplier=1,
        ),
        lambda: check_l4_memory_admission_v80(teacher_bytes=10, student_bytes=10, workspace_bytes=0, mode="unknown"),
    ):
        with pytest.raises(ValueError):
            bad_adm()

    # P0-04: CommonVocabMappingV80 keeps OTHER strictly disjoint from pad_token_id!
    vm = CommonVocabMappingV80(152_064, 151_936, 151_936, eos_token_id=151_645, pad_token_id=151_643)
    assert vm.num_common_events == 151_937
    c_ids = vm.map_teacher_ids_to_common(torch.tensor([0, 151_935, 151_936, 152_063], dtype=torch.int64))
    assert c_ids.tolist() == [0, 151_935, 151_936, 151_936]
    assert vm.is_shared_event(c_ids).tolist() == [True, True, False, False]
    assert vm.map_shared_common_ids_to_student(c_ids[:2]).tolist() == [0, 151_935]
    with pytest.raises(ValueError, match="OTHER"):
        vm.map_shared_common_ids_to_student(c_ids)
    for bad_vm in (
        lambda: CommonVocabMappingV80(10, 10, 11, 0, 1),
        lambda: CommonVocabMappingV80(10, 10, 10, 10, 1),
        lambda: vm.map_teacher_ids_to_common(torch.tensor([0.0])),
        lambda: vm.map_teacher_ids_to_common(torch.tensor([152_064], dtype=torch.int64)),
        lambda: vm.is_shared_event(torch.tensor([0.0])),
        lambda: vm.map_shared_common_ids_to_student(torch.tensor([0.0])),
    ):
        with pytest.raises(ValueError):
            bad_vm()

    # P1-05: Exact standard binary Fano (27.807191 bits), chance boundary continuity & Zipf beta=1.001 no OverflowError.
    f_bin = compute_fano_fact_bits_lower_bound_v80(num_facts=100, alphabet_size=2, target_retention=0.80)
    assert abs(float(f_bin["shannon_bits_lower_bound"]) - 27.80719051126377) < 1.0e-9
    f_ch = compute_fano_fact_bits_lower_bound_v80(num_facts=100, alphabet_size=4, target_retention=0.25)
    assert f_ch["shannon_bits_lower_bound"] == 0.0 and f_ch["erasure_bits_exact"] == 0.0
    for bad_f in (
        lambda: compute_fano_fact_bits_lower_bound_v80(num_facts=10, alphabet_size=1, target_retention=0.9),
        lambda: compute_fano_fact_bits_lower_bound_v80(num_facts=10, alphabet_size=4, target_retention=1.5),
        lambda: compute_fano_fact_bits_lower_bound_v80(
            num_facts=10, alphabet_size=2, target_retention=0.8, baseline_retention=0.0
        ),
    ):
        with pytest.raises(ValueError):
            bad_f()
    k_ov = compute_50_80_95_knee_ledger_v80(zipf_beta=1.001, d_inf_floor=0.0)
    assert k_ov["ratio_overflowed"] is True and k_ov["passive_ratio_50_to_95"] is None
    k_hi = compute_50_80_95_knee_ledger_v80(zipf_beta=2.0, d_inf_floor=0.25)
    assert k_hi["feasible_80"] is False and k_hi["feasible_95"] is False
    with pytest.raises(ValueError):
        compute_50_80_95_knee_ledger_v80(zipf_beta=1.0)
    with pytest.raises(ValueError):
        compute_50_80_95_knee_ledger_v80(zipf_beta=2.0, d_inf_floor=0.5)


def test_sealed_oracle_p0_03_p0_04_p1_03_and_mutants_11_12_v80() -> None:
    """Close P0-03, P0-04, P1-03 and kill R1 mutants #8, #9, #10, #11, #12."""
    vm = CommonVocabMappingV80(40, 32, 32, eos_token_id=0, pad_token_id=1)
    teacher = MiniCausalLMV80(vocab_size=40, d_model=12, d_ff=24, num_layers=1).eval()
    prompts = torch.randint(2, 32, (2, 4), dtype=torch.int64)

    # Exact codec round-trip for O2 probability grid (on-grid, sums to 1.0 identically!).
    p_in = torch.tensor([[0.55, 0.30, 0.10], [0.999, 0.0005, 0.0]], dtype=torch.float64)
    qi, ti = encode_o2_prob_grid_v80(p_in, quant_bits=8)
    lp_q, tail_q = decode_o2_prob_grid_v80(qi, ti, quant_bits=8)
    p_dec = torch.where(torch.isfinite(lp_q), torch.exp(lp_q), torch.zeros_like(lp_q))
    assert float((p_dec.sum(dim=-1) + tail_q - 1.0).abs().max().item()) < 1.0e-12
    with pytest.raises(ValueError):
        encode_o2_prob_grid_v80(p_in, quant_bits=1)
    with pytest.raises(ValueError):
        decode_o2_prob_grid_v80(qi, ti, quant_bits=17)

    # P0-03 & Mutant #11: Sealed oracle has ZERO callable teacher/step attributes!
    calls_exec = [0]

    def _counting_teacher(x: Tensor) -> Tensor:
        calls_exec[0] += 1
        return teacher(x)

    o2 = SealedTeacherOracleV80(
        _counting_teacher, vm, channel="O2", top_k=4, quant_bits=8, budget=OracleBudgetV80(max_calls=2)
    )
    assert not any(callable(v) for v in vars(o2).values())
    r2a = o2.query(prompts, max_new_tokens=2, greedy=True)
    c_after_1 = calls_exec[0]
    # P1-03: Repeated identical greedy query returns cached response with 0 new teacher calls!
    r2b = o2.query(prompts, max_new_tokens=2, greedy=True)
    assert r2b.from_cache is True and calls_exec[0] == c_after_1 and o2.meter.cache_hits == 1 and o2.meter.calls == 1
    assert torch.equal(r2a.generated_ids, r2b.generated_ids)

    # P1-03: Malformed teacher response does NOT charge the meter!
    o_nan = SealedTeacherOracleV80(
        lambda x: torch.full((x.shape[0], x.shape[1], 40), float("nan")),
        vm,
        channel="O1",
        budget=OracleBudgetV80(max_calls=2),
    )
    with pytest.raises(ValueError, match="non-finite"):
        o_nan.query(prompts, max_new_tokens=1)
    assert o_nan.meter.calls == 0 and o_nan.meter.wire_bits == 0

    # P1-03: Rationale token counting respects rationale_end_token_id delimiter!
    o3_rat = SealedTeacherOracleV80(
        teacher.forward, vm, channel="O3", rationale_end_token_id=int(r2a.generated_ids[0, 0].item())
    )
    r_rat = o3_rat.query(prompts, max_new_tokens=2, include_rationale=True, greedy=True)
    assert 1 <= r_rat.rationale_tokens <= r_rat.output_tokens

    # P0-04: Exact 2-step sequence enumeration (teacher fwd KL, student rev KL & exact +inf support mismatch)!
    vm2 = CommonVocabMappingV80(3, 2, 2, eos_token_id=0, pad_token_id=1)
    ev_sup = HeldOutEvaluatorV80(
        lambda x: (
            torch.log(torch.tensor([0.25, 0.25, 0.5], dtype=torch.float64))
            .view(1, 1, 3)
            .expand(x.shape[0], x.shape[1], 3)
        ),
        vm2,
    )
    div_inf = ev_sup.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 2), dtype=torch.float64),
        torch.tensor([[0, 0]], dtype=torch.int64),
        prompt_len=1,
    )
    assert math.isinf(div_inf["mean_seq_kl_forward"]) and div_inf["support_mismatch"] is True

    # Mutant #12: Sequence KL MUST sum across steps (== 2 * single-step KL on stationary 2-step sequences)!
    vm_eq = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)
    t_logits = torch.log(torch.tensor([0.8, 0.2], dtype=torch.float64))
    s_logits = torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64))
    ev_st = HeldOutEvaluatorV80(lambda x: t_logits.view(1, 1, 2).expand(x.shape[0], x.shape[1], 2), vm_eq)
    div_2step = ev_st.evaluate_sequence_divergence(
        lambda x: s_logits.view(1, 1, 2).expand(x.shape[0], x.shape[1], 2),
        torch.tensor([[0, 0, 1]], dtype=torch.int64),
        prompt_len=1,
        student_sequences=torch.tensor([[0, 1, 0]], dtype=torch.int64),
    )
    exp_step_fwd = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    assert abs(div_2step["mean_seq_kl_forward"] - 2.0 * exp_step_fwd) < 1.0e-11
    assert div_2step["reverse_kl_on_student_prefixes"] is True

    # Remaining oracle/meter/tiled_vocab validation coverage.
    assert effective_vocab_tile_v80(23, 32) == 22 and effective_vocab_tile_v80(1, 32) == 1
    with pytest.raises(ValueError):
        effective_vocab_tile_v80(10, 0)
    assert compute_wire_bits_v80(channel="O1", vocab_size=32, output_tokens=4) == 24
    for bad_w in (
        lambda: compute_wire_bits_v80(channel="O9", vocab_size=32, output_tokens=4),
        lambda: compute_wire_bits_v80(channel="O1", vocab_size=1, output_tokens=4),
        lambda: compute_wire_bits_v80(channel="O1", vocab_size=32, output_tokens=-1),
        lambda: compute_wire_bits_v80(channel="O2", vocab_size=32, output_tokens=4, top_k=0),
        lambda: compute_wire_bits_v80(channel="O2", vocab_size=32, output_tokens=4, top_k=2, quant_bits=0),
        lambda: OracleBudgetV80(max_calls=0),
        lambda: OracleMeterV80("O9"),
        lambda: SealedTeacherOracleV80("bad", vm, channel="O1"),  # type: ignore[arg-type]
        lambda: SealedTeacherOracleV80(teacher.forward, vm, channel="O9"),
        lambda: SealedTeacherOracleV80(teacher.forward, vm, channel="O2", top_k=0),
        lambda: SealedTeacherOracleV80(teacher.forward, vm, channel="O2", quant_bits=1),
        lambda: SealedTeacherOracleV80(teacher.forward, vm, channel="O2", temperature=0.0),
    ):
        with pytest.raises(ValueError):
            bad_w()
    m_chk = OracleMeterV80("O1", budget=OracleBudgetV80(max_calls=1, max_output_tokens=2, max_wire_bits=10))
    with pytest.raises(ValueError):
        m_chk.check_budget_available(calls=-1, output_tokens=0, wire_bits=0)
    with pytest.raises(BudgetExceededError):
        m_chk.check_budget_available(calls=1, output_tokens=3, wire_bits=0)
    with pytest.raises(BudgetExceededError):
        m_chk.check_budget_available(calls=1, output_tokens=1, wire_bits=11)
    with pytest.raises(ValueError):
        m_chk._charge(prompt_tokens=1, output_tokens=2, rationale_tokens=3, wire_bits=2, query_kind="passive")
    h_t = torch.randn((3, 5), dtype=torch.float64)
    w_t = torch.randn((12, 5), dtype=torch.float64)
    b_t = torch.randn((12,), dtype=torch.float64)
    assert (
        float(
            (tiled_logsumexp_lm_head_v80(h_t, w_t, b_t, tile_v=5) - torch.logsumexp(h_t @ w_t.T + b_t, dim=-1))
            .abs()
            .max()
            .item()
        )
        < 1.0e-12
    )
    for bad_tv in (
        lambda: tiled_logsumexp_lm_head_v80(h_t.unsqueeze(0), w_t),
        lambda: tiled_logsumexp_lm_head_v80(h_t, torch.randn((12, 4))),
        lambda: tiled_topk_and_tail_logp_v80(h_t.unsqueeze(0), w_t, torch.zeros((3, 2), dtype=torch.int64)),
        lambda: tiled_topk_and_tail_logp_v80(h_t, torch.randn((12, 4)), torch.zeros((3, 2), dtype=torch.int64)),
        lambda: tiled_topk_and_tail_logp_v80(h_t, w_t, torch.zeros((3, 2), dtype=torch.float32)),
        lambda: tiled_topk_and_tail_logp_v80(h_t, w_t, torch.full((3, 2), 99, dtype=torch.int64)),
        lambda: tiled_topk_and_tail_logp_v80(h_t, w_t, torch.zeros((3, 2), dtype=torch.int64)),
    ):
        with pytest.raises(ValueError):
            bad_tv()


def test_pullback_p0_05_p1_06_p2_01_and_mutants_13_14_v80() -> None:
    """Close P0-05 (shift-invariant fisherPull + autograd parity), P1-06, P2-01 and kill mutants #13 & #14."""
    # P0-05: Shift-invariance [1,2] vs [2,3] -> exact 0.25 (kills mutant #13 doubled Fisher!).
    h0 = torch.zeros((1, 1), dtype=torch.float64)
    for rows in ([[1.0], [2.0]], [[2.0], [3.0]]):
        fp = compute_behavioral_fisher_pullback_v80(
            h0, torch.tensor(rows, dtype=torch.float64), torch.tensor([[0]], dtype=torch.int64), tile_v=1
        )
        assert fp["psd_valid"] is True and abs(float(fp["fisher_pullback"][0, 0].item()) - 0.25) < 1.0e-12

    # P0-05: Exact agreement with autograd Jacobian-pulled coarsened categorical Fisher on biased random model!
    torch.manual_seed(21)
    h_r = torch.randn((4, 5), dtype=torch.float64)
    w_r = torch.randn((11, 5), dtype=torch.float64)
    b_r = torch.randn((11,), dtype=torch.float64)
    ids_r = torch.tensor([[0, 2, 5], [1, 3, 7], [2, 4, 8], [0, 6, 9]], dtype=torch.int64)
    fp_r = compute_behavioral_fisher_pullback_v80(h_r, w_r, ids_r, student_lm_bias=b_r, tile_v=4)
    g_auto = torch.zeros((5, 5), dtype=torch.float64)
    for m in range(4):
        hm = h_r[m].clone().requires_grad_(True)
        probs = torch.softmax(hm @ w_r.T + b_r, dim=-1)
        sel = ids_r[m]
        p_ev = torch.cat([probs[sel], (1.0 - probs[sel].sum()).unsqueeze(0)])
        for c in range(4):
            grad_c = torch.autograd.grad(torch.log(p_ev[c]), hm, retain_graph=True)[0]
            g_auto += float(p_ev[c].item()) * torch.outer(grad_c, grad_c)
    g_auto /= 4.0
    assert float((fp_r["fisher_pullback"] - g_auto).abs().max().item()) < 1.0e-12

    # P0-05: Scale-invariant d_eff_fisher at 1e-100 and 1e100!
    for sc in (1.0e-100, 1.0e100):
        fp_sc = compute_behavioral_fisher_pullback_v80(
            h0, sc * torch.tensor([[1.0], [2.0]], dtype=torch.float64), torch.tensor([[0]], dtype=torch.int64), tile_v=1
        )
        assert fp_sc["psd_valid"] is True and abs(fp_sc["d_eff_fisher"] - 1.0) < 1.0e-12

    # P1-06 & Mutant #14: ill-conditioned diag(1, 1e-6) retained; rank-deficient wide H zeros nullspace!
    f_ill = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0, 1.0e-6], dtype=torch.float64)), torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    )
    assert f_ill["frozen95_feasible"] is True and abs(f_ill["rho_zb"] - 1.0) < 1.0e-9 and f_ill["cert_valid"] is True
    f_trunc = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0, 1.0e-6], dtype=torch.float64)),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        rel_sv_tol=1.0e-4,
    )
    assert f_trunc["truncated_positive_modes"] is True and f_trunc["cert_valid"] is False
    # Wide rank-1 H [3, 5] with orthogonal Y -> rho_zb == 0.0 (kills mutant #14 retaining wide nullspace!).
    h_w_r1 = torch.zeros((3, 5), dtype=torch.float64)
    h_w_r1[0, 0] = 1.0
    f_w_orth = detect_frozen95_feasibility_v80(h_w_r1, torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64))
    assert f_w_orth["frozen95_feasible"] is False and f_w_orth["rho_zb"] < 1.0e-12

    # P2-01: Protected ridge sample-normalized (1/3) vs unnormalized (1/2) exact closed-form match!
    ha = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    dy = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    hp = torch.tensor([[1.0]], dtype=torch.float64)
    r_norm = fit_protected_blackbox_ridge_v80(
        ha, dy, h_prot=hp, lambda_prot=1.0, lambda_ridge=1.0, normalize_by_samples=True
    )
    r_raw = fit_protected_blackbox_ridge_v80(
        ha, dy, h_prot=hp, lambda_prot=1.0, lambda_ridge=1.0, normalize_by_samples=False
    )
    assert abs(float(r_norm["delta_w"][0, 0].item()) - 1.0 / 3.0) < 1.0e-12
    assert abs(float(r_raw["delta_w"][0, 0].item()) - 0.5) < 1.0e-12


def test_fcd_gkd_p0_06_p0_07_p1_07_p1_08_p1_09_and_mutants_17_19_20_v80() -> None:
    """Close P0-06, P0-07, P1-07, P1-08, P1-09 and kill R1 mutants #17, #19, #20."""
    # P0-06: Exact FP64 autograd parity on BOTH loss AND ALL rows (selected & non-selected!) for SFT, fwd KL & rev KL!
    h_u = torch.tensor([[1.0, 0.5], [-0.4, 0.8]], dtype=torch.float64)
    w_init = torch.tensor([[0.2, -0.1], [-0.3, 0.4], [0.1, 0.2], [-0.2, -0.3]], dtype=torch.float64)
    ids_b = torch.tensor([[0], [2]], dtype=torch.int64)
    p_b = torch.tensor([[0.6], [0.5]], dtype=torch.float64)
    tail_b = torch.tensor([0.4, 0.5], dtype=torch.float64)
    lp_b = torch.log(p_b)

    for mode in ("sft", "forward_kl", "reverse_kl"):
        head = torch.nn.Linear(2, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            head.weight.copy_(w_init)
        w_ref = w_init.clone().requires_grad_(True)
        probs = torch.softmax(h_u @ w_ref.T, dim=-1)
        if mode == "sft":
            loss_ref = -torch.log(probs[torch.arange(2), ids_b[:, 0]]).mean()
        else:
            q_sel = probs.gather(1, ids_b)
            q_o = 1.0 - q_sel.sum(dim=-1)
            if mode == "forward_kl":
                loss_ref = (p_b * (lp_b - torch.log(q_sel))).sum(dim=-1) + tail_b * (torch.log(tail_b) - torch.log(q_o))
            else:
                loss_ref = (q_sel * (torch.log(q_sel) - lp_b)).sum(dim=-1) + q_o * (torch.log(q_o) - torch.log(tail_b))
            loss_ref = loss_ref.mean()
        loss_ref.backward()
        assert w_ref.grad is not None
        expected_w = w_init - 0.5 * w_ref.grad

        res = apply_on_policy_gkd_step_v80(
            h_u,
            head,
            target_ids=ids_b[:, 0],
            topk_common_ids=ids_b,
            topk_logp_q=lp_b,
            tail_mass=tail_b,
            lr=0.5,
            mode=mode,
            tile_v=2,
        )
        assert res["ok"] is True
        assert abs(res["loss"] - float(loss_ref.item())) < 1.0e-12
        assert (
            float((head.weight.detach() - expected_w).abs().max().item()) < 1.0e-12
        )  # exact ALL-row parity & kills mutant #17!

    # P0-07: Corrupted supervision (+inf logp, NaN/inf tail, duplicate IDs, missing KL supervision) NEVER commits!
    head_c = torch.nn.Linear(2, 4, bias=False, dtype=torch.float64)
    w_snap = head_c.weight.detach().clone()
    for bad_lp, bad_tail in (
        (torch.tensor([[float("inf")], [-0.5]], dtype=torch.float64), tail_b),
        (lp_b, torch.tensor([float("nan"), 0.5], dtype=torch.float64)),
        (lp_b, torch.tensor([float("inf"), 0.5], dtype=torch.float64)),
        (lp_b, torch.tensor([-0.1, 0.5], dtype=torch.float64)),
    ):
        out_bad = apply_on_policy_gkd_step_v80(
            h_u, head_c, topk_common_ids=ids_b, topk_logp_q=bad_lp, tail_mass=bad_tail, mode="forward_kl", tile_v=2
        )
        assert out_bad["ok"] is False and torch.equal(head_c.weight.detach(), w_snap)
    with pytest.raises(ValueError, match="no SFT fallback"):
        apply_on_policy_gkd_step_v80(h_u, head_c, target_ids=ids_b[:, 0], mode="forward_kl")
    with pytest.raises(ValueError, match="duplicate"):
        apply_on_policy_gkd_step_v80(
            h_u,
            head_c,
            topk_common_ids=torch.tensor([[1, 1], [2, 3]], dtype=torch.int64),
            topk_logp_q=torch.log(torch.tensor([[0.4, 0.4], [0.4, 0.4]], dtype=torch.float64)),
            tail_mass=torch.tensor([0.2, 0.2], dtype=torch.float64),
            mode="forward_kl",
        )

    # P1-07 & P1-03: FCD probes ALL positions (catches pos 1 of H=4!), skips CF when identical, atomic budget!
    vm_f = CommonVocabMappingV80(8, 8, 8, eos_token_id=0, pad_token_id=1)

    def _const_teacher(x: Tensor) -> Tensor:
        out = torch.full((x.shape[0], x.shape[1], 8), -5.0, dtype=torch.float32)
        out[:, :, 3] = 5.0  # always predicts token 3
        return out

    o3_tight = SealedTeacherOracleV80(_const_teacher, vm_f, channel="O3", budget=OracleBudgetV80(max_calls=3))
    with pytest.raises(BudgetExceededError):
        locate_blackbox_fcd_v80(
            o3_tight, torch.ones((2, 2), dtype=torch.int64), torch.full((2, 4), 3, dtype=torch.int64)
        )
    assert o3_tight.meter.calls == 0  # atomic reservation burned 0 calls!

    o3_exact = SealedTeacherOracleV80(_const_teacher, vm_f, channel="O3", budget=OracleBudgetV80(max_calls=12))
    # Diverges ONLY at position 1 of H=4!
    stu_div1 = torch.tensor([[3, 7, 3, 3], [3, 3, 3, 3]], dtype=torch.int64)
    fcd1 = locate_blackbox_fcd_v80(o3_exact, torch.ones((2, 2), dtype=torch.int64), stu_div1, counterfactual_window=2)
    assert fcd1["any_diverged"] is True and fcd1["first_div_positions"].tolist() == [1, 4]
    assert len(fcd1["counterfactual_responses"]) == 1 and fcd1["counterfactual_responses"][0]["problem_idx"] == 0
    # Identical rollout -> any_diverged=False and 0 counterfactual calls!
    o3_same = SealedTeacherOracleV80(_const_teacher, vm_f, channel="O3", budget=OracleBudgetV80(max_calls=12))
    fcd_none = locate_blackbox_fcd_v80(
        o3_same, torch.ones((2, 2), dtype=torch.int64), torch.full((2, 4), 3, dtype=torch.int64)
    )
    assert (
        fcd_none["any_diverged"] is False
        and len(fcd_none["counterfactual_responses"]) == 0
        and o3_same.meter.counterfactual_calls == 0
    )

    # P1-08/P1-09 & Mutants #19/#20: dup checks, answer-sensitive digest, 128/128 exact B&B, exact payload bytes!
    c16 = build_independent_fact_corpus_v80(num_train=4, num_eval=128, alphabet_size=16, key_dim=12, seed=5)
    c256 = build_independent_fact_corpus_v80(num_train=4, num_eval=128, alphabet_size=256, key_dim=12, seed=5)
    assert c16.train_content_sha256 != c256.train_content_sha256  # answer-sensitive digest!
    dup_tr = type(c16)(**{**c16.__dict__, "train_keys": c16.train_keys[[0, 0, 1, 2]]})
    assert verify_fact_corpus_integrity_v80(dup_tr)["disjoint_verified"] is False
    cross_dup = type(c16)(**{**c16.__dict__, "eval_keys": torch.cat([c16.train_keys[:1], c16.eval_keys[1:]], dim=0)})
    assert verify_fact_corpus_integrity_v80(cross_dup)["disjoint_verified"] is False  # kills mutant #19!

    mem128 = ChordDyadicFactMemoryV80(c16.eval_keys, c16.eval_answers, block_size=4)
    q128 = mem128.query(c16.eval_keys, initial_blocks=2, exact_branch_and_bound=True)
    assert bool((q128["pred_answers"] == c16.eval_answers).all().item())  # 128/128 exact!
    # Exact FP64+bool payload bytes: unit+raw keys + key_valid + answers + centroids + radii (kills mutant #20!)
    assert mem128.memory_payload_bytes == 2 * 128 * 12 * 8 + 128 * 1 + 128 * 8 + 32 * 12 * 8 + 32 * 8
    # Owned compact backing storage (not oversized slice!)
    big_k = torch.randn((100, 8))
    mem_sl = ChordDyadicFactMemoryV80(big_k[:4], torch.arange(4, dtype=torch.int64), block_size=2)
    assert mem_sl.keys.untyped_storage().nbytes() == 4 * 8 * 8


def test_estimators_gates_p0_09_p1_10_p1_11_and_mutants_23_24_25_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close P0-09, P1-10, P1-11 and kill R1 mutants #21..#26, #28."""
    # P1-10: Single-cluster degeneracy warning & 1e308 overflow safety!
    b_single = cluster_bootstrap_ci_v80(
        torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([0, 0], dtype=torch.int64), n_resamples=20
    )
    assert b_single["degenerate_single_cluster"] is True
    b_big = cluster_bootstrap_ci_v80(
        torch.tensor([1.0e308, 1.0e308], dtype=torch.float64), torch.tensor([0, 1], dtype=torch.int64), n_resamples=20
    )
    assert math.isfinite(b_big["mean"]) and math.isfinite(b_big["ucb"])

    # P1-11: Analytical 1 - S(N) = 0.3 * N^(-1/2) -> exact beta=1.5 targeted & beta=2.0 passive; non-constant h_crit!
    pts_exact = [
        {"tokens": 0, "wire_bits": 0, "score": 0.40},
        {"tokens": 1, "wire_bits": 10, "score": 1.0 - 0.3 * (1.0**-0.5)},
        {"tokens": 4, "wire_bits": 40, "score": 1.0 - 0.3 * (4.0**-0.5)},
        {"tokens": 16, "wire_bits": 160, "score": 1.0 - 0.3 * (16.0**-0.5)},
    ]
    obs_t = estimate_recreation_observables_v80(
        pts_exact, d_eff_fisher=5.0, rho_zb=0.95, fcd_divergence_rate=0.1, horizon_len=10, acquisition_mode="targeted"
    )
    obs_p = estimate_recreation_observables_v80(
        pts_exact, d_eff_fisher=5.0, rho_zb=0.95, fcd_divergence_rate=0.5, horizon_len=10, acquisition_mode="passive"
    )
    assert abs(float(obs_t["beta_zipf"]) - 1.5) < 1.0e-12 and abs(float(obs_p["beta_zipf"]) - 2.0) < 1.0e-12
    assert float(obs_t["h_crit"]) > float(obs_p["h_crit"]) > 0.0  # h_crit strictly decreases with div_rate!
    # Unidentifiable flat curve -> beta_zipf is None (never defaults to 2.0!)
    pts_flat = [
        {"tokens": 0, "wire_bits": 0, "score": 0.5},
        {"tokens": 10, "wire_bits": 10, "score": 0.5},
        {"tokens": 20, "wire_bits": 20, "score": 0.5},
    ]
    obs_flat = estimate_recreation_observables_v80(
        pts_flat, d_eff_fisher=1.0, rho_zb=0.5, fcd_divergence_rate=0.0, horizon_len=4
    )
    assert obs_flat["slope_identifiable"] is False and obs_flat["beta_zipf"] is None and obs_flat["h_crit"] is None
    for bad_l in (
        [{"tokens": 10, "wire_bits": 10, "score": 0.5}, {"tokens": 20, "wire_bits": 20, "score": 0.6}],  # no 0 baseline
        [
            {"tokens": 0, "wire_bits": 0, "score": 0.5},
            {"tokens": 10, "wire_bits": 20, "score": 0.6},
            {"tokens": 10, "wire_bits": 30, "score": 0.7},
        ],  # dup tokens
        [
            {"tokens": 0, "wire_bits": 0, "score": 0.5},
            {"tokens": 10, "wire_bits": 20, "score": 0.6},
            {"tokens": 20, "wire_bits": 10, "score": 0.7},
        ],  # dec bits
    ):
        with pytest.raises(ValueError):
            estimate_recreation_observables_v80(
                bad_l, d_eff_fisher=1.0, rho_zb=0.5, fcd_divergence_rate=0.2, horizon_len=4
            )

    # P0-09 & Mutants #23, #24, #25: Locked live gates reject bogus/missing tiers, synthetic flag, G0, G9, G10!
    req_tiers = ("math_prot", "code_prot")
    live_prov = _make_auth_live_prov_v80(monkeypatch)
    good_ev = {
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "required_protected_tiers": list(req_tiers),
        "run_provenance": live_prov,
        "all_solvers_ok": True,
        "all_certificates_valid": True,
        "active_token_speedup_80": 3.0,
        "active_token_speedup_95": 5.0,
        "o2_kl_improvement_matched_calls": 0.12,
        "o2_holds_under_bit_control": True,
        "zipf_slope_identifiable": True,
        "zipf_slope_rel_err": 0.10,
        "fcd_beats_matched_random": True,
        "zb_ceiling_pred_abs_err": 0.02,
        "parametric_respects_fano": True,
        "retrieval_fact_retention": 0.98,
        "protected_tier_regressions": {"math_prot": 0.01, "code_prot": 0.005},
        "full_seq_kl_forward_ucb": 0.004,
        "full_seq_kl_measured": True,
        "num_eval_sequences": 32,
        "seq_kl_ci_n_clusters": 8,
    }
    assert (
        evaluate_blackbox_recreation_gates_v80(_sign_live_ev_v80(good_ev), required_protected_tiers=req_tiers)[
            "verdict"
        ]
        == "PASS"
    )
    for fail_ovr in (
        {"all_solvers_ok": False},  # #23
        {"full_seq_kl_measured": False},  # #24
        {"protected_tier_regressions": {"math_prot": 0.05, "code_prot": 0.0}},  # #25
        {"zipf_slope_identifiable": False},
        {"seq_kl_ci_n_clusters": 1},
    ):
        ev_f = _sign_live_ev_v80({**good_ev, **fail_ovr})
        assert evaluate_blackbox_recreation_gates_v80(ev_f, required_protected_tiers=req_tiers)["verdict"] == "FAIL"
    for bad_ev in (
        dict(good_ev, protected_tier_regressions={"bogus": 0.0}),
        dict(good_ev, protected_tier_regressions={"math_prot": 0.0}),
        dict(good_ev, synthetic_verification_only=True),
        dict(good_ev, evaluation_mode="synthetic_smoke"),
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                bad_ev, required_protected_tiers=req_tiers, evaluation_mode="live_certified"
            )


def test_pipeline_p0_08_p0_10_p1_02_p1_12_p1_15_and_cli_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close P0-08, P0-10, P1-02 (linalg traps in tests/), P1-12, P1-15, kill mutant #27 & verify CLI."""
    # P1-02: Non-vacuous linalg & cholesky positive controls live in tests/ (zero .linalg AST in src/!).
    g_lin = FakeCudaGuardV80(forbid_cpu=False)
    with FakeTensorMode(allow_non_fake_inputs=True), g_lin:
        _ = torch.linalg.eigh(torch.eye(4, device="cuda", dtype=torch.float64))
    assert any("linalg" in v for v in g_lin.violations)
    g_chol = FakeCudaGuardV80(forbid_cpu=False)
    with FakeTensorMode(allow_non_fake_inputs=True), g_chol:
        _ = torch.linalg.cholesky(torch.eye(4, device="cuda", dtype=torch.float64))
    assert any("cholesky" in v for v in g_chol.violations)

    # P1-15: BF16 causal mask at pos 256..259 MUST have EXACT 0.0 future-token leakage!
    torch.manual_seed(1)
    bf_lm = MiniCausalLMV80(vocab_size=32, d_model=8, d_ff=16, num_layers=1, dtype=torch.bfloat16).eval()
    x1 = torch.randint(0, 32, (1, 260), dtype=torch.int64)
    x2 = x1.clone()
    x2[0, 257] = (x2[0, 257] + 1) % 32
    y1, y2 = bf_lm(x1), bf_lm(x2)
    assert float((y1[:, :257, :] - y2[:, :257, :]).abs().max().item()) == 0.0

    # Full self-test (10/10 + 4-dtype FakeCUDA zero violations + 3/3 in-src positive controls)
    st = run_self_test_v80()
    assert st["self_test_passed"] is True and st["checks_passed"] == st["checks_total"] == 10
    assert st["fakecuda_audit"]["total_violations"] == 0 and st["fakecuda_audit"]["all_controls_passed"] is True

    # Complete A0..A9 smoke probe + P0-08/P0-10/P1-12/Mutant #27 checks!
    suite_17 = build_synthetic_probe_suite_v80(seed=17)
    assert not hasattr(suite_17, "teacher")  # P0-03 sealed suite!
    assert verify_probe_suite_integrity_v80(suite_17)["integrity_ok"] is True
    # P1-12: Tampered suite with stale splits_disjoint=True MUST be rejected!
    tampered = type(suite_17)(**{**suite_17.__dict__, "eval_prompts": suite_17.train_prompts.clone()})
    with pytest.raises(ValueError, match="tampered"):
        run_blackbox_recreation_probe_v80(suite=tampered)

    probe_res = run_blackbox_recreation_probe_v80(seed=9999, gen_tokens=3, top_k=4, suite=suite_17)
    assert probe_res["ok"] is True and probe_res["gates"]["verdict"] == "SYNTHETIC_SMOKE_OK"
    assert probe_res["run_provenance"]["seeds"]["suite_seed"] == 17  # records actual suite seed, NOT 9999!
    assert set(probe_res["gates"]["required_protected_tiers"]) == set(REQUIRED_PROTECTED_TIERS_V80)
    # All 10 arms A0..A9 present; A3 applied & scored; A6/A8 present; A7 separates recall vs transfer; A9 != A2!
    for arm_k in (
        "A0_frozen",
        "A1_passive_O1_sft",
        "A2_passive_O2_topk",
        "A3_protected_closed_form",
        "A4_active_O3_fcd",
        "A5_active_O3plus_gkd",
        "A6_verified_self_play",
        "A7_chord_dyadic_retrieval",
        "A8_combined",
        "A9_matched_random_control",
    ):
        assert arm_k in probe_res["arms"]
    assert probe_res["arms"]["A3_protected_closed_form"]["protected_ridge"]["applied_update_l2"] > 0.0
    assert "stored_recall" in probe_res["arms"]["A7_chord_dyadic_retrieval"]
    assert "disjoint_transfer" in probe_res["arms"]["A7_chord_dyadic_retrieval"]
    assert (
        probe_res["arms"]["A9_matched_random_control"]["oracle_meter"]["output_tokens"]
        != probe_res["arms"]["A2_passive_O2_topk"]["oracle_meter"]["output_tokens"]
    )  # kills mutant #27!
    validate_run_provenance_v80(probe_res["run_provenance"])
    assert clone_student_from_suite_v80(suite_17, device=torch.device("cpu"), dtype=torch.float32).vocab_size == 64

    # CLI tests (including P1-15 ordinal validation, EOS mismatch rejection, pre-alloc admission & Ozaki override).
    st_out = tmp_path / "st.json"
    sm_out = tmp_path / "sm.json"
    monkeypatch.setattr("chord_v80.blackbox_recreation.cli.run_self_test_v80", lambda: st)
    assert main(["--self-test"]) == 0 and main(["--self-test", "--output", str(st_out)]) == 0
    assert main(["--smoke", "--gen-tokens", "3", "--top-k", "4"]) == 0
    assert main(["--smoke", "--gen-tokens", "3", "--top-k", "4", "--output", str(sm_out)]) == 0
    assert main(["--live-hf", "--device", "cpu"]) == 1
    with pytest.raises(ValueError):
        validate_live_hf_device_v80("")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert validate_live_hf_device_v80("cuda:0").type == "cuda"
    with pytest.raises(RuntimeError, match="ordinal"):
        validate_live_hf_device_v80("cuda:2")

    # Mocked live-HF admission with full provenance, pre-alloc admission & EOS alignment check!
    fake_tf = types.ModuleType("transformers")

    class _FakeTok:
        def __init__(self, eos: int = 0) -> None:
            self.eos_token_id = eos
            self.pad_token_id = 1

        def __len__(self) -> int:
            return 32

        def get_vocab(self) -> dict[str, int]:
            return {f"tok_{i}": i for i in range(40)}

    class _FakeCfg:
        def __init__(self, v: int) -> None:
            self.vocab_size = v
            self.hidden_size = 8
            self.num_hidden_layers = 1
            self.intermediate_size = 16
            self.num_attention_heads = 2
            self.num_key_value_heads = 1
            self.tie_word_embeddings = False

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(_mid: str) -> _FakeTok:
            return _FakeTok(0)

    class _FakeAutoCfg:
        @staticmethod
        def from_pretrained(mid: str) -> _FakeCfg:
            return _FakeCfg(40 if "7B" in mid else 32)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(mid: str, **_kw: object) -> MiniCausalLMV80:
            return MiniCausalLMV80(vocab_size=40 if "7B" in mid else 32, d_model=8, d_ff=16, num_layers=1)

    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_tf.AutoConfig = _FakeAutoCfg  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr("chord_v80.blackbox_recreation.cli.validate_live_hf_device_v80", lambda _d: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    live_out = tmp_path / "live.json"
    assert main(["--live-hf", "--device", "cuda:0"]) == 0
    assert main(["--live-hf", "--device", "cuda:0", "--output", str(live_out)]) == 0
    live_payload = json.loads(live_out.read_text())
    assert live_payload["status"] == "admitted"
    validate_run_provenance_v80(live_payload["run_provenance"])

    # Subprocess check: facade overrides conflicting Ozaki env & refuses --live-hf --device cpu!
    env = dict(os.environ, CUBLAS_EMULATE_DOUBLE_PRECISION="0")
    proc_cpu = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(_CLI_SCRIPT), "--live-hf", "--device", "cpu"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_cpu.returncode == 1 and "non-CUDA" in proc_cpu.stderr


def test_r2_full_branch_and_validation_coverage_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise every fail-closed guard & branch across all 14 modules for >=95% L / >=90% Br."""
    # 1. pullback_and_frozen95.py guards & edge cases
    h = torch.randn((4, 3), dtype=torch.float64)
    w = torch.randn((10, 3), dtype=torch.float64)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=torch.int64)
    for bad_pb in (
        lambda: compute_behavioral_fisher_pullback_v80(h.unsqueeze(0), w, ids),
        lambda: compute_behavioral_fisher_pullback_v80(h, torch.randn((10, 2)), ids),
        lambda: compute_behavioral_fisher_pullback_v80(torch.empty((0, 3)), w, torch.empty((0, 2), dtype=torch.int64)),
        lambda: compute_behavioral_fisher_pullback_v80(h, w, ids.to(torch.float32)),
        lambda: detect_frozen95_feasibility_v80(h.unsqueeze(0), torch.ones((4, 1))),
        lambda: detect_frozen95_feasibility_v80(h, torch.ones((3, 1))),
        lambda: detect_frozen95_feasibility_v80(h, torch.ones((4, 1)), rel_sv_tol=0.0),
        lambda: detect_frozen95_feasibility_v80(h, torch.ones((4, 1)), threshold_orth_frac=1.5),
        lambda: detect_frozen95_feasibility_v80(torch.full((4, 3), float("nan")), torch.ones((4, 1))),
        lambda: fit_protected_blackbox_ridge_v80(h, torch.ones((3, 1))),
        lambda: fit_protected_blackbox_ridge_v80(torch.empty((0, 3)), torch.empty((0, 1))),
        lambda: fit_protected_blackbox_ridge_v80(h, torch.ones((4, 1)), lambda_prot=-1.0),
        lambda: fit_protected_blackbox_ridge_v80(h, torch.ones((4, 1)), lambda_ridge=0.0),
        lambda: fit_protected_blackbox_ridge_v80(
            h,
            torch.ones((4, 1)),
            normalize_by_samples=1,  # type: ignore[arg-type]
        ),
        lambda: fit_protected_blackbox_ridge_v80(h, torch.ones((4, 1)), h_prot=torch.ones((2, 2))),
    ):
        with pytest.raises(ValueError):
            bad_pb()
    assert detect_frozen95_feasibility_v80(torch.zeros((3, 2)), torch.ones((3, 1)))["frozen95_feasible"] is False
    assert detect_frozen95_feasibility_v80(torch.zeros((3, 2)), torch.zeros((3, 1)))["frozen95_feasible"] is True
    assert fit_protected_blackbox_ridge_v80(h, torch.ones((4, 1)))["protected_drift_ratio"] == 0.0

    # 2. fcd_and_gkd.py & fact_retrieval.py guards, biased head & NaN hidden rollback
    assert causal_answer_positions_v80(3, 2) == (2, 4)
    for bad_c in (lambda: causal_answer_positions_v80(0, 2), lambda: causal_answer_positions_v80(3, 0)):
        with pytest.raises(ValueError):
            bad_c()
    suite_s = build_synthetic_probe_suite_v80(seed=3, prompt_len=2)
    o1_s = suite_s.make_sealed_oracle(channel="O1")
    o3_s = suite_s.make_sealed_oracle(channel="O3")
    for bad_fcd in (
        lambda: locate_blackbox_fcd_v80(o1_s, suite_s.train_prompts[:2], torch.ones((2, 2), dtype=torch.int64)),
        lambda: locate_blackbox_fcd_v80(
            o3_s, suite_s.train_prompts[:2].unsqueeze(0), torch.ones((2, 2), dtype=torch.int64)
        ),
        lambda: locate_blackbox_fcd_v80(o3_s, suite_s.train_prompts[:2], torch.ones((1, 2), dtype=torch.int64)),
        lambda: locate_blackbox_fcd_v80(
            o3_s, suite_s.train_prompts[:2], torch.ones((2, 2), dtype=torch.int64), counterfactual_window=0
        ),
    ):
        with pytest.raises(ValueError):
            bad_fcd()

    head_b = torch.nn.Linear(3, 8, bias=True, dtype=torch.float64)
    assert (
        apply_on_policy_gkd_step_v80(
            torch.full((2, 3), float("nan"), dtype=torch.float64),
            head_b,
            target_ids=torch.zeros((2,), dtype=torch.int64),
            mode="sft",
        )["ok"]
        is False
    )
    for m_gkd in ("sft", "forward_kl", "reverse_kl"):
        assert (
            apply_on_policy_gkd_step_v80(
                torch.randn((2, 3), dtype=torch.float64),
                head_b,
                target_ids=torch.tensor([0, 1], dtype=torch.int64),
                topk_common_ids=torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
                topk_logp_q=torch.log(torch.tensor([[0.4, 0.3], [0.4, 0.3]], dtype=torch.float64)),
                tail_mass=torch.tensor([0.3, 0.3], dtype=torch.float64),
                mode=m_gkd,
                tile_v=3,
            )["ok"]
            is True
        )
    for bad_gkd in (
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)), "bad", target_ids=torch.zeros((2,), dtype=torch.int64)
        ),  # type: ignore[arg-type]
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 2)), head_b, target_ids=torch.zeros((2,), dtype=torch.int64)
        ),
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)), head_b, target_ids=torch.zeros((2,), dtype=torch.int64), lr=0.0
        ),
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)), head_b, target_ids=torch.zeros((2,), dtype=torch.int64), mode="bad"
        ),
        lambda: apply_on_policy_gkd_step_v80(torch.randn((2, 3)), head_b, target_ids=None, mode="sft"),
        lambda: apply_on_policy_gkd_step_v80(torch.randn((2, 3)), head_b, target_ids=torch.tensor([99, 0]), mode="sft"),
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)),
            head_b,
            topk_common_ids=torch.zeros((2, 2), dtype=torch.int64),
            topk_logp_q=torch.zeros((2, 3)),
            tail_mass=torch.zeros((2,)),
            mode="forward_kl",
        ),
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)),
            head_b,
            topk_common_ids=torch.zeros((3, 2), dtype=torch.int64),
            topk_logp_q=torch.zeros((3, 2)),
            tail_mass=torch.zeros((2,)),
            mode="forward_kl",
        ),
        lambda: apply_on_policy_gkd_step_v80(
            torch.randn((2, 3)),
            head_b,
            topk_common_ids=torch.tensor([[99, 0], [0, 1]]),
            topk_logp_q=torch.zeros((2, 2)),
            tail_mass=torch.zeros((2,)),
            mode="forward_kl",
        ),
    ):
        with pytest.raises(ValueError):
            bad_gkd()

    corp = build_independent_fact_corpus_v80(num_train=4, num_eval=4, alphabet_size=8, key_dim=6, seed=2)
    mem = ChordDyadicFactMemoryV80(corp.eval_keys, corp.eval_answers, block_size=2)
    assert mem.query(corp.eval_keys, initial_blocks=1, exact_branch_and_bound=False)["exact_certified"] is False
    for bad_fr in (
        lambda: build_independent_fact_corpus_v80(num_train=0),
        lambda: build_independent_fact_corpus_v80(seed=True),  # type: ignore[arg-type]
        lambda: ChordDyadicFactMemoryV80(corp.eval_keys, corp.eval_answers[:2]),
        lambda: ChordDyadicFactMemoryV80(torch.empty((0, 6)), torch.empty((0,), dtype=torch.int64)),
        lambda: ChordDyadicFactMemoryV80(corp.eval_keys, corp.eval_answers, block_size=0),
        lambda: mem.query(torch.randn((2, 3))),
        lambda: mem.query(corp.eval_keys, initial_blocks=0),
        lambda: mem.query(corp.eval_keys, min_cosine=2.0),
    ):
        with pytest.raises(ValueError):
            bad_fr()

    # 3. estimators_and_gates.py, synthetic_models.py, pipeline.py, pipeline_arms.py & cli.py remaining branches
    v2 = torch.tensor([0.2, 0.8], dtype=torch.float64)
    c2 = torch.tensor([0, 1], dtype=torch.int64)
    assert cluster_bootstrap_ci_v80(v2, c2, n_resamples=20, num_clusters=2)["num_clusters"] == 2
    for bad_eg in (
        lambda: cluster_bootstrap_ci_v80(v2, c2[:1]),
        lambda: cluster_bootstrap_ci_v80(torch.empty((0,)), torch.empty((0,), dtype=torch.int64)),
        lambda: cluster_bootstrap_ci_v80(v2, c2.to(torch.float32)),
        lambda: cluster_bootstrap_ci_v80(v2, c2, n_resamples=5),
        lambda: cluster_bootstrap_ci_v80(v2, c2, seed=False),  # type: ignore[arg-type]
        lambda: cluster_bootstrap_ci_v80(v2, c2, num_clusters=0),
        lambda: cluster_bootstrap_ci_v80(v2, c2, num_clusters=5),
        lambda: cluster_bootstrap_ci_v80(v2, torch.tensor([-1, 0], dtype=torch.int64)),
        lambda: estimate_recreation_observables_v80(
            [{"tokens": 0, "wire_bits": 0, "score": 0.5}],
            d_eff_fisher=1.0,
            rho_zb=0.5,
            fcd_divergence_rate=0.1,
            horizon_len=4,
        ),
        lambda: estimate_recreation_observables_v80(
            [{"tokens": 0, "wire_bits": 0, "score": 0.5}, {"tokens": 1, "wire_bits": 1, "score": 0.6}],
            d_eff_fisher=1.0,
            rho_zb=0.5,
            fcd_divergence_rate=0.1,
            horizon_len=4,
            acquisition_mode="bad",
        ),
        lambda: evaluate_blackbox_recreation_gates_v80(
            "bad",
            required_protected_tiers=("a",),  # type: ignore[arg-type]
        ),
        lambda: evaluate_blackbox_recreation_gates_v80({}, required_protected_tiers=("a",), evaluation_mode="bad"),
        lambda: evaluate_blackbox_recreation_gates_v80({}, required_protected_tiers=()),
        lambda: evaluate_blackbox_recreation_gates_v80({}, required_protected_tiers=("a", "a")),
        lambda: MiniCausalLMV80(vocab_size=4, d_model=2, d_ff=2),
        lambda: build_synthetic_probe_suite_v80(teacher_vocab=32, student_vocab=64),
        lambda: build_synthetic_probe_suite_v80(prompt_len=1),
        lambda: build_synthetic_probe_suite_v80(seed=True),  # type: ignore[arg-type]
        lambda: run_blackbox_recreation_probe_v80(evaluation_mode="live_certified"),
        lambda: run_blackbox_recreation_probe_v80(gen_tokens=1),
    ):
        with pytest.raises(ValueError):
            bad_eg()

    # pipeline_arms.py +inf support_mismatch & biased rollout branches + cli.py EOS mismatch & pre-alloc fail!
    from chord_v80.blackbox_recreation.cli import _estimate_bf16_bytes_from_hf_config_v80, _run_live_hf_admission_v80
    from chord_v80.blackbox_recreation.pipeline_arms import score_arm_post_freeze_v80, student_tiled_rollout_v80

    stu_b = clone_student_from_suite_v80(suite_s, device=torch.device("cpu"), dtype=torch.float32)
    stu_b.lm_head = torch.nn.Linear(stu_b.d_model, stu_b.vocab_size, bias=True)
    assert student_tiled_rollout_v80(
        stu_b, suite_s.eval_prompts[:2], max_new_tokens=2, greedy=True, tile_v=8
    ).shape == (2, 2)
    assert student_tiled_rollout_v80(
        stu_b, suite_s.eval_prompts[:2], max_new_tokens=2, greedy=False, tile_v=8
    ).shape == (2, 2)
    # Trigger +inf support_mismatch inside score_arm_post_freeze_v80 cleanly (no crash, seq_kl_forward_ucb is None!).
    vm_mm = CommonVocabMappingV80(80, 64, 64, eos_token_id=0, pad_token_id=1)
    suite_mm = type(suite_s)(
        **{
            **suite_s.__dict__,
            "vocab_map": vm_mm,
            "evaluator": HeldOutEvaluatorV80(
                lambda x: torch.zeros((x.shape[0], x.shape[1], 80), dtype=torch.float32), vm_mm
            ),
        }
    )
    seqs_mm = torch.cat(
        [suite_s.eval_prompts, torch.full((int(suite_s.eval_prompts.shape[0]), 2), 2, dtype=torch.int64)], dim=1
    )
    prot_mm = torch.cat(
        [
            suite_s.protected_eval_prompts,
            torch.full((int(suite_s.protected_eval_prompts.shape[0]), 2), 2, dtype=torch.int64),
        ],
        dim=1,
    )
    sc_mm = score_arm_post_freeze_v80(stu_b, suite_mm, seqs_mm, prot_mm, prompt_len=2, gen_tokens=2, tile_v=8)
    assert sc_mm["seq_kl_forward_ucb"] is None and sc_mm["eval_divergence"]["mean_seq_kl_forward"] is None

    # cli.py fallback config estimate + EOS mismatch + oversized pre-allocation rejection
    assert _estimate_bf16_bytes_from_hf_config_v80(types.SimpleNamespace(vocab_size=10, hidden_size=0)) == 20
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        validate_live_hf_device_v80("cuda:0")
    fake_bad_tf = types.ModuleType("transformers")

    class _MisTok:
        def __init__(self, eos: int) -> None:
            self.eos_token_id = eos
            self.pad_token_id = 1

        def __len__(self) -> int:
            return 32

        def get_vocab(self) -> dict[str, int]:
            return {f"tok_{i}": i for i in range(152_064)}

    class _HugeCfg:
        vocab_size = 152_064
        hidden_size = 16_384
        num_hidden_layers = 80
        intermediate_size = 65_536
        num_attention_heads = 64
        num_key_value_heads = 8
        tie_word_embeddings = False

    fake_bad_tf.AutoTokenizer = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda m: _MisTok(0 if "7B" in m else 1)
    )
    fake_bad_tf.AutoConfig = types.SimpleNamespace(from_pretrained=lambda _m: _HugeCfg())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_bad_tf)
    with pytest.raises(ValueError, match="EOS mismatch"):
        _run_live_hf_admission_v80(
            teacher_id="7B", student_id="1.5B", device=torch.device("cpu"), seed=1, output_path=None, argv=[]
        )
    fake_bad_tf.AutoTokenizer = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda _m: _MisTok(0)
    )
    with pytest.raises(RuntimeError, match="Pre-allocation"):
        _run_live_hf_admission_v80(
            teacher_id="7B", student_id="1.5B", device=torch.device("cpu"), seed=1, output_path=None, argv=[]
        )

    # 4. estimators_and_gates.py & oracle.py remaining branch coverage (>=90% branch on ALL 14 modules!)
    assert (
        cluster_bootstrap_ci_v80(
            torch.tensor([0.5], dtype=torch.float64), torch.tensor([0], dtype=torch.int64), n_resamples=10
        )["degenerate_single_cluster"]
        is True
    )
    with pytest.raises(ValueError):
        cluster_bootstrap_ci_v80(torch.tensor([float("nan"), 1.0], dtype=torch.float64), c2)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci_v80(v2, c2, alpha=0.0)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci_v80(v2, c2, alpha=0.9)
    with pytest.raises(ValueError):
        estimate_recreation_observables_v80(
            [{"tokens": 0, "wire_bits": 0, "score": 0.5}, {"tokens": 1, "wire_bits": 1, "score": float("nan")}],
            d_eff_fisher=1.0,
            rho_zb=0.5,
            fcd_divergence_rate=0.1,
            horizon_len=4,
        )
    with pytest.raises(ValueError):
        estimate_recreation_observables_v80(
            [{"tokens": 0, "wire_bits": 0, "score": 0.5}, {"tokens": 1, "wire_bits": 1, "score": 0.6}],
            d_eff_fisher=1.0,
            rho_zb=0.5,
            fcd_divergence_rate=0.1,
            horizon_len=0,
        )
    syn_prov = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="synthetic_probe",
        argv=["--smoke"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"suite_seed": 2026},
        extra={"evaluation_mode": "synthetic_smoke", "synthetic_verification_only": True},
        probe_packages=False,
    )
    with pytest.raises(ValueError):
        evaluate_blackbox_recreation_gates_v80(
            {
                "evaluation_mode": "synthetic_smoke",
                "synthetic_verification_only": True,
                "run_provenance": syn_prov,
                "all_solvers_ok": True,
                "all_certificates_valid": True,
                "active_token_speedup_80": 2.0,
                "active_token_speedup_95": 4.0,
                "o2_kl_improvement_matched_calls": 0.1,
                "o2_holds_under_bit_control": True,
                "zipf_slope_identifiable": True,
                "zipf_slope_rel_err": 0.1,
                "fcd_beats_matched_random": True,
                "zb_ceiling_pred_abs_err": 0.01,
                "parametric_respects_fano": True,
                "retrieval_fact_retention": 0.99,
                "protected_tier_regressions": {},
                "full_seq_kl_forward_ucb": 0.001,
                "full_seq_kl_measured": True,
                "num_eval_sequences": 4,
                "seq_kl_ci_n_clusters": 2,
            },
            required_protected_tiers=("a",),
            evaluation_mode="synthetic_smoke",
        )
    assert (
        evaluate_blackbox_recreation_gates_v80(
            {
                "evaluation_mode": "synthetic_smoke",
                "synthetic_verification_only": True,
                "run_provenance": syn_prov,
                "all_solvers_ok": False,
                "all_certificates_valid": True,
                "active_token_speedup_80": 0.0,
                "active_token_speedup_95": 0.0,
                "o2_kl_improvement_matched_calls": 0.0,
                "o2_holds_under_bit_control": False,
                "zipf_slope_identifiable": False,
                "zipf_slope_rel_err": None,
                "fcd_beats_matched_random": False,
                "zb_ceiling_pred_abs_err": 0.1,
                "parametric_respects_fano": True,
                "retrieval_fact_retention": 0.99,
                "protected_tier_regressions": {"a": 0.0},
                "full_seq_kl_forward_ucb": 0.1,
                "full_seq_kl_measured": True,
                "num_eval_sequences": 4,
                "seq_kl_ci_n_clusters": 2,
            },
            required_protected_tiers=("a",),
            evaluation_mode="synthetic_smoke",
        )["verdict"]
        == "SYNTHETIC_SMOKE_FAIL"
    )
    vm_o = CommonVocabMappingV80(16, 12, 12, eos_token_id=0, pad_token_id=1)
    o_bad_dim = SealedTeacherOracleV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 5)), vm_o, channel="O1")
    with pytest.raises(ValueError, match="V_T=16"):
        o_bad_dim.query(torch.ones((1, 2), dtype=torch.int64), max_new_tokens=1)
    o2_g = SealedTeacherOracleV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 16)), vm_o, channel="O2", top_k=3)
    assert o2_g.query(torch.ones((1, 2), dtype=torch.int64), max_new_tokens=1, greedy=False).generated_ids.shape == (
        1,
        1,
    )
    p2 = torch.ones((2, 2), dtype=torch.int64)
    for bad_oq in (
        lambda: o2_g.query(torch.empty((0, 2), dtype=torch.int64), max_new_tokens=1),
        lambda: o2_g.query(p2, max_new_tokens=0),
        lambda: o2_g.query(p2, max_new_tokens=1, include_rationale="yes"),  # type: ignore[arg-type]
        lambda: o2_g.query(p2, max_new_tokens=1, query_kind="bogus"),
        lambda: o2_g.query(p2, max_new_tokens=1, forced_prefix=torch.ones((2, 1), dtype=torch.int64)),
        lambda: o2_g.query(p2, max_new_tokens=1, include_rationale=True),
        lambda: o2_g.query(p2, max_new_tokens=1, query_kind="fcd_discovery"),
    ):
        with pytest.raises(ValueError):
            bad_oq()
    o3_g = SealedTeacherOracleV80(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 16)), vm_o, channel="O3", rationale_end_token_id=11
    )
    with pytest.raises(ValueError, match="forced_prefix"):
        o3_g.query(p2, max_new_tokens=1, forced_prefix=torch.ones((1, 1), dtype=torch.int64))
    assert o3_g.query(p2, max_new_tokens=2, include_rationale=True, greedy=True).rationale_tokens == 4


def test_r4_close_all_astra_r3_findings_and_3_surviving_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Directly verify ALL 20 Astra R3 findings (P0-01..P0-10, P1-02..P1-15) & kill ALL 3 surviving mutations!"""
    # 1. P0-01: Rescaling underflow & subnormal rounding MUST be certified on actual returned x!
    s_uf = solve_spd_f64_v80(
        torch.tensor([[1.0e308]], dtype=torch.float64), torch.tensor([[1.0e-20]], dtype=torch.float64)
    )
    assert s_uf["ok"] is False and abs(float(s_uf["rel_residual"]) - 1.0) < 1.0e-12
    s_sub = solve_spd_f64_v80(
        torch.tensor([[1.0e308]], dtype=torch.float64), torch.tensor([[4.0e-16]], dtype=torch.float64)
    )
    assert s_sub["ok"] is False and abs(float(s_sub["rel_residual"]) - 0.105211) < 1.0e-3

    # 2. P0-02 + Surviving Mutation #1 (small negative teacher tail with valid total 1.0!)
    # 2a. Omitting student_topk_logp on +1e16 uniform MUST fail closed (valid=False)!
    kl_omit = coarsened_topk_kl_tv_f64_v80(
        torch.log(torch.tensor([[0.5]], dtype=torch.float64)),
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([[1.0e16]], dtype=torch.float64),
        torch.tensor([1.0e16], dtype=torch.float64),
    )
    assert bool(kl_omit["valid"][0].item()) is False
    # 2b. Fallback tail on teacher [0,-2] vs student [0,-40] (K=1):
    #     - With tiled_logsumexp_lm_head_v80 (log1p-exact): finite 4.402783025797494, valid=True!
    #     - With rounded logz=0.0 (e.g. torch.logsumexp) & omitted student_tail_logp: fails closed (valid=False)!
    lp_t02 = torch.log_softmax(torch.tensor([[0.0, -2.0]], dtype=torch.float64), dim=-1)
    lz_s40_exact = tiled_logsumexp_lm_head_v80(
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64),
        torch.tensor([0.0, -40.0], dtype=torch.float64),
        tile_v=1,
    )
    kl_fb40 = coarsened_topk_kl_tv_f64_v80(
        lp_t02[:, :1],
        torch.exp(lp_t02[:, 1]),
        torch.tensor([[0.0]], dtype=torch.float64),
        lz_s40_exact,
    )
    assert bool(kl_fb40["valid"][0].item()) is True
    assert abs(float(kl_fb40["kl_forward"][0].item()) - 4.402783025797494) < 1.0e-9
    kl_fb40_rounded = coarsened_topk_kl_tv_f64_v80(
        lp_t02[:, :1],
        torch.exp(lp_t02[:, 1]),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.logsumexp(torch.tensor([[0.0, -40.0]], dtype=torch.float64), dim=-1),
    )
    assert bool(kl_fb40_rounded["valid"][0].item()) is False
    # 2c. Explicit log-space tails on [0,-2] vs [0,-800] MUST be exact finite 94.99700376260684 (NOT +inf)!
    kl_800 = coarsened_topk_kl_tv_f64_v80(
        lp_t02[:, :1],
        torch.exp(lp_t02[:, 1]),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        student_topk_logp=torch.tensor([[0.0]], dtype=torch.float64),
        student_tail_logp=torch.tensor([-800.0], dtype=torch.float64),
    )
    assert bool(kl_800["valid"][0].item()) is True
    assert abs(float(kl_800["kl_forward"][0].item()) - 94.99700376260684) < 1.0e-9
    # 2d. Reverse KL at gap 720 MUST be exact 0.12692801 (NOT 0.007725)!
    kl_720 = coarsened_topk_kl_tv_f64_v80(
        lp_t02[:, :1],
        torch.exp(lp_t02[:, 1]),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        student_topk_logp=torch.tensor([[0.0]], dtype=torch.float64),
        student_tail_logp=torch.tensor([-720.0], dtype=torch.float64),
    )
    assert abs(float(kl_720["kl_reverse"][0].item()) - 0.1269280110429726) < 1.0e-9
    # 2e. Valid quantized -inf teacher logp from decode_o2_prob_grid_v80 MUST be valid=True!
    lp_q0, tl_q0 = decode_o2_prob_grid_v80(
        torch.tensor([[0]], dtype=torch.int64), torch.tensor([255], dtype=torch.int64), quant_bits=8
    )
    kl_q0 = coarsened_topk_kl_tv_f64_v80(
        lp_q0,
        tl_q0,
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([math.log(2.0)], dtype=torch.float64),
        student_topk_logp=torch.tensor([[-math.log(2.0)]], dtype=torch.float64),
        student_tail_logp=torch.tensor([-math.log(2.0)], dtype=torch.float64),
    )
    assert bool(kl_q0["valid"][0].item()) is True and math.isfinite(float(kl_q0["kl_forward"][0].item()))
    # 2f. Surviving Mutation #1: small negative teacher tail (-1e-6) with EXACT sum p_sum + tail == 1.0!
    lp_nt = torch.log(torch.tensor([[0.6, 0.400001]], dtype=torch.float64))
    tail_nt = torch.tensor([-1.0e-6], dtype=torch.float64)
    kl_nt = coarsened_topk_kl_tv_f64_v80(
        lp_nt,
        tail_nt,
        torch.zeros((1, 2), dtype=torch.float64),
        torch.tensor([math.log(3.0)], dtype=torch.float64),
        student_topk_logp=torch.full((1, 2), -math.log(3.0), dtype=torch.float64),
        student_tail_logp=torch.tensor([-math.log(3.0)], dtype=torch.float64),
    )
    assert bool(kl_nt["valid"][0].item()) is False
    hd_nt = torch.nn.Linear(2, 4, bias=False, dtype=torch.float64)
    w_nt0 = hd_nt.weight.detach().clone()
    assert (
        apply_on_policy_gkd_step_v80(
            torch.ones((1, 2), dtype=torch.float64),
            hd_nt,
            topk_common_ids=torch.tensor([[0, 1]], dtype=torch.int64),
            topk_logp_q=lp_nt,
            tail_mass=tail_nt,
            mode="forward_kl",
            tile_v=2,
        )["ok"]
        is False
    )
    assert torch.equal(hd_nt.weight.detach(), w_nt0)

    # 3. P0-03 & P1-03 + Surviving Mutation #2 (exact rationale count = 5, 16-bit 65536/65536 codec, cache immutability)
    suite_26 = build_synthetic_probe_suite_v80(seed=2026)
    assert not any(callable(v) for v in vars(suite_26.evaluator).values()) and isinstance(
        suite_26.evaluator._vault_handle, int
    )
    # Exhaustive 16-bit codec round-trip (65,536 / 65,536 exact!)
    all_codes = torch.arange(65_536, dtype=torch.int64).unsqueeze(1)
    all_tails = 65_535 - all_codes.squeeze(1)
    dec_lp, _ = decode_o2_prob_grid_v80(all_codes, all_tails, quant_bits=16)
    dec_p = torch.where(torch.isfinite(dec_lp), torch.exp(dec_lp), torch.zeros_like(dec_lp))
    re_q, re_t = encode_o2_prob_grid_v80(dec_p, quant_bits=16)
    assert torch.equal(re_q, all_codes) and torch.equal(re_t, all_tails)
    # Off-grid rounding adjustment (sum > levels clamped cleanly via Hamilton decrement)
    q_ov, t_ov = encode_o2_prob_grid_v80(torch.full((1, 5), 0.2, dtype=torch.float64), quant_bits=2)
    assert int(q_ov.sum().item()) + int(t_ov.item()) == 3 and int(q_ov.amin().item()) >= 0
    # Cache immutability, non-final NaN rejection & post-temp overflow rejection (zero charge!)
    vm_c = CommonVocabMappingV80(8, 8, 8, eos_token_id=0, pad_token_id=1)
    o_c = SealedTeacherOracleV80(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 8), dtype=torch.float32), vm_c, channel="O2", top_k=2
    )
    p_c = torch.ones((1, 2), dtype=torch.int64)
    r_c1 = o_c.query(p_c, max_new_tokens=2, greedy=True)
    snap_gen = r_c1.generated_ids.clone()
    r_c1.generated_ids.fill_(7)
    r_c2 = o_c.query(p_c, max_new_tokens=2, greedy=True)
    assert r_c2.from_cache is True and torch.equal(r_c2.generated_ids, snap_gen)

    def _nan_early(x: Tensor) -> Tensor:
        out = torch.zeros((x.shape[0], x.shape[1], 8), dtype=torch.float32)
        out[:, 0, 0] = float("nan")
        return out

    o_nan = SealedTeacherOracleV80(_nan_early, vm_c, channel="O1")
    with pytest.raises(ValueError, match="non-finite"):
        o_nan.query(p_c, max_new_tokens=1)
    assert o_nan.meter.calls == 0
    o_ov = SealedTeacherOracleV80(
        lambda x: torch.full((x.shape[0], x.shape[1], 8), 1.0e308, dtype=torch.float64),
        vm_c,
        channel="O2",
        top_k=2,
        temperature=0.5,
    )
    with pytest.raises(ValueError, match="overflowed"):
        o_ov.query(p_c, max_new_tokens=1)
    assert o_ov.meter.calls == 0
    # Surviving Mutation #2: Exact rationale_tokens == 5 on controlled 2-row delimiter witness!
    step_ctr = [0]

    def _rat_teacher(x: Tensor) -> Tensor:
        s = step_ctr[0]
        step_ctr[0] += 1
        out = torch.full((x.shape[0], x.shape[1], 8), -10.0, dtype=torch.float32)
        # Row 0: [2, 5, 3, 3] -> delimiter 5 at idx 1 -> 2 rationale tokens; Row 1: [2, 2, 5, 3] -> idx 2 -> 3 tokens!
        tok0 = [2, 5, 3, 3][min(s, 3)]
        tok1 = [2, 2, 5, 3][min(s, 3)]
        out[0, -1, tok0] = 10.0
        out[1, -1, tok1] = 10.0
        return out

    o_rat = SealedTeacherOracleV80(_rat_teacher, vm_c, channel="O3", rationale_end_token_id=5)
    r_rat = o_rat.query(torch.ones((2, 2), dtype=torch.int64), max_new_tokens=4, include_rationale=True, greedy=True)
    assert r_rat.rationale_tokens == 5

    # 4. P0-04 + Surviving Mutation #3: Permuted private tokens -> EXACT 0.0 KL/TV; non-stationary rev-KL witness!
    vm_perm = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1)

    def _perm_model(swap: bool):
        def _fn(seq: Tensor) -> Tensor:
            bsz, t_l = int(seq.shape[0]), int(seq.shape[1])
            out = torch.zeros((bsz, t_l, 4), dtype=torch.float64)
            for b in range(bsz):
                for t in range(t_l):
                    prev = int(seq[b, t].item())
                    if t == 0:
                        probs = [0.2, 0.2, 0.42, 0.18] if not swap else [0.2, 0.2, 0.18, 0.42]
                    elif (prev == 2 and not swap) or (prev == 3 and swap):
                        probs = [0.8, 0.1, 0.05, 0.05]
                    else:
                        probs = [0.1, 0.8, 0.05, 0.05]
                    out[b, t] = torch.log(torch.tensor(probs, dtype=torch.float64))
            return out

        return _fn

    ev_perm = HeldOutEvaluatorV80(_perm_model(False), vm_perm)
    seq_other = torch.tensor([[0, 2, 0], [0, 2, 1]], dtype=torch.int64)  # common event 2 == OTHER!
    div_perm = ev_perm.evaluate_sequence_divergence(
        _perm_model(True), seq_other, prompt_len=1, student_sequences=seq_other
    )
    assert div_perm["exact_marginalized"] is True
    assert abs(div_perm["mean_seq_kl_forward"]) < 1.0e-12 and abs(div_perm["mean_seq_kl_reverse"]) < 1.0e-12
    assert abs(div_perm["mc_seq_tv"]) < 1.0e-12

    # Surviving Mutation #3: Non-stationary 2-step binary process P=(3/8,3/8,1/16,3/16) vs Q=(3/16,1/16,3/8,3/8)!
    vm_bin = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)

    def _ns_proc(p0: float, p1_after0: float, p1_after1: float):
        def _fn(seq: Tensor) -> Tensor:
            bsz, t_l = int(seq.shape[0]), int(seq.shape[1])
            out = torch.zeros((bsz, t_l, 2), dtype=torch.float64)
            for b in range(bsz):
                out[b, 0] = torch.log(torch.tensor([p0, 1.0 - p0], dtype=torch.float64))
                if t_l >= 2:
                    c1 = int(seq[b, 1].item())
                    pa = p1_after0 if c1 == 0 else p1_after1
                    out[b, 1] = torch.log(torch.tensor([pa, 1.0 - pa], dtype=torch.float64))
            return out

        return _fn

    # P: p(0)=0.75, p(0|0)=0.5 -> (0.375,0.375); p(1)=0.25, p(0|1)=0.25 -> (0.0625,0.1875)
    # Q: q(0)=0.25, q(0|0)=0.75 -> (0.1875,0.0625); q(1)=0.75, q(0|1)=0.5 -> (0.375,0.375)
    p_seqs = torch.tensor([[0, 0, 0]] * 6 + [[0, 0, 1]] * 6 + [[0, 1, 0]] * 1 + [[0, 1, 1]] * 3, dtype=torch.int64)
    q_seqs = torch.tensor([[0, 0, 0]] * 3 + [[0, 0, 1]] * 1 + [[0, 1, 0]] * 6 + [[0, 1, 1]] * 6, dtype=torch.int64)
    ev_ns = HeldOutEvaluatorV80(_ns_proc(0.75, 0.5, 0.25), vm_bin)
    div_ns = ev_ns.evaluate_sequence_divergence(
        _ns_proc(0.25, 0.75, 0.5), p_seqs, prompt_len=1, student_sequences=q_seqs
    )
    assert div_ns["reverse_kl_on_student_prefixes"] is True
    assert abs(div_ns["mean_seq_kl_forward"] - 0.6898899304887570) < 1.0e-10
    assert abs(div_ns["mean_seq_kl_reverse"] - 0.6898899304887570) < 1.0e-10  # != 0.683375 on teacher prefixes!
    assert abs(div_ns["mc_seq_tv"] - 0.5) < 1.0e-12

    # 5. P0-05: Concentrated Fisher pullback at [0, -40] with [1,2], [2,3], AND [1e9, 1e9+1] -> EXACT 4.248354e-18!
    h_f0 = torch.zeros((1, 1), dtype=torch.float64)
    b_f40 = torch.tensor([0.0, -40.0], dtype=torch.float64)
    ref_f40 = math.exp(-40.0) / ((1.0 + math.exp(-40.0)) ** 2)
    for w_pair in ([[1.0], [2.0]], [[2.0], [3.0]], [[1.0e9], [1.0e9 + 1.0]]):
        fp_c = compute_behavioral_fisher_pullback_v80(
            h_f0,
            torch.tensor(w_pair, dtype=torch.float64),
            torch.tensor([[0]], dtype=torch.int64),
            student_lm_bias=b_f40,
            tile_v=1,
        )
        assert (
            fp_c["psd_valid"] is True and abs(float(fp_c["fisher_pullback"][0, 0].item()) - ref_f40) / ref_f40 < 1.0e-11
        )

    # 6. P0-06 & P0-07: Shift invariance at uniform bias 1e16 in ALL 3 GKD modes + fractional ID rejection!
    h_s16 = torch.ones((1, 1), dtype=torch.float64)
    b_s16 = torch.tensor([1.0e16, 1.0e16], dtype=torch.float64)
    for m_sh, exp_g in (
        ("sft", [-0.5, 0.5]),
        ("forward_kl", [-0.3, 0.3]),
        ("reverse_kl", [-0.5 * math.log(2.0), 0.5 * math.log(2.0)]),
    ):
        hd16 = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd16.weight.zero_()
            hd16.bias.copy_(b_s16)
        r16 = apply_on_policy_gkd_step_v80(
            h_s16,
            hd16,
            target_ids=torch.tensor([0], dtype=torch.int64),
            topk_common_ids=torch.tensor([[0]], dtype=torch.int64),
            topk_logp_q=torch.log(torch.tensor([[0.8]], dtype=torch.float64)),
            tail_mass=torch.tensor([0.2], dtype=torch.float64),
            lr=1.0,
            mode=m_sh,
            tile_v=1,
        )
        assert r16["ok"] is True
        if m_sh == "sft":
            assert abs(r16["loss"] - math.log(2.0)) < 1.0e-12
        got_g = (-hd16.weight.detach().squeeze(1)).tolist()
        assert abs(got_g[0] - exp_g[0]) < 1.0e-11 and abs(got_g[1] - exp_g[1]) < 1.0e-11
    hd_frac = torch.nn.Linear(1, 3, bias=False, dtype=torch.float64)
    with pytest.raises(ValueError, match="int32/int64"):
        apply_on_policy_gkd_step_v80(h_s16, hd_frac, target_ids=torch.tensor([1.9]), mode="sft", tile_v=1)
    with pytest.raises(ValueError, match="int32/int64"):
        apply_on_policy_gkd_step_v80(
            h_s16,
            hd_frac,
            topk_common_ids=torch.tensor([[1.9]]),
            topk_logp_q=torch.log(torch.tensor([[0.8]], dtype=torch.float64)),
            tail_mass=torch.tensor([0.2], dtype=torch.float64),
            mode="forward_kl",
            tile_v=1,
        )

    # 7. P0-08, P1-04, P1-05, P1-06, P1-09:
    # P1-04: 21 distinct overlapping BF16 elements -> total_params == 21 AND weight_bytes == 42!
    class _Ov21(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            buf = torch.zeros(21, dtype=torch.bfloat16)
            self.a = torch.nn.Parameter(buf[:20])
            self.b = torch.nn.Parameter(buf[2:])

    l21 = measure_instantiated_model_ledger_v80(_Ov21())
    assert l21["total_params"] == 21 and l21["weight_bytes"] == 42
    # P1-05: Conditional Fano at N=100, A=2, base=0.9, alpha=1.0 -> EXACT 20.0 bits!
    f_cond = compute_fano_fact_bits_lower_bound_v80(
        num_facts=100, alphabet_size=2, target_retention=1.0, baseline_retention=0.9
    )
    assert abs(f_cond["conditional_fano_bits_lower_bound"] - 20.0) < 1.0e-12
    assert abs(f_cond["erasure_bits_exact"] - 20.0) < 1.0e-12
    # P1-06: H=diag(1, 1e-8), Y=(0,1)^T MUST NOT falsely certify exact_span!
    f_1e8 = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0, 1.0e-8], dtype=torch.float64)), torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    )
    assert f_1e8["truncated_positive_modes"] is True and f_1e8["cert_valid"] is False
    assert f_1e8["cert_scope"] == "numerical_truncated_span"
    # P1-09: Near-tie 6-key witness MUST NOT prune block 3!
    k_nt = torch.tensor(
        [[1.0, 0.001], [0.0, 1.0], [0.85, -0.53], [0.03, 0.97], [1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32
    )
    mem_nt = ChordDyadicFactMemoryV80(k_nt, torch.arange(6, dtype=torch.int64), block_size=2)
    q_nt = mem_nt.query(torch.tensor([[1.0, 0.0]], dtype=torch.float32), initial_blocks=2, exact_branch_and_bound=True)
    assert int(q_nt["best_indices"][0].item()) == 4 and abs(float(q_nt["best_cosine"][0].item()) - 1.0) < 1.0e-6
    # P0-08: Uncertainty-aware binomial LCB Fano check (2/16 null noise -> respects_fano=True; 13/16 -> False!)
    corp16 = build_independent_fact_corpus_v80(num_train=4, num_eval=16, alphabet_size=16, key_dim=8, seed=9)
    mem16 = ChordDyadicFactMemoryV80(corp16.train_keys, corp16.train_answers, block_size=2)
    ev_null = mem16.evaluate_fact_retention(
        corp16.eval_keys,
        corp16.eval_answers,
        alphabet_size=16,
        parametric_accuracy=2.0 / 16.0,
        parametric_bits_received=0.0,
    )
    ev_viol = mem16.evaluate_fact_retention(
        corp16.eval_keys,
        corp16.eval_answers,
        alphabet_size=16,
        parametric_accuracy=13.0 / 16.0,
        parametric_bits_received=0.0,
    )
    assert ev_null["parametric_respects_fano"] is True and ev_null["binomial_null_pvalue"] > 0.25
    assert ev_viol["parametric_respects_fano"] is False

    # 8. P0-09: Reject ALL 8 live-gate corruptions!
    req_t = ("math_prot", "code_prot")
    live_p = _make_auth_live_prov_v80(monkeypatch, seeds={"live_seed": 1})
    syn_p_bad = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="syn",
        argv=["--smoke"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"suite_seed": 1},
        extra={"evaluation_mode": "live_certified", "synthetic_verification_only": True},
        probe_packages=False,
    )
    base_live = {
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "required_protected_tiers": list(req_t),
        "run_provenance": live_p,
        "all_solvers_ok": True,
        "all_certificates_valid": True,
        "active_token_speedup_80": 3.0,
        "active_token_speedup_95": 5.0,
        "o2_kl_improvement_matched_calls": 0.1,
        "o2_holds_under_bit_control": True,
        "zipf_slope_identifiable": True,
        "zipf_slope_rel_err": 0.05,
        "fcd_beats_matched_random": True,
        "zb_ceiling_pred_abs_err": 0.01,
        "parametric_respects_fano": True,
        "retrieval_fact_retention": 0.99,
        "protected_tier_regressions": {"math_prot": 0.0, "code_prot": 0.0},
        "full_seq_kl_forward_ucb": 0.002,
        "full_seq_kl_measured": True,
        "num_eval_sequences": 16,
        "seq_kl_ci_n_clusters": 4,
    }
    for corrupt in (
        {k: v for k, v in base_live.items() if k != "evaluation_mode"},
        {k: v for k, v in base_live.items() if k != "synthetic_verification_only"},
        {k: v for k, v in base_live.items() if k not in ("evaluation_mode", "synthetic_verification_only")},
        {**base_live, "synthetic_verification_only": 1},
        {**base_live, "num_eval_sequences": 1, "seq_kl_ci_n_clusters": 8},
        {**base_live, "required_protected_tiers": ["wrong_tier"]},
        {**base_live, "run_provenance": syn_p_bad},
        {k: v for k, v in base_live.items() if k != "run_provenance"},
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                corrupt, required_protected_tiers=req_t, evaluation_mode="live_certified"
            )

    # 9. P1-02 (singleton [1, V] trap), P0-10/P1-11/P1-12 (smoke invariants, A6 non-oracle, cluster hash), P1-15 (cli)
    g1v = FakeCudaGuardV80(forbidden_vocab_dim=23, forbid_cpu=True)
    with FakeTensorMode(allow_non_fake_inputs=True), g1v:
        _ = torch.randn((1, 4), device="cuda", dtype=torch.bfloat16) @ torch.randn(
            (4, 23), device="cuda", dtype=torch.bfloat16
        )
    assert any("forbidden_vocab_alloc" in v for v in g1v.violations)

    # P1-12: Mutating eval_cluster_ids MUST break integrity!
    bad_cl = type(suite_26)(**{**suite_26.__dict__, "eval_cluster_ids": torch.zeros_like(suite_26.eval_cluster_ids)})
    assert verify_probe_suite_integrity_v80(bad_cl)["integrity_ok"] is False

    # P0-04 / P0-10 / P1-11: Default seed 2026 smoke (MC seq TV, UCB, matched A1/A2 & A5/A9, A8 3-comp, fitted beta!)
    sm26 = run_blackbox_recreation_probe_v80(seed=2026, suite=suite_26)
    assert sm26["arms"]["A0_frozen"]["eval"]["eval_divergence"]["mc_seq_tv"] > 0.1
    assert (
        sm26["arms"]["A0_frozen"]["eval"]["mc_seq_tv_ucb"]
        >= sm26["arms"]["A0_frozen"]["eval"]["eval_divergence"]["mc_seq_tv"]
    )
    assert (
        sm26["arms"]["A1_passive_O1_sft"]["oracle_meter"]["calls"]
        == sm26["arms"]["A2_passive_O2_topk"]["oracle_meter"]["calls"]
    )
    assert sm26["arms"]["A9_matched_random_control"]["budget_matched_to_a5"] is True
    assert sm26["arms"]["A3_protected_closed_form"]["protected_ridge"]["deployed_matches_fitted"] is True
    assert sm26["arms"]["A6_verified_self_play"]["uses_heldout_labels_for_selection"] is False
    assert sm26["arms"]["A8_combined"]["protected_projection_applied"] is True
    assert sm26["arms"]["A8_combined"]["retrieval_attached"] is True
    assert sm26["knee_50_80_95_ledger"]["beta_source"] == "fitted_empirical"
    assert abs(float(sm26["knee_50_80_95_ledger"]["zipf_beta"]) - float(sm26["observables"]["beta_zipf"])) < 1.0e-12

    # P1-06: Fault-injecting A3 frozen95 cert_valid=False MUST fail all_certificates_valid & emit SYNTHETIC_SMOKE_FAIL!
    from chord_v80.blackbox_recreation import pipeline_arms as _pa_mod

    orig_f95 = _pa_mod.detect_frozen95_feasibility_v80
    monkeypatch.setattr(
        _pa_mod,
        "detect_frozen95_feasibility_v80",
        lambda *a, **kw: {**orig_f95(*a, **kw), "cert_valid": False, "cert_scope": "numerical_truncated_span"},
    )
    sm_bad_f95 = run_blackbox_recreation_probe_v80(seed=2026, gen_tokens=2, top_k=4, suite=suite_26)
    assert sm_bad_f95["ok"] is False and sm_bad_f95["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"
    monkeypatch.setattr(_pa_mod, "detect_frozen95_feasibility_v80", orig_f95)

    # P0-10: A6 selection indices MUST be invariant to held-out teacher answers!
    from chord_v80.blackbox_recreation.pipeline_arms import run_a6_verified_self_play_arm_v80

    stu_a6 = clone_student_from_suite_v80(suite_26, device=torch.device("cpu"), dtype=torch.float32)
    t_seq_a = torch.cat([suite_26.eval_prompts, torch.full((8, 3), 2, dtype=torch.int64)], dim=1)
    t_seq_b = torch.cat([suite_26.eval_prompts, torch.full((8, 3), 5, dtype=torch.int64)], dim=1)
    torch.manual_seed(77)
    a6_a = run_a6_verified_self_play_arm_v80(stu_a6, suite_26, t_seq_a, prompt_len=6, gen_tokens=3, n_candidates=3)
    torch.manual_seed(77)
    a6_b = run_a6_verified_self_play_arm_v80(stu_a6, suite_26, t_seq_b, prompt_len=6, gen_tokens=3, n_candidates=3)
    assert a6_a["selected_candidate_indices"] == a6_b["selected_candidate_indices"]

    # P1-15: cuda:255 & cuda:256 rejected; exact 7B/1.5B BF16 byte estimates; permuted shared vocab rejected!
    from chord_v80.blackbox_recreation.cli import (
        _estimate_bf16_bytes_from_hf_config_v80,
        _verify_shared_tokenizer_alignment_v80,
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    for bad_dev in ("cuda:255", "cuda:256", "cuda:-1", "cuda:abc"):
        with pytest.raises(RuntimeError):
            validate_live_hf_device_v80(bad_dev)
    assert validate_live_hf_device_v80("cuda").index == 0
    cfg_7b = types.SimpleNamespace(
        vocab_size=152_064,
        hidden_size=3584,
        num_hidden_layers=28,
        intermediate_size=18_944,
        num_attention_heads=28,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    cfg_1p5b = types.SimpleNamespace(
        vocab_size=151_936,
        hidden_size=1536,
        num_hidden_layers=28,
        intermediate_size=8960,
        num_attention_heads=12,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    assert _estimate_bf16_bytes_from_hf_config_v80(cfg_7b) == 2 * QWEN25_7B_EXACT_PARAMS_V80
    assert _estimate_bf16_bytes_from_hf_config_v80(cfg_1p5b) == 2 * QWEN25_1P5B_EXACT_PARAMS_V80
    tok_a = types.SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    tok_b = types.SimpleNamespace(get_vocab=lambda: {"b": 0, "a": 1})
    with pytest.raises(ValueError, match="mismatch"):
        _verify_shared_tokenizer_alignment_v80(tok_a, tok_b, 2)
    tok_c1 = types.SimpleNamespace(convert_ids_to_tokens=lambda ids: [f"t{i}" for i in ids])
    tok_c2 = types.SimpleNamespace(convert_ids_to_tokens=lambda ids: [f"x{i}" for i in ids])
    _verify_shared_tokenizer_alignment_v80(tok_c1, tok_c1, 2)
    with pytest.raises(ValueError, match="mismatch"):
        _verify_shared_tokenizer_alignment_v80(tok_c1, tok_c2, 2)
    with pytest.raises(ValueError, match="get_vocab"):
        _verify_shared_tokenizer_alignment_v80(types.SimpleNamespace(), types.SimpleNamespace(), 2)

    # 10. Branch-coverage closure for new R4 paths in ledgers.py, pipeline_arms.py & tiled_vocab.py (>=90% Br ALL 14!)
    # ledgers.py: map_student_ids_to_common valid + bad dtype + out-of-range + non-contiguous parameter stride
    vm_l = CommonVocabMappingV80(16, 12, 8, eos_token_id=0, pad_token_id=1)
    assert vm_l.map_student_ids_to_common(torch.tensor([0, 7, 8, 11], dtype=torch.int64)).tolist() == [0, 7, 8, 8]
    with pytest.raises(ValueError):
        vm_l.map_student_ids_to_common(torch.tensor([0.0]))
    with pytest.raises(ValueError):
        vm_l.map_student_ids_to_common(torch.tensor([12], dtype=torch.int64))

    class _StridedMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16).t())
            self.frozen = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)

    assert measure_instantiated_model_ledger_v80(_StridedMod())["trainable_params"] == 16

    # pipeline_arms.py: biased _student_seq_logp_tiled_v80 & run_a9_matched_random_control_v80 default/oversized sched
    from chord_v80.blackbox_recreation.pipeline_arms import (
        _student_seq_logp_tiled_v80,
        run_a9_matched_random_control_v80,
    )

    stu_pb = clone_student_from_suite_v80(suite_26, device=torch.device("cpu"), dtype=torch.float32)
    stu_pb.lm_head = torch.nn.Linear(stu_pb.d_model, stu_pb.vocab_size, bias=True)
    assert _student_seq_logp_tiled_v80(
        stu_pb, suite_26.eval_prompts[:2], torch.ones((2, 2), dtype=torch.int64), tile_v=8
    ).shape == (2,)
    ev_s2 = torch.cat([suite_26.eval_prompts, torch.full((8, 2), 2, dtype=torch.int64)], dim=1)
    pr_s2 = torch.cat([suite_26.protected_eval_prompts, torch.full((4, 2), 2, dtype=torch.int64)], dim=1)
    a9_big = run_a9_matched_random_control_v80(
        suite_26,
        ev_s2,
        pr_s2,
        prompt_len=6,
        gen_tokens=2,
        top_k=4,
        quant_bits=8,
        lr=0.05,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=8,
        target_call_schedule=[(10, 2)],
    )
    assert a9_big["step"]["ok"] is True

    # tiled_vocab.py: HeldOutEvaluatorV80 guards, mixed OTHER/non-OTHER batch, n_priv=0 dead branch & branch pruning!
    with pytest.raises(ValueError, match="max_exact_branches"):
        HeldOutEvaluatorV80(_perm_model(False), vm_perm, max_exact_branches=0)
    with pytest.raises(ValueError, match="callable"):
        HeldOutEvaluatorV80("bad", vm_perm)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int32/int64"):
        ev_perm.evaluate_sequence_divergence(_perm_model(True), torch.zeros((1, 3), dtype=torch.float32), prompt_len=1)
    with pytest.raises(ValueError, match="Prompt tokens"):
        ev_perm.evaluate_sequence_divergence(
            _perm_model(True), torch.tensor([[2, 0, 0]], dtype=torch.int64), prompt_len=1
        )
    with pytest.raises(ValueError, match="Generated tokens"):
        ev_perm.evaluate_sequence_divergence(
            _perm_model(True), torch.tensor([[0, 99, 0]], dtype=torch.int64), prompt_len=1
        )
    # Mixed batch (row 0 has NO OTHER prefix, row 1 HAS OTHER prefix) + branch pruning (max_exact_branches=1)!
    ev_prune = HeldOutEvaluatorV80(_perm_model(False), vm_perm, max_exact_branches=1)
    mix_seqs = torch.tensor([[0, 1, 0], [0, 2, 0]], dtype=torch.int64)
    div_mix = ev_prune.evaluate_sequence_divergence(_perm_model(True), mix_seqs, prompt_len=1)
    assert div_mix["exact_marginalized"] is False and div_mix["reverse_kl_on_student_prefixes"] is False
    # Zero student private tokens (n_priv=0) with OTHER in conditioning prefix -> support_mismatch=True!
    vm_nop = CommonVocabMappingV80(4, 2, 2, eos_token_id=0, pad_token_id=1)
    ev_nop = HeldOutEvaluatorV80(_perm_model(False), vm_nop)
    div_nop = ev_nop.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 2), dtype=torch.float64),
        torch.tensor([[0, 2, 0]], dtype=torch.int64),
        prompt_len=1,
    )
    assert div_nop["support_mismatch"] is True
    # Bad teacher/student dims & non-finite logits in vault evaluator
    ev_bad_t = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 9)), vm_perm)
    with pytest.raises(ValueError, match="V_T=4"):
        ev_bad_t.evaluate_sequence_divergence(_perm_model(True), mix_seqs, prompt_len=1)
    ev_nan_t = HeldOutEvaluatorV80(lambda x: torch.full((x.shape[0], x.shape[1], 4), float("nan")), vm_perm)
    with pytest.raises(ValueError, match="non-finite"):
        ev_nan_t.evaluate_sequence_divergence(_perm_model(True), mix_seqs, prompt_len=1)
    with pytest.raises(ValueError, match="V_S=4"):
        ev_perm.evaluate_sequence_divergence(lambda x: torch.zeros((x.shape[0], x.shape[1], 9)), mix_seqs, prompt_len=1)
    with pytest.raises(ValueError, match="non-finite"):
        ev_perm.evaluate_sequence_divergence(
            lambda x: torch.full((x.shape[0], x.shape[1], 4), float("nan")), mix_seqs, prompt_len=1
        )
    # Zero-probability branch termination (new_lw all -inf)
    ev_zero = HeldOutEvaluatorV80(
        lambda x: torch.tensor([[[0.0, -1.0e9, 0.0, 0.0]] * x.shape[1]] * x.shape[0], dtype=torch.float64), vm_perm
    )
    div_z = ev_zero.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64),
        torch.tensor([[0, 2, 1, 0]], dtype=torch.int64),
        prompt_len=1,
    )
    assert math.isfinite(div_z["mean_step_tv"])


def test_r5_close_all_astra_r4_findings_and_10_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Directly verify ALL 18 Astra R4 findings (6 P0, 9 P1, 3 P2) & kill ALL 10 surviving mutations!"""
    import gc
    import weakref

    # 1. R4-P0-01: Extreme-tail forward-KL GKD gradient at gap=720 AND gap=800 -> exact [+0.2, -0.2]!
    h1 = torch.ones((1, 1), dtype=torch.float64)
    for gap in (700.0, 720.0, 800.0):
        hd = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd.weight.zero_()
            hd.bias.copy_(torch.tensor([0.0, -gap], dtype=torch.float64))
        res_g = apply_on_policy_gkd_step_v80(
            h1,
            hd,
            topk_common_ids=torch.tensor([[0]], dtype=torch.int64),
            topk_logp_q=torch.log(torch.tensor([[0.8]], dtype=torch.float64)),
            tail_mass=torch.tensor([0.2], dtype=torch.float64),
            lr=1.0,
            mode="forward_kl",
            tile_v=1,
        )
        assert res_g["ok"] is True
        g_rec = (-hd.weight.detach().squeeze(1)).tolist()
        assert abs(g_rec[0] - 0.2) < 1.0e-12 and abs(g_rec[1] + 0.2) < 1.0e-12

    # 2. R4-P0-02: Truncated marginalization (seed=2028) MUST fail all_certificates_valid & full_seq_kl_measured!
    sm_2028 = run_blackbox_recreation_probe_v80(seed=2028)
    assert sm_2028["arms"]["A5_active_O3plus_gkd"]["eval"]["eval_divergence"]["exact_marginalized"] is False
    assert sm_2028["ok"] is False and sm_2028["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"
    assert sm_2028["gates"]["gates"]["G0_all_solvers_and_certs_ok"] is False
    assert sm_2028["gates"]["gates"]["G10_full_seq_kl_95"] is False

    # 3. R4-P0-03: Reject ALL 3 contradictory/admission-only live-provenance bypasses!
    req_t = ("math_prot",)
    base_live = {
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "required_protected_tiers": list(req_t),
        "all_solvers_ok": True,
        "all_certificates_valid": True,
        "active_token_speedup_80": 3.0,
        "active_token_speedup_95": 5.0,
        "o2_kl_improvement_matched_calls": 0.1,
        "o2_holds_under_bit_control": True,
        "zipf_slope_identifiable": True,
        "zipf_slope_rel_err": 0.05,
        "fcd_beats_matched_random": True,
        "zb_ceiling_pred_abs_err": 0.01,
        "parametric_respects_fano": True,
        "retrieval_fact_retention": 0.99,
        "protected_tier_regressions": {"math_prot": 0.0},
        "full_seq_kl_forward_ucb": 0.002,
        "full_seq_kl_measured": True,
        "num_eval_sequences": 16,
        "seq_kl_ci_n_clusters": 4,
    }
    prov_omitted = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        argv=["--live-hf"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={},
        probe_packages=False,
    )
    prov_adm = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        argv=["--live-hf"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={
            "mode": "live_hf_admission_only",
            "evaluation_mode": "live_certified",
            "synthetic_verification_only": False,
        },
        probe_packages=False,
    )
    prov_smoke_args = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        argv=["--smoke"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={
            "mode": "live_capability_eval",
            "evaluation_mode": "live_certified",
            "synthetic_verification_only": False,
        },
        probe_packages=False,
    )
    prov_syn_id = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="synthetic_asymmetric_qwen25_probe",
        argv=["--live-hf"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={
            "mode": "live_capability_eval",
            "evaluation_mode": "live_certified",
            "synthetic_verification_only": False,
        },
        probe_packages=False,
    )
    prov_wrong_eval = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        argv=["--live-hf"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={
            "mode": "live_capability_eval",
            "evaluation_mode": "synthetic_smoke",
            "synthetic_verification_only": False,
        },
        probe_packages=False,
    )
    prov_wrong_syn = build_run_provenance_v80(
        source_paths=[_CLI_SCRIPT],
        model_id="Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        argv=["--live-hf"],
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"s": 1},
        extra={
            "mode": "live_capability_eval",
            "evaluation_mode": "live_certified",
            "synthetic_verification_only": True,
        },
        probe_packages=False,
    )
    for bad_prov in (prov_omitted, prov_adm, prov_smoke_args, prov_syn_id, prov_wrong_eval, prov_wrong_syn):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                {**base_live, "run_provenance": bad_prov},
                required_protected_tiers=req_t,
                evaluation_mode="live_certified",
            )
    base_syn = {**base_live, "evaluation_mode": "synthetic_smoke", "synthetic_verification_only": True}
    for bad_syn_ev in (
        {**base_syn, "synthetic_verification_only": False},
        {**base_syn, "run_provenance": "not_a_mapping"},
        {**base_syn, "run_provenance": prov_adm},
        {**base_syn, "run_provenance": prov_wrong_syn},
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                bad_syn_ev, required_protected_tiers=req_t, evaluation_mode="synthetic_smoke"
            )

    # 4. R4-P0-04: FCD maps student native private IDs (8, 9, 10, 11) to common OTHER -> first_div == [2], 0 CF!
    vm_priv = CommonVocabMappingV80(12, 12, 8, eos_token_id=0, pad_token_id=1)
    for priv_tok in (8, 9, 10, 11):

        def _priv_t(x: Tensor, tok: int = priv_tok) -> Tensor:
            out = torch.full((x.shape[0], x.shape[1], 12), -10.0, dtype=torch.float32)
            out[:, :, tok] = 10.0
            return out

        o3_p = SealedTeacherOracleV80(_priv_t, vm_priv, channel="O3", budget=OracleBudgetV80(max_calls=8))
        fcd_p = locate_blackbox_fcd_v80(
            o3_p, torch.ones((1, 2), dtype=torch.int64), torch.full((1, 2), priv_tok, dtype=torch.int64)
        )
        assert fcd_p["first_div_positions"].tolist() == [2]
        assert fcd_p["any_diverged"] is False and len(fcd_p["counterfactual_responses"]) == 0
        assert fcd_p["prefix_contained_private_tokens"] is True

    # 5. R4-P0-05 + Mutation #5 & #6: A8 causal retrieval intervention + A8 projection verification!
    from chord_v80.blackbox_recreation.pipeline_arms import (
        run_a3_protected_closed_form_arm_v80,
        run_a6_verified_self_play_arm_v80,
        run_a8_combined_arm_v80,
        run_g3_bit_controlled_comparison_v80,
    )

    suite_26 = build_synthetic_probe_suite_v80(seed=2026)
    ev_o = suite_26.make_sealed_oracle(channel="O1", budget=OracleBudgetV80(max_calls=4))
    ev_seqs = torch.cat(
        [suite_26.eval_prompts, ev_o.query(suite_26.eval_prompts, max_new_tokens=2).generated_ids], dim=1
    )
    pr_seqs = torch.cat(
        [suite_26.protected_eval_prompts, ev_o.query(suite_26.protected_eval_prompts, max_new_tokens=2).generated_ids],
        dim=1,
    )
    fc26 = suite_26.fact_corpus
    mem_good = ChordDyadicFactMemoryV80(fc26.train_keys, fc26.train_answers, block_size=4)
    mem_bad = ChordDyadicFactMemoryV80(fc26.train_keys, (fc26.train_answers + 1) % fc26.alphabet_size, block_size=4)
    torch.manual_seed(55)
    a8_good = run_a8_combined_arm_v80(
        suite_26,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        top_k=4,
        quant_bits=8,
        lr=0.05,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=16,
        fact_memory=mem_good,
    )
    torch.manual_seed(55)
    a8_bad = run_a8_combined_arm_v80(
        suite_26,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        top_k=4,
        quant_bits=8,
        lr=0.05,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=16,
        fact_memory=mem_bad,
    )
    assert a8_good["retrieval_causally_wired"] is True and a8_good["retrieval_stored_accuracy"] == 1.0
    assert a8_bad["retrieval_stored_accuracy"] == 0.0
    assert (
        abs(
            a8_good["eval"]["eval_divergence"]["mean_seq_kl_forward"]
            - a8_bad["eval"]["eval_divergence"]["mean_seq_kl_forward"]
        )
        > 1.0e-4
    )
    # Mutation #5: Verify A8 gradient projection strictly changes the updated LM head vs unprojected!
    orig_gkd = __import__("chord_v80.blackbox_recreation.pipeline_arms", fromlist=["apply_on_policy_gkd_step_v80"])
    seen_projs: list[Tensor] = []
    real_gkd = orig_gkd.apply_on_policy_gkd_step_v80

    def _spy_gkd(*a: object, **kw: object) -> dict[str, object]:
        gp = kw.get("grad_projector")
        if isinstance(gp, Tensor):
            seen_projs.append(gp.detach().clone())
        return real_gkd(*a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(orig_gkd, "apply_on_policy_gkd_step_v80", _spy_gkd)
    _ = run_a8_combined_arm_v80(
        suite_26,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        top_k=4,
        quant_bits=8,
        lr=0.05,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=16,
    )
    monkeypatch.setattr(orig_gkd, "apply_on_policy_gkd_step_v80", real_gkd)
    assert len(seen_projs) > 0 and float((seen_projs[0] - torch.eye(16, dtype=torch.float64)).abs().max().item()) > 0.05

    # 6. R4-P0-06 + R4-P2-03 + Mutations #8 & #9: Genuine G3 bit-controlled O1 vs O2 & G5 matching ledger!
    g3_bc = run_g3_bit_controlled_comparison_v80(
        suite_26,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        top_k=8,
        quant_bits=8,
        lr=0.08,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=16,
    )
    assert g3_bc["bit_budget_satisfied"] is True
    assert g3_bc["o2_meter"]["wire_bits"] <= g3_bc["o1_meter"]["wire_bits"]
    sm26 = run_blackbox_recreation_probe_v80(seed=2026, gen_tokens=2, top_k=4, suite=suite_26)
    g5_l = sm26["arms"]["A9_matched_random_control"]["g5_budget_matching_ledger"]
    assert g5_l["calls_matched"] is True and g5_l["output_tokens_matched"] is True and g5_l["wire_bits_matched"] is True
    assert "prompt_tokens_delta" in g5_l and "optimizer_steps_delta" in g5_l
    # Mutation #8 & #9: G3 bit-comparability False when O2 > O1 bits; G5 1-bit mismatch -> False!
    assert (
        sm26["arms"]["A2_passive_O2_topk"]["oracle_meter"]["wire_bits"]
        <= sm26["arms"]["A1_passive_O1_sft"]["oracle_meter"]["wire_bits"]
    ) is False
    a5_b = sm26["arms"]["A5_active_O3plus_gkd"]["oracle_meter"]["wire_bits"]
    assert (a5_b == sm26["arms"]["A9_matched_random_control"]["oracle_meter"]["wire_bits"]) is True
    assert (a5_b == sm26["arms"]["A9_matched_random_control"]["oracle_meter"]["wire_bits"] - 1) is False

    # 7. R4-P1-01: H=diag(1, 1e-13) and diag(1, 1e-14) MUST NOT falsely certify exact_span!
    for eps_sv in (1.0e-8, 1.0e-13, 1.0e-14):
        f_eps = detect_frozen95_feasibility_v80(
            torch.diag(torch.tensor([1.0, eps_sv], dtype=torch.float64)),
            torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        )
        assert f_eps["cert_valid"] is False and f_eps["cert_scope"] == "numerical_truncated_span"
        assert f_eps["truncated_positive_modes"] is True

    # 8. R4-P1-02 + Mutation #7: A3 FP16 overflow MUST return ok=False, deployed_matches_fitted=False; exact row check!
    h_ov = torch.eye(4, 16, dtype=torch.float32)
    ids_ov = torch.tensor([[0], [1], [2], [3]], dtype=torch.int64)
    lp_ov = torch.full((4, 1), -1.0e9, dtype=torch.float64)
    a3_ov = run_a3_protected_closed_form_arm_v80(
        suite_26,
        h_ov,
        ids_ov,
        lp_ov,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        device=torch.device("cpu"),
        dtype=torch.float16,
        tile_v=16,
    )
    assert a3_ov["protected_ridge"]["ok"] is False and a3_ov["protected_ridge"]["deployed_matches_fitted"] is False
    # Mutation #7: Verify A3 deploys fitted delta_w to the exact active vocab rows (not reversed)!
    stu_a3_spy: list[Tensor] = []
    orig_score = orig_gkd.score_arm_post_freeze_v80

    def _cap_a3(student: MiniCausalLMV80, *a: object, **kw: object) -> dict[str, object]:
        stu_a3_spy.append(student.lm_head.weight.detach().clone())
        return orig_score(student, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(orig_gkd, "score_arm_post_freeze_v80", _cap_a3)
    h_a3 = torch.randn((4, 16), dtype=torch.float32)
    ids_a3 = torch.tensor([[2, 5], [2, 5], [5, 7], [7, 2]], dtype=torch.int64)
    lp_a3 = torch.tensor([[-0.2, -2.0], [-0.3, -1.8], [-1.9, -0.25], [-0.4, -1.7]], dtype=torch.float64)
    a3_ok = run_a3_protected_closed_form_arm_v80(
        suite_26,
        h_a3,
        ids_a3,
        lp_a3,
        ev_seqs,
        pr_seqs,
        prompt_len=6,
        gen_tokens=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=16,
    )
    monkeypatch.setattr(orig_gkd, "score_arm_post_freeze_v80", orig_score)
    assert a3_ok["protected_ridge"]["deployed_matches_fitted"] is True
    w_diff = stu_a3_spy[0] - suite_26.student_init_state["lm_head.weight"]
    assert float(w_diff[2].abs().max().item()) > 0.0 and float(w_diff[0].abs().max().item()) == 0.0
    assert float((w_diff[2] - w_diff[7]).abs().max().item()) > 1.0e-4

    # 9. R4-P1-03: Positive-scale invariance of exact retrieval at 1e20 and 1e-15!
    k_base = torch.tensor(
        [[1.0, 0.001], [0.0, 1.0], [0.85, -0.53], [0.03, 0.97], [1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32
    )
    for sc in (1.0, 1.0e20, 1.0e-15):
        k_s = k_base.clone()
        k_s[4] = k_s[4] * sc
        mem_s = ChordDyadicFactMemoryV80(k_s, torch.arange(6, dtype=torch.int64), block_size=2)
        q_s = mem_s.query(
            torch.tensor([[1.0, 0.0]], dtype=torch.float32), initial_blocks=2, exact_branch_and_bound=True
        )
        assert int(q_s["best_indices"][0].item()) == 4 and q_s["exact_certified"] is True

    # 10. R4-P1-04: Zero pre-computation scalar syncs in cluster_bootstrap_ci_v80 (only 1 final readback!)
    sync_ops: list[str] = []

    class _SyncSpy(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(
            self, func: object, types: object, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None
        ) -> object:
            name = str(func)
            if "_local_scalar_dense" in name or "sort" in name:
                sync_ops.append(name)
            return func(*args, **({} if kwargs is None else kwargs))  # type: ignore[operator]

    with _SyncSpy():
        _ = cluster_bootstrap_ci_v80(
            torch.tensor([0.1, 0.2, 0.8, 0.9], dtype=torch.float64),
            torch.tensor([0, 0, 1, 1], dtype=torch.int64),
            n_resamples=20,
        )
    assert all("_local_scalar_dense" not in s for s in sync_ops)

    # 11. R4-P1-05: Strided buf[::2] (11 distinct BF16 elements = 22 B, NOT 21 / 42 B!)
    class _Stride11(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            buf = torch.zeros(21, dtype=torch.bfloat16)
            self.p = torch.nn.Parameter(buf[::2])

    led11 = measure_instantiated_model_ledger_v80(_Stride11())
    assert led11["total_params"] == 11 and led11["weight_bytes"] == 22

    # 12. R4-P1-06: Incomplete / empty tokenizer mappings MUST be rejected!
    from chord_v80.blackbox_recreation.cli import _verify_shared_tokenizer_alignment_v80

    for tok_pair in (
        (types.SimpleNamespace(get_vocab=lambda: {}), types.SimpleNamespace(get_vocab=lambda: {})),
        (types.SimpleNamespace(get_vocab=lambda: {"a": 0}), types.SimpleNamespace(get_vocab=lambda: {"a": 0})),
        (
            types.SimpleNamespace(convert_ids_to_tokens=lambda ids: ["" for _ in ids]),
            types.SimpleNamespace(convert_ids_to_tokens=lambda ids: ["" for _ in ids]),
        ),
    ):
        with pytest.raises(ValueError):
            _verify_shared_tokenizer_alignment_v80(tok_pair[0], tok_pair[1], 2)

    # 13. R4-P1-07 + Mutation #1: Strict integer dtype at ALL 4 entry points + rev-KL-only fractional-ID guard!
    vm_i = CommonVocabMappingV80(8, 8, 8, eos_token_id=0, pad_token_id=1)
    o3_i = SealedTeacherOracleV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 8)), vm_i, channel="O3")
    with pytest.raises(ValueError, match="int32/int64"):
        o3_i.query(torch.tensor([[1.5, 2.0]]), max_new_tokens=1)
    with pytest.raises(ValueError, match="int32/int64"):
        o3_i.query(torch.ones((1, 2), dtype=torch.int64), max_new_tokens=1, forced_prefix=torch.tensor([[1.5]]))
    with pytest.raises(ValueError, match="int32/int64"):
        locate_blackbox_fcd_v80(o3_i, torch.ones((1, 2), dtype=torch.int64), torch.tensor([[1.5, 2.0]]))
    with pytest.raises(ValueError, match="int32/int64"):
        coarsened_topk_kl_tv_f64_v80(
            torch.log(torch.tensor([[0.5]], dtype=torch.float64)),
            torch.tensor([0.5], dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            torch.tensor([math.log(2.0)], dtype=torch.float64),
            topk_ids=torch.tensor([[1.9]]),
        )
    bad_fcl = type(suite_26)(
        **{**suite_26.__dict__, "eval_cluster_ids": suite_26.eval_cluster_ids.to(torch.float32) + 0.5}
    )
    assert verify_probe_suite_integrity_v80(bad_fcl)["integrity_ok"] is False
    # Mutation #1: Fractional ID explicitly rejected in reverse_kl mode!
    hd_r = torch.nn.Linear(1, 3, bias=False, dtype=torch.float64)
    with pytest.raises(ValueError, match="int32/int64"):
        apply_on_policy_gkd_step_v80(
            h1,
            hd_r,
            topk_common_ids=torch.tensor([[1.9]]),
            topk_logp_q=torch.log(torch.tensor([[0.8]], dtype=torch.float64)),
            tail_mass=torch.tensor([0.2], dtype=torch.float64),
            mode="reverse_kl",
            tile_v=1,
        )

    # 14. R4-P1-08 & R4-P2-02: Vault weakref GC release AND single-field vars(evaluator) == {'_vault_handle'}!
    t_gc = MiniCausalLMV80(vocab_size=12, d_model=4, d_ff=8, num_layers=1)
    ref_t = weakref.ref(t_gc)
    o_gc = SealedTeacherOracleV80(t_gc.forward, vm_priv, channel="O1")
    e_gc = HeldOutEvaluatorV80(t_gc.forward, vm_priv)
    assert list(vars(e_gc).keys()) == ["_vault_handle"] and isinstance(e_gc._vault_handle, int)
    del t_gc, o_gc, e_gc
    gc.collect()
    assert ref_t() is None

    # 15. R4-P1-09: Reverse-only support mismatch sets support_mismatch=True & reverse_support_mismatch=True!
    vm_rev = CommonVocabMappingV80(8, 10, 8, eos_token_id=0, pad_token_id=1)
    ev_rev = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 8), dtype=torch.float64), vm_rev)
    div_rev = ev_rev.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 10), dtype=torch.float64),
        torch.tensor([[0, 2, 3]], dtype=torch.int64),
        prompt_len=1,
        student_sequences=torch.tensor([[0, 2, 3]], dtype=torch.int64),
    )
    assert div_rev["forward_support_mismatch"] is False and div_rev["reverse_support_mismatch"] is True
    assert div_rev["support_mismatch"] is True

    # 16. Mutations #2, #3, #4, #10:
    # Mutation #2: Exact Clopper-Pearson alpha=0.01 vs alpha=0.05 inversion!
    from chord_v80.blackbox_recreation.fact_retrieval import _binomial_one_sided_lcb_v80, _binomial_upper_tail_v80

    lcb_99 = _binomial_one_sided_lcb_v80(16, 13, alpha=0.01)
    lcb_95 = _binomial_one_sided_lcb_v80(16, 13, alpha=0.05)
    assert abs(_binomial_upper_tail_v80(16, 13, lcb_99) - 0.01) < 1.0e-12 and lcb_99 < lcb_95 - 0.05
    # Mutation #3 & #4: A6 controlled competing candidates (consensus beats logp & invariant to gold swap)!
    stu_a6 = clone_student_from_suite_v80(suite_26, device=torch.device("cpu"), dtype=torch.float32)
    cands_iter = iter(
        [
            torch.full((8, 2), 2, dtype=torch.int64),
            torch.full((8, 2), 5, dtype=torch.int64),
            torch.full((8, 2), 5, dtype=torch.int64),
        ]
    )
    lps_iter = iter(
        [
            torch.full((8,), -0.1, dtype=torch.float64),  # cand 0 has slightly higher logp
            torch.full((8,), -1.0, dtype=torch.float64),  # cand 1 & 2 form 2/3 consensus!
            torch.full((8,), -1.0, dtype=torch.float64),
        ]
    )
    monkeypatch.setattr(orig_gkd, "student_tiled_rollout_v80", lambda *a, **kw: next(cands_iter))
    monkeypatch.setattr(orig_gkd, "_student_seq_logp_tiled_v80", lambda *a, **kw: next(lps_iter))
    t_gold2 = torch.cat([suite_26.eval_prompts, torch.full((8, 2), 2, dtype=torch.int64)], dim=1)
    a6_cons = run_a6_verified_self_play_arm_v80(stu_a6, suite_26, t_gold2, prompt_len=6, gen_tokens=2, n_candidates=3)
    assert all(idx in (1, 2) for idx in a6_cons["selected_candidate_indices"])  # consensus chose 5 over gold 2!
    # Mutation #10: Direct singleton [1, 23] allocation trapped across ALL 4 dtypes WITHOUT allocating [4, 23]!
    for dt_s in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        g_s = FakeCudaGuardV80(forbidden_vocab_dim=23, forbid_cpu=True)
        with FakeTensorMode(allow_non_fake_inputs=True), g_s:
            _ = torch.zeros((1, 23), device="cuda", dtype=dt_s)
        assert any("forbidden_vocab_alloc" in v for v in g_s.violations)


def test_genuine_transformers_qwen2_blackbox_contract_v80() -> None:
    """Genuine transformers Qwen2ForCausalLM asymmetric-vocab sealed-oracle contract test (skipped if absent)."""
    transformers = pytest.importorskip("transformers")
    cfg_t = transformers.Qwen2Config(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    cfg_s = transformers.Qwen2Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    torch.manual_seed(42)
    tea = transformers.Qwen2ForCausalLM(cfg_t).eval()
    stu = transformers.Qwen2ForCausalLM(cfg_s).eval()
    vm = CommonVocabMappingV80(48, 40, 40, eos_token_id=0, pad_token_id=1)
    oracle = SealedTeacherOracleV80(lambda x: tea(x).logits, vm, channel="O3+", top_k=4)
    prompts = torch.randint(2, 40, (2, 4), dtype=torch.int64)
    resp = oracle.query(prompts, max_new_tokens=2, include_rationale=True)
    assert resp.generated_ids.shape == (2, 2) and resp.topk_common_ids is not None
    ev = HeldOutEvaluatorV80(lambda x: tea(x).logits, vm)
    div = ev.evaluate_sequence_divergence(
        lambda x: stu(x).logits, torch.cat([prompts, resp.generated_ids], dim=1), prompt_len=4
    )
    assert div["mean_seq_kl_forward"] >= 0.0 and 0.0 <= div["mc_seq_tv"] <= 1.0


def test_r6_close_all_astra_r5_findings_and_9_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 9 Astra R5 findings (2 P0, 5 P1, 2 P2) & kill ALL 9 surviving mutations."""
    import chord_v80.blackbox_recreation.pipeline as pipe_mod
    import chord_v80.blackbox_recreation.pipeline_arms as arms_mod
    from chord_v80.blackbox_recreation.cli import _verify_shared_tokenizer_alignment_v80
    from chord_v80.blackbox_recreation.pipeline_arms import (
        run_g3_bit_controlled_comparison_v80,
        score_arm_post_freeze_v80,
    )

    # 1. R5-P0-01: Parser forbids abbreviations (--smo/--self-t); live_certified requires affirmative CUDA provenance!
    parser = build_arg_parser_v80()
    for abbr in (["--smo"], ["--self-t"]):
        with pytest.raises(SystemExit):
            parser.parse_args(abbr)

    def _make_live_prov(**overrides: Any) -> dict[str, Any]:
        cuda_flag = overrides.pop("cuda_available", True)
        return _make_auth_live_prov_v80(monkeypatch, runtime_overrides={"cuda_available": cuda_flag}, **overrides)

    req_t = ("math_prot",)
    base_live: dict[str, Any] = {
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "required_protected_tiers": list(req_t),
        "all_solvers_ok": True,
        "all_certificates_valid": True,
        "active_token_speedup_80": 3.0,
        "active_token_speedup_95": 5.0,
        "o2_kl_improvement_matched_calls": 0.1,
        "o2_holds_under_bit_control": True,
        "zipf_slope_identifiable": True,
        "zipf_slope_rel_err": 0.05,
        "fcd_beats_matched_random": True,
        "zb_ceiling_pred_abs_err": 0.01,
        "parametric_respects_fano": True,
        "retrieval_fact_retention": 0.99,
        "protected_tier_regressions": {"math_prot": 0.0},
        "full_seq_kl_forward_ucb": 0.002,
        "full_seq_kl_measured": True,
        "num_eval_sequences": 16,
        "seq_kl_ci_n_clusters": 4,
    }
    for gp in (
        _make_live_prov(
            model_revision=None,
            model_revisions={"teacher": "rev_t", "student": "rev_s"},
            argv=["--live-hf", "--device=cuda:0"],
        ),
        _make_live_prov(argv=["--live-hf", "--device", "cuda"]),
    ):
        g_res = evaluate_blackbox_recreation_gates_v80(
            _sign_live_ev_v80({**base_live, "run_provenance": gp}),
            required_protected_tiers=req_t,
            evaluation_mode="live_certified",
        )
        assert g_res["verdict"] == "PASS"
    bad_provs = [
        _make_live_prov(argv=["--smo"]),
        _make_live_prov(argv=["--self-t"]),
        _make_live_prov(argv=["--SMOKE"]),
        _make_live_prov(argv=["--SmOkE"]),
        _make_live_prov(argv=["--live-hf", "--device", "cuda:0", "--smo"]),
        _make_live_prov(argv=[]),
        _make_live_prov(argv=["--device", "cpu"]),
        _make_live_prov(argv=["--liv", "--device", "cuda"]),
        _make_live_prov(argv=["--live-hf"]),
        _make_live_prov(argv=["--live-hf", "--device"]),
        _make_live_prov(argv=["--live-hf", "--device", "cpu"]),
        _make_live_prov(argv=["--live-hf", "--device=cuda:0", "--device=cpu"]),
        _make_live_prov(cuda_available=False),
        _make_live_prov(dataset_splits={}),
        _make_live_prov(model_revision=None),
        _make_live_prov(model_id="mock_qwen_model"),
        _make_live_prov(extra=None),
    ]
    for bp in bad_provs:
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                {**base_live, "run_provenance": bp}, required_protected_tiers=req_t, evaluation_mode="live_certified"
            )

    # 2. R5-P0-02: Zero-[M, V_S] tiled A8 post-freeze scoring (V=67, 4-dtype FakeCUDA = 0 violations + FP64 parity!)
    v_t67, v_s67, v_sh67 = 80, 67, 60
    vm67 = CommonVocabMappingV80(v_t67, v_s67, v_sh67, eos_token_id=0, pad_token_id=1)
    for dt_f in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        g67 = FakeCudaGuardV80(forbidden_vocab_dim=v_s67, forbid_cpu=True)
        with FakeTensorMode(allow_non_fake_inputs=True), g67:
            dev_c = torch.device("cuda")
            t67 = MiniCausalLMV80(vocab_size=v_t67, d_model=8, d_ff=16, num_layers=1, device=dev_c, dtype=dt_f)
            s67 = MiniCausalLMV80(vocab_size=v_s67, d_model=8, d_ff=16, num_layers=1, device=dev_c, dtype=dt_f)
            k67 = torch.randn((8, 8), device=dev_c, dtype=dt_f)
            a67 = torch.arange(8, device=dev_c, dtype=torch.int64)
            m67 = ChordDyadicFactMemoryV80(k67, a67, block_size=4)
            p67 = torch.ones((4, 4), device=dev_c, dtype=torch.int64)
            seq67 = torch.ones((4, 6), device=dev_c, dtype=torch.int64)
            fs67 = types.SimpleNamespace(
                vocab_map=vm67,
                eval_prompts=p67,
                protected_eval_prompts=p67,
                eval_cluster_ids=torch.arange(4, device=dev_c, dtype=torch.int64) // 2,
                evaluator=HeldOutEvaluatorV80(t67.forward, vm67),
            )
            _ = score_arm_post_freeze_v80(
                s67,
                fs67,  # type: ignore[arg-type]
                seq67,
                seq67,
                prompt_len=4,
                gen_tokens=2,
                tile_v=16,
                retrieval_memory=m67,
                retrieval_alpha=0.5,
            )
        assert len(g67.violations) == 0, f"{dt_f}: {g67.violations[:5]}"

    # Parity of tiled student evaluation (fast path, slow OTHER path, bias, retrieval, pruning, n_priv=0, error guards)
    torch.manual_seed(19)
    vm_p = CommonVocabMappingV80(12, 10, 7, eos_token_id=0, pad_token_id=1)
    t_par = MiniCausalLMV80(vocab_size=12, d_model=6, d_ff=12, num_layers=1, dtype=torch.float64).eval()
    s_par = MiniCausalLMV80(vocab_size=10, d_model=6, d_ff=12, num_layers=1, dtype=torch.float64).eval()
    s_par.lm_head = torch.nn.Linear(6, 10, bias=True, dtype=torch.float64)
    k_par = torch.randn((8, 6), dtype=torch.float64)
    m_par = ChordDyadicFactMemoryV80(k_par, torch.arange(8, dtype=torch.int64), block_size=4)
    ev_par = HeldOutEvaluatorV80(t_par.forward, vm_p)

    def _dense_ret_logits(x: Tensor) -> Tensor:
        hx = s_par.forward_hidden(x)
        lg = s_par.lm_head(hx).to(torch.float64)
        b_x, t_x, d_x = int(hx.shape[0]), int(hx.shape[1]), int(hx.shape[2])
        rq = m_par.query(hx.reshape(b_x * t_x, d_x), initial_blocks=2, min_cosine=-1.0)
        tok = (rq["pred_answers"] % 7).reshape(b_x, t_x, 1)
        bst = (0.5 * torch.where(rq["hit_mask"], 0.5 * (1.0 + rq["best_cosine"]), 0.0)).reshape(b_x, t_x, 1)
        return lg.scatter_add(2, tok, bst)

    def _sparse_bias_par(h2d: Tensor) -> tuple[Tensor, Tensor]:
        rq = m_par.query(h2d, initial_blocks=2, min_cosine=-1.0)
        return rq["pred_answers"] % 7, 0.5 * torch.where(rq["hit_mask"], 0.5 * (1.0 + rq["best_cosine"]), 0.0)

    head_par = {
        "forward_hidden": s_par.forward_hidden,
        "lm_weight": s_par.lm_head.weight,
        "lm_bias": s_par.lm_head.bias,
        "tile_v": 4,
        "sparse_bias_fn": _sparse_bias_par,
    }
    seq_fast = torch.tensor([[2, 3, 4, 5, 6], [3, 4, 5, 6, 7]], dtype=torch.int64)
    seq_slow = torch.tensor([[2, 3, 4, 5, 6], [2, 3, 7, 4, 7]], dtype=torch.int64)
    for seqs_chk in (seq_fast, seq_slow):
        d_ref = ev_par.evaluate_sequence_divergence(_dense_ret_logits, seqs_chk, prompt_len=2)
        d_til = ev_par.evaluate_sequence_divergence(None, seqs_chk, prompt_len=2, student_tiled_head=head_par)
        assert abs(d_ref["mean_seq_kl_forward"] - d_til["mean_seq_kl_forward"]) < 1.0e-12
        assert abs(d_ref["mean_seq_kl_reverse"] - d_til["mean_seq_kl_reverse"]) < 1.0e-12
        assert abs(d_ref["mc_seq_tv"] - d_til["mc_seq_tv"]) < 1.0e-12
        assert d_til["exact_marginalized"] is True
    # Branch pruning & n_priv=0 & error guards on tiled path
    ev_pr = HeldOutEvaluatorV80(t_par.forward, vm_p, max_exact_branches=1)
    assert (
        ev_pr.evaluate_sequence_divergence(None, seq_slow, prompt_len=2, student_tiled_head=head_par)[
            "exact_marginalized"
        ]
        is False
    )
    vm_nop = CommonVocabMappingV80(12, 8, 8, eos_token_id=0, pad_token_id=1)
    s_nop = MiniCausalLMV80(vocab_size=8, d_model=6, d_ff=12, num_layers=1, dtype=torch.float64).eval()
    ev_nop = HeldOutEvaluatorV80(t_par.forward, vm_nop)
    seq_slow_8 = torch.tensor([[2, 3, 4, 5, 6], [2, 3, 8, 4, 8]], dtype=torch.int64)
    d_nop = ev_nop.evaluate_sequence_divergence(
        None,
        seq_slow_8,
        prompt_len=2,
        student_tiled_head={
            "forward_hidden": s_nop.forward_hidden,
            "lm_weight": s_nop.lm_head.weight,
            "lm_bias": None,
            "tile_v": 3,
        },
    )
    assert d_nop["support_mismatch"] is True
    with pytest.raises(ValueError, match="Provide either"):
        ev_par.evaluate_sequence_divergence(None, seq_fast, prompt_len=2)
    with pytest.raises(ValueError, match="non-finite student hidden"):
        ev_par.evaluate_sequence_divergence(
            None,
            seq_fast,
            prompt_len=2,
            student_tiled_head={
                "forward_hidden": lambda x: torch.full((x.shape[0], x.shape[1], 6), float("nan"), dtype=torch.float64),
                "lm_weight": s_par.lm_head.weight,
                "tile_v": 4,
            },
        )

    # 3. R5-P1-01: Frozen95 fails closed on ALL nonzero eps in {1e-8..1e-300}, certifies eps in {1, 1e-6, 0}!
    y_e2 = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    for eps_ok in (1.0, 1.0e-6, 0.0):
        r_ok = detect_frozen95_feasibility_v80(torch.diag(torch.tensor([1.0, eps_ok], dtype=torch.float64)), y_e2)
        assert r_ok["cert_valid"] is True and r_ok["cert_scope"] == "exact_span"
    for eps_tr in (1.0e-8, 1.0e-13, 1.0e-14, 1.0e-15, 1.0e-16, 1.0e-30, 1.0e-300):
        r_tr = detect_frozen95_feasibility_v80(torch.diag(torch.tensor([1.0, eps_tr], dtype=torch.float64)), y_e2)
        assert r_tr["cert_valid"] is False and r_tr["cert_scope"] == "numerical_truncated_span"

    # 4. R5-P1-02: A3 measures actual deployed delta (catches FP16 tiny update rounding to zero!)
    suite_s = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
    )
    t_ev_s = torch.cat([suite_s.eval_prompts, torch.full((4, 2), 2, dtype=torch.int64)], dim=1)
    t_pr_s = torch.cat([suite_s.protected_eval_prompts, torch.full((2, 2), 2, dtype=torch.int64)], dim=1)
    h_tiny = torch.full((4, 6), 1.0e-8, dtype=torch.float64)
    k_tiny = torch.tensor([[2, 3], [2, 3], [2, 3], [2, 3]], dtype=torch.int64)
    a3_tiny = run_a3_protected_closed_form_arm_v80(
        suite_s,
        h_tiny,
        k_tiny,
        torch.full((4, 2), -1.0, dtype=torch.float64),
        t_ev_s,
        t_pr_s,
        prompt_len=3,
        gen_tokens=2,
        device=torch.device("cpu"),
        dtype=torch.float16,
        tile_v=8,
    )
    pr_tiny = a3_tiny["protected_ridge"]
    assert pr_tiny["fitted_update_l2"] > 0.0 and pr_tiny["applied_update_l2"] == 0.0
    assert abs(pr_tiny["deployment_rounding_error_l2"] - pr_tiny["fitted_update_l2"]) < 1.0e-12
    assert pr_tiny["deployed_matches_fitted"] is False

    # 5. R5-P1-03: FP64 near-tie exact resolution ([1, 0] vs [1, 1e-4]) & zero-norm unconditional miss!
    k_nt = torch.tensor(
        [[1.0, 1.0e-4], [0.0, 1.0], [0.85, -0.53], [0.03, 0.97], [1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64
    )
    mem_nt = ChordDyadicFactMemoryV80(k_nt, torch.arange(6, dtype=torch.int64), block_size=2)
    q_nt = mem_nt.query(torch.tensor([[1.0, 0.0]], dtype=torch.float64), initial_blocks=1, exact_branch_and_bound=True)
    assert int(q_nt["best_indices"][0].item()) == 4 and abs(float(q_nt["best_cosine"][0].item()) - 1.0) < 1.0e-15
    assert q_nt["arithmetic_precision"] == "float64" and q_nt["zero_query_policy"] == "unconditional_miss"
    for mc_z in (0.0, -1.0):
        q_z = mem_nt.query(torch.zeros((1, 2), dtype=torch.float64), min_cosine=mc_z)
        assert bool(q_z["hit_mask"][0].item()) is False and float(q_z["best_cosine"][0].item()) == 0.0

    # 6. R5-P1-04: Tokenizer alignment rejects aliases, duplicates, fractional/bool IDs, None tokens & non-mappings!
    ns = types.SimpleNamespace
    bad_tok_pairs = [
        (ns(convert_ids_to_tokens=lambda _i: ["a", "a"]), ns(convert_ids_to_tokens=lambda _i: ["a", "a"])),
        (ns(get_vocab=lambda: {"a": 0, "b": 1, "alias_a": 0}), ns(get_vocab=lambda: {"a": 0, "b": 1})),
        (ns(get_vocab=lambda: {"a": 0.5, "b": 1.5}), ns(get_vocab=lambda: {"a": 0.5, "b": 1.5})),
        (ns(get_vocab=lambda: {"a": False, "b": True}), ns(get_vocab=lambda: {"a": False, "b": True})),
        (ns(get_vocab=lambda: {None: 0, "b": 1}), ns(get_vocab=lambda: {"None": 0, "b": 1})),
        (ns(get_vocab=lambda: [("a", 0), ("b", 1)]), ns(get_vocab=lambda: {"a": 0, "b": 1})),
    ]
    for tt, ts in bad_tok_pairs:
        with pytest.raises(ValueError):
            _verify_shared_tokenizer_alignment_v80(tt, ts, 2)

    # 7. R5-P1-05: Lossless fact answer hashing + rollout & oracle range validation before charging!
    bad_fc = type(suite_s.fact_corpus)(
        **{**suite_s.fact_corpus.__dict__, "eval_answers": suite_s.fact_corpus.eval_answers.to(torch.float32) + 0.5}
    )
    fc_chk = verify_fact_corpus_integrity_v80(bad_fc)
    assert (
        (not fc_chk["answers_dtype_ok"]) and (not fc_chk["disjoint_verified"]) and (not fc_chk["hashes_match_stored"])
    )
    assert (
        verify_probe_suite_integrity_v80(type(suite_s)(**{**suite_s.__dict__, "fact_corpus": bad_fc}))["integrity_ok"]
        is False
    )

    stu_v = clone_student_from_suite_v80(suite_s, device=torch.device("cpu"), dtype=torch.float32)
    for bad_p in (
        torch.tensor([[1.5, 2.0]]),
        torch.empty((0, 2), dtype=torch.int64),
        torch.tensor([[-1, 2]], dtype=torch.int64),
        torch.tensor([[2, stu_v.vocab_size]], dtype=torch.int64),
    ):
        with pytest.raises(ValueError):
            student_tiled_rollout_v80(stu_v, bad_p, max_new_tokens=1)

    o_rng = SealedTeacherOracleV80(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 12), dtype=torch.float64), vm_p, channel="O3", top_k=4
    )
    for p_bad, fp_bad in (
        (torch.tensor([[-1, 2]], dtype=torch.int64), None),
        (torch.tensor([[2, 12]], dtype=torch.int64), None),
        (torch.tensor([[2, 3]], dtype=torch.int64), torch.tensor([[12]], dtype=torch.int64)),
    ):
        with pytest.raises(ValueError, match="out of"):
            o_rng.query(p_bad, max_new_tokens=1, forced_prefix=fp_bad)
    assert o_rng.meter.calls == 0 and o_rng.meter.wire_bits == 0

    # 8. R5-P2-01: Behaviorally discriminating tests killing ALL 9 surviving mutations!
    # Survivor 1: 95% vs 99% confidence at evaluate_fact_retention consumer (13/16 hits, 18.0 bits)
    corp16 = build_independent_fact_corpus_v80(num_train=4, num_eval=16, alphabet_size=16, key_dim=6, seed=9)
    mem16 = ChordDyadicFactMemoryV80(corp16.eval_keys, corp16.eval_answers, block_size=4)
    ret99 = mem16.evaluate_fact_retention(
        corp16.eval_keys,
        corp16.eval_answers,
        alphabet_size=16,
        parametric_accuracy=13.0 / 16.0,
        parametric_bits_received=18.0,
        fano_alpha=0.01,
    )
    ret95 = mem16.evaluate_fact_retention(
        corp16.eval_keys,
        corp16.eval_answers,
        alphabet_size=16,
        parametric_accuracy=13.0 / 16.0,
        parametric_bits_received=18.0,
        fano_alpha=0.05,
    )
    assert ret99["parametric_respects_fano"] is True and ret95["parametric_respects_fano"] is False

    # Survivor 2: Reversing fitted A3 update rows -> verify actual deployed rows match exact reference ridge!
    h_a3 = torch.randn((8, 6), dtype=torch.float64)
    k_a3 = torch.tensor([[2, 5], [3, 6], [2, 6], [3, 5], [4, 7], [2, 7], [4, 5], [3, 7]], dtype=torch.int64)
    lp_a3 = torch.full((8, 2), -0.7, dtype=torch.float64)
    captured_w: list[Tensor] = []
    captured_ref: list[Tensor] = []
    orig_score_fn, orig_ridge_fn = arms_mod.score_arm_post_freeze_v80, arms_mod.fit_protected_blackbox_ridge_v80

    def _spy_ridge(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_ridge_fn(*a, **kw)
        captured_ref.append(out["delta_w"].detach().clone())
        return out

    def _spy_score(stu_in: Any, *a: Any, **kw: Any) -> dict[str, Any]:
        captured_w.append(stu_in.lm_head.weight.detach().clone())
        return orig_score_fn(stu_in, *a, **kw)

    monkeypatch.setattr(arms_mod, "fit_protected_blackbox_ridge_v80", _spy_ridge)
    monkeypatch.setattr(arms_mod, "score_arm_post_freeze_v80", _spy_score)
    a3_chk = run_a3_protected_closed_form_arm_v80(
        suite_s,
        h_a3,
        k_a3,
        lp_a3,
        t_ev_s,
        t_pr_s,
        prompt_len=3,
        gen_tokens=2,
        device=torch.device("cpu"),
        dtype=torch.float64,
        tile_v=8,
    )
    monkeypatch.setattr(arms_mod, "fit_protected_blackbox_ridge_v80", orig_ridge_fn)
    monkeypatch.setattr(arms_mod, "score_arm_post_freeze_v80", orig_score_fn)
    act_ids = torch.tensor(sorted(set(k_a3.reshape(-1).tolist())), dtype=torch.int64)
    orig_w64 = clone_student_from_suite_v80(
        suite_s, device=torch.device("cpu"), dtype=torch.float64
    ).lm_head.weight.detach()
    actual_dw = captured_w[0].index_select(0, act_ids) - orig_w64.index_select(0, act_ids)
    assert float((actual_dw - captured_ref[0].transpose(0, 1)).abs().max().item()) < 1.0e-12
    assert a3_chk["protected_ridge"]["deployed_matches_fitted"] is True

    # Survivor 3: Forcing G3 bit-comparability True -> O1 bits < O2 bits MUST fail bit_budget_satisfied & hold!
    orig_make_o = suite_s.make_sealed_oracle

    def _under_bits_oracle(**kw: Any) -> SealedTeacherOracleV80:
        o = orig_make_o(**kw)
        if kw.get("channel") == "O1":
            orig_q = o.query

            def _q_under(*qa: Any, **qkw: Any) -> Any:
                r = orig_q(*qa, **qkw)
                o.meter.wire_bits = 1
                return r

            o.query = _q_under  # type: ignore[method-assign]
        return o

    suite_g3b = type(suite_s)(**{**suite_s.__dict__, "make_sealed_oracle": _under_bits_oracle})
    g3_bad = run_g3_bit_controlled_comparison_v80(
        suite_g3b,
        t_ev_s,
        t_pr_s,
        prompt_len=3,
        gen_tokens=2,
        top_k=4,
        quant_bits=8,
        lr=0.05,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tile_v=8,
    )
    assert g3_bad["bit_budget_satisfied"] is False and g3_bad["o2_holds_under_bit_control"] is False

    # Survivor 4: G5 +/-1 wire-bit tolerance inside pipeline!
    orig_a9 = pipe_mod.run_a9_matched_random_control_v80
    for bit_delta in (1, -1):

        def _a9_delta(*a: Any, _d: int = bit_delta, **kw: Any) -> dict[str, Any]:
            res = orig_a9(*a, **kw)
            res["oracle_meter"]["wire_bits"] = int(res["oracle_meter"]["wire_bits"]) + _d
            return res

        monkeypatch.setattr(pipe_mod, "run_a9_matched_random_control_v80", _a9_delta)
        pr_d = run_blackbox_recreation_probe_v80(suite=suite_s, gen_tokens=2, top_k=4)
        assert pr_d["arms"]["A9_matched_random_control"]["budget_matched_to_a5"] is False
        assert pr_d["arms"]["A9_matched_random_control"]["g5_budget_matching_ledger"]["wire_bits_matched"] is False
    monkeypatch.setattr(pipe_mod, "run_a9_matched_random_control_v80", orig_a9)

    # Survivor 5: Ignoring grad_projector inside apply_on_policy_gkd_step_v80 -> exact 0.075 vs 0.30!
    hd_pr = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    hd_pr.weight.data.zero_()
    st_pr = apply_on_policy_gkd_step_v80(
        torch.ones((1, 1), dtype=torch.float64),
        hd_pr,
        topk_common_ids=torch.tensor([[0]], dtype=torch.int64),
        topk_logp_q=torch.log(torch.tensor([[0.8]], dtype=torch.float64)),
        tail_mass=torch.tensor([0.2], dtype=torch.float64),
        lr=1.0,
        mode="forward_kl",
        tile_v=1,
        grad_projector=torch.tensor([[0.25]], dtype=torch.float64),
    )
    assert st_pr["ok"] is True and abs(float(hd_pr.weight[0, 0].item()) - 0.075) < 1.0e-12
    assert abs(float(hd_pr.weight[1, 0].item()) + 0.075) < 1.0e-12

    # Survivors 6, 7, 8: Pipeline G3 evidence False (with positive matched-call KL gain!), protected & G3 inexact!
    base_pr_s = run_blackbox_recreation_probe_v80(suite=suite_s, gen_tokens=2, top_k=4)
    assert base_pr_s["ok"] is True and base_pr_s["gates"]["verdict"] == "SYNTHETIC_SMOKE_OK"
    orig_g3_pipe = pipe_mod.run_g3_bit_controlled_comparison_v80
    orig_sc_pipe = pipe_mod.score_arm_post_freeze_v80

    def _g3_false(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_g3_pipe(*a, **kw)
        out["o2_holds_under_bit_control"] = False
        return out

    kl_idx = [0]

    def _sc_pos_g3_gain(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_sc_pipe(*a, **kw)
        if kl_idx[0] == 1:
            out["eval_divergence"]["mean_step_kl_forward"] = 0.5  # A1
        elif kl_idx[0] == 3:
            out["eval_divergence"]["mean_step_kl_forward"] = 0.1  # A2 -> matched-call gain = +0.4 > 0!
        kl_idx[0] += 1
        return out

    monkeypatch.setattr(pipe_mod, "run_g3_bit_controlled_comparison_v80", _g3_false)
    monkeypatch.setattr(pipe_mod, "score_arm_post_freeze_v80", _sc_pos_g3_gain)
    pr_g3f = run_blackbox_recreation_probe_v80(suite=suite_s, gen_tokens=2, top_k=4)
    assert pr_g3f["gates"]["gates"]["G3_o2_topk_gain"] is False
    monkeypatch.setattr(pipe_mod, "score_arm_post_freeze_v80", orig_sc_pipe)

    def _g3_inexact(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_g3_pipe(*a, **kw)
        out["exact_marginalized"] = False
        return out

    monkeypatch.setattr(pipe_mod, "run_g3_bit_controlled_comparison_v80", _g3_inexact)
    pr_g3i = run_blackbox_recreation_probe_v80(suite=suite_s, gen_tokens=2, top_k=4)
    assert pr_g3i["ok"] is False and pr_g3i["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"
    monkeypatch.setattr(pipe_mod, "run_g3_bit_controlled_comparison_v80", orig_g3_pipe)

    prot_flip = [0]

    def _sc_prot_inexact(*a: Any, **kw: Any) -> dict[str, Any]:
        out = orig_sc_pipe(*a, **kw)
        if prot_flip[0] == 0:
            out["protected_divergence"]["exact_marginalized"] = False
        prot_flip[0] += 1
        return out

    monkeypatch.setattr(pipe_mod, "score_arm_post_freeze_v80", _sc_prot_inexact)
    pr_pi = run_blackbox_recreation_probe_v80(suite=suite_s, gen_tokens=2, top_k=4)
    assert pr_pi["ok"] is False and pr_pi["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"
    monkeypatch.setattr(pipe_mod, "score_arm_post_freeze_v80", orig_sc_pipe)

    # Survivor 9: Context-sensitive teacher distinguishes canonical private prefix 8 vs pad 1 in FCD!
    vm_ctx = CommonVocabMappingV80(12, 10, 8, eos_token_id=0, pad_token_id=1)

    def _ctx_teacher(x: Tensor) -> Tensor:
        bsz_c, t_c = int(x.shape[0]), int(x.shape[1])
        lg = torch.full((bsz_c, t_c, 12), -20.0, dtype=torch.float64)
        for b_i in range(bsz_c):
            tok_tgt = 8 if t_c == 2 else (2 if int(x[b_i, -1].item()) == 8 else 3)
            lg[b_i, -1, tok_tgt] = 20.0
        return lg

    o3_ctx = SealedTeacherOracleV80(_ctx_teacher, vm_ctx, channel="O3", budget=OracleBudgetV80(max_calls=8))
    fcd_ctx = locate_blackbox_fcd_v80(
        o3_ctx, torch.tensor([[2, 3]], dtype=torch.int64), torch.tensor([[9, 2]], dtype=torch.int64)
    )
    assert fcd_ctx["any_diverged"] is False and int(fcd_ctx["first_div_positions"][0].item()) == 2
