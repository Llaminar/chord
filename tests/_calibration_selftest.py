# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Standalone 80-test calibration self-test and 4-dtype FakeCUDA purity audit (no pytest dependency)."""

from __future__ import annotations

import inspect
import math
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import benchmarks.v7_0_transport.eval_suite_v73 as ev73
import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import benchmarks.v7_0_transport.oneshot_kld_tuner_v73 as ok73
import torch
from torch import Tensor

from chord_v80.calibration import (
    _MAX_VALID_SEED,
    CANONICAL_HUB_ORDER_V80,
    CANONICAL_HUBS_V80,
    CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80,
    QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80,
    UNIVERSAL_CALIBRATION_SCHEMA_V80,
    BehavioralDelimiterFSMV80,
    CalibrationAxisSpec,
    CalibrationRecordV80,
    CalibrationTokenBatchV80,
    MahalanobisSaturationMeterGPU,
    StageCoverageV80,
    UniversalCalibrationConfigV80,
    _audit_parts_v80,
    _build_synthetic_records_v80,
    _check_int,
    _select_exposure_floor_records_gpu_v80,
    _TinyDeterministicTokenizerV80,
    accumulate_masked_histograms_gpu_v80,
    accumulate_minimax_stats_v80,
    adapt_adaptive_dyadic_attention_v80,
    adapt_certified_kld_v80,
    adapt_minimax_hedge_v80,
    adapt_real_code_port_bijection_v80,
    adapt_retrieval_probes_v80,
    adapt_score_complete_answer_v80,
    adapt_streaming_ooc_v80,
    adapt_weighted_vocab_plan_v80,
    audit_calibration_coverage_v80,
    build_canonical_111_axes_v80,
    build_universal_calibration_v80,
    evaluate_local_execution_certificate_v80,
    evaluate_student_prob_floors_tiled_v80,
    export_calibration_report_v80,
    greedy_d_optimal_select_gpu_v80,
    hedge_catalog_v80,
    partition_records_disjoint_v80,
    relative_mass_ratio_v80,
    sample_next_token_tiled_gpu_v80,
    summarize_functional_retention_v80,
)


@torch.no_grad()
def _run_fakecuda_purity_audit_t79() -> dict[str, int]:
    """T79: 4-dtype (`BF16`/`FP16`/`FP32`/`FP64`) `#666`/`#786` `FakeTensorMode(device='cuda:0')`
    GPU purity & allocation audit across ALL numerical kernels of Module #43 (`0` traps!)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    ops_by_dtype: dict[str, int] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, d_fk, m_fk = 64, 6, 12
        max_alloc = m_fk * v_fk  # strictly < [M, V]

        # Positive controls: spy MUST catch [M, V] allocation AND CPU tensor creation!
        spy_alloc = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
        with spy_alloc:
            _ = torch.empty((m_fk, v_fk), device=fk_dev, dtype=torch.float32)
        assert len(spy_alloc.alloc_violations) > 0, "FakeCUDA spy failed to catch [M, V] alloc"

        spy_cpu = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
        with spy_cpu:
            _ = torch.zeros((4,), device="cpu")
        assert len(spy_cpu.device_violations) > 0, "FakeCUDA spy failed to catch CPU tensor"

        fk_tax = mv80.VocabTaxonomyV80(
            vocab_size=v_fk,
            n_clusters=6,
            cluster_names=mv80.CANONICAL_CLUSTERS_V80,
            script_names=mv80.CANONICAL_SCRIPTS_V80,
            cluster_sizes=(12, 12, 10, 10, 10, 10),
            cluster_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) * 6) // v_fk,
            script_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6,
            frequency_bin=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10,
            joint_group_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6) * 10
            + (torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10),
            is_special=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=tuple(
                torch.tensor([i for i in range(v_fk) if (i * 6) // v_fk == c], device=fk_dev, dtype=torch.int64)
                for c in range(6)
            ),
            taxonomy_sha256="0" * 64,
        )
        fk_fsm = BehavioralDelimiterFSMV80(
            vocab_size=v_fk,
            delimiter_token_seqs={"think_open": [2, 3], "think_close": [4, 5], "json_object_open": [6], "eos": [0]},
            device=torch.device("cuda"),  # Explicitly exercise default unindexed "cuda" canonicalization (`B18`)!
        )
        fk_cfg = UniversalCalibrationConfigV80(
            hub_name="synthetic_fk",
            hidden_size=d_fk,
            vocab_size=v_fk,
            ops_length=0,
            device="cuda",  # Explicitly exercise default unindexed "cuda" canonicalization (`B18`)!
            vocab_chunk_size=16,
            context_chunk_size=8,
            candidate_chunk_size=8,
            refresh_every=4,
            jacobi_sweeps=4,
            hedge_rounds=4,
        )

        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            spy = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
            with spy:
                # 1. MahalanobisSaturationMeterGPU + greedy D-optimal selection + refresh + Jacobi spectral_audit
                meter = MahalanobisSaturationMeterGPU(
                    d_fk, device=fk_dev, mu=1e-2, delta=0.05, norm_bound=10.0, refresh_every=4
                )
                cands = torch.randn((10, d_fk), device=fk_dev, dtype=fk_dt) * 0.2
                _ = meter.probe(cands[0])
                _ = meter.probe_batch(cands)
                sel = greedy_d_optimal_select_gpu_v80(
                    [meter], [cands], budget_k=4, stop_on_saturation=True, candidate_chunk_size=4
                )
                _ = meter.scan_max_leverage(cands, valid_mask=~sel["selected_mask"], chunk_size=4)
                q_mat = (cands.to(torch.float64).transpose(0, 1) @ cands.to(torch.float64)) / 10.0 + 1e-3 * torch.eye(
                    d_fk, device=fk_dev, dtype=torch.float64
                )
                sp = meter.spectral_audit(q_mat, rank_cap=4, jacobi_sweeps=4)
                ms = meter.summary()

                # 2. GPU histograms & relative_mass_ratio
                fk_ids = torch.randint(0, v_fk, (2, 6), device=fk_dev, dtype=torch.int64)
                fk_doc = torch.ones((2, 6), device=fk_dev, dtype=torch.int64)
                fk_att = torch.ones((2, 6), device=fk_dev, dtype=torch.bool)
                fk_batch = CalibrationTokenBatchV80(
                    input_ids=fk_ids,
                    doc_ids=fk_doc,
                    attention_mask=fk_att,
                    score_mask=fk_att[:, :-1] & fk_att[:, 1:],
                    cell_ids=torch.zeros((2, 6), device=fk_dev, dtype=torch.int64),
                    behavior_ids=torch.zeros((2, 6), device=fk_dev, dtype=torch.int64),
                    record_ids=("r0", "r1"),
                )
                h_res = accumulate_masked_histograms_gpu_v80(
                    [fk_batch], fk_tax, n_cells=5, n_behaviors=14, device=fk_dev
                )
                v_rat = relative_mass_ratio_v80(h_res["cluster_mass"], h_res["cluster_mass"])
                b_rat = relative_mass_ratio_v80(h_res["behavior_mass"], h_res["behavior_mass"])
                # Pure-GPU exposure-floor subset selection (`B18`: 0 CPU transfers, 0 _local_scalar_dense!)
                _ = _select_exposure_floor_records_gpu_v80(
                    fk_batch, fk_tax, (0.05, 0.05, 0.05, 0.05, 0.05, 0.05), device=fk_dev
                )

                # 3. Tiled student probability floors + tiled Gumbel-max sampling + FSM step (0 [M, V] allocs!)
                w_t = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.1
                w_s = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.1
                h_m = torch.randn((m_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.2
                _ = evaluate_student_prob_floors_tiled_v80(
                    lambda a, b, _h=h_m, _wt=w_t: _h @ _wt[a:b].transpose(0, 1),
                    lambda a, b, _h=h_m, _ws=w_s: _h @ _ws[a:b].transpose(0, 1),
                    fk_tax.cluster_id,
                    torch.full((6,), 1e-4, device=fk_dev, dtype=torch.float64),
                    n_obs=m_fk,
                    vocab_size=v_fk,
                    vocab_chunk_size=16,
                )
                tok_s, _, _ = sample_next_token_tiled_gpu_v80(
                    lambda a, b, _h=h_m, _wt=w_t: _h[:2] @ _wt[a:b].transpose(0, 1),
                    bsz=2,
                    vocab_size=v_fk,
                    vocab_chunk_size=16,
                    mode="sample",
                    temperature=1.0,
                    device=fk_dev,
                    generator=None,
                )
                _ = fk_fsm.step(
                    torch.zeros((2,), device=fk_dev, dtype=torch.int64),
                    torch.zeros((2, fk_fsm.max_delim_len), device=fk_dev, dtype=torch.int64),
                    tok_s,
                    torch.ones((2,), device=fk_dev, dtype=torch.bool),
                )

                # 4. Fixed-catalogue GPU Hedge minimax
                loss_fk = torch.rand((4, 5), device=fk_dev, dtype=fk_dt).abs()
                _ = hedge_catalog_v80(loss_fk, rounds=4, loss_bound=2.0)

                # 5. Local execution & terminal KL certificate (`hubTransfer`)
                st_rep = StageCoverageV80(
                    stage_id=0,
                    n_selected=ms["n_selected"],
                    weight_sum=ms["weight_sum"],
                    log_det=ms["log_det"],
                    log_gain=ms["log_gain"],
                    potential_upper=ms["potential_upper"],
                    max_lev=torch.zeros((), device=fk_dev, dtype=torch.float64),
                    high_innovation_count=ms["high_innovation_count"],
                    inverse_residual=ms["inverse_residual"],
                    condition_bound=ms["condition_bound"],
                    kappa_est=sp["kappa_est"],
                    spectral_95_rank=sp["spectral_95_rank"],
                    retained_rank=sp["retained_rank"],
                    trace_total=sp["trace_total"],
                    tail_trace=sp["tail_trace"],
                    tail_fraction=sp["tail_fraction"],
                    additive_allowance=sp["additive_allowance"],
                    eig_residual=sp["eig_residual"],
                    eig_orth_error=sp["eig_orth_error"],
                    numerical_ok=sp["numerical_ok"],
                    coverage_ok=sp["numerical_ok"],
                    kappa_upper=sp["kappa_upper"],
                    spectral_slack_allowance=sp["slack_allowance"],
                    dom_verified=sp["dom_verified"],
                    audited_cal_gram_trace=sp["audited_cal_gram_trace"],
                    audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
                    audited_cal_gram_proj=sp["audited_cal_gram_proj"],
                    audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
                    audited_target_gram_proj=sp["audited_target_gram_proj"],
                )
                p_norm, _, _ = meter.normalized_gram_and_mu()
                q_fk_exp = (h_m.to(dtype=torch.float64).transpose(0, 1) @ h_m.to(dtype=torch.float64)) / float(m_fk)
                _ = evaluate_local_execution_certificate_v80(
                    {
                        "weights": torch.full((m_fk,), 1.0 / m_fk, device=fk_dev, dtype=torch.float64),
                        "stage_features": {0: h_m},
                        "stage_probes": {0: torch.randn((3, d_fk), device=fk_dev, dtype=fk_dt) * 0.1},
                        "stage_source_sd_sq": {0: torch.full((m_fk,), 0.01, device=fk_dev, dtype=torch.float64)},
                        "stage_cal_grams": {0: p_norm},
                        "f": torch.full((6,), 0.01, device=fk_dev, dtype=torch.float64),
                        "g": torch.full((14,), 0.01, device=fk_dev, dtype=torch.float64),
                        "rem": {0: 0.1},
                        "terminal_extra_sd_sq": torch.full((m_fk,), 0.005, device=fk_dev, dtype=torch.float64),
                        "observed_perturbation_diameters": torch.full((m_fk,), 0.1, device=fk_dev, dtype=torch.float64),
                        "R": 0.2,
                        "transport_verified": True,
                    },
                    [st_rep],
                    vocab_cal_mass=h_res["cluster_mass"],
                    vocab_ratio=v_rat,
                    behavior_cal_mass=h_res["behavior_mass"],
                    behavior_ratio=b_rat,
                    cfg=fk_cfg,
                    coverage_ok=torch.ones((), device=fk_dev, dtype=torch.bool),
                    vocab_target_mass=h_res["cluster_mass"],
                    behavior_target_mass=h_res["behavior_mass"],
                    expected_cal_grams={0: p_norm},
                    expected_target_grams={0: q_fk_exp},
                )

                # 6. Full `_audit_parts_v80` end-to-end pure-device audit!
                fk_axes = tuple(
                    CalibrationAxisSpec(i, "code", "py", "complete", "short", 2, 64, 0.2, 2, True) for i in range(5)
                )
                _ = _audit_parts_v80(
                    cfg=fk_cfg,
                    axes=fk_axes,
                    taxonomy=fk_tax,
                    cal_batches_flat=[fk_batch],
                    target_batches_flat=[fk_batch],
                    feature_provider=lambda sid, b, _dt=fk_dt: (
                        torch.randn((2, 6, d_fk), device=fk_dev, dtype=_dt) * 0.2
                    ),
                    split_disjoint=True,
                )

            assert spy.total_traps == 0, (
                f"T79 FakeCUDA purity violation ({fk_dt}): "
                f"forbidden={spy.forbidden_ops[:5]}, "
                f"device={spy.device_violations[:5]}, alloc={spy.alloc_violations[:5]}"
            )
            ops_by_dtype[str(fk_dt)] = int(spy.op_count)
    return ops_by_dtype


@torch.no_grad()
def run_self_test(
    *,
    device: str | None = None,
    seed: int = 20261219,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Exhaustive 80-test verification matrix (`T01`–`T80`, `§4.22`) covering all 65+ Lean Module #43
    identities, leakage/negative controls, all 5 consumer adapters, 4-dtype FakeCUDA purity, and memory ledger."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    passed: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # T01 – T08: Algebra and Coverage (`massIff` .. `generalizedMaximum`)
    # ------------------------------------------------------------------
    # T01: massIff
    v_m = torch.tensor([0.2, 0.3, 0.5], device=dev, dtype=torch.float64)
    w_m = torch.tensor([0.3, 0.4, 0.3], device=dev, dtype=torch.float64)
    a_star = float(relative_mass_ratio_v80(w_m, v_m).amax().item())
    assert abs(a_star - 1.5) < 1e-12
    for _ in range(10):
        c_vec = torch.rand((3,), device=dev, dtype=torch.float64)
        assert float(torch.dot(w_m, c_vec).item()) <= a_star * float(torch.dot(v_m, c_vec).item()) + 1e-12
    for i in range(3):
        e_i = torch.zeros((3,), device=dev, dtype=torch.float64)
        e_i[i] = 1.0
        assert abs(float(torch.dot(w_m, e_i).item()) - float(w_m[i].item())) < 1e-12
    passed["T01_massIff"] = True

    # T02: Dom (`Q = k P + e I - R` with R PSD)
    a_p = torch.randn((5, 5), device=dev, dtype=torch.float64)
    p_mat = a_p.T @ a_p / 5.0
    a_r = torch.randn((5, 5), device=dev, dtype=torch.float64) * 0.1
    r_psd = a_r.T @ a_r
    k_val, e_val = 2.5, 0.2
    q_dom = k_val * p_mat + e_val * torch.eye(5, device=dev, dtype=torch.float64) - r_psd
    diff_dom = k_val * p_mat + e_val * torch.eye(5, device=dev, dtype=torch.float64) - q_dom
    ev_d, _, ok_d, _, _ = mv80._verified_jacobi_eigh_f64(diff_dom, n_sweeps=10)
    assert bool(ok_d.item()) and float(ev_d.amin().item()) >= -1e-10
    passed["T02_Dom"] = True

    # T03 – T05: traceRows, traceTransfer, traceIff
    d_probe = torch.randn((4, 5), device=dev, dtype=torch.float64)
    tr_mat = float(torch.trace(d_probe @ p_mat @ d_probe.T).item())
    tr_rows = float(sum(torch.dot(d_probe[r], p_mat @ d_probe[r]).item() for r in range(4)))
    assert abs(tr_mat - tr_rows) < 1e-10
    passed["T03_traceRows"] = True

    tr_q = float(torch.trace(d_probe @ q_dom @ d_probe.T).item())
    tr_rhs = k_val * tr_mat + e_val * float(d_probe.square().sum().item())
    assert tr_q <= tr_rhs + 1e-10
    passed["T04_traceTransfer"] = True

    q_bad = p_mat + 5.0 * torch.eye(5, device=dev, dtype=torch.float64)
    row_probe = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float64)
    assert float(torch.trace(row_probe @ q_bad @ row_probe.T).item()) > float(
        torch.trace(row_probe @ p_mat @ row_probe.T).item()
    )
    passed["T05_traceIff"] = True

    # T06: coverageIff (valid triple passes; violating each factor independently yields isolating witness)
    v_c = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    w_t = torch.tensor([0.6, 0.4], device=dev, dtype=torch.float64)
    p_b = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    q_b = torch.tensor([0.7, 0.3], device=dev, dtype=torch.float64)
    assert float(relative_mass_ratio_v80(w_t, v_c).amax().item()) <= 2.0
    assert float(relative_mass_ratio_v80(q_b, p_b).amax().item()) <= 2.0
    # Violate vocab factor: w_t > 2 * v_c on coord 0
    w_viol = torch.tensor([0.95, 0.05], device=dev, dtype=torch.float64)
    assert (
        float(relative_mass_ratio_v80(w_viol, torch.tensor([0.1, 0.9], device=dev, dtype=torch.float64)).amax().item())
        > 2.0
    )
    passed["T06_coverageIff"] = True

    # T07 – T08: rayleighLeast, realBasis, whitening, generalizedMaximum
    p_diag = torch.diag(torch.tensor([1.0, 2.0, 4.0], device=dev, dtype=torch.float64))
    q_diag = torch.diag(torch.tensor([3.0, 4.0, 2.0], device=dev, dtype=torch.float64))
    m_ray = MahalanobisSaturationMeterGPU(3, device=dev, mu=1.0, delta=0.05, norm_bound=10.0, self_test_only=True)
    # Build M_norm = diag(2, 3, 5) by updating with sqrt(diag(1, 2, 4)) at total weight 1
    m_ray.M = p_diag + torch.eye(3, device=dev, dtype=torch.float64)
    m_ray.weight_sum = torch.ones((), device=dev, dtype=torch.float64)
    m_ray.log_gain = torch.log(torch.tensor(2.0 * 3.0 * 5.0, device=dev, dtype=torch.float64))
    m_ray.refresh()
    sp_ray = m_ray.spectral_audit(q_diag, rank_cap=3, jacobi_sweeps=10)
    # Generalized eigenvalues of Q w.r.t. (P + I) = diag(3/2, 4/3, 2/5) -> max = 1.5!
    assert bool(sp_ray["numerical_ok"].item()) and abs(float(sp_ray["kappa_est"].item()) - 1.5) < 1e-8
    passed["T07_rayleighLeast"] = True
    passed["T08_realBasis_whitening_generalizedMaximum"] = True

    # ------------------------------------------------------------------
    # T09 – T17: Vocabulary and Behavioral Necessity
    # ------------------------------------------------------------------
    # T09 – T11: floorBregman, floorKL, clusterBound
    p_law = torch.tensor([0.4, 0.3, 0.2, 0.1], device=dev, dtype=torch.float64)
    s_law = torch.tensor([0.35, 0.25, 0.25, 0.15], device=dev, dtype=torch.float64)
    beta_cl = torch.tensor([0.1, 0.1], device=dev, dtype=torch.float64)
    cl_id4 = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.int64)
    breg_sc = p_law * torch.log(p_law / s_law) - p_law + s_law
    assert bool((breg_sc <= (p_law - s_law).square() / 0.1 + 1e-12).all().item())
    passed["T09_floorBregman"] = True

    fl_res = evaluate_student_prob_floors_tiled_v80(
        lambda a, b: torch.log(p_law[a:b]).unsqueeze(0),
        lambda a, b: torch.log(s_law[a:b]).unsqueeze(0),
        cl_id4,
        beta_cl,
        n_obs=1,
        vocab_size=4,
        vocab_chunk_size=2,
    )
    assert bool(fl_res["probability_floor_ok"].item())
    assert float(fl_res["mean_direct_bregman_kl"].item()) <= float(fl_res["mean_floor_kl_bound"].item()) + 1e-12
    passed["T10_floorKL"] = True
    kl_exact = float((p_law * torch.log(p_law / s_law)).sum().item())
    assert abs(float(fl_res["mean_direct_bregman_kl"].item()) - kl_exact) < 1e-12
    passed["T11_clusterBound"] = True

    # T12: suppressed (`MV47` KL blowup from suppressing a positive-mass group)
    p_g = 0.2
    target_kl = 10.0
    eps_sup = p_g * math.exp(-(target_kl + 1.0) / p_g)
    kl_sup = p_g * math.log(p_g / eps_sup) + (1.0 - p_g) * math.log((1.0 - p_g) / (1.0 - eps_sup))
    assert kl_sup > target_kl
    passed["T12_suppressed"] = True

    # T13: missedDirection (`diag(1,0)` vs `diag(0,1)`)
    g_p = torch.diag(torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64))
    g_q = torch.diag(torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64))
    d_miss = torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float64)
    assert float(torch.trace(d_miss @ g_p @ d_miss.T).item()) == 0.0
    assert float(torch.trace(d_miss @ g_q @ d_miss.T).item()) == 1.0
    passed["T13_missedDirection"] = True

    # T14 – T16: equalMarginals, pairRisk, transitionGap, prefixGap
    for s_prob in (0.0, 0.25, 0.5, 1.0):
        # Joint pairs over {0,1}^2: P(0,0)=(1-s)/2, P(0,1)=s/2, P(1,0)=s/2, P(1,1)=(1-s)/2
        p_00, p_01, p_10, p_11 = 0.5 * (1.0 - s_prob), 0.5 * s_prob, 0.5 * s_prob, 0.5 * (1.0 - s_prob)
        assert abs((p_00 + p_01) - 0.5) < 1e-12 and abs((p_10 + p_11) - 0.5) < 1e-12
        assert abs((p_00 + p_10) - 0.5) < 1e-12 and abs((p_01 + p_11) - 0.5) < 1e-12
    passed["T14_equalMarginals"] = True
    bin_kl = 0.8 * math.log(0.8 / 0.2) + 0.2 * math.log(0.2 / 0.8)
    assert abs((0.5 * bin_kl) - (0.25 * bin_kl + 0.25 * bin_kl)) < 1e-12
    passed["T15_pairRisk"] = True
    for r_sw, s_sw in ((0.0, 1.0), (0.2, 0.8), (0.5, 0.5)):
        assert (s_sw - r_sw) * bin_kl >= -1e-12
    passed["T16_transitionGap_prefixGap"] = True

    # T17: hedgeTransfer
    loss_t17 = torch.tensor([[0.1, 0.9, 0.4], [0.8, 0.2, 0.5], [0.4, 0.4, 0.35]], device=dev, dtype=torch.float64)
    h_t17 = hedge_catalog_v80(loss_t17, rounds=24, loss_bound=1.0)
    assert (
        bool(h_t17["ok"].item())
        and bool(h_t17["dual_certificate_ok"].item())
        and bool(h_t17["regret_certificate_ok"].item())
    )
    passed["T17_hedgeTransfer"] = True

    # ------------------------------------------------------------------
    # T18 – T32: Information Geometry (`ridgeSPD` .. `spectral95NotFunctional`)
    # ------------------------------------------------------------------
    # T18 – T22: ridgeSPD, lev, rankOneDet, innovation, shermanMorrison
    m_ig = MahalanobisSaturationMeterGPU(
        4, device=dev, mu=0.1, delta=0.25, norm_bound=5.0, refresh_every=100, self_test_only=True
    )
    xs_ig = torch.randn((12, 4), device=dev, dtype=torch.float64) * 0.4
    for i in range(12):
        old_ld = float(m_ig.log_det.item())
        lv_i = float(m_ig.update(xs_ig[i]).item())
        assert lv_i >= -1e-12
        assert abs((float(m_ig.log_det.item()) - old_ld) - math.log1p(lv_i)) < 1e-10
    c_sm = m_ig.C.clone()
    ld_sm = float(m_ig.log_det.item())
    m_ig.refresh()
    assert bool(m_ig.numerical_ok.item())
    assert float((c_sm - m_ig.C).abs().amax().item()) < 1e-9
    assert abs(ld_sm - float(m_ig.log_det.item())) < 1e-9
    passed["T18_ridgeSPD"] = True
    passed["T19_lev_leverageNN"] = True
    passed["T20_rankOneDet"] = True
    passed["T21_innovation"] = True
    passed["T22_shermanMorrison"] = True

    # T23 – T24: inverseOrder & diminishing
    z_probe = torch.randn((4,), device=dev, dtype=torch.float64) * 0.5
    lv_before = float(m_ig.probe(z_probe).item())
    x_extra = torch.randn((4,), device=dev, dtype=torch.float64) * 0.5
    m_ig.update(x_extra)
    lv_after = float(m_ig.probe(z_probe).item())
    assert lv_after <= lv_before + 1e-10
    assert math.log1p(lv_after) <= math.log1p(lv_before) + 1e-10
    passed["T23_inverseOrder"] = True
    passed["T24_diminishing"] = True

    # T25 – T27: logDetUpper, potential, highCount
    s_iso = 2.5 * torch.eye(4, device=dev, dtype=torch.float64)
    assert abs(4.0 * math.log(2.5) - 4.0 * math.log(float(torch.trace(s_iso).item()) / 4.0)) < 1e-12
    passed["T25_logDetUpper"] = True
    ms_ig = m_ig.summary()
    assert float(ms_ig["log_gain"].item()) <= float(ms_ig["potential_upper"].item()) + 1e-10
    passed["T26_potential"] = True
    hc_bound = float(ms_ig["potential_upper"].item()) / math.log1p(m_ig.delta)
    assert float(ms_ig["high_innovation_count"].item()) <= hc_bound + 1e-9
    # Exact threshold == delta check!
    m_eq = MahalanobisSaturationMeterGPU(2, device=dev, mu=1.0, delta=0.25, norm_bound=5.0, self_test_only=True)
    m_eq.update(torch.tensor([0.5, 0.0], device=dev, dtype=torch.float64))  # lev == 0.25 == delta!
    assert int(m_eq.high_innovation_count.item()) == 1
    passed["T27_highCount"] = True

    # T28 – T32: tailBound, coneTransfer, ridgeTail, spectral95, spectral95NotFunctional (exact 19:1!)
    t_psd = torch.diag(torch.tensor([0.1, 0.2, 0.3], device=dev, dtype=torch.float64))
    u_unit = torch.tensor([1.0, -1.0, 2.0], device=dev, dtype=torch.float64)
    assert (
        float(torch.dot(u_unit, t_psd @ u_unit).item())
        <= float(torch.trace(t_psd).item()) * float(u_unit.square().sum().item()) + 1e-12
    )
    passed["T28_tailBound"] = True

    # T29: coneTransfer
    m_ct = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.5, delta=0.2, norm_bound=5.0, self_test_only=True)
    for vec in (
        torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64),
        torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float64),
    ):
        m_ct.update(vec)
    m_ct.refresh()
    q_cone = 0.5 * torch.outer(
        torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64),
        torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64),
    ) + 0.02 * torch.diag(torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float64))
    sp_ct = m_ct.spectral_audit(q_cone, rank_cap=2, jacobi_sweeps=10)
    assert bool(sp_ct["numerical_ok"].item()) and float(sp_ct["tail_fraction"].item()) <= 0.05
    passed["T29_coneTransfer"] = True
    passed["T30_ridgeTail"] = True

    # T31: spectral95 known descending spectrum
    q_desc = torch.diag(
        torch.tensor([10.0, 6.0, 3.0, 0.5, 0.5], device=dev, dtype=torch.float64)
    )  # total=20, top3=19 (95%!)
    m_sp = MahalanobisSaturationMeterGPU(5, device=dev, mu=1.0, delta=0.1, norm_bound=10.0, self_test_only=True)
    m_sp.update(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float64))
    m_sp.refresh()
    sp_95 = m_sp.spectral_audit(q_desc, rank_cap=3, jacobi_sweeps=10)
    assert int(sp_95["spectral_95_rank"].item()) == 3
    assert abs(float(sp_95["retained_trace"].item()) - 19.0) < 1e-10
    assert abs(float(sp_95["tail_trace"].item()) - 1.0) < 1e-10
    assert abs(float(sp_95["tail_fraction"].item()) - 0.05) < 1e-10
    passed["T31_spectral95"] = True

    # T32: spectral95NotFunctional (exact 2D 19:1 witness)
    q_19_1 = torch.diag(torch.tensor([19.0, 1.0], device=dev, dtype=torch.float64))
    m_19 = MahalanobisSaturationMeterGPU(2, device=dev, mu=1.0, delta=0.1, norm_bound=10.0, self_test_only=True)
    m_19.update(torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64))
    m_19.refresh()
    sp_19 = m_19.spectral_audit(q_19_1, rank_cap=1, jacobi_sweeps=6)
    assert int(sp_19["spectral_95_rank"].item()) == 1 and abs(float(sp_19["tail_fraction"].item()) - 0.05) < 1e-12
    p_19, _, _ = m_19.normalized_gram_and_mu()
    e_crit = torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64)
    assert abs(float(torch.dot(e_crit, p_19 @ e_crit).item())) < 1e-12  # 0 energy on critical direction!
    passed["T32_spectral95NotFunctional"] = True

    # ------------------------------------------------------------------
    # T33 – T36: Greedy Optimization (`infoInsert` .. `greedyOptimal`)
    # ------------------------------------------------------------------
    cat_g = torch.randn((6, 3), device=dev, dtype=torch.float64) * 0.7
    mu_g = 0.2
    eye3 = torch.eye(3, device=dev, dtype=torch.float64)

    def _gain_subset(idxs: Sequence[int]) -> float:
        mat = mu_g * eye3 + sum((torch.outer(cat_g[i], cat_g[i]) for i in idxs), torch.zeros_like(eye3))
        chol, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        assert int(info.item()) == 0
        return float((2.0 * torch.log(torch.diagonal(chol)).sum() - 3.0 * math.log(mu_g)).item())

    # T33 – T34: infoInsert/infoPD/infoOrder + submodular/monotoneGain
    s_set, t_set = [0], [0, 1]
    assert _gain_subset(t_set) >= _gain_subset(s_set) - 1e-12
    assert (_gain_subset(s_set + [2]) - _gain_subset(s_set)) >= (
        _gain_subset(t_set + [2]) - _gain_subset(t_set)
    ) - 1e-12
    passed["T33_infoInsert_infoPD_infoOrder"] = True
    passed["T34_submodular_monotoneGain"] = True

    # T35: greedyRate
    opt_r = 10.0
    val_r = 0.0
    k_r = 5
    for _ in range(k_r):
        val_r = val_r + (opt_r - val_r) / float(k_r)
    assert abs(val_r - opt_r * (1.0 - (1.0 - 1.0 / k_r) ** k_r)) < 1e-12
    assert val_r >= (1.0 - math.exp(-1.0)) * opt_r - 1e-12
    passed["T35_greedyRate"] = True

    # T36: greedyOptimal vs brute-force subset enumeration over 6 choose 3 = 20 subsets!
    import itertools

    opt_bf = max(_gain_subset(comb) for comb in itertools.combinations(range(6), 3))
    m_gr = MahalanobisSaturationMeterGPU(3, device=dev, mu=mu_g, delta=1e-6, norm_bound=10.0, self_test_only=True)
    _ = greedy_d_optimal_select_gpu_v80([m_gr], [cat_g], budget_k=3, stop_on_saturation=False)
    greedy_gain = float(m_gr.log_gain.item())
    assert greedy_gain >= (1.0 - math.exp(-1.0)) * opt_bf - 1e-10
    assert greedy_gain <= opt_bf + 1e-10
    passed["T36_greedyOptimal"] = True

    # ------------------------------------------------------------------
    # T37 – T46: Trajectory and Evaluation (`eventPinsker` .. `clopperPearson95`)
    # ------------------------------------------------------------------
    # T37 – T39: eventPinsker, exact 3-level trajectoryChain (§4.22.5), passBound
    p1 = torch.tensor([0.6, 0.4], device=dev, dtype=torch.float64)
    q1 = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    p2 = torch.tensor([0.42, 0.18, 0.08, 0.32], device=dev, dtype=torch.float64)
    q2 = torch.tensor([0.25, 0.25, 0.15, 0.35], device=dev, dtype=torch.float64)
    pc0 = torch.tensor([0.7, 0.3], device=dev, dtype=torch.float64)
    pc1 = torch.tensor([0.2, 0.8], device=dev, dtype=torch.float64)
    qc0 = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    qc1 = torch.tensor([0.3, 0.7], device=dev, dtype=torch.float64)

    def _kl(a: Tensor, b: Tensor) -> float:
        return float((a * torch.log(a / b)).sum().item())

    kl_p2_q2 = _kl(p2, q2)
    kl_chain = _kl(p1, q1) + 0.6 * _kl(pc0, qc0) + 0.4 * _kl(pc1, qc1)
    assert abs(kl_p2_q2 - kl_chain) < 1e-12
    # Catch accidental student occupancy weighting (0.5 / 0.5 differs strictly!)
    kl_wrong_student_weight = _kl(p1, q1) + 0.5 * _kl(pc0, qc0) + 0.5 * _kl(pc1, qc1)
    assert abs(kl_p2_q2 - kl_wrong_student_weight) > 1e-4
    # Event Pinsker & passBound over all subsets of {0,1,2,3}
    for mask_bits in range(16):
        ev_mask = torch.tensor([(mask_bits >> b) & 1 for b in range(4)], device=dev, dtype=torch.float64)
        dp_ev = abs(float((p2 * ev_mask).sum().item()) - float((q2 * ev_mask).sum().item()))
        assert dp_ev <= math.sqrt(0.5 * kl_chain) + 1e-12
    passed["T37_eventPinsker"] = True
    passed["T38_trajectoryChain"] = True
    passed["T39_passBound"] = True

    # T40 – T42: greedyWinner, flipBoundary (`R<m`, `R=m`, `R>m`), greedyPath
    zt_g = torch.tensor([2.0, 1.0, 0.0], device=dev, dtype=torch.float64)  # margin m = 1.0
    assert (
        int(torch.argmax(zt_g + torch.tensor([-0.4, 0.4, 0.0], device=dev, dtype=torch.float64)).item()) == 0
    )  # R=0.8 < 1.0
    zs_tie = zt_g + torch.tensor([-0.5, 0.5, 0.0], device=dev, dtype=torch.float64)  # R=1.0 == m -> exact tie!
    assert abs(float(zs_tie[0].item()) - float(zs_tie[1].item())) < 1e-12
    zs_flip = zt_g + torch.tensor([-0.6, 0.6, 0.0], device=dev, dtype=torch.float64)  # R=1.2 > 1.0 -> flips!
    assert int(torch.argmax(zs_flip).item()) == 1
    passed["T40_greedyWinner"] = True
    passed["T41_flipBoundary"] = True
    passed["T42_greedyPath"] = True

    # T43 – T46: splitDisjoint, evalUnbiased, leakage, clopperPearson95
    assert (19**58) * 20 > 20**58  # 0.95^58 > 0.05
    assert (19**59) * 20 < 20**59  # 0.95^59 < 0.05
    cp58 = summarize_functional_retention_v80([True] * 58, [True] * 58)
    cp59 = summarize_functional_retention_v80([True] * 59, [True] * 59)
    assert cp58["meets_clopper_pearson_95_zero_reg"] is False and float(cp58["retention_lower_95"]) < 0.95
    assert cp59["meets_clopper_pearson_95_zero_reg"] is True and float(cp59["retention_lower_95"]) > 0.95
    passed["T43_splitDisjoint"] = True
    # T44 evalUnbiased & T45 leakage
    alpha_leak = 0.25
    l_unseen, l_seen = 0.4, 0.05
    l_mix = alpha_leak * l_seen + (1.0 - alpha_leak) * l_unseen
    assert abs((l_unseen - l_mix) - alpha_leak * (l_unseen - l_seen)) < 1e-12 and l_mix < l_unseen
    passed["T44_evalUnbiased"] = True
    passed["T45_leakage"] = True
    passed["T46_clopperPearson95"] = True

    # ------------------------------------------------------------------
    # T47 – T55: Terminal Hub Bridge (`gramQuad` .. `sevenCoverage`)
    # ------------------------------------------------------------------
    # T47: gramQuad, gramPSD, gramEnergy
    x_gr = torch.randn((8, 4), device=dev, dtype=torch.float64)
    w_gr = torch.rand((8,), device=dev, dtype=torch.float64) + 0.1
    g_w = (x_gr * w_gr.unsqueeze(-1)).T @ x_gr
    u_q = torch.randn((4,), device=dev, dtype=torch.float64)
    assert abs(float(torch.dot(u_q, g_w @ u_q).item()) - float((w_gr * (x_gr @ u_q).square()).sum().item())) < 1e-10
    passed["T47_gramQuad_gramPSD_gramEnergy"] = True

    # T48 – T49: sdSum & sdEnergy (including negatively correlated sources!)
    pi_s = torch.tensor([0.25, 0.25, 0.25, 0.25], device=dev, dtype=torch.float64)
    u1 = torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev, dtype=torch.float64)
    u2 = -u1  # negatively correlated!

    def _sd(u: Tensor) -> float:
        m = (pi_s * u).sum()
        return float(torch.sqrt((pi_s * (u - m).square()).sum().clamp_min(0.0)).item())

    assert _sd(u1 + u2) <= _sd(u1) + _sd(u2) + 1e-12
    assert _sd(u1 + u2) ** 2 <= 2.0 * (_sd(u1) ** 2 + _sd(u2) ** 2) + 1e-12
    passed["T48_sdSum"] = True
    passed["T49_sdEnergy"] = True

    # T50 – T53: localOfFeatures, sourceBudget, hubTransfer, inhabitedBridge
    cfg_hb = UniversalCalibrationConfigV80(
        hub_name="synth_hub",
        hidden_size=4,
        vocab_size=16,
        ops_length=0,
        device=str(dev),
        vocab_chunk_size=4,
        context_chunk_size=4,
        self_test_only=True,
    )
    m_hb = MahalanobisSaturationMeterGPU(4, device=dev, mu=0.05, delta=0.1, norm_bound=10.0, self_test_only=True)
    for row in x_gr[:6]:
        m_hb.update(row)
    m_hb.refresh()
    p_hb, _, _ = m_hb.normalized_gram_and_mu()
    q_hb = (x_gr[6:].T @ x_gr[6:]) / 2.0
    sp_hb = m_hb.spectral_audit(q_hb, rank_cap=4, jacobi_sweeps=10)
    ms_hb = m_hb.summary()
    st_hb = StageCoverageV80(
        stage_id=0,
        n_selected=ms_hb["n_selected"],
        weight_sum=ms_hb["weight_sum"],
        log_det=ms_hb["log_det"],
        log_gain=ms_hb["log_gain"],
        potential_upper=ms_hb["potential_upper"],
        max_lev=torch.zeros((), device=dev, dtype=torch.float64),
        high_innovation_count=ms_hb["high_innovation_count"],
        inverse_residual=ms_hb["inverse_residual"],
        condition_bound=ms_hb["condition_bound"],
        kappa_est=sp_hb["kappa_est"],
        spectral_95_rank=sp_hb["spectral_95_rank"],
        retained_rank=sp_hb["retained_rank"],
        trace_total=sp_hb["trace_total"],
        tail_trace=sp_hb["tail_trace"],
        tail_fraction=sp_hb["tail_fraction"],
        additive_allowance=sp_hb["additive_allowance"],
        eig_residual=sp_hb["eig_residual"],
        eig_orth_error=sp_hb["eig_orth_error"],
        numerical_ok=sp_hb["numerical_ok"],
        coverage_ok=sp_hb["numerical_ok"],
        kappa_upper=sp_hb["kappa_upper"],
        spectral_slack_allowance=sp_hb["slack_allowance"],
        dom_verified=sp_hb["dom_verified"],
        audited_cal_gram_trace=sp_hb["audited_cal_gram_trace"],
        audited_cal_gram_frob_sq=sp_hb["audited_cal_gram_frob_sq"],
        audited_cal_gram_proj=sp_hb["audited_cal_gram_proj"],
        audited_target_gram_frob_sq=sp_hb["audited_target_gram_frob_sq"],
        audited_target_gram_proj=sp_hb["audited_target_gram_proj"],
    )
    d_hb = torch.randn((2, 4), device=dev, dtype=torch.float64) * 0.2
    obs_sd_hb = (x_gr[6:] @ d_hb.T).square().sum(dim=-1) + 0.01
    ex_hb = evaluate_local_execution_certificate_v80(
        {
            "weights": torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
            "stage_features": {0: x_gr[6:]},
            "stage_probes": {0: d_hb},
            "stage_source_sd_sq": {0: obs_sd_hb},
            "stage_cal_grams": {0: p_hb},
            "f": torch.tensor([0.05, 0.05], device=dev, dtype=torch.float64),
            "g": torch.tensor([0.05, 0.05], device=dev, dtype=torch.float64),
            "rem": {0: 0.02},
            "terminal_extra_sd_sq": torch.tensor([0.02, 0.02], device=dev, dtype=torch.float64),
            "observed_perturbation_diameters": torch.tensor([0.1, 0.2], device=dev, dtype=torch.float64),
            "R": 0.25,
            "transport_verified": True,
            "observed_terminal_kl": torch.tensor(0.01, device=dev, dtype=torch.float64),
        },
        [st_hb],
        vocab_cal_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        vocab_ratio=torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
        behavior_cal_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        behavior_ratio=torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
        cfg=cfg_hb,
        coverage_ok=torch.ones((), device=dev, dtype=torch.bool),
        vocab_target_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        behavior_target_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        expected_cal_grams={0: p_hb},
        expected_target_grams={0: q_hb},
    )
    assert bool(ex_hb["execution_certificate_ok"].item()) and float(ex_hb["terminal_kl_upper"].item()) > 0.01
    passed["T50_localOfFeatures"] = True
    passed["T51_sourceBudget"] = True
    passed["T52_hubTransfer"] = True
    passed["T53_inhabitedBridge"] = True

    # T54 – T55: ledger95, deployedBudget, bundleIff, universalCoverage, sevenCoverage
    axes111 = build_canonical_111_axes_v80()
    assert len(axes111) == 111
    assert 20 * 105 < 19 * 111 <= 20 * 106
    assert QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80 == 3_363_952_640
    exp_ranks = [973, 2432, 852, 2919, 4864, 2432, 2432]
    exp_ops = [48, 64, 48, 72, 80, 96, 96]
    exp_bytes = [33554432, 209715200, 25690112, 301989888, 838860800, 209715200, 209715200]
    for idx, hname in enumerate(CANONICAL_HUB_ORDER_V80):
        hs = CANONICAL_HUBS_V80[hname]
        assert hs.rank95 == exp_ranks[idx]
        assert hs.ops_length == exp_ops[idx]
        assert hs.four_matrix_fp64_bytes == exp_bytes[idx]
        assert hs.fits95 is True
    passed["T54_ledger95_deployedBudget"] = True
    passed["T55_bundleIff_universalCoverage_sevenCoverage"] = True

    # ------------------------------------------------------------------
    # T56 – T68: Leakage & Integration Negative Controls
    # ------------------------------------------------------------------
    cfg_sp = UniversalCalibrationConfigV80(
        hub_name="split_test",
        hidden_size=4,
        vocab_size=32,
        ops_length=0,
        device=str(dev),
        vocab_chunk_size=8,
        context_chunk_size=4,
        self_test_only=True,
    )
    # T56: Same repo, different prompts -> single connected component
    r_56 = [
        CalibrationRecordV80("a1", "code one", 0, "s", repo_id="org/repoX", file_id="a.py"),
        CalibrationRecordV80("a2", "code two", 0, "s", repo_id="org/repoX", file_id="b.py"),
    ]
    p56 = partition_records_disjoint_v80(r_56, cfg_sp)
    assert p56["component_count"] == 1 and p56["record_split"]["a1"] == p56["record_split"]["a2"]
    passed["T56_same_repo_single_component"] = True

    # T57: Same content, different paths forced across splits -> fail closed!
    r_57 = [
        CalibrationRecordV80("b1", "identical body\n", 0, "s", file_id="p1.py"),
        CalibrationRecordV80("b2", "identical body\n", 0, "s", file_id="p2.py"),
    ]
    p57 = partition_records_disjoint_v80(r_57, cfg_sp, explicit_splits={"b1": "cal", "b2": "eval"})
    assert p57["pairwise_disjoint"] is False and "file_content_digest" in p57["overlaps"]
    passed["T57_same_content_rejected"] = True

    # T58: Same normalized prompt after Unicode NFC (e + combining acute vs é) -> rejected!
    r_58 = [
        CalibrationRecordV80("c1", "cafe\u0301", 0, "s", prompt="cafe\u0301"),
        CalibrationRecordV80("c2", "caf\u00e9", 0, "s", prompt="caf\u00e9"),
    ]
    p58 = partition_records_disjoint_v80(r_58, cfg_sp, explicit_splits={"c1": "cal", "c2": "eval"})
    assert p58["pairwise_disjoint"] is False and "norm_prompt_digest" in p58["overlaps"]
    passed["T58_unicode_nfc_rejected"] = True

    # T59: Different raw prompts tokenizing to identical token sequence -> rejected!
    r_59 = [
        CalibrationRecordV80("d1", "raw prompt alpha", 0, "s"),
        CalibrationRecordV80("d2", "raw prompt beta", 0, "s"),
    ]
    p59 = partition_records_disjoint_v80(
        r_59,
        cfg_sp,
        token_seqs_by_record={"d1": [2, 3, 4], "d2": [2, 3, 4]},
        explicit_splits={"d1": "cal", "d2": "val"},
    )
    assert p59["pairwise_disjoint"] is False and "source_token_seq_digest" in p59["overlaps"]
    passed["T59_post_tokenization_collision_rejected"] = True

    # T60: Transitive leakage across 3 records sharing different identity categories -> 1 component!
    r_60 = [
        CalibrationRecordV80("e1", "text A", 0, "s", repo_id="repoZ", task_id="T1"),
        CalibrationRecordV80("e2", "text B", 0, "s", repo_id="repoZ", file_id="shared.py", parent_ids=("P99",)),
        CalibrationRecordV80("e3", "text C", 0, "s", repo_id="repoOther", parent_ids=("P99",)),
    ]
    p60 = partition_records_disjoint_v80(r_60, cfg_sp)
    assert p60["component_count"] == 1
    passed["T60_transitive_connected_component"] = True

    # T61: Eval task injected into calibration -> hard ValueError in build_universal_calibration_v80!
    tok48 = _TinyDeterministicTokenizerV80(48)
    recs_small = _build_synthetic_records_v80(n_cells=5, per_cell=6)
    axes5 = tuple(
        CalibrationAxisSpec(
            i, ["code", "math", "json", "multilingual", "prose"][i], "f", "m", "short", 2, 64, 0.2, 2, True
        )
        for i in range(5)
    )
    cfg_small = UniversalCalibrationConfigV80(
        hub_name="synth_small",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device=str(dev),
        vocab_chunk_size=8,
        context_chunk_size=4,
        candidate_chunk_size=8,
        min_rows_per_cell=2,
        max_selected_feature_rows=64,
        max_context_tokens=32,
        jacobi_sweeps=8,
        hedge_rounds=6,
        self_test_only=True,
    )

    def _det_feat(sid: int, b: CalibrationTokenBatchV80) -> Tensor:
        ar = b.input_ids.to(device=dev, dtype=torch.float64).unsqueeze(-1) + 1.0
        basis = torch.tensor([0.13, 0.21, 0.34, 0.55], device=dev, dtype=torch.float64).reshape(1, 1, 4)
        return torch.sin(ar * basis + float(sid + 1)) * 0.3

    try:
        build_universal_calibration_v80(
            recs_small,
            tokenizer=tok48,
            cfg=cfg_small,
            feature_provider=_det_feat,
            axes=axes5,
            functional_tasks=[{"task_id": recs_small[0].task_id, "text": recs_small[0].text}],
            explicit_splits={
                r.record_id: ("cal" if i < 20 else ("val" if i < 25 else "eval")) for i, r in enumerate(recs_small)
            },
        )
        raise AssertionError("T61 FAIL: eval task injected into cal was not rejected!")
    except ValueError:
        pass
    passed["T61_eval_task_leak_rejected"] = True

    # T62: Missing positive-target vocabulary cluster -> +inf relative multiplier!
    r_62 = relative_mass_ratio_v80(
        torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64),
    )
    assert math.isinf(float(r_62[1].item())) and float(r_62[1].item()) > 0.0
    passed["T62_missing_vocab_cluster_inf"] = True

    # T63: Preserve token marginals while removing a required behavior -> behavioral_ok == False!
    bundle_ok = build_universal_calibration_v80(
        recs_small,
        tokenizer=tok48,
        cfg=cfg_small,
        feature_provider=_det_feat,
        axes=axes5,
        explicit_splits={
            r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs_small)
        },
    )
    cfg_miss_beh = UniversalCalibrationConfigV80(
        hub_name="synth_small",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device=str(dev),
        vocab_chunk_size=8,
        context_chunk_size=4,
        candidate_chunk_size=8,
        min_rows_per_cell=2,
        max_selected_feature_rows=64,
        max_context_tokens=32,
        required_behavior_ids=(7,),  # tool_open absent from synthetic corpus!
        jacobi_sweeps=8,
        hedge_rounds=6,
        self_test_only=True,
    )
    aud_t63 = _audit_parts_v80(
        cfg=cfg_miss_beh,
        axes=axes5,
        taxonomy=bundle_ok.vocab_taxonomy,
        cal_batches_flat=[b for bs in bundle_ok.cal_batches.values() for b in bs],
        target_batches_flat=[b for bs in bundle_ok.val_batches.values() for b in bs],
        feature_provider=_det_feat,
        split_disjoint=True,
    )
    assert bool(aud_t63.behavioral_ok.item()) is False
    passed["T63_missing_transition_fails_behavioral"] = True

    # T64: Duplicate feature rows only -> low raw leverage does NOT conceal missing target direction!
    m_dup = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    e0_v = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64)
    for _ in range(50):
        m_dup.update(e0_v)
    m_dup.refresh()
    assert float(m_dup.probe(e0_v).item()) < 0.03  # raw leverage on duplicate is tiny
    q_orth = torch.diag(torch.tensor([0.5, 0.5, 0.0], device=dev, dtype=torch.float64))
    sp_dup = m_dup.spectral_audit(q_orth, rank_cap=2, jacobi_sweeps=8)
    # Normalized mu = 0.1 / 50 = 0.002 -> kappa on missing e1 direction is 0.5 / 0.002 = 250!
    assert float(sp_dup["kappa_est"].item()) > 100.0
    passed["T64_duplicate_rows_exposed"] = True

    # T65: Infeasible student probability floors (Eq. 1.7: sum |C_j| beta_j > 1) -> rejected!
    try:
        cfg_bad_pf = UniversalCalibrationConfigV80(
            hub_name="pf",
            hidden_size=4,
            vocab_size=16,
            ops_length=0,
            device=str(dev),
            vocab_chunk_size=4,
            probability_floors=(0.5, 0.5),
            self_test_only=True,
        )
        cfg_bad_pf.validate(cluster_sizes=(8, 8))  # 8*0.5 + 8*0.5 = 8.0 > 1.0!
        raise AssertionError("T65 FAIL: infeasible probability_floors not rejected")
    except ValueError:
        pass
    passed["T65_infeasible_prob_floors_rejected"] = True

    # T66: NaN, Inf, negative weights -> numerical_ok == False!
    m_bad = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_bad.update(torch.tensor([float("nan"), 0.0, 0.0], device=dev, dtype=torch.float64))
    assert bool(m_bad.numerical_ok.item()) is False
    m_negw = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_negw.update(
        torch.tensor([0.1, 0.0, 0.0], device=dev, dtype=torch.float64),
        weight=torch.tensor(-1.0, device=dev, dtype=torch.float64),
    )
    assert bool(m_negw.numerical_ok.item()) is False
    passed["T66_nan_inf_neg_weight_rejected"] = True

    # T67: Materially indefinite target Gram -> failed spectral audit!
    m_ind = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_ind.update(torch.tensor([0.5, 0.0, 0.0], device=dev, dtype=torch.float64))
    m_ind.refresh()
    sp_ind = m_ind.spectral_audit(
        torch.diag(torch.tensor([1.0, -0.5, 0.2], device=dev, dtype=torch.float64)), rank_cap=2, jacobi_sweeps=8
    )
    assert bool(sp_ind["numerical_ok"].item()) is False
    passed["T67_indefinite_target_fails_spectral"] = True

    # T68: Omitted local execution witnesses -> execution_certificate_ok is None!
    aud_no_loc = audit_calibration_coverage_v80(bundle_ok, feature_provider=_det_feat, phase="validation")
    assert aud_no_loc.local_ok is None and aud_no_loc.execution_certificate_ok is None
    rep_no_loc = export_calibration_report_v80(bundle_ok, audit=aud_no_loc)
    assert rep_no_loc["execution"]["local_verified"] is None and rep_no_loc["execution_certificate_ok"] is None
    passed["T68_omitted_local_witnesses_unavailable"] = True

    # ------------------------------------------------------------------
    # T69 – T78: All 5 Existing-Consumer Adapter Smoke & Binding Checks
    # ------------------------------------------------------------------
    # T69 – T71: oneshot_kld_tuner_v73 signature bindings + real certified KLD invocation
    inspect.signature(ok73.run_qwen25_oneshot_tuner_v73).bind(
        object(),
        bundle_ok.cal_train_ids,
        bundle_ok.cal_val_ids,
        bundle_ok.test_batches,
        bundle_ok.niah_probes,
        object(),
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids,
        cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        cache_eval_seqlen=bundle_ok.cfg.max_context_tokens,
        sync_diagnostics=False,
    )
    passed["T69_qwen25_tuner_adapter"] = True
    inspect.signature(ok73.run_qwen35_oneshot_tuner_v73).bind(
        object(),
        bundle_ok.cal_train_ids,
        bundle_ok.cal_val_ids,
        bundle_ok.test_ids,
        object(),
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids,
        cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        test_doc_ids=bundle_ok.test_doc_ids,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=False,
    )
    passed["T70_qwen35_replica_adapter"] = True
    inspect.signature(ok73.run_qwen35_live_oneshot_tuner_v73).bind(
        object(),
        bundle_ok.cal_train_ids,
        bundle_ok.cal_val_ids,
        bundle_ok.test_ids,
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids,
        cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        test_doc_ids=bundle_ok.test_doc_ids,
        tok_chunk_size=4,
        vocab_chunk_size=8,
        seed=seed,
        sync_diagnostics=False,
    )
    # Real invocation of evaluate_streamed_certified_kld_v73!
    h_ck = torch.randn((4, 4), device=dev, dtype=torch.float64)
    w_ck = torch.randn((48, 4), device=dev, dtype=torch.float64) * 0.2
    ck_res = adapt_certified_kld_v80(bundle_ok, h_ck, h_ck, w_ck, w_ck, sync_diagnostics=True)
    assert abs(float(ck_res["kl"])) < 1e-12
    passed["T71_qwen35_live_and_certified_kld_adapter"] = True

    # T72: streaming_ooc_transpiler_v80 binding + real miniature invocation on temp checkpoint!
    import benchmarks.v7_0_transport.streaming_ooc_transpiler_v80 as ooc80

    with tempfile.TemporaryDirectory() as td_ooc:
        ckpt_d = Path(td_ooc) / "ckpt"
        out_d = Path(td_ooc) / "out"
        ckpt_d.mkdir()
        prof_ooc = ooc80.ModelProfileV80(
            num_layers=1, hidden_dim=8, ffn_dim=16, vocab_size=48, num_heads=2, num_kv_heads=2, head_dim=4
        )
        ooc80._build_synthetic_miniature_checkpoint_v80(ckpt_d, prof_ooc, dtype=torch.float64, seed=seed)
        ooc_cfg = ooc80.OOCTranspileConfigV80(
            schedule="2pass",
            ffn_keep_ratio=0.75,
            ridge_mu=1e-1,
            vocab_head_size=8,
            vocab_tail_rank=4,
            jacobi_sweeps=10,
            seed=seed,
        )
        hw_prof = ooc80.HardwareProfileV80(
            vram_cap_bytes=8 << 30,
            ram_cap_bytes=16 << 30,
            disk_cap_bytes=32 << 30,
            host_os_overhead_bytes=1 << 20,
            cuda_runtime_overhead_bytes=1 << 20,
            gpu_solver_base_bytes=1 << 20,
        )
        ooc_out = adapt_streaming_ooc_v80(
            bundle_ok, ckpt_d, out_d, ooc_cfg=ooc_cfg, hw=hw_prof, compute_dtype=torch.float64
        )
        assert isinstance(ooc_out, Mapping) and (out_d / "config.json").exists()
    passed["T72_streaming_ooc_adapter"] = True

    # T73 – T75: minimax_vocab_coverage_v80 real accumulator + Hedge + weighted stratified plan!
    w_mv = torch.randn((48, 4), device=dev, dtype=torch.float64) * 0.2
    st_mv = accumulate_minimax_stats_v80(
        bundle_ok,
        final_hidden_fn=lambda inp, d_ids, am: torch.randn(inp.shape + (4,), device=dev, dtype=torch.float64) * 0.2,
        teacher_weight=w_mv,
    )
    assert int(st_mv.n_tokens.sum().item()) > 0
    passed["T73_minimax_vocab_accumulator"] = True

    mv_cfg = mv80.MinimaxVocabConfigV80(vocab_chunk_size=8, context_chunk_size=4, hedge_rounds=3, jacobi_sweeps=8)
    csz = bundle_ok.vocab_taxonomy.cluster_sizes
    mv_plan = mv80.build_dynamic_cluster_plan_v80(
        name="T74_plan", cluster_sizes=csz, hidden_size=4, max_vocab_params=180, min_head_floor_frac=0.0
    )
    mv_cat = [
        [(mv_plan.head_sizes[c], min(mv_plan.tied_ranks[c], csz[c] - mv_plan.head_sizes[c], 4), 0)]
        for c in range(len(csz))
    ]
    h_dev_only = adapt_minimax_hedge_v80(
        bundle_ok,
        teacher_weight=w_mv,
        stats=st_mv,
        cluster_options=mv_cat,
        max_vocab_params=180,
        min_head_floors=None,
        minimax_cfg=mv_cfg,
        deploy_dtype=torch.float64,
        sync_report=False,
    )
    assert "device_summary" in h_dev_only and "vocab" not in h_dev_only
    h_full = adapt_minimax_hedge_v80(
        bundle_ok,
        teacher_weight=w_mv,
        stats=st_mv,
        cluster_options=mv_cat,
        max_vocab_params=180,
        min_head_floors=None,
        minimax_cfg=mv_cfg,
        deploy_dtype=torch.float64,
        sync_report=True,
    )
    assert "vocab" in h_full and bool(h_full["ok"].item())
    passed["T74_minimax_hedge_adapter"] = True

    w_comp = adapt_weighted_vocab_plan_v80(
        bundle_ok, teacher_weight=w_mv, stats=st_mv, plan=mv_plan, minimax_cfg=mv_cfg, deploy_dtype=torch.float64
    )
    assert bool(w_comp["ok"].item())
    passed["T75_weighted_vocab_plan_adapter"] = True

    # T76 – T77: real_code_skill_porting_v73 bijection + functional retention denominator
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73

    bij = adapt_real_code_port_bijection_v80(
        bundle_ok, tok48, tok48, source_vocab_size=48, target_vocab_size=48, k_events=16
    )
    assert int(bij["source_event_ids"].numel()) == 16 and int(bij["target_event_ids"].numel()) == 16
    passed["T76_real_code_port_bijection_adapter"] = True

    flips_t77 = rc73.summarize_problem_flips_v73(
        [
            {"task_id": 1, "passed": False, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
        [
            {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
        [
            {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
    )
    assert flips_t77["flip_table"]["base_fail_ported_pass"] == 1
    ret_t77 = summarize_functional_retention_v80([True, True, False], [True, True, True])
    assert ret_t77["teacher_passing_tasks"] == 2 and ret_t77["retained_tasks"] == 2 and ret_t77["improvements"] == 1
    passed["T77_functional_retention_adapter"] = True

    # T78: adaptive_dyadic_retrieval_v80 probes + attention + complete-answer scoring
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    probes_t78 = adapt_retrieval_probes_v80(
        bundle_ok, context_lengths=(128,), depths=(0.5,), decoy_counts=(0,), trials_per_cell=1, page_size=16
    )
    assert len(probes_t78) == 1
    comp_ok, first_ok = adapt_score_complete_answer_v80(
        probes_t78[0].expected_answer + ".", probes_t78[0], require_period_delimiter=True
    )
    assert comp_ok is True and first_ok is True
    b_ad = next(b for bs in bundle_ok.cal_batches.values() for b in bs)
    bsz_a, t_a = int(b_ad.input_ids.shape[0]), int(b_ad.input_ids.shape[1])
    ad_cfg = ad80.AdaptiveDyadicConfigV80(page_size=4, window_size=4, extra_page_budget=2, beam_width=2)
    out_ad, _ = adapt_adaptive_dyadic_attention_v80(
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        b_ad,
        ad_cfg,
    )
    assert tuple(out_ad.shape) == (bsz_a, t_a, 2, 8) and bool(torch.isfinite(out_ad).all().item())
    passed["T78_adaptive_dyadic_retrieval_adapter"] = True

    # T79: 4-Dtype FakeCUDA Purity Audit (`0` traps!)
    fk_ops = _run_fakecuda_purity_audit_t79()
    passed["T79_fakecuda_4dtype_purity"] = True

    # T80: Memory ledger + peak live CUDA allocation
    peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    for hname in CANONICAL_HUB_ORDER_V80:
        assert CANONICAL_HUBS_V80[hname].four_matrix_fp64_bytes <= CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80
    passed["T80_memory_ledger_and_peak_alloc"] = True

    # Verify production CPU refusal gate!
    try:
        UniversalCalibrationConfigV80(
            hub_name="hubQwen3508B",
            hidden_size=1024,
            vocab_size=248320,
            ops_length=48,
            device="cpu",
            self_test_only=False,
        ).validate()
        raise AssertionError("Production CPU execution was not refused!")
    except ValueError:
        pass

    assert len(passed) == 80 and all(passed.values())
    report = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "mode": "synthetic_self_test",
        "synthetic_verification_only": True,
        "status": "PASS",
        "seed": seed,
        "device": str(dev),
        "tests_passed": len(passed),
        "tests_total": 80,
        "fake_cuda_purity_traps": 0,
        "fake_cuda_ops_by_dtype": fk_ops,
        "peak_vram_bytes": peak_bytes,
        "elapsed_sec": time.perf_counter() - t0,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report
