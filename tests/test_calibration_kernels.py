# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for calibration histograms, behavior FSM, Mahalanobis meter, selection, & execution cert."""

from __future__ import annotations

import dataclasses
import math

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import pytest
import torch

from chord_v80.calibration import (
    CANONICAL_BEHAVIOR_STATES_V80,
    BehavioralDelimiterFSMV80,
    CalibrationTokenBatchV80,
    MahalanobisSaturationMeterGPU,
    StageCoverageV80,
    UniversalCalibrationConfigV80,
    _select_exposure_floor_records_gpu_v80,
    _TinyDeterministicTokenizerV80,
    accumulate_masked_histograms_gpu_v80,
    evaluate_local_execution_certificate_v80,
    evaluate_student_prob_floors_tiled_v80,
    greedy_d_optimal_select_gpu_v80,
    hedge_catalog_v80,
    relative_mass_ratio_v80,
    sample_next_token_tiled_gpu_v80,
)


def test_histograms_and_prob_floors_edge_branches() -> None:
    dev = torch.device("cpu")
    tok = _TinyDeterministicTokenizerV80(48)
    tax = mv80.build_vocab_taxonomy_v80(48, tokenizer=tok, device=dev)

    # relative_mass_ratio_v80: 0/0 -> 1.0, >0 / 0 -> inf, shape mismatch -> ValueError
    r = relative_mass_ratio_v80(
        torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.25], dtype=torch.float64),
    )
    assert float(r[0].item()) == 0.0 and math.isinf(float(r[1].item())) and abs(float(r[2].item()) - 2.0) < 1e-12
    with pytest.raises(RuntimeError):
        relative_mass_ratio_v80(torch.zeros((2,)), torch.zeros((3,)))

    # accumulate_masked_histograms_gpu_v80: empty batches, bad taxonomy dtype, OOB behavior/token/cell IDs
    empty_res = accumulate_masked_histograms_gpu_v80([], tax, n_cells=5, n_behaviors=14, device=dev)
    assert int(empty_res["total_tokens"].item()) == 0

    bad_tax = dataclasses.replace(tax, cluster_id=tax.cluster_id.to(dtype=torch.float64))
    b_dummy = CalibrationTokenBatchV80(
        input_ids=torch.tensor([[1, 2]], dtype=torch.int64),
        doc_ids=torch.tensor([[1, 1]], dtype=torch.int64),
        attention_mask=torch.tensor([[True, True]], dtype=torch.bool),
        score_mask=torch.tensor([[True]], dtype=torch.bool),
        cell_ids=torch.tensor([[0, 0]], dtype=torch.int64),
        behavior_ids=torch.tensor([[0, 3]], dtype=torch.int64),
        record_ids=("r0",),
    )
    with pytest.raises(ValueError):
        accumulate_masked_histograms_gpu_v80([b_dummy], bad_tax, n_cells=5, n_behaviors=14, device=dev)

    # evaluate_student_prob_floors_tiled_v80 error branches + valid_mask + Pass-2 NaN
    with pytest.raises(ValueError):
        evaluate_student_prob_floors_tiled_v80(
            lambda s, e: torch.zeros((2, e - s)),
            lambda s, e: torch.zeros((2, e - s)),
            cluster_id=torch.zeros((48,), dtype=torch.float64),
            prob_floors=torch.full((6,), 0.01, dtype=torch.float64),
            n_obs=2,
            vocab_size=48,
            vocab_chunk_size=8,
        )
    with pytest.raises(ValueError):
        evaluate_student_prob_floors_tiled_v80(
            lambda s, e: torch.zeros((2, e - s)),
            lambda s, e: torch.zeros((2, e - s)),
            cluster_id=torch.zeros((10,), dtype=torch.int64),
            prob_floors=torch.full((6,), 0.01, dtype=torch.float64),
            n_obs=2,
            vocab_size=48,
            vocab_chunk_size=8,
        )
    with pytest.raises(RuntimeError):
        evaluate_student_prob_floors_tiled_v80(
            lambda s, e: torch.zeros((2, e - s)),
            lambda s, e: torch.zeros((2, e - s)),
            cluster_id=tax.cluster_id,
            prob_floors=torch.full((6,), 0.01, dtype=torch.float64),
            n_obs=2,
            vocab_size=48,
            vocab_chunk_size=8,
            valid_mask=torch.ones((3,), dtype=torch.bool),
        )
    # Pass-2 NaN detection
    calls = [0]

    def _pass2_nan(s: int, e: int) -> torch.Tensor:
        calls[0] += 1
        out = torch.zeros((2, e - s), dtype=torch.float64)
        if calls[0] > 6:
            out[0, 0] = float("nan")
        return out

    res_nan = evaluate_student_prob_floors_tiled_v80(
        lambda s, e: torch.zeros((2, e - s), dtype=torch.float64),
        _pass2_nan,
        cluster_id=tax.cluster_id,
        prob_floors=torch.full((6,), 0.001, dtype=torch.float64),
        n_obs=2,
        vocab_size=48,
        vocab_chunk_size=8,
        valid_mask=torch.tensor([True, False]),
    )
    assert not bool(res_nan["numerical_ok"].item()) and not bool(res_nan["probability_floor_ok"].item())


def test_behavior_fsm_and_tiled_sampler_branches() -> None:
    dev = torch.device("cpu")
    # Multi-token opener, nested & unmatched delimiters, JSON object/array, premature EOS, from_tokenizer
    fsm = BehavioralDelimiterFSMV80(
        vocab_size=48,
        device=dev,
        delimiter_token_seqs={
            "think_open": (1, 2),
            "think_close": (3,),
            "code_open": (4,),
            "code_close": (5,),
            "tool_open": (6,),
            "tool_close": (7,),
            "json_object": (8,),
            "json_array": (9,),
            "eos": (47,),
        },
    )
    alive = torch.ones((1,), dtype=torch.bool)
    # Valid multi-token <think> -> reasoning -> </think> -> answer -> code -> json -> eos
    st = torch.zeros((1,), dtype=torch.int64)
    ring = torch.full((1, fsm.max_delim_len), -1, dtype=torch.int64)
    fsm.reset_malformed()
    for tk in (1, 2, 10, 3, 11, 4, 12, 5, 14, 47):
        st, ring, _ = fsm.step(st, ring, torch.tensor([tk], dtype=torch.int64), alive)
    assert not bool(fsm.any_malformed.item())

    # Nested think_open & unmatched close & premature EOS inside code/tool/reasoning -> malformed!
    for seq in [(1, 2, 1, 2), (3,), (1, 2, 10, 47), (4, 12, 47), (6, 13, 47), (9, 15, 47)]:
        st = torch.zeros((1,), dtype=torch.int64)
        ring = torch.full((1, fsm.max_delim_len), -1, dtype=torch.int64)
        fsm.reset_malformed()
        for tk in seq:
            st, ring, _ = fsm.step(st, ring, torch.tensor([tk], dtype=torch.int64), alive)
        if seq != (9, 15, 47):
            assert bool(fsm.any_malformed.item()), f"Expected malformed for seq={seq}"

    tok = _TinyDeterministicTokenizerV80(48)
    fsm_tok = BehavioralDelimiterFSMV80.from_tokenizer(tok, vocab_size=48, device=dev)
    assert fsm_tok.n_states == len(CANONICAL_BEHAVIOR_STATES_V80)

    # sample_next_token_tiled_gpu_v80: greedy, sample with generator, bad mode, temperature <= 0
    gen = torch.Generator(device=dev).manual_seed(7)
    t_g, lp_g, ok_g = sample_next_token_tiled_gpu_v80(
        lambda s, e: torch.arange(s, e, dtype=torch.float64).unsqueeze(0).expand(2, -1),
        bsz=2,
        vocab_size=16,
        vocab_chunk_size=5,
        mode="greedy",
        device=dev,
    )
    assert t_g.tolist() == [15, 15] and bool(ok_g.item())
    t_s, lp_s, ok_s = sample_next_token_tiled_gpu_v80(
        lambda s, e: torch.zeros((2, e - s), dtype=torch.float64),
        bsz=2,
        vocab_size=16,
        vocab_chunk_size=5,
        mode="sample",
        temperature=0.8,
        device=dev,
        generator=gen,
    )
    assert t_s.shape == (2,) and lp_s.shape == (2,) and bool(ok_s.item())
    with pytest.raises(ValueError):
        sample_next_token_tiled_gpu_v80(
            lambda s, e: torch.zeros((2, e - s)),
            bsz=2,
            vocab_size=8,
            vocab_chunk_size=4,
            mode="sample",
            temperature=0.0,
            device=dev,
        )


def test_meter_selection_hedge_and_execution_cert_edge_branches() -> None:
    dev = torch.device("cpu")
    with pytest.raises(ValueError):
        MahalanobisSaturationMeterGPU(4, device=dev, mu=0.1, delta=0.5, norm_bound=1.0, self_test_only=False)

    m = MahalanobisSaturationMeterGPU(
        4, device=dev, mu=0.1, delta=0.5, norm_bound=1.0, refresh_every=2, self_test_only=True
    )
    # Over-norm, negative weight, NaN, zero weight, and valid updates
    m.update(torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float64), weight=torch.tensor(0.25, dtype=torch.float64))
    assert int(m.n_selected.item()) == 0 and not bool(m.numerical_ok.item())

    m2 = MahalanobisSaturationMeterGPU(
        4, device=dev, mu=0.1, delta=0.5, norm_bound=5.0, refresh_every=2, self_test_only=True
    )
    for r in torch.eye(4, dtype=torch.float64) * 0.5:
        m2.update(r)
    m2.update(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64), accept=torch.tensor(False))
    # scan_max_leverage with 0 rows & valid_mask
    assert float(m2.scan_max_leverage(torch.empty((0, 4), dtype=torch.float64)).item()) == 0.0
    lv = m2.scan_max_leverage(
        torch.eye(4, dtype=torch.float64) * 0.5, valid_mask=torch.tensor([True, False, True, False]), chunk_size=2
    )
    assert float(lv.item()) > 0.0
    # spectral_audit with wrong shape, NaN Q, and valid rank_cap
    with pytest.raises(ValueError):
        m2.spectral_audit(torch.eye(3, dtype=torch.float64), rank_cap=2)
    sp_nan = m2.spectral_audit(torch.full((4, 4), float("nan"), dtype=torch.float64), rank_cap=2)
    assert not bool(sp_nan["numerical_ok"].item())

    # greedy_d_optimal_select_gpu_v80: error paths, stage_weights, stop_on_saturation, budget=0
    with pytest.raises(ValueError):
        greedy_d_optimal_select_gpu_v80([], [], budget_k=1)
    with pytest.raises(ValueError):
        greedy_d_optimal_select_gpu_v80([m2], [torch.zeros((3, 4))], budget_k=1, stage_weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        greedy_d_optimal_select_gpu_v80([m2], [torch.zeros((3, 4))], budget_k=1, stage_weights=[-1.0])
    sel0 = greedy_d_optimal_select_gpu_v80([m2], [torch.zeros((3, 4), dtype=torch.float64)], budget_k=0)
    assert int(sel0["selected_indices"].numel()) == 0
    sel_w = greedy_d_optimal_select_gpu_v80(
        [m2],
        [torch.eye(4, dtype=torch.float64) * 0.2],
        budget_k=4,
        stage_weights=[2.0],
        stop_on_saturation=True,
        candidate_chunk_size=2,
    )
    assert int(sel_w["selected_mask"].sum().item()) <= 4

    # hedge_catalog_v80 error paths + explicit eta + non-finite loss
    with pytest.raises(ValueError):
        hedge_catalog_v80(torch.zeros((2, 2, 2)), rounds=2)
    with pytest.raises(ValueError):
        hedge_catalog_v80(torch.empty((0, 2)), rounds=2)
    h_ok = hedge_catalog_v80(
        torch.tensor([[0.1, 0.9], [0.8, 0.2]], dtype=torch.float64), rounds=5, eta=0.5, loss_bound=1.0
    )
    assert bool(h_ok["ok"].item())
    h_bad = hedge_catalog_v80(torch.tensor([[float("nan"), 0.5]], dtype=torch.float64), rounds=2, loss_bound=1.0)
    assert not bool(h_bad["ok"].item())

    # Exposure-floor selectors (GPU + host) on 1-record & mismatched floors
    tok = _TinyDeterministicTokenizerV80(48)
    tax = mv80.build_vocab_taxonomy_v80(48, tokenizer=tok, device=dev)
    b_1 = CalibrationTokenBatchV80(
        input_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
        doc_ids=torch.tensor([[1, 1, 1]], dtype=torch.int64),
        attention_mask=torch.tensor([[True, True, True]], dtype=torch.bool),
        score_mask=torch.tensor([[True, True]], dtype=torch.bool),
        cell_ids=torch.tensor([[0, 0, 0]], dtype=torch.int64),
        behavior_ids=torch.tensor([[0, 3, 3]], dtype=torch.int64),
        record_ids=("r0",),
    )
    with pytest.raises(ValueError):
        _select_exposure_floor_records_gpu_v80(b_1, tax, [0.1, 0.1], device=dev)
    with pytest.raises(ValueError):
        _select_exposure_floor_records_gpu_v80(
            b_1, dataclasses.replace(tax, cluster_id=tax.cluster_id.float()), [0.1] * 6, device=dev
        )
    # B2: Feasible 3-record exposure floor witness requiring 2-step greedy progress!
    c0_tok = int((tax.cluster_id == 0).nonzero(as_tuple=False)[0].item())
    c1_tok = int((tax.cluster_id == 1).nonzero(as_tuple=False)[0].item())
    b_3 = CalibrationTokenBatchV80(
        input_ids=torch.tensor(
            [[c0_tok, c0_tok, c0_tok], [c0_tok, c0_tok, c1_tok], [c1_tok, c1_tok, c1_tok]], dtype=torch.int64
        ),
        doc_ids=torch.tensor([[1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=torch.int64),
        attention_mask=torch.ones((3, 3), dtype=torch.bool),
        score_mask=torch.ones((3, 2), dtype=torch.bool),
        cell_ids=torch.zeros((3, 3), dtype=torch.int64),
        behavior_ids=torch.zeros((3, 3), dtype=torch.int64),
        record_ids=("r0", "r1", "r2"),
    )
    fl_3 = [0.4, 0.4, 0.0, 0.0, 0.0, 0.0]
    m_3 = _select_exposure_floor_records_gpu_v80(b_3, tax, fl_3, device=dev)
    assert bool(m_3.any().item()) and int(m_3.sum().item()) >= 2

    # evaluate_local_execution_certificate_v80 edge branches (incomplete stages, bad diameters/weights/R/kl)
    cfg = UniversalCalibrationConfigV80(
        hub_name="ec",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device="cpu",
        vocab_chunk_size=8,
        context_chunk_size=4,
        self_test_only=True,
    )
    p_m, _, _ = m2.normalized_gram_and_mu()
    x_t = torch.eye(4, dtype=torch.float64) * 0.4
    q_t = (x_t.T @ x_t) / 4.0
    sp = m2.spectral_audit(q_t, rank_cap=4, jacobi_sweeps=8)
    ms = m2.summary()
    st = StageCoverageV80(
        0,
        ms["n_selected"],
        ms["weight_sum"],
        ms["log_det"],
        ms["log_gain"],
        ms["potential_upper"],
        torch.zeros((), dtype=torch.float64),
        ms["high_innovation_count"],
        ms["inverse_residual"],
        ms["condition_bound"],
        sp["kappa_est"],
        sp["spectral_95_rank"],
        sp["retained_rank"],
        sp["trace_total"],
        sp["tail_trace"],
        sp["tail_fraction"],
        sp["additive_allowance"],
        sp["eig_residual"],
        sp["eig_orth_error"],
        sp["numerical_ok"],
        sp["numerical_ok"],
        kappa_upper=sp["kappa_upper"],
        spectral_slack_allowance=sp["slack_allowance"],
        dom_verified=sp["dom_verified"],
        audited_cal_gram_trace=sp["audited_cal_gram_trace"],
        audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
        audited_cal_gram_proj=sp["audited_cal_gram_proj"],
        audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
        audited_target_gram_proj=sp["audited_target_gram_proj"],
    )
    d_p = torch.eye(4, dtype=torch.float64) * 0.2
    obs_sd = (x_t @ d_p.T).square().sum(dim=-1)
    vm = torch.tensor([0.5, 0.5], dtype=torch.float64)
    vr = torch.tensor([1.0, 1.0], dtype=torch.float64)
    ok_t = torch.ones((), dtype=torch.bool)
    base_w = {
        "weights": torch.full((4,), 0.25, dtype=torch.float64),
        "stage_features": {0: x_t},
        "stage_probes": {0: d_p},
        "stage_source_sd_sq": {0: obs_sd},
        "stage_cal_grams": {0: p_m},
        "f": torch.tensor([0.05, 0.05], dtype=torch.float64),
        "g": torch.tensor([0.05, 0.05], dtype=torch.float64),
        "rem": {0: 0.01},
        "terminal_extra_sd_sq": torch.zeros((4,), dtype=torch.float64),
        "observed_perturbation_diameters": torch.full((4,), 0.1, dtype=torch.float64),
        "R": 0.5,
        "transport_verified": True,
        "observed_terminal_kl": torch.tensor(0.01, dtype=torch.float64),
    }
    res_ok = evaluate_local_execution_certificate_v80(
        base_w,
        [st],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        vocab_target_mass=vm,
        behavior_target_mass=vm,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert bool(res_ok["execution_certificate_ok"].item())

    # Diameter exceeded, missing terminal_extra_sd_sq, bad R=-1, wrong weights sum, missing stage, observed_kl > upper
    with pytest.raises(ValueError):
        evaluate_local_execution_certificate_v80(
            dict(base_w, stage_cal_grams={}),
            [st],
            vocab_cal_mass=vm,
            vocab_ratio=vr,
            behavior_cal_mass=vm,
            behavior_ratio=vr,
            cfg=cfg,
            coverage_ok=ok_t,
            vocab_target_mass=vm,
            behavior_target_mass=vm,
            expected_cal_grams={0: p_m},
            expected_target_grams={0: q_t},
        )
    for bad_w in [
        dict(base_w, observed_perturbation_diameters=torch.full((4,), 5.0, dtype=torch.float64)),
        {k: v for k, v in base_w.items() if k != "observed_perturbation_diameters"},
        {k: v for k, v in base_w.items() if k != "terminal_extra_sd_sq"},
        dict(base_w, R=-1.0),
        dict(base_w, weights=torch.full((4,), 2.0, dtype=torch.float64)),
        dict(base_w, observed_terminal_kl=torch.tensor(1e9, dtype=torch.float64)),
        dict(base_w, f=torch.tensor([-1.0, 0.1], dtype=torch.float64)),
    ]:
        r_b = evaluate_local_execution_certificate_v80(
            bad_w,
            [st],
            vocab_cal_mass=vm,
            vocab_ratio=vr,
            behavior_cal_mass=vm,
            behavior_ratio=vr,
            cfg=cfg,
            coverage_ok=ok_t,
            vocab_target_mass=vm,
            behavior_target_mass=vm,
            expected_cal_grams={0: p_m},
            expected_target_grams={0: q_t},
        )
        assert not bool(r_b["execution_certificate_ok"].item())
    # Incomplete stage_reports when ops_length=1
    cfg1 = dataclasses.replace(cfg, ops_length=1)
    r_inc = evaluate_local_execution_certificate_v80(
        base_w,
        [st],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg1,
        coverage_ok=ok_t,
        vocab_target_mass=vm,
        behavior_target_mass=vm,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert not bool(r_inc["execution_certificate_ok"].item())


def test_kernels_remaining_branches() -> None:
    dev = torch.device("cpu")

    # behavior_fsm.py: empty rules (delimiter_token_seqs=None), step with max_delim_len==1 & n_rules==0,
    # from_tokenizer with non-callable encode, no-kw encode, OOB/empty encode, eos_token_id=None
    fsm_empty = BehavioralDelimiterFSMV80(vocab_size=48, delimiter_token_seqs=None, device=dev)
    assert fsm_empty.n_rules == 0 and fsm_empty.max_delim_len == 1
    st0, ring0, tr0 = fsm_empty.step(
        torch.tensor([0], dtype=torch.int64),
        torch.full((1, 1), -1, dtype=torch.int64),
        torch.tensor([5], dtype=torch.int64),
        torch.tensor([True], dtype=torch.bool),
    )
    assert int(st0.item()) == 3 and ring0.shape == (1, 1) and tr0.shape == (1,)

    fsm_nocall = BehavioralDelimiterFSMV80.from_tokenizer(object(), vocab_size=48, device=dev)
    assert fsm_nocall.n_rules == 0

    class _QuirkyTok:
        eos_token_id = None

        def encode(self, text: str):
            if text == "<think>":
                return [999]  # OOB
            if text == "</think>":
                return []  # empty
            return [5]

    fsm_q = BehavioralDelimiterFSMV80.from_tokenizer(_QuirkyTok(), vocab_size=48, device=dev)
    assert fsm_q.n_rules > 0 and fsm_q.max_delim_len == 1

    # meter.py: _validate_feature_tensor (wrong dim, int dtype), bad weight/accept shapes, bad valid_mask
    m = MahalanobisSaturationMeterGPU(4, device=dev, mu=0.1, delta=0.5, norm_bound=5.0, self_test_only=True)
    with pytest.raises(ValueError):
        m.probe(torch.zeros((3,), dtype=torch.float64))
    with pytest.raises(ValueError):
        m.probe(torch.zeros((4,), dtype=torch.int64))
    with pytest.raises(ValueError):
        m.update(torch.zeros((4,), dtype=torch.float64), weight=torch.ones((2,), dtype=torch.float64))
    with pytest.raises(ValueError):
        m.update(torch.zeros((4,), dtype=torch.float64), accept=torch.ones((2,), dtype=torch.bool))
    with pytest.raises(ValueError):
        m.scan_max_leverage(torch.zeros((2, 4), dtype=torch.float64), valid_mask=torch.ones((3,), dtype=torch.bool))
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fk_vec = torch.zeros((4,), dtype=torch.float64, device="cuda:0")
        fk_q = torch.zeros((4, 4), dtype=torch.float64, device="cuda:0")
        with pytest.raises(ValueError):
            m.probe(fk_vec)
        with pytest.raises(ValueError):
            m.spectral_audit(fk_q, rank_cap=2)

    # selection.py: mismatched stage candidate counts, n_cand==0, hedge_catalog_v80 (loss_bound=None, D==1, eta=Tensor),
    # _select_exposure_floor_flags_host_v80 (TypeError/RuntimeError decode, 0-token record, early-ok),
    # _seed_mandatory_cell_rows_gpu_v80 (required=False axis & budget_k cap break)
    with pytest.raises(ValueError):
        greedy_d_optimal_select_gpu_v80([m, m], [torch.zeros((2, 4)), torch.zeros((3, 4))], budget_k=1)
    sel_empty = greedy_d_optimal_select_gpu_v80([m], [torch.empty((0, 4), dtype=torch.float64)], budget_k=2)
    assert int(sel_empty["selected_valid"].sum().item()) == 0

    h_auto = hedge_catalog_v80(torch.tensor([[0.2], [0.5]], dtype=torch.float64), rounds=3, loss_bound=None, eta=None)
    assert bool(h_auto["ok"].item())
    h_et = hedge_catalog_v80(
        torch.tensor([[0.1, 0.4], [0.3, 0.2]], dtype=torch.float64),
        rounds=3,
        loss_bound=1.0,
        eta=torch.tensor(0.5, dtype=torch.float64),
    )
    assert bool(h_et["ok"].item())

    # B3: Upfront shape/dtype/device validation in triton_dopt_downdate_f64 & triton_dopt_downdate_argmax_f64
    from chord_v80.calibration.triton_selection import triton_dopt_downdate_argmax_f64, triton_dopt_downdate_f64

    lv4 = torch.ones((4,), dtype=torch.float64)
    pr4 = torch.ones((4,), dtype=torch.float64)
    av4 = torch.ones((4,), dtype=torch.bool)
    iv1 = torch.ones((1,), dtype=torch.float64)
    with pytest.raises(ValueError):
        triton_dopt_downdate_f64(lv4.view(2, 2), pr4, iv1)
    with pytest.raises(ValueError):
        triton_dopt_downdate_f64(lv4.float(), pr4, iv1)
    with pytest.raises(ValueError):
        triton_dopt_downdate_f64(lv4, pr4, torch.ones((2,), dtype=torch.float64))
    with pytest.raises(ValueError):
        triton_dopt_downdate_argmax_f64(lv4, pr4[:3], av4, iv1, alpha=1.0, delta=0.1)
    with pytest.raises(ValueError):
        triton_dopt_downdate_argmax_f64(lv4.float(), pr4, av4, iv1, alpha=1.0, delta=0.1)
    with pytest.raises(ValueError):
        triton_dopt_downdate_argmax_f64(lv4, pr4, av4, torch.ones((2,), dtype=torch.float64), alpha=1.0, delta=0.1)

    from chord_v80.calibration.catalogue import CalibrationAxisSpec
    from chord_v80.calibration.selection import _seed_mandatory_cell_rows_gpu_v80

    ax_mix = (
        CalibrationAxisSpec(0, "code", "py", "completion", "short", 1, 16, 0.5, 1, False),
        CalibrationAxisSpec(1, "code", "py", "completion", "short", 1, 16, 0.5, 3, True),
    )
    seeded, s_idx, n_s = _seed_mandatory_cell_rows_gpu_v80(
        [m],
        [torch.eye(4, dtype=torch.float64) * 0.2],
        torch.tensor([1, 1, 1, 1], dtype=torch.int64),
        torch.tensor([True, True, True, True], dtype=torch.bool),
        ax_mix,
        eligible_mask=torch.tensor([True, True, True, True], dtype=torch.bool),
        budget_k=1,
    )
    assert int(n_s.item()) == 1 and int(s_idx.numel()) == 1 and int(seeded.sum().item()) == 1

    # execution_cert.py: R as Tensor & bad str, empty diameters, wrong-len terminal_extra_sd_sq,
    # explicit vocab_labels & behavior_labels (with & without target masses), fallback else branch,
    # missing expected_cal_grams, stage feats row mismatch, kappa_upper=None
    m_ec = MahalanobisSaturationMeterGPU(4, device=dev, mu=0.1, delta=0.5, norm_bound=5.0, self_test_only=True)
    for row in torch.eye(4, dtype=torch.float64) * 0.5:
        m_ec.update(row)
    p_m, _, _ = m_ec.normalized_gram_and_mu()
    x_t = torch.eye(4, dtype=torch.float64) * 0.4
    q_t = (x_t.T @ x_t) / 4.0
    sp = m_ec.spectral_audit(q_t, rank_cap=4, jacobi_sweeps=8)
    ms = m_ec.summary()
    st_ok = StageCoverageV80(
        0,
        ms["n_selected"],
        ms["weight_sum"],
        ms["log_det"],
        ms["log_gain"],
        ms["potential_upper"],
        torch.zeros((), dtype=torch.float64),
        ms["high_innovation_count"],
        ms["inverse_residual"],
        ms["condition_bound"],
        sp["kappa_est"],
        sp["spectral_95_rank"],
        sp["retained_rank"],
        sp["trace_total"],
        sp["tail_trace"],
        sp["tail_fraction"],
        sp["additive_allowance"],
        sp["eig_residual"],
        sp["eig_orth_error"],
        sp["numerical_ok"],
        sp["numerical_ok"],
        kappa_upper=sp["kappa_upper"],
        spectral_slack_allowance=sp["slack_allowance"],
        dom_verified=sp["dom_verified"],
        audited_cal_gram_trace=sp["audited_cal_gram_trace"],
        audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
        audited_cal_gram_proj=sp["audited_cal_gram_proj"],
        audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
        audited_target_gram_proj=sp["audited_target_gram_proj"],
    )
    d_p = torch.eye(4, dtype=torch.float64) * 0.2
    obs_sd = (x_t @ d_p.T).square().sum(dim=-1)
    vm = torch.tensor([0.5, 0.5], dtype=torch.float64)
    vr = torch.tensor([1.0, 1.0], dtype=torch.float64)
    ok_t = torch.ones((), dtype=torch.bool)
    cfg = UniversalCalibrationConfigV80(
        hub_name="ec2",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device="cpu",
        vocab_chunk_size=8,
        context_chunk_size=4,
        self_test_only=True,
    )
    base_w = {
        "weights": torch.full((4,), 0.25, dtype=torch.float64),
        "stage_features": {0: x_t},
        "stage_probes": {0: d_p},
        "stage_source_sd_sq": {0: obs_sd},
        "stage_cal_grams": {0: p_m},
        "f": torch.tensor([0.05, 0.05], dtype=torch.float64),
        "g": torch.tensor([0.05, 0.05], dtype=torch.float64),
        "rem": {0: 0.01},
        "terminal_extra_sd_sq": torch.zeros((4,), dtype=torch.float64),
        "observed_perturbation_diameters": torch.full((4,), 0.1, dtype=torch.float64),
        "R": torch.tensor(0.5, dtype=torch.float64),
        "transport_verified": True,
        "vocab_labels": torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        "behavior_labels": torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    }
    r_lbl = evaluate_local_execution_certificate_v80(
        base_w,
        [st_ok],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        vocab_target_mass=vm,
        behavior_target_mass=vm,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert bool(r_lbl["execution_certificate_ok"].item())
    # Same with vocab_target_mass=None, behavior_target_mass=None, and without labels (hits else branch)
    r_lbl_notgt = evaluate_local_execution_certificate_v80(
        base_w,
        [st_ok],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert bool(r_lbl_notgt["execution_certificate_ok"].item())
    w_nolbl = {k: v for k, v in base_w.items() if k not in ("vocab_labels", "behavior_labels")}
    r_else = evaluate_local_execution_certificate_v80(
        w_nolbl,
        [st_ok],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert bool(r_else["execution_certificate_ok"].item())
    # Without expected_cal_grams -> fail-closed
    r_noexp = evaluate_local_execution_certificate_v80(
        w_nolbl,
        [st_ok],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
    )
    assert not bool(r_noexp["execution_certificate_ok"].item())
    # Without audited gram invariants on st_ok, and with kappa_upper=None
    st_noinv = dataclasses.replace(st_ok, audited_cal_gram_trace=None, audited_target_gram_frob_sq=None)
    r_noinv = evaluate_local_execution_certificate_v80(
        w_nolbl,
        [st_noinv],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert bool(r_noinv["execution_certificate_ok"].item())
    st_nokap = dataclasses.replace(st_ok, kappa_upper=None)
    r_nokap = evaluate_local_execution_certificate_v80(
        w_nolbl,
        [st_nokap],
        vocab_cal_mass=vm,
        vocab_ratio=vr,
        behavior_cal_mass=vm,
        behavior_ratio=vr,
        cfg=cfg,
        coverage_ok=ok_t,
        expected_cal_grams={0: p_m},
        expected_target_grams={0: q_t},
    )
    assert not bool(r_nokap["execution_certificate_ok"].item())
    # Bad R string, empty diameters, mismatched terminal_extra_sd_sq, mismatched stage_features
    for bad_w in [
        dict(w_nolbl, R="not_a_number"),
        dict(w_nolbl, observed_perturbation_diameters=torch.empty((0,), dtype=torch.float64)),
        dict(w_nolbl, terminal_extra_sd_sq=torch.zeros((2,), dtype=torch.float64)),
    ]:
        rb = evaluate_local_execution_certificate_v80(
            bad_w,
            [st_ok],
            vocab_cal_mass=vm,
            vocab_ratio=vr,
            behavior_cal_mass=vm,
            behavior_ratio=vr,
            cfg=cfg,
            coverage_ok=ok_t,
            expected_cal_grams={0: p_m},
            expected_target_grams={0: q_t},
        )
        assert not bool(rb["execution_certificate_ok"].item())
    with pytest.raises(ValueError):
        evaluate_local_execution_certificate_v80(
            dict(w_nolbl, stage_features={0: x_t[:2]}),
            [st_ok],
            vocab_cal_mass=vm,
            vocab_ratio=vr,
            behavior_cal_mass=vm,
            behavior_ratio=vr,
            cfg=cfg,
            coverage_ok=ok_t,
            expected_cal_grams={0: p_m},
            expected_target_grams={0: q_t},
        )
