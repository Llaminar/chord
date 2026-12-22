# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive verification suite for ``chord_v80.adaptive_compute`` (Lean #49 + Stage 1 Observatory)."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.adaptive_compute import (
    ADAPTIVE_COMPUTE_SCHEMA_V80,
    ALLOC_STRATEGIES_V80,
    FP16_MAX_V80,
    basis_box_width_probe_tensors_v80,
    basis_box_width_probe_v80,
    build_peeled_cover_v80,
    build_peeled_dyadic_tree_v80,
    calibrate_dual_threshold_mu_v80,
    calibrate_dual_threshold_v80,
    compute_gpu_correlations_v80,
    compute_head_geometry_drivers_v80,
    compute_peeled_enclosures_v80,
    estimate_head_sensitivities_v80,
    eval_peeled_bridge_attention_v80,
    eval_piecewise_curve_v80,
    fit_rate_distortion_laws_v80,
    fwht_last_dim_v80,
    main,
    power_iteration_pca_basis_v80,
    run_adaptive_compute_observatory_v80,
    run_fakecuda_4dtype_adaptive_audit_v80,
    run_live_hf_adaptive_compute_v80,
    run_self_test_v80,
    run_smoke_v80,
    select_dual_threshold_frontier_v80,
    select_per_head_budget_frontier_v80,
    select_priority_frontier_v80,
    solve_head_layer_allocation_v80,
    sweep_layer_rate_distortion_v80,
    symmetric_jacobi_eigh_v80,
    value_hadamard_probe_tensors_v80,
    value_hadamard_probe_v80,
)
from chord_v80.adaptive_compute.global_allocator import _lower_convex_envelope_slopes
from chord_v80.adaptive_compute.peel_tree import _device_vec_f64, _safe_l2_norm
from chord_v80.adaptive_compute.rate_distortion import (
    _build_sampled_cover_v80,
    _eval_fitted_scores_on_tokens_v80,
    _mid_ranks_1d,
)
from chord_v80.adaptive_compute.strategy_eval import (
    _annotate_stage1d_ratios_v80,
    _compute_needle_mass_ratio_v80,
    _compute_sampled_routing_tv_v80,
    _eval_chunked_layer_strategy_v80,
    _extract_needle_mask_v80,
    _extract_needle_positions_v80,
    _pad_and_stack_hlt_pool,
)
from chord_v80.attention_anatomy.corpus import MiniDenseGqaModelV80
from chord_v80.hub.json_strict import loads_strict_rfc8259


def test_peeled_tree_enclosures_causality_shared_pq_and_extreme_scales() -> None:
    """Verify Lean #49 peelCover/widthMono/outlierPeel + F01 causality + F02 shared P/Q + F03 scales."""
    assert _device_vec_f64([], torch.device("cpu")).numel() == 0
    g = torch.Generator(device="cpu").manual_seed(101)
    k = torch.randn((1, 2, 68, 8), generator=g, dtype=torch.float64) * 0.3
    v = torch.randn((1, 2, 68, 8), generator=g, dtype=torch.float64)
    q = torch.randn((1, 4, 68, 8), generator=g, dtype=torch.float64) * 0.3
    k[:, :, 9, :] = 50.0
    k[:, :, 27, :] = -60.0

    # Fail-closed validation (including F01 local_window < 0)
    with pytest.raises(ValueError, match="4D"):
        build_peeled_dyadic_tree_v80(k[0], v[0])
    with pytest.raises(ValueError, match="page_size"):
        build_peeled_dyadic_tree_v80(k, v, page_size=0)

    z_fixed = torch.zeros((1, 2, 8), dtype=torch.float64)
    tau_fixed = torch.full((2,), 5.0, dtype=torch.float64)
    tr0 = build_peeled_dyadic_tree_v80(k, v, sink_len=4, page_size=16, m_out=0, z_ref=z_fixed)
    tr2 = build_peeled_dyadic_tree_v80(
        k, v, sink_len=4, page_size=16, m_out=2, z_ref=z_fixed, outlier_tau=tau_fixed
    )
    with pytest.raises(ValueError, match="local_window"):
        build_peeled_cover_v80(q_start=0, q_end=16, local_window=-1, tree=tr0, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="local_window"):
        _build_sampled_cover_v80(torch.tensor([10]), local_window=-1, tree=tr0)

    # 1D & scalar outlier_tau broadcast + 2D z_ref broadcast
    tr_tau0 = build_peeled_dyadic_tree_v80(
        k, v, sink_len=4, page_size=16, m_out=2, z_ref=z_fixed[0], outlier_tau=torch.tensor(5.0)
    )
    assert bool(tr_tau0.outlier_valid.any().item())

    # Fixed-center z_ref guarantees unconditional widthMono across every node
    all_nids = torch.arange(tr0.n_nodes, dtype=torch.int64).view(1, 1, 1, -1).expand(1, 4, 1, -1)
    q_sc = q[:, :, -1:, :] / math.sqrt(8.0)
    _, _, w0, _ = compute_peeled_enclosures_v80(q_sc, tr0, all_nids)
    _, _, w2, _ = compute_peeled_enclosures_v80(q_sc, tr2, all_nids)
    assert bool((w2 <= w0 + 1.0e-10).all())
    assert float(w2[:, :, :, 0].max().item()) < 0.2 * float(w0[:, :, :, 0].max().item())

    # Exact dense parity when opening all pages (0 double-counting) + row_law_output_certified flag (F03)
    scale_f = 1.0 / math.sqrt(8.0)
    k_e = k.repeat_interleave(2, dim=1)
    v_e = v.repeat_interleave(2, dim=1)
    q_sl = q[:, :, 52:68, :]
    q_pos = torch.arange(52, 68, dtype=torch.int64)
    k_pos = torch.arange(68, dtype=torch.int64)
    causal = (k_pos[None, :] <= q_pos[:, None]).view(1, 1, 16, 68)
    sc_ref = torch.matmul(q_sl * scale_f, k_e.transpose(-1, -2))
    o_dense = torch.matmul(torch.softmax(torch.where(causal, sc_ref, -float("inf")), dim=-1), v_e)

    for tr, mode in ((tr0, "P0"), (tr0, "P1"), (tr2, "P2")):
        cov = build_peeled_cover_v80(q_start=52, q_end=68, local_window=16, tree=tr, device=torch.device("cpu"))
        fr_all = select_priority_frontier_v80(q_sl * scale_f, k, tr, cov, b_open=8, priority_mode=mode)
        out_all = eval_peeled_bridge_attention_v80(q_sl, k, v, tr, cov, fr_all, use_cross_moment=True)
        assert float((out_all["o_out"] - o_dense).abs().max().item()) < 1.0e-12  # type: ignore[operator]
        assert out_all["row_law_output_certified"] is True

    cov_s = build_peeled_cover_v80(q_start=52, q_end=68, local_window=16, tree=tr2, device=torch.device("cpu"))
    fr0 = select_priority_frontier_v80(q_sl * scale_f, k, tr2, cov_s, b_open=0, priority_mode="P2")
    out0 = eval_peeled_bridge_attention_v80(q_sl, k, v, tr2, cov_s, fr0, use_cross_moment=False)
    assert out0["row_law_output_certified"] is False and int(fr0.open_pages.size(-1)) == 0
    with pytest.raises(ValueError, match="priority_mode"):
        select_priority_frontier_v80(q_sl * scale_f, k, tr2, cov_s, b_open=1, priority_mode="BAD")

    # F01: Strict causal prefix invariance on future-key mutation at t >= 15 across P0/P1/P2
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, 15:, :] = k_mut[:, :, 15:, :] + 1000.0
    v_mut[:, :, 15:, :] = v_mut[:, :, 15:, :] - 500.0
    for mode, mo in (("P0", 0), ("P1", 0), ("P2", 2)):
        t_a = build_peeled_dyadic_tree_v80(k, v, sink_len=2, page_size=4, m_out=mo)
        t_b = build_peeled_dyadic_tree_v80(k_mut, v_mut, sink_len=2, page_size=4, m_out=mo)
        c_a = build_peeled_cover_v80(q_start=0, q_end=15, local_window=4, tree=t_a, device=torch.device("cpu"))
        c_b = build_peeled_cover_v80(q_start=0, q_end=15, local_window=4, tree=t_b, device=torch.device("cpu"))
        fa = select_priority_frontier_v80(q[:, :, :15, :] * scale_f, k, t_a, c_a, b_open=1, priority_mode=mode)
        fb = select_priority_frontier_v80(q[:, :, :15, :] * scale_f, k_mut, t_b, c_b, b_open=1, priority_mode=mode)
        oa = eval_peeled_bridge_attention_v80(q[:, :, :15, :], k, v, t_a, c_a, fa)["o_out"]
        ob = eval_peeled_bridge_attention_v80(q[:, :, :15, :], k_mut, v_mut, t_b, c_b, fb)["o_out"]
        assert float((oa - ob).abs().max().item()) == 0.0  # type: ignore[operator]

    # F02: Adversarial 3-page shared P & Q mass bound check: Q(g) <= p_g^+ AND P(g) <= p_g^+
    k_adv = torch.zeros((1, 1, 196, 8), dtype=torch.float64)
    k_adv[0, 0, 4, 0] = 4.0
    k_adv[0, 0, 195, 0] = 0.01
    v_adv = torch.randn((1, 1, 196, 8), generator=g, dtype=torch.float64)
    q_adv = torch.zeros((1, 1, 196, 8), dtype=torch.float64)
    q_adv[0, 0, :, 0] = math.sqrt(8.0)
    tr_adv = build_peeled_dyadic_tree_v80(k_adv, v_adv, sink_len=4, page_size=64, m_out=0)
    cov_adv = build_peeled_cover_v80(q_start=195, q_end=196, local_window=0, tree=tr_adv, device=torch.device("cpu"))
    fr_adv = select_priority_frontier_v80(q_adv[:, :, 195:196, :] * scale_f, k_adv, tr_adv, cov_adv, b_open=0)
    x_adv = torch.matmul(q_adv[:, :, 195:196, :] * scale_f, k_adv.transpose(-1, -2))
    causal_adv = torch.ones((1, 1, 1, 196), dtype=torch.bool)
    y_adv = _eval_fitted_scores_on_tokens_v80(x_adv, causal_adv, tr_adv, fr_adv)
    lse_p = float(torch.logsumexp(x_adv, dim=-1).item())
    lse_q = float(torch.logsumexp(y_adv, dim=-1).item())
    assert float(fr_adv.z_low_log.item()) <= min(lse_p, lse_q) + 1.0e-12
    p_adv = torch.softmax(x_adv, dim=-1)
    q_adv_p = torch.softmax(y_adv, dim=-1)
    # Check cell mass cap for every closed cell
    for fi in range(int(fr_adv.closed_nodes.size(-1))):
        if bool(fr_adv.closed_valid[0, 0, 0, fi].item()):
            nid = int(fr_adv.closed_nodes[0, 0, 0, fi].item())
            sp = int(tr_adv.node_start[nid].item())
            ep = sp + (1 << int(tr_adv.node_level[nid].item()))
            t0, t1 = 4 + sp * 64, 4 + ep * 64
            hi_g = float(fr_adv.closed_lo[0, 0, 0, fi].item() + fr_adv.closed_width[0, 0, 0, fi].item())
            cnt_g = float(tr_adv.counts[0, 0, nid].item())
            p_cap = min(1.0, cnt_g * math.exp(hi_g - float(fr_adv.z_low_log.item())))
            assert float(p_adv[0, 0, 0, t0:t1].sum().item()) <= p_cap + 1.0e-12
            assert float(q_adv_p[0, 0, 0, t0:t1].sum().item()) <= p_cap + 1.0e-12

    # F01/F02/F03: Token-zero scatter overwrite witness (unused outlier slot must NOT erase token 0!)
    p0_vals: list[float] = []
    for fut_v in (0.0, 100.0):
        k_t0 = torch.tensor(
            [5.0, 0.0, 0.5, 1.0, -1.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, fut_v], dtype=torch.float64
        ).view(1, 1, 12, 1)
        v_t0 = torch.zeros_like(k_t0)
        v_t0[0, 0, 0, 0] = 1.0
        q_t0 = torch.ones_like(k_t0)
        tr_t0 = build_peeled_dyadic_tree_v80(
            k_t0, v_t0, sink_len=0, page_size=4, m_out=2,
            z_ref=torch.zeros((1, 1, 1), dtype=torch.float64), outlier_tau=torch.tensor([2.0], dtype=torch.float64),
        )
        cov_t0 = _build_sampled_cover_v80(torch.tensor([7]), local_window=0, tree=tr_t0)
        fr_t0 = select_priority_frontier_v80(q_t0[:, :, 7:8, :], k_t0, tr_t0, cov_t0, b_open=0, priority_mode="P2")
        x_t0 = torch.matmul(q_t0[:, :, 7:8, :], k_t0.transpose(-1, -2))
        c_t0 = (torch.arange(12)[None, :] <= torch.tensor([[7]])).view(1, 1, 1, 12)
        y_t0 = _eval_fitted_scores_on_tokens_v80(x_t0, c_t0, tr_t0, fr_t0)
        p0_vals.append(float(torch.softmax(torch.where(c_t0, y_t0, -float("inf")), dim=-1)[0, 0, 0, 0].item()))
    assert abs(p0_vals[0] - p0_vals[1]) == 0.0

    # F03: Extreme FP64 keys=[1e8, nextafter(1e8, +inf)] moment rounding & certificate soundness
    k_big = torch.tensor([1.0e8, math.nextafter(1.0e8, math.inf)], dtype=torch.float64).view(1, 1, 2, 1)
    v_big = torch.ones_like(k_big)
    q_big = torch.ones_like(k_big)
    tr_b = build_peeled_dyadic_tree_v80(k_big, v_big, sink_len=0, page_size=2, m_out=0)
    cov_b = build_peeled_cover_v80(q_start=1, q_end=2, local_window=0, tree=tr_b, device=torch.device("cpu"))
    fr_b = select_priority_frontier_v80(q_big[:, :, 1:2, :], k_big, tr_b, cov_b, b_open=0, priority_mode="P1")
    out_b = eval_peeled_bridge_attention_v80(
        q_big[:, :, 1:2, :], k_big, v_big, tr_b, cov_b, fr_b, use_cross_moment=True
    )
    lse_ex = 1.0e8 + math.log(1.0 + math.exp(math.nextafter(1.0e8, math.inf) - 1.0e8))
    assert abs(float(out_b["lse_out"].item()) - lse_ex) <= float(fr_b.certified_w.item()) + 1.0e-12  # type: ignore[union-attr]
    assert abs(float(out_b["o_out"].item()) - 1.0) <= 2.0 * float(fr_b.certified_w.item()) + 1.0e-12  # type: ignore[union-attr]

    # F03: Extreme-scale _safe_l2_norm (1e-200 and 1e200) + NaN causal leak + 1e±200 cross-moment + FP32 1-ULP
    k_nan = torch.tensor([0.0, 1.0e200, -1.0e200, 1.0e200], dtype=torch.float64).view(1, 1, 4, 1)
    v_nan = torch.tensor([1.0, 1.0e200, -1.0e200, 1.0e200], dtype=torch.float64).view(1, 1, 4, 1)
    q_nan = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    tr_nan = build_peeled_dyadic_tree_v80(k_nan, v_nan, sink_len=0, page_size=4, m_out=0)
    cov_nan = build_peeled_cover_v80(q_start=0, q_end=1, local_window=0, tree=tr_nan, device=torch.device("cpu"))
    fr_nan = select_priority_frontier_v80(q_nan, k_nan, tr_nan, cov_nan, b_open=0)
    out_nan = eval_peeled_bridge_attention_v80(q_nan, k_nan, v_nan, tr_nan, cov_nan, fr_nan)
    assert float(out_nan["o_out"].item()) == 1.0  # type: ignore[union-attr]
    for kv_sc, q_sc_v in ((1.0e-200, 1.0e198), (1.0e200, 1.0e-202)):
        k_ex = torch.tensor([kv_sc, -kv_sc], dtype=torch.float64).view(1, 1, 2, 1)
        q_ex = torch.full((1, 1, 1, 1), q_sc_v, dtype=torch.float64)
        tr_ex = build_peeled_dyadic_tree_v80(k_ex, k_ex, sink_len=0, page_size=2, m_out=0)
        cov_ex = build_peeled_cover_v80(q_start=1, q_end=2, local_window=0, tree=tr_ex, device=torch.device("cpu"))
        fr_ex = select_priority_frontier_v80(q_ex, k_ex, tr_ex, cov_ex, b_open=0)
        out_ex = eval_peeled_bridge_attention_v80(q_ex, k_ex, k_ex, tr_ex, cov_ex, fr_ex)
        o_dn = math.tanh(kv_sc * q_sc_v) * kv_sc
        assert abs(float(out_ex["o_out"].item()) - o_dn) <= abs(o_dn) * 1.0e-3  # type: ignore[union-attr]

    # Direct unchunked eval_peeled_bridge_attention_v80 (q_len >= t_len) chunks Q automatically!
    tr_u17 = build_peeled_dyadic_tree_v80(k[:, :1, :17, :], v[:, :1, :17, :], sink_len=0, page_size=16, m_out=0)
    cov_u17 = build_peeled_cover_v80(q_start=0, q_end=17, local_window=1, tree=tr_u17, device=torch.device("cpu"))
    fr_u17 = select_priority_frontier_v80(q[:, :1, :17, :] * scale_f, k[:, :1, :17, :], tr_u17, cov_u17, b_open=1)
    out_u17 = eval_peeled_bridge_attention_v80(
        q[:, :1, :17, :], k[:, :1, :17, :], v[:, :1, :17, :], tr_u17, cov_u17, fr_u17
    )
    assert out_u17["o_out"].shape == (1, 1, 17, 8)  # type: ignore[union-attr]

    x_tiny = torch.tensor([[3.0e-200, 4.0e-200]], dtype=torch.float64)
    x_huge = torch.tensor([[3.0e200, 4.0e200]], dtype=torch.float64)
    assert abs(float(_safe_l2_norm(x_tiny).item()) - 5.0e-200) < 1.0e-212
    assert abs(float(_safe_l2_norm(x_huge).item()) - 5.0e200) < 1.0e188
    sw_f32 = sweep_layer_rate_distortion_v80(
        q.float(), k.float(), v.float(), budgets=(0, 1), priority_mode="P1", sink_len=4, page_size=16,
        local_window=16, sample_q=8,
    )
    assert bool((sw_f32["kl_head"] <= 2.0 * sw_f32["certified_w"] + 1.0e-9).all())

    # Edge cases: empty remote, empty cover, single-level tree, sink_len==0
    tr_empty = build_peeled_dyadic_tree_v80(k[:, :1, :8, :], v[:, :1, :8, :], sink_len=4, page_size=16, m_out=2)
    cov_empty = build_peeled_cover_v80(q_start=0, q_end=0, local_window=4, tree=tr_empty, device=torch.device("cpu"))
    assert cov_empty.init_nodes.shape == (0, 1)
    assert _eval_fitted_scores_on_tokens_v80(
        torch.zeros((1, 1, 1, 8), dtype=torch.float64), torch.ones((1, 1, 1, 8), dtype=torch.bool), tr_empty,
        select_priority_frontier_v80(
            q[:, :1, :1, :] * scale_f, k[:, :1, :8, :], tr_empty,
            build_peeled_cover_v80(q_start=0, q_end=1, local_window=0, tree=tr_empty, device=torch.device("cpu")),
            b_open=0,
        ),
    ).shape == (1, 1, 1, 8)
    tr_l1 = build_peeled_dyadic_tree_v80(k[:, :1, :16, :], v[:, :1, :16, :], sink_len=0, page_size=16, m_out=1)
    cov_l1 = build_peeled_cover_v80(q_start=15, q_end=16, local_window=0, tree=tr_l1, device=torch.device("cpu"))
    fr_l1 = select_priority_frontier_v80(q[:, :1, 15:16, :] * scale_f, k[:, :1, :16, :], tr_l1, cov_l1, b_open=1)
    out_l1 = eval_peeled_bridge_attention_v80(
        q[:, :1, 15:16, :], k[:, :1, :16, :], v[:, :1, :16, :], tr_l1, cov_l1, fr_l1
    )
    assert bool(torch.isfinite(out_l1["o_out"]).all())  # type: ignore[arg-type]


def test_f05_basis_probes_fwht_fp16_jacobi_d64_and_causal_basis_probe() -> None:
    """Verify F05 fixes: FP16 FWHT no-overflow, D=64 Jacobi convergence, causal held-out PCA basis probe."""
    x1 = torch.tensor([[3.5]], dtype=torch.float64)
    assert torch.equal(fwht_last_dim_v80(x1), x1)
    x8 = torch.randn((4, 8), dtype=torch.float64)
    assert float((fwht_last_dim_v80(fwht_last_dim_v80(x8)) - x8).abs().max().item()) < 1.0e-13
    # F05: FP16 large input (1000.0 at D=128) must NOT overflow intermediates!
    x16 = torch.full((2, 128), 1000.0, dtype=torch.float16)
    y16 = fwht_last_dim_v80(x16)
    assert bool(torch.isfinite(y16).all().item())
    assert float((fwht_last_dim_v80(y16) - x16).abs().max().item()) < 1.0
    with pytest.raises(ValueError, match="power-of-2"):
        fwht_last_dim_v80(torch.randn((2, 6)))

    # Symmetric Jacobi: d=1, odd d=5, d=64 (random, repeated, cond=1e14) + scale-invariance
    ev1, u1 = symmetric_jacobi_eigh_v80(torch.tensor([[[4.2]]], dtype=torch.float64))
    assert float((ev1 - 4.2).abs().max().item()) < 1e-14 and float((u1 - 1.0).abs().max().item()) < 1e-14
    g = torch.Generator().manual_seed(205)
    for d_sz in (5, 64):
        m_r = torch.randn((1, d_sz, d_sz), generator=g, dtype=torch.float64)
        sym = 0.5 * (m_r + m_r.transpose(-1, -2))
        evals, evecs = symmetric_jacobi_eigh_v80(sym)
        recon = torch.matmul(evecs * evals.unsqueeze(-2), evecs.transpose(-1, -2))
        orth = torch.matmul(evecs.transpose(-1, -2), evecs) - torch.eye(d_sz, dtype=torch.float64)
        assert float((recon - sym).abs().max().item()) < 1.0e-10
        assert float(orth.abs().max().item()) < 1.0e-10
    # Repeated + cond=1e14 at D=64 using default sweeps
    u_r, _ = torch.linalg.qr(torch.randn((64, 64), generator=g, dtype=torch.float64))
    for lam_v in (
        torch.tensor([10.0] * 16 + [1.0] * 16 + [0.1] * 16 + [0.0] * 16, dtype=torch.float64),
        torch.logspace(0, -14, 64, dtype=torch.float64),
    ):
        mat = u_r @ torch.diag(lam_v) @ u_r.T
        ev, vv = symmetric_jacobi_eigh_v80(mat)
        rel = float(((vv @ torch.diag(ev) @ vv.T) - mat).abs().max().item()) / float(mat.abs().max().item())
        assert rel < 1.0e-10
    with pytest.raises(ValueError, match="square"):
        symmetric_jacobi_eigh_v80(torch.zeros((2, 3)))
    with pytest.raises(ValueError, match="4D"):
        power_iteration_pca_basis_v80(torch.zeros((2, 3, 4)))

    # Value-Hadamard & causal held-out PCA basis probe (mutating future keys beyond q_max -> 0 diff!)
    q = torch.randn((1, 2, 52, 16), generator=g, dtype=torch.float64)
    k = torch.randn((1, 2, 52, 16), generator=g, dtype=torch.float64)
    v = torch.zeros((1, 2, 52, 16), dtype=torch.float64)
    v[:, :, :, 0] = 5000.0
    vh_no_wo = value_hadamard_probe_v80(q, k, v, w_o=None, sink_len=4, page_size=16)
    wo_r = torch.randn((32, 32), generator=g, dtype=torch.float64)
    vh_wo = value_hadamard_probe_v80(q, k, v, w_o=wo_r, sink_len=4, page_size=16)
    assert vh_no_wo["readout_invariance_err"] < 1.0e-10 and vh_wo["fused_wo_invariance_err"] < 1.0e-9
    assert float(vh_no_wo["c_compression_ratio"]) > 2.0 and bool(vh_no_wo["rot_c_fits_fp16"])
    assert value_hadamard_probe_v80(q, k, torch.zeros_like(v), sink_len=4, page_size=16)["c_compression_ratio"] == 1.0
    vh_gqa = value_hadamard_probe_tensors_v80(
        q, k[:, :1, :, :], v[:, :1, :, :], sink_len=4, page_size=16, sample_q=1
    )
    assert vh_gqa["readout_invariance_err"].item() < 1.0e-10
    assert FP16_MAX_V80 == 65504.0

    # Strictly causal basis probe with BOTH default PCA (None) and held-out PCA: mutate REAL future tokens [20:]!
    assert basis_box_width_probe_v80(q[:, :, :8, :], k[:, :, :8, :], sink_len=4, page_size=16)["orig_box_mean"] == 0.0
    with pytest.raises(ValueError, match="basis probe"):
        basis_box_width_probe_tensors_v80(q, k, local_window=-1)
    q_iso = q.clone()
    q_iso[:, :, 20:, :] = 0.0  # isolate earliest sampled query at pos 19!
    k_fut = k.clone()
    k_fut[:, :, 20:, :] = k_fut[:, :, 20:, :] + 999.0  # mutate real future keys after pos 19!
    _, u_cal = power_iteration_pca_basis_v80(k[:, :, :20, :], sink_len=4)
    z_cal = k[:, :, :4, :].mean(dim=2)[0]
    for pca_arg, z_arg in ((None, None), (u_cal, z_cal)):
        bp1 = basis_box_width_probe_tensors_v80(
            q_iso, k, sink_len=4, page_size=16, local_window=0, sample_q=2, pca_basis=pca_arg, z_ref=z_arg,
        )
        bp2 = basis_box_width_probe_tensors_v80(
            q_iso, k_fut, sink_len=4, page_size=16, local_window=0, sample_q=2, pca_basis=pca_arg, z_ref=z_arg,
        )
        assert float((bp1["pca_box_mean"] - bp2["pca_box_mean"]).abs().max().item()) == 0.0
        assert float(bp1["ball_invariance_err"].item()) < 1.0e-10
    # GQA g_rep > 1 and sink_len == 0 and sample_q == 1
    bp_gqa = basis_box_width_probe_v80(q, k[:, :1, :, :], sink_len=0, page_size=16, sample_q=1)
    assert bp_gqa["ball_invariance_err"] < 1.0e-10 and len(bp_gqa["per_head_pca_over_orig_box"]) == 2


def test_f06_rate_distortion_geometry_fits_and_scale_invariant_correlations() -> None:
    """Verify F06 fixes: scale-invariant spectra, 1D/2-pt d_eff, masked beta, post-clamp OLS, Pearson scales."""
    g = torch.Generator().manual_seed(404)
    k = torch.randn((1, 2, 84, 8), generator=g, dtype=torch.float64) * 0.5
    v = torch.randn((1, 2, 84, 8), generator=g, dtype=torch.float64)
    q = torch.randn((1, 4, 84, 8), generator=g, dtype=torch.float64) * 0.5
    drv = compute_head_geometry_drivers_v80(k, sink_len=4, page_size=16)
    assert set(drv.keys()) == {"r_eff", "kv_r90", "beta_holder", "d_eff_doubling", "m_outlier"}
    assert bool((drv["r_eff"] >= 1.0).all())

    # F06-1: Zero keys -> r_eff = 0, kv_r90 = 0, beta = 0, d_eff = 0
    drv_zero = compute_head_geometry_drivers_v80(
        torch.zeros((1, 1, 68, 8), dtype=torch.float64), sink_len=4, page_size=16
    )
    assert float(drv_zero["r_eff"].item()) == 0.0 and float(drv_zero["kv_r90"].item()) == 0.0
    assert float(drv_zero["beta_holder"].item()) == 0.0 and float(drv_zero["d_eff_doubling"].item()) == 0.0

    # F06-2: 1e-200, 1e-12, & 1e200 rank-1 linear trajectory -> r_eff == 1, kv_r90 == 1
    for sc_r1 in (1.0e-200, 1.0e-12, 1.0e200):
        k_lin = torch.zeros((1, 1, 132, 8), dtype=torch.float64)
        k_lin[0, 0, :, 0] = torch.arange(132, dtype=torch.float64) * sc_r1
        drv_lin = compute_head_geometry_drivers_v80(k_lin, sink_len=4, page_size=16)
        assert abs(float(drv_lin["r_eff"].item()) - 1.0) < 1.0e-6
        assert float(drv_lin["kv_r90"].item()) == 1.0
        if sc_r1 == 1.0e-12:
            assert abs(float(drv_lin["beta_holder"].item()) - 1.0) < 1.0e-5
            assert 0.85 <= float(drv_lin["d_eff_doubling"].item()) <= 1.15

    # F06-3: Alternating 2-point support (-1)^t -> d_eff == 0.0, beta == 0.0 (zero-drift even deltas masked!)
    k_alt = torch.zeros((1, 1, 132, 8), dtype=torch.float64)
    k_alt[0, 0, :, 0] = torch.where((torch.arange(132) % 2) == 0, 1.0, -1.0)
    drv_alt = compute_head_geometry_drivers_v80(k_alt, sink_len=4, page_size=16)
    assert float(drv_alt["d_eff_doubling"].item()) == 0.0
    assert abs(float(drv_alt["beta_holder"].item())) < 1.0e-6

    # Tiny K & invalid dim
    drv_tiny = compute_head_geometry_drivers_v80(k[:, :, :2, :], sink_len=4, page_size=16)
    assert float(drv_tiny["beta_holder"].abs().max().item()) == 0.0 and float(drv_tiny["m_outlier"].max().item()) == 0.0
    with pytest.raises(ValueError, match="4D"):
        compute_head_geometry_drivers_v80(k[0])

    # Sweep with needle_mask [B, T], needle_positions, local_window<0, empty budgets
    nm = torch.zeros((1, 84), dtype=torch.bool)
    nm[0, 6:8] = True
    sw = sweep_layer_rate_distortion_v80(
        q, k, v, budgets=(1, 2, 4), priority_mode="P2", m_out=2, sink_len=4, page_size=16,
        local_window=16, sample_q=16, needle_mask=nm,
    )
    assert sw["certified_w"].shape == (4, 3) and bool((sw["kl_head"] <= 2.0 * sw["certified_w"] + 1.0e-9).all())
    with pytest.raises(ValueError, match="needle_mask"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=(1,), needle_mask=torch.zeros((2, 84), dtype=torch.bool))
    with pytest.raises(ValueError, match="local_window"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=(1,), local_window=-1)
    with pytest.raises(ValueError, match="non-empty"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=())
    # F10: Direct tensor needle_positions rejects non-int dtype and out-of-bounds indices
    with pytest.raises(ValueError, match="integer dtype"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=(1,), needle_positions=torch.tensor([2.5]))
    with pytest.raises(ValueError, match="out-of-bounds"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=(1,), needle_positions=torch.tensor([-1, 5]))
    with pytest.raises(ValueError, match="out-of-bounds"):
        sweep_layer_rate_distortion_v80(q, k, v, budgets=(1,), needle_positions=torch.tensor([999]))

    # F06-4: Zero curve -> c=0, alpha=0, r2=0; Increasing curve y=B -> alpha=0, r2=0.0; Two-phase beats single
    b_g = (1, 2, 4, 8, 16, 32, 64)
    bt = torch.tensor(b_g, dtype=torch.float64)
    y_pow = 3.0 * bt.pow(-0.75)
    y_2p = torch.where(bt <= 4.0, torch.full_like(bt, 10.0), 5.0 * (bt - 4.0).clamp_min(1.0).pow(-1.2))
    y_zero = torch.zeros_like(bt)
    y_inc = bt.clone()
    laws = fit_rate_distortion_laws_v80(b_g, torch.stack((y_pow, y_2p, y_zero, y_inc), dim=0))
    assert abs(float(laws["single_alpha"][0].item()) - 0.75) < 1.0e-5
    assert float(laws["two_phase_m"][1].item()) >= 2.0
    assert float(laws["single_c"][2].item()) == 0.0 and float(laws["single_r2"][2].item()) == 0.0
    assert float(laws["single_alpha"][3].item()) == 0.0 and float(laws["single_r2"][3].item()) == 0.0
    with pytest.raises(ValueError, match="budgets"):
        fit_rate_distortion_laws_v80((1,), y_pow[:1])

    # F06-5: Scale-invariant Pearson on 1e-13 and 1e100 + constant + empty
    x_c = torch.tensor([1.0, 2.0, 2.0, 4.0, 5.0], dtype=torch.float64)
    y_c = torch.tensor([10.0, 20.0, 20.0, 40.0, 100.0], dtype=torch.float64)
    assert float(compute_gpu_correlations_v80(x_c * 1.0e-13, x_c * 2.0e-13)["pearson"].item()) > 0.999999
    assert float(compute_gpu_correlations_v80(x_c * 1.0e100, x_c * 3.0e100)["pearson"].item()) > 0.999999
    assert float(compute_gpu_correlations_v80(torch.ones(5), x_c)["pearson"].item()) == 0.0
    assert float(compute_gpu_correlations_v80(x_c, y_c)["spearman"].item()) > 0.999
    assert float(compute_gpu_correlations_v80(x_c[:1], y_c[:1])["pearson"].item()) == 0.0
    assert _mid_ranks_1d(torch.empty((0,), dtype=torch.float64)).numel() == 0
    with pytest.raises(ValueError, match="Mismatched"):
        compute_gpu_correlations_v80(x_c, y_c[:3])


def test_f07_f08_f09_exact_dp_pav_hlt_ties_and_head_independence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F07 exact DP & PAV & kkt_mu, F08 exact HLT order-stat/ties/b_cap=0, F09 HL head independence."""
    # F07-1: Exact lower convex envelope on [3, 3, 3, 0] -> slopes [1, 1, 1]
    sl_pav = _lower_convex_envelope_slopes(
        torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64),
        torch.tensor([[3.0, 3.0, 3.0, 0.0]], dtype=torch.float64),
    )
    assert float((sl_pav - 1.0).abs().max().item()) < 1.0e-13

    # F07-2: Exhaustive brute-force optimality check over 24 random convex & non-convex 3-head curves!
    b_small = (0, 1, 2, 3, 4)
    g = torch.Generator().manual_seed(707)
    for trial in range(24):
        raw = torch.rand((1, 3, 5), generator=g, dtype=torch.float64) * 5.0
        # Half monotone non-convex, half strictly convex
        if trial % 2 == 0:
            w_t = torch.flip(torch.cumsum(raw, dim=-1), dims=(-1,))
        else:
            slopes = torch.sort(raw[:, :, :4], dim=-1, descending=True).values
            w_tail = torch.flip(torch.cumsum(torch.flip(slopes, (-1,)), dim=-1), (-1,))
            w_t = torch.cat((w_tail, torch.zeros((1, 3, 1), dtype=torch.float64)), dim=-1)
        lam_t = torch.rand((1, 3), generator=g, dtype=torch.float64) + 0.1
        tgt = float((trial % 4) + 1)
        cap = int(round(tgt * 3))
        plan_t = solve_head_layer_allocation_v80(w_t, lam_t, b_small, target_avg_b=tgt)
        best_bf = float("inf")
        for b0, b1, b2 in itertools.product(range(5), repeat=3):
            if b0 + b1 + b2 <= cap:
                val = (
                    float(lam_t[0, 0].item()) * float(w_t[0, 0, b0].item())
                    + float(lam_t[0, 1].item()) * float(w_t[0, 1, b1].item())
                    + float(lam_t[0, 2].item()) * float(w_t[0, 2, b2].item())
                )
                best_bf = min(best_bf, val)
        assert float(plan_t.expected_weighted_w.item()) <= best_bf + 1.0e-12

    # F07-3: True continuous kkt_mu = 1/9 on W(B)=1/B AND dynamic bracket at W(B)=1e20/B + endpoint cancellation
    b_g = (1, 2, 4, 8, 16, 32)
    bt = torch.tensor(b_g, dtype=torch.float64)
    y_ep = eval_piecewise_curve_v80(
        (0, 1, 2, 3),
        torch.tensor([[1.0, 1.0, 1.0e18, 10.0]], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
    )
    assert float(y_ep.item()) == 10.0
    plan_1b = solve_head_layer_allocation_v80(
        (1.0 / bt).view(1, 1, 6), torch.ones((1, 1), dtype=torch.float64), b_g, target_avg_b=3.0
    )
    assert abs(float(plan_1b.kkt_mu.item()) - (1.0 / 9.0)) < 1.0e-6
    plan_e20 = solve_head_layer_allocation_v80(
        (1.0e20 / bt).view(1, 1, 6), torch.ones((1, 1), dtype=torch.float64), b_g, target_avg_b=3.0
    )
    assert abs(float(plan_e20.continuous_b_lh.item()) - 3.0) < 1.0e-5
    assert abs(float(plan_e20.kkt_mu.item()) - (1.0e20 / 9.0)) / (1.0e20 / 9.0) < 1.0e-5

    w_rows = (10.0 * bt.pow(-0.8), 0.1 * bt.pow(-0.8), 5.0 * bt.pow(-0.6), 0.2 * bt.pow(-0.5))
    w_curves = torch.stack(w_rows, dim=0).view(2, 2, 6)
    lambdas = torch.tensor([[2.0, 0.2], [1.5, 0.1]], dtype=torch.float64)
    ev0 = eval_piecewise_curve_v80(b_g, w_curves[0], torch.tensor([1.0, 3.0], dtype=torch.float64))
    assert abs(float(ev0[0].item()) - 10.0) < 1e-12
    import chord_v80.adaptive_compute.global_allocator as ga_mod

    with monkeypatch.context() as mp:
        mp.setattr(ga_mod, "_EXACT_DP_WORK_LIMIT", 0)  # exercise large-scale greedy fallback + uniform safety guard
        plan_gr = solve_head_layer_allocation_v80(w_curves, lambdas, b_g, target_avg_b=8.0, min_b=1, max_b=32)
        assert not plan_gr.exact_dp_used and int(plan_gr.total_budget.item()) == 32
        assert float(plan_gr.gain_ratio.item()) > 1.2
        # Non-convex fallback with non-divisible cap (r_u > 0): never underperforms integer uniform!
        w_nc = torch.tensor(
            [[[100.0, 1.0, 0.5, 0.0], [10.0, 10.0, 10.0, 0.0], [10.0, 10.0, 10.0, 0.0]]], dtype=torch.float64
        )
        p_nc = solve_head_layer_allocation_v80(
            w_nc, torch.ones((1, 3), dtype=torch.float64), (0, 1, 2, 3), target_avg_b=1.67
        )
        assert float(p_nc.expected_weighted_w.item()) <= float(p_nc.uniform_weighted_w.item()) + 1.0e-9
    # rem_cap == 0 edge case in DP
    plan_zero = solve_head_layer_allocation_v80(w_curves, lambdas, b_g, target_avg_b=1.0, min_b=1, max_b=32)
    assert int(plan_zero.total_budget.item()) == 4

    with pytest.raises(ValueError, match="3D"):
        solve_head_layer_allocation_v80(w_curves[0], lambdas, b_g, target_avg_b=4.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        solve_head_layer_allocation_v80(w_curves, lambdas, (4, 2, 1, 8, 16, 32), target_avg_b=4.0)
    with pytest.raises(ValueError, match="lambdas shape"):
        solve_head_layer_allocation_v80(w_curves, lambdas[:1], b_g, target_avg_b=4.0)
    with pytest.raises(ValueError, match="budget bounds"):
        solve_head_layer_allocation_v80(w_curves, lambdas, b_g, target_avg_b=4.0, min_b=16, max_b=4)

    # F08: Exact order-stat HLT calibration on distinct AND all-ones tied scores + max_per_row + b_cap=0
    sc_dist = torch.tensor([[5.0, 3.0, 1.0, 0.1], [4.0, 2.0, 0.5, 0.0]], dtype=torch.float64)
    mu_d, tf_d = calibrate_dual_threshold_v80(sc_dist, target_avg_b=1.5, valid_mask=(sc_dist >= 0.0), max_per_row=2)
    assert int((sc_dist > mu_d).sum().item()) == 3 and float(tf_d.item()) == 0.0
    assert float(calibrate_dual_threshold_mu_v80(sc_dist, target_avg_b=1.5).item()) == float(mu_d.item())
    mu_ones, tf_ones = calibrate_dual_threshold_v80(torch.ones((10, 8), dtype=torch.float64), target_avg_b=2.0)
    assert abs(float(mu_ones.item()) - 1.0) < 1e-12 and abs(float(tf_ones.item()) - 0.25) < 1e-12
    mu_cap0, tf_cap0 = calibrate_dual_threshold_v80(sc_dist, target_avg_b=1.5, max_per_row=0)
    assert float(mu_cap0.item()) > 5.0 and float(tf_cap0.item()) == 0.0
    mu_k0, _ = calibrate_dual_threshold_v80(sc_dist, target_avg_b=0.0)
    assert float(mu_k0.item()) > 5.0

    # F09: Zero cross-head interference in select_per_head_budget_frontier_v80 + b_cap==0 in HLT!
    k = torch.randn((1, 1, 68, 8), generator=g, dtype=torch.float64)
    v = torch.randn((1, 1, 68, 8), generator=g, dtype=torch.float64)
    q = torch.randn((1, 2, 16, 8), generator=g, dtype=torch.float64) / math.sqrt(8.0)
    tr = build_peeled_dyadic_tree_v80(k, v, sink_len=4, page_size=16, m_out=2)
    cov = build_peeled_cover_v80(q_start=52, q_end=68, local_window=16, tree=tr, device=torch.device("cpu"))

    fr_a, r_a = select_per_head_budget_frontier_v80(q, k, tr, cov, b_open_per_head=torch.tensor([0, 0]), b_cap=4)
    fr_b, r_b = select_per_head_budget_frontier_v80(q, k, tr, cov, b_open_per_head=torch.tensor([0, 3]), b_cap=4)
    assert float((fr_a.certified_w[:, 0] - fr_b.certified_w[:, 0]).abs().max().item()) == 0.0
    assert float(r_b[:, 0].sum().item()) == 0.0 and float(r_b[:, 1].sum().item()) > 0.0
    assert float(r_a.sum().item()) == 0.0
    # Also verify P0 branch, b_cap=0, single-level tree, and invalid args
    fr_p0, _ = select_per_head_budget_frontier_v80(
        q, k, tr, cov, b_open_per_head=torch.tensor([1, 2]), b_cap=2, priority_mode="P0"
    )
    assert fr_p0.open_pages.shape[-1] == 2
    _, r_hl0 = select_per_head_budget_frontier_v80(q, k, tr, cov, b_open_per_head=torch.tensor([0, 0]), b_cap=0)
    assert float(r_hl0.sum().item()) == 0.0
    with pytest.raises(ValueError, match="priority_mode"):
        select_per_head_budget_frontier_v80(
            q, k, tr, cov, b_open_per_head=torch.tensor([1, 1]), b_cap=2, priority_mode="BAD"
        )
    with pytest.raises(ValueError, match="b_open_per_head"):
        select_per_head_budget_frontier_v80(q, k, tr, cov, b_open_per_head=torch.tensor([1]), b_cap=2)

    # HLT b_cap=0 MUST open 0 pages (F08!) + normal HLT + single-level tree
    fr_hlt0, r_hlt0, lsc0 = select_dual_threshold_frontier_v80(
        q, k, tr, cov, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=0
    )
    assert int(fr_hlt0.open_pages.size(-1)) == 0 and float(r_hlt0.sum().item()) == 0.0 and lsc0.size(-1) == 0
    fr_hlt, r_hlt, lsc = select_dual_threshold_frontier_v80(
        q, k, tr, cov, lambda_h=torch.tensor([2.0, 0.5], dtype=torch.float64),
        mu_threshold=torch.tensor(0.0, dtype=torch.float64), b_cap=8, tie_keep_frac=torch.tensor(0.5),
    )
    assert fr_hlt.open_pages.shape[-1] == 8 and lsc.shape[:3] == (1, 2, 16) and float(r_hlt.sum().item()) > 0.0
    with pytest.raises(ValueError, match="priority_mode"):
        select_dual_threshold_frontier_v80(
            q, k, tr, cov, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=2, priority_mode="BAD"
        )
    tr1 = build_peeled_dyadic_tree_v80(k[:, :, :20, :], v[:, :, :20, :], sink_len=4, page_size=16, m_out=0)
    cov1 = build_peeled_cover_v80(q_start=19, q_end=20, local_window=0, tree=tr1, device=torch.device("cpu"))
    fr_hl1, _ = select_per_head_budget_frontier_v80(
        q[:, :, :1, :], k[:, :, :20, :], tr1, cov1, b_open_per_head=torch.tensor([1, 1]), b_cap=2
    )
    fr_hlt1, _, _ = select_dual_threshold_frontier_v80(
        q[:, :, :1, :], k[:, :, :20, :], tr1, cov1, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=1
    )
    assert fr_hl1.open_pages.shape == (1, 2, 1, 2) and fr_hlt1.open_pages.shape == (1, 2, 1, 1)

    # F08: Exact rank-based tie openings [4, 3, 2] on 2-head 4-page all-ones frontier + 0.0 sampled/full diff!
    k_t8 = torch.zeros((1, 1, 16, 4), dtype=torch.float64)
    k_t8[0, 0, 0::4, 0] = 1.0
    v_t8 = torch.ones_like(k_t8)
    q_t8 = torch.ones((1, 2, 1, 4), dtype=torch.float64)
    tr8 = build_peeled_dyadic_tree_v80(k_t8, v_t8, sink_len=0, page_size=4, m_out=0)
    cov8 = build_peeled_cover_v80(q_start=15, q_end=16, local_window=0, tree=tr8, device=torch.device("cpu"))
    cov8_s = _build_sampled_cover_v80(torch.tensor([15]), local_window=0, tree=tr8)
    _, _, wsc8 = select_dual_threshold_frontier_v80(
        q_t8, k_t8, tr8, cov8, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=4
    )
    mu_eq = wsc8.amax()
    for frac, exp_n in ((0.5, 4), (0.375, 3), (0.25, 2)):
        fr_f, r_f, _ = select_dual_threshold_frontier_v80(
            q_t8, k_t8, tr8, cov8, lambda_h=torch.ones(2), mu_threshold=mu_eq, b_cap=4, tie_keep_frac=frac
        )
        fr_s, r_s, _ = select_dual_threshold_frontier_v80(
            q_t8, k_t8, tr8, cov8_s, lambda_h=torch.ones(2), mu_threshold=mu_eq, b_cap=4,
            tie_keep_frac=frac, q_positions=torch.tensor([15]),
        )
        assert int(r_f.sum().item()) == exp_n and int(r_s.sum().item()) == exp_n
        assert torch.equal(fr_f.open_pages, fr_s.open_pages) and torch.equal(fr_f.open_valid, fr_s.open_valid)
    # F08: Capped b_cap=2 all-ones tie parity hits exact {1, 2, 3, 4} without overspend!
    for tgt_tot in (1, 2, 3, 4):
        mu_c, tf_c = calibrate_dual_threshold_v80(
            wsc8.reshape(2, -1), target_avg_b=tgt_tot / 2.0, valid_mask=(wsc8.reshape(2, -1) > 0), max_per_row=2
        )
        _, r_c, _ = select_dual_threshold_frontier_v80(
            q_t8, k_t8, tr8, cov8, lambda_h=torch.ones(2), mu_threshold=mu_c, b_cap=2, tie_keep_frac=tf_c
        )
        assert int(r_c.sum().item()) == tgt_tot


def test_f10_f11_f12_observatory_self_test_smoke_cli_and_live_hf_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise F10 metadata/dense-ref, F11 fail-closed cal/self-test, F12 teardown watchdog, smoke & CLI."""
    cpu = torch.device("cpu")
    # F10: Real corpus.py schema + per-example 2D tensor/list + sequence of dicts + require_present fail-closed
    # F10: Strict fail-closed metadata checks (bool, float, str, OOB, reversed, missing hop-1/hop-2, batch mismatch)
    m_real = _extract_needle_mask_v80(
        {"needle_span": [4, 7], "needle_start_pos": 4, "needle_pos": 6, "hop2_start_pos": 12, "hop2_pos": 14},
        2, 32, cpu, require_present=True,
    )
    assert m_real is not None and bool(m_real[:, 4:7].all()) and bool(m_real[:, 12:15].all())
    m_2d = _extract_needle_mask_v80({"needle_positions": [[2, 3], [10, 11]]}, 2, 32, cpu, require_present=True)
    assert m_2d is not None and bool(m_2d[0, 2]) and not bool(m_2d[0, 10]) and bool(m_2d[1, 10])
    m_2dt = _extract_needle_mask_v80({"needle_positions": torch.tensor([[2, 3], [10, 11]])}, 2, 32, cpu)
    assert m_2dt is not None and bool(torch.equal(m_2d, m_2dt))
    m_seq = _extract_needle_mask_v80([{"needle_start_pos": 5}, {"hop2_start_pos": 9}], 2, 32, cpu)
    assert m_seq is not None and bool(m_seq[0, 5]) and bool(m_seq[1, 9])
    m_1dt = _extract_needle_mask_v80({"needle_positions": torch.tensor([3, 7])}, 1, 32, cpu)
    assert m_1dt is not None and bool(m_1dt[0, 3])
    assert _extract_needle_positions_v80(None, 32) is None
    assert _extract_needle_positions_v80({"target_positions": [3, 4, 9]}, 32) is not None
    assert _extract_needle_positions_v80({"needle_positions": []}, 32) is None
    for bad_meta, bs_m in (
        (None, 1),
        ({"probe_mode": "competition"}, 1),
        ([{"needle_pos": 2}, {}], 2),
        ([{"needle_pos": 2}], 2),
        ({"needle_pos": True}, 1),
        ({"needle_positions": [3, 99]}, 1),
        ({"needle_positions": [3.8]}, 1),
        ({"needle_positions": ["3"]}, 1),
        ({"needle_positions": "3"}, 1),
        ({"needle_positions": torch.tensor([2.5])}, 1),
        ({"needle_positions": torch.tensor([[2]])}, 2),
        ({"needle_positions": [[2]]}, 2),
        ({"needle_positions": [[2], 3]}, 2),
        ({"needle_span": [-10, 3]}, 1),
        ({"needle_span": [5]}, 1),
        ({"needle_start_pos": 8, "needle_pos": 5}, 1),
        ({"probe_mode": "two_hop_associative", "needle_pos": 2}, 1),
        ({"probe_mode": "two_hop_associative", "hop2_pos": 5}, 1),
        ({"probe_mode": "two_hop_associative", "needle_pos": 2, "hop2_start_pos": 5}, 1),
        ({"probe_mode": "two_hop_associative", "needle_pos": 2, "hop2_start_pos": 14, "hop2_pos": 99}, 1),
    ):
        with pytest.raises(ValueError):
            _extract_needle_mask_v80(bad_meta, bs_m, 16, cpu, require_present=True)

    # F09: Equal-compute parity fails closed on grand-total mismatch & zero-main/nonzero-two-hop mismatch!
    st_mock = {
        "uniform_P2": {
            "total_open_page_splits": 100.0, "two_hop_open_page_splits": 100.0,
            "grand_total_open_page_splits": 200.0, "grand_total_register_reads": 0.0,
        },
        "unified_hub_hlt": {
            "total_open_page_splits": 97.0, "two_hop_open_page_splits": 10.0,
            "grand_total_open_page_splits": 107.0, "grand_total_register_reads": 5.0,
        },
    }
    _annotate_stage1d_ratios_v80(st_mock, has_two_hop=True)
    assert st_mock["uniform_P2"]["equal_compute_matched_within_5pct"] is True
    assert st_mock["unified_hub_hlt"]["equal_compute_matched_within_5pct"] is False
    assert st_mock["unified_hub_hlt"]["grand_total_register_ratio_vs_uniform_p2"] is None

    # _compute_needle_mass_ratio_v80, _compute_sampled_routing_tv_v80, & F13 fail-closed HL/HLT args
    q_m = torch.randn((1, 2, 36, 8), dtype=torch.float64)
    k_m = torch.randn((1, 1, 36, 8), dtype=torch.float64)
    v_m = torch.randn((1, 1, 36, 8), dtype=torch.float64)
    nr = _compute_needle_mass_ratio_v80(
        q_m, k_m, v_m, torch.tensor([5, 6]), strategy="uniform_P1", b_bar=1, m_out_p2=0,
        sink_len=4, local_window=8, page_size=8,
    )
    tv1 = _compute_sampled_routing_tv_v80(
        q_m, k_m, q_m, k_m, v_m, strategy="unified_hub_hl", b_bar=1, m_out_p2=2,
        sink_len=4, local_window=8, page_size=8, sample_q=1, b_per_head=torch.tensor([1, 2]), b_cap_hl=2,
    )
    assert math.isfinite(nr) and math.isfinite(tv1)
    for bad_spec in (torch.empty((0,), dtype=torch.int64), torch.tensor([2.5]), torch.tensor([99])):
        with pytest.raises(ValueError):
            _compute_needle_mass_ratio_v80(
                q_m, k_m, v_m, bad_spec, strategy="uniform_P1", b_bar=1, m_out_p2=0,
                sink_len=4, local_window=8, page_size=8,
            )
    for bad_st in ("unified_hub_hl", "unified_hub_hlt"):
        with pytest.raises(ValueError, match="requires both"):
            _compute_sampled_routing_tv_v80(
                q_m, k_m, q_m, k_m, v_m, strategy=bad_st, b_bar=1, m_out_p2=2,
                sink_len=4, local_window=8, page_size=8, sample_q=1,
            )
        with pytest.raises(ValueError, match="requires both"):
            _eval_chunked_layer_strategy_v80(
                q_m, k_m, v_m, strategy=bad_st, b_bar=1, m_out_p2=2, sink_len=4, local_window=8,
                page_size=8, q_chunk=16,
            )
    o_hl, op_hl, _, _ = _eval_chunked_layer_strategy_v80(
        q_m, k_m, v_m, strategy="unified_hub_hl", b_bar=1, m_out_p2=2, sink_len=4, local_window=8,
        page_size=8, q_chunk=16, b_per_head=torch.tensor([1, 2]), b_cap_hl=2,
    )
    o_p20, _, reg_p20, _ = _eval_chunked_layer_strategy_v80(
        q_m, k_m, v_m, strategy="uniform_P2", b_bar=0, m_out_p2=2, sink_len=4, local_window=8,
        page_size=8, q_chunk=16,
    )
    assert o_hl.shape == q_m.shape and float(op_hl.item()) >= 0.0
    assert o_p20.shape == q_m.shape and float(reg_p20.item()) >= 0.0

    # Self-test + extended 4-dtype FakeCUDA audit (single full run covers both run_self_test_v80 & FakeCUDA!)
    st = run_self_test_v80(device="cpu")
    assert st["self_test_passed"] is True and st["fakecuda_audit"]["passed"] is True
    assert all(st["fakecuda_audit"]["positive_controls"].values()) and callable(run_fakecuda_4dtype_adaptive_audit_v80)

    # Smoke end-to-end writing strict RFC-8259 final + partial JSON AND output_path=None branch
    smoke_out = tmp_path / "smoke_out.json"
    sm = run_smoke_v80(output_path=smoke_out, device="cpu")
    assert sm["synthetic_verification_only"] is True
    sm_none = run_smoke_v80(output_path=None, device="cpu")
    assert sm_none["synthetic_verification_only"] is True
    loaded = loads_strict_rfc8259(smoke_out.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == ADAPTIVE_COMPUTE_SCHEMA_V80
    b1_strats = loaded["observatory"]["stage1d_global_allocation"]["B1"]["strategies"]
    assert set(b1_strats.keys()) == set(ALLOC_STRATEGIES_V80)
    assert "effective_remote_tokens_per_row" in b1_strats["uniform_P2"]

    # Error branches: F11 empty cal_batches / eval_batches / local_window<0 / budgets<2 / missing retrieval_meta
    ps_p, pv_p = _pad_and_stack_hlt_pool([torch.ones((2, 2)), torch.ones((2, 4))], cpu)
    assert ps_p.shape == (4, 4) and bool(pv_p[0, 3].item()) is False
    with pytest.raises(ValueError, match="no discoverable"):
        estimate_head_sensitivities_v80(nn.Linear(4, 4), [], {})
    m_mini = MiniDenseGqaModelV80(vocab_size=64, d_model=32, n_layers=2, num_heads=4, num_kv_heads=2)
    b_ev = {"prose": torch.randint(0, 64, (1, 40), dtype=torch.int64)}
    b_cal = {"prose": torch.randint(0, 64, (1, 40), dtype=torch.int64)}
    with pytest.raises(ValueError, match="cal_batches"):
        run_adaptive_compute_observatory_v80(m_mini, b_ev, cal_batches=None, budgets=(1, 2))
    with pytest.raises(ValueError, match="cal_batches"):
        estimate_head_sensitivities_v80(m_mini, [SimpleNamespace(num_q_heads=4)], {})  # type: ignore[list-item]
    with pytest.raises(ValueError, match="eval_batches"):
        run_adaptive_compute_observatory_v80(m_mini, {}, cal_batches=b_cal, budgets=(1, 2))
    with pytest.raises(ValueError, match="local_window"):
        run_adaptive_compute_observatory_v80(m_mini, b_ev, cal_batches=b_cal, budgets=(1, 2), local_window=-1)
    with pytest.raises(ValueError, match=">= 2"):
        run_adaptive_compute_observatory_v80(m_mini, b_ev, cal_batches=b_cal, budgets=(1,))
    with pytest.raises(ValueError, match="Missing"):
        run_adaptive_compute_observatory_v80(
            m_mini, {"multi_decoy_retrieval": b_ev["prose"]}, cal_batches=b_cal, budgets=(1, 2)
        )
    bad_mon = SimpleNamespace(stop_and_fix_triggered=True, stop_and_fix_alerts=["low_sm"])
    with pytest.raises(RuntimeError, match="stop-and-fix"):
        run_adaptive_compute_observatory_v80(
            m_mini, b_ev, cal_batches=b_cal, budgets=(1, 2), alloc_avg_budgets=(1,), monitor=bad_mon
        )

    m_mha = MiniDenseGqaModelV80(vocab_size=64, d_model=16, n_layers=1, num_heads=2, num_kv_heads=2)
    obs_mha = run_adaptive_compute_observatory_v80(
        m_mha, {"prose": torch.randint(0, 64, (1, 24), dtype=torch.int64)},
        cal_batches={"prose": torch.randint(0, 64, (1, 24), dtype=torch.int64)},
        budgets=(1, 2), alloc_avg_budgets=(1,), m_out_sweep=(0,), m_out_p2=0,
        sink_len=4, local_window=16, page_size=8, sample_q=16, q_chunk=16, chunk_v=32, token_chunk=16,
    )
    assert obs_mha["n_layers"] == 1 and obs_mha["num_heads"] == obs_mha["num_kv_heads"]

    # CLI main() covering --self-test, --smoke, and --live-hf --device cpu (fail-closed RC=1)
    import chord_v80.adaptive_compute.cli as ac_cli

    with monkeypatch.context() as mp_cli_st:
        mp_cli_st.setattr(ac_cli, "run_self_test_v80", lambda device="cpu": st)
        assert main(["--self-test"]) == 0
    assert main(["--smoke", "--output", str(tmp_path / "cli_smoke.json")]) == 0
    assert main(["--live-hf", "--device", "cpu"]) == 1

    # Mocked live-HF runner covering F11 (cal_bs<=0, self_test fail) & F12 (mid-run, pre-exit, teardown abort!)

    class _MockTok:
        vocab_size = 64

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            out_ids: list[int] = []
            for w in text.split():
                h_v = 0
                for ch in w:
                    h_v = (h_v * 131 + ord(ch)) & 0xFFFF
                out_ids.append((h_v % 60) + 1)
            return out_ids or [1, 2, 3, 4]

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    class _MockModelCls:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            del a, kw
            m = MiniDenseGqaModelV80(vocab_size=64, d_model=32, n_layers=2, num_heads=4, num_kv_heads=2)
            m.config._commit_hash = "0" * 40
            orig_to = m.to
            m.to = lambda *_a, **_k: orig_to(torch.device("cpu"))  # type: ignore[method-assign]
            return m

    class _MockTokCls:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            del a, kw
            return _MockTok()

    corpus_p = tmp_path / "corpus.jsonl"
    recs = [
        json.dumps({"domain": dom, "text": " ".join(f"d{dom_i}i{doc_i}w{k}" for k in range(80))})
        for dom_i, dom in enumerate(("prose", "code", "math", "multi_decoy_retrieval"))
        for doc_i in range(4)
    ]
    corpus_p.write_text("\n".join(recs) + "\n", encoding="utf-8")

    class _FlexMon:
        def __init__(self, *a: Any, mode: str = "clean", **kw: Any) -> None:
            del a, kw
            self.mode = mode
            self.samples: list[Any] = []
            self.step_timings: list[Any] = []
            self.stop_and_fix_triggered = mode == "early"
            self.stop_and_fix_alerts = ["low_sm"] if mode == "early" else []

        def __enter__(self) -> _FlexMon:
            return self

        def __exit__(self, *a: Any) -> None:
            if self.mode in ("teardown", "teardown_exc"):
                self.stop_and_fix_triggered = True
                self.stop_and_fix_alerts = ["teardown_low_sm"]
            if self.mode == "teardown_exc":
                raise OSError("nvml_teardown_boom")

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(ac_cli, "GPUMonitorThreadV80", lambda *a, **kw: _FlexMon(mode="clean"))
        mp.setattr(ac_cli, "_resolve_preload_immutable_revision_v80", lambda _m, _r: ("0" * 40, "0" * 40))
        mp.setattr(ac_cli, "_resolve_strict_immutable_revision_v80", lambda _m, _mod, _r: "0" * 40)
        mp.setattr(ac_cli, "run_self_test_v80", lambda device="cpu": {"self_test_passed": True, "checks": {}})
        orig_load = ac_cli.load_real_4domain_corpus_v80
        orig_2h = ac_cli.build_multidecoy_sweep_batches_v80
        mp.setattr(ac_cli, "load_real_4domain_corpus_v80", lambda *a, **kw: orig_load(*a, **{**kw, "device": cpu}))
        mp.setattr(ac_cli, "build_multidecoy_sweep_batches_v80", lambda *a, **kw: orig_2h(*a, **{**kw, "device": cpu}))
        mp.setattr(ac_cli, "verify_global_16gram_disjointness_v80", lambda d: {"disjoint_ok": True, "split_hashes": {}})
        mp.setattr(ac_cli, "build_run_provenance_v80", lambda **kw: {"mock_prov": True})
        th_docs = ["a b c " * 30, "d e f " * 30]
        mp.setattr(ac_cli, "_build_hf_doc_disjoint_jsonl_v80", lambda: (corpus_p, corpus_p, th_docs))
        mp.setattr(ac_cli, "_filter_hf_eval_16gram_clean_v80", lambda _t, _c, p, **_k: p)
        mock_tf = SimpleNamespace(AutoModelForCausalLM=_MockModelCls, AutoTokenizer=_MockTokCls)
        mp.setitem(sys.modules, "transformers", mock_tf)

        with pytest.raises(ValueError, match="cal_batch_size"):
            run_live_hf_adaptive_compute_v80(
                model_id="mock/qwen", device="cuda", cal_batch_size=0,
                auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
            )
        with pytest.raises(ValueError, match="Unsupported dtype"):
            run_live_hf_adaptive_compute_v80(
                model_id="mock/qwen", device="cuda", dtype_str="float64",
                auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
            )

        live_out1 = tmp_path / "live1.json"
        res1 = run_live_hf_adaptive_compute_v80(
            model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
            eval_batch_size=1, cal_batch_size=1, num_decoys=2,
            budgets=(1, 2), alloc_avg_budgets=(1,), m_out_sweep=(0, 2), m_out_p2=2,
            sink_len=4, local_window=8, page_size=8, sample_q=4, q_chunk=16, chunk_v=32, token_chunk=16,
            corpus_jsonl=None, output_path=live_out1,
        )
        assert res1["synthetic_verification_only"] is False and live_out1.is_file()

        # output_path=None branch in run_live_hf_adaptive_compute_v80
        res_none = run_live_hf_adaptive_compute_v80(
            model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
            eval_batch_size=1, cal_batch_size=1, num_decoys=2,
            budgets=(1, 2), alloc_avg_budgets=(1,), m_out_sweep=(0,), m_out_p2=0,
            sink_len=4, local_window=8, page_size=8, sample_q=4, q_chunk=16, chunk_v=32, token_chunk=16,
            corpus_jsonl=corpus_p, output_path=None,
            auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
        )
        assert res_none["self_test_passed"] is True

        # Empty cal_batches produced after filtering out multi_decoy_retrieval -> ValueError (F11)
        with monkeypatch.context() as mp_ec:
            mp_ec.setattr(
                ac_cli,
                "load_real_4domain_corpus_v80",
                lambda *a, **kw: ({"multi_decoy_retrieval": torch.zeros((1, 40), dtype=torch.int64)}, {}, {}),
            )
            with pytest.raises(ValueError, match="zero calibration batches"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )

        # F12-C: Pre-exit stop-and-fix trigger (after observatory returns, before with-exit) + output_path=None
        with monkeypatch.context() as mp_pre:
            def _obs_flip_mon(*a: Any, **kw: Any) -> dict[str, Any]:
                del a
                kw["monitor"].stop_and_fix_triggered = True
                kw["monitor"].stop_and_fix_alerts = ["pre_exit_low_sm"]
                return {}

            mp_pre.setattr(ac_cli, "run_adaptive_compute_observatory_v80", _obs_flip_mon)
            with pytest.raises(RuntimeError, match="stop-and-fix"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p, output_path=None,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )

        # F12-D: ValueError accompanied by watchdog alert STILL persists abort to BOTH paths!
        ve_out = tmp_path / "abort_ve.json"
        with monkeypatch.context() as mp_ve:
            def _obs_ve(*a: Any, **kw: Any) -> dict[str, Any]:
                del a
                kw["monitor"].stop_and_fix_triggered = True
                kw["monitor"].stop_and_fix_alerts = ["ve_low_sm"]
                raise ValueError("synthetic_ve")

            mp_ve.setattr(ac_cli, "run_adaptive_compute_observatory_v80", _obs_ve)
            with pytest.raises(ValueError, match="synthetic_ve"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p, output_path=ve_out,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )
        ve_fin = loads_strict_rfc8259(ve_out.read_text(encoding="utf-8"))
        ve_prt = loads_strict_rfc8259(Path(f"{ve_out}.partial.json").read_text(encoding="utf-8"))
        assert ve_fin == ve_prt and ve_fin["status"] == "aborted_stop_and_fix"

        # F12-E: Teardown alert accompanied by __exit__ OSError STILL persists abort to BOTH paths!
        te_out = tmp_path / "abort_td_exc.json"
        with monkeypatch.context() as mp_te:
            mp_te.setattr(ac_cli, "GPUMonitorThreadV80", lambda *a, **kw: _FlexMon(mode="teardown_exc"))
            mp_te.setattr(ac_cli, "run_adaptive_compute_observatory_v80", lambda *a, **kw: {})
            with pytest.raises(OSError, match="nvml_teardown_boom"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p, output_path=te_out,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )
        te_fin = loads_strict_rfc8259(te_out.read_text(encoding="utf-8"))
        te_prt = loads_strict_rfc8259(Path(f"{te_out}.partial.json").read_text(encoding="utf-8"))
        assert te_fin == te_prt and te_fin["status"] == "aborted_stop_and_fix"

        # Non-monitor RuntimeError inside observatory re-raises cleanly without writing abort file
        with monkeypatch.context() as mp_err:
            def _obs_boom(*a: Any, **kw: Any) -> dict[str, Any]:
                del a, kw
                raise RuntimeError("synthetic_boom")

            mp_err.setattr(ac_cli, "run_adaptive_compute_observatory_v80", _obs_boom)
            with pytest.raises(RuntimeError, match="synthetic_boom"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p, output_path=None,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )

        with monkeypatch.context() as mp2:
            mp2.setattr(
                ac_cli,
                "run_live_hf_adaptive_compute_v80",
                lambda **_k: {"schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80, "model_id": "mock/qwen"},
            )
            assert main(["--live-hf", "--device", "cuda"]) == 0

        # F11: Failed pre-flight self-test MUST abort live run!
        with monkeypatch.context() as mp_st:
            mp_st.setattr(
                ac_cli,
                "run_self_test_v80",
                lambda device="cpu": {"self_test_passed": False, "checks": {"row_law_ok": False}},
            )
            with pytest.raises(RuntimeError, match="self-test failed"):
                run_live_hf_adaptive_compute_v80(
                    model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                    cal_batch_size=1, corpus_jsonl=corpus_p,
                    auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
                )

        # F12-A: Early stop-and-fix abort persistence
        mp.setattr(ac_cli, "GPUMonitorThreadV80", lambda *a, **kw: _FlexMon(mode="early"))
        abort_out = tmp_path / "abort_early.json"
        with pytest.raises(RuntimeError, match="stop-and-fix"):
            run_live_hf_adaptive_compute_v80(
                model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                eval_batch_size=1, cal_batch_size=1, num_decoys=2,
                budgets=(1, 2), alloc_avg_budgets=(1,), m_out_sweep=(0,), m_out_p2=0,
                sink_len=4, local_window=8, page_size=8, sample_q=4, q_chunk=16, chunk_v=32, token_chunk=16,
                corpus_jsonl=corpus_p, output_path=abort_out,
                auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
            )
        ab_fin = loads_strict_rfc8259(abort_out.read_text(encoding="utf-8"))
        ab_prt = loads_strict_rfc8259(Path(f"{abort_out}.partial.json").read_text(encoding="utf-8"))
        assert ab_fin == ab_prt and ab_fin["status"] == "aborted_stop_and_fix"

        # F12-B: Teardown __exit__ stop-and-fix abort persistence (late sample!)
        mp.setattr(ac_cli, "GPUMonitorThreadV80", lambda *a, **kw: _FlexMon(mode="teardown"))
        td_out = tmp_path / "abort_teardown.json"
        with pytest.raises(RuntimeError, match="stop-and-fix"):
            run_live_hf_adaptive_compute_v80(
                model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                eval_batch_size=1, cal_batch_size=1, num_decoys=2,
                budgets=(1, 2), alloc_avg_budgets=(1,), m_out_sweep=(0,), m_out_p2=0,
                sink_len=4, local_window=8, page_size=8, sample_q=4, q_chunk=16, chunk_v=32, token_chunk=16,
                corpus_jsonl=corpus_p, output_path=td_out,
                auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
            )
        td_fin = loads_strict_rfc8259(td_out.read_text(encoding="utf-8"))
        td_prt = loads_strict_rfc8259(Path(f"{td_out}.partial.json").read_text(encoding="utf-8"))
        assert td_fin == td_prt and td_fin["status"] == "aborted_stop_and_fix"

        # 16-gram overlap fail-closed
        mp.setattr(ac_cli, "verify_global_16gram_disjointness_v80", lambda d: {"disjoint_ok": False})
        with pytest.raises(RuntimeError, match="16-gram overlap"):
            run_live_hf_adaptive_compute_v80(
                model_id="mock/qwen", device="cuda", dtype_str="float32", seq_len=40,
                cal_batch_size=1, corpus_jsonl=corpus_p,
                auto_model_cls=_MockModelCls, auto_tokenizer_cls=_MockTokCls,
            )

    root_dir = Path(__file__).resolve().parents[1]
    facade = root_dir / "benchmarks" / "v7_0_transport" / "adaptive_compute_observatory_v80.py"
    cp = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(facade), "--live-hf", "--device", "cpu"],
        capture_output=True, text=True, check=False,
    )
    assert cp.returncode == 1 and "CUDA GPU" in cp.stderr


def test_genuine_transformers_qwen2_adaptive_compute_under_werror() -> None:
    """When transformers is installed, verify genuine Qwen2ForCausalLM runs all 4 Stage 1 observatory stages."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(20260849)
    cfg = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    cal = {"prose": torch.randint(0, 64, (1, 48), dtype=torch.int64)}
    ev = {
        "prose": torch.randint(0, 64, (1, 48), dtype=torch.int64),
        "multi_decoy_retrieval": torch.randint(0, 64, (1, 48), dtype=torch.int64),
    }
    obs = run_adaptive_compute_observatory_v80(
        model, ev, cal_batches=cal, retrieval_meta={"needle_start_pos": 6, "needle_pos": 7, "needle_span": [6, 8]},
        two_hop_batch=torch.randint(0, 64, (1, 48), dtype=torch.int64),
        two_hop_meta={"needle_start_pos": 10, "needle_pos": 11, "hop2_start_pos": 18, "hop2_pos": 19},
        budgets=(1, 2, 4), alloc_avg_budgets=(1, 2), m_out_sweep=(0, 2), m_out_p2=2,
        sink_len=4, local_window=16, page_size=8, sample_q=8, q_chunk=16, chunk_v=32, token_chunk=16,
    )
    assert obs["n_layers"] == 2 and obs["stage1a_basis_probes"]["summary"]["max_readout_invariance_err"] < 1.0e-5
    assert set(obs["stage1d_global_allocation"]["B2"]["strategies"].keys()) == set(ALLOC_STRATEGIES_V80)


def test_r5_audit_memory_numerical_and_contract_regressions() -> None:
    """Close all 7 #1819 Round 5 audit items: 7B peak alloc, numerical invariance, F07/F08/F09/F10."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    from chord_v80.adaptive_compute.metadata_and_ledger import _normalize_needle_spec_v80, _safe_compute_ratio_v80
    from chord_v80.adaptive_compute.rate_distortion import _eval_fitted_scores_on_tokens_v80
    from chord_v80.adaptive_compute.strategy_eval import _eval_strategy_fitted_probs_v80

    cpu = torch.device("cpu")
    view_ops = (
        "expand", "view", "reshape", "slice", "transpose", "permute", "unsqueeze", "squeeze", "select", "alias",
    )

    # 1. 7B FakeCUDA peak allocated temporary tensor guard (kills 9.775 GiB HLT & 1.815 GiB Stage 1C OOMs!)
    class _AllocPeakMode(TorchDispatchMode):
        def __init__(self) -> None:
            self.max_mb = 0.0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            out = func(*args, **(kwargs or {}))
            name = str(func)
            if any(v in name for v in view_ops):
                return out
            for x in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(x, torch.Tensor):
                    self.max_mb = max(self.max_mb, x.numel() * x.element_size() / (1024 * 1024))
            return out

    with FakeTensorMode():
        dev = torch.device("cuda")
        q7 = torch.empty((1, 28, 4096, 128), device=dev, dtype=torch.bfloat16)
        k7 = torch.empty((1, 4, 4096, 128), device=dev, dtype=torch.bfloat16)
        v7 = torch.empty((1, 4, 4096, 128), device=dev, dtype=torch.bfloat16)
        tr7 = build_peeled_dyadic_tree_v80(k7, v7, sink_len=4, page_size=16, m_out=8)
        cov7 = build_peeled_cover_v80(q_start=3968, q_end=4096, local_window=64, tree=tr7, device=dev)
        q7_sc = q7[:, :, 3968:4096, :].to(torch.float64) * (128.0 ** -0.5)
        with _AllocPeakMode() as pm_hlt:
            fr7, _, _ = select_dual_threshold_frontier_v80(
                q7_sc, k7, tr7, cov7, lambda_h=torch.ones(28, device=dev),
                mu_threshold=torch.zeros((), device=dev), b_cap=256,
            )
        with _AllocPeakMode() as pm_ev:
            _ = eval_peeled_bridge_attention_v80(q7[:, :, 3968:4096, :], k7, v7, tr7, cov7, fr7, use_cross_moment=True)
        with _AllocPeakMode() as pm_1c:
            x7 = torch.empty((1, 28, 128, 4096), device=dev, dtype=torch.float64)
            c7 = torch.ones((1, 1, 128, 4096), device=dev, dtype=torch.bool)
            _ = _eval_fitted_scores_on_tokens_v80(x7, c7, tr7, fr7)
        # FakeCUDA needle_spec normalization must execute with 0 DataDependentOutputException!
        _ = _normalize_needle_spec_v80(torch.empty((1, 2), device=dev, dtype=torch.int64), 1, 128, dev)
        _ = _normalize_needle_spec_v80(torch.empty((2,), device=dev, dtype=torch.int64), 1, 128, dev)
    assert pm_hlt.max_mb < 96.0 and pm_ev.max_mb < 96.0 and pm_1c.max_mb <= 128.0

    # 2. Orthogonal 1e200 zero-projection NaN fix + 0*NaN invalid-slot guard in _eval_fitted_scores_on_tokens_v80
    q_o = torch.tensor([[[[1e200, 0.0], [1e200, 0.0]]]], dtype=torch.float64)
    k_o = torch.tensor([[[[0.0, 1e200], [0.0, -1e200]]]], dtype=torch.float64)
    v_o = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float64)
    tr_o = build_peeled_dyadic_tree_v80(k_o, v_o, sink_len=0, page_size=2, m_out=0)
    cov_o = build_peeled_cover_v80(q_start=0, q_end=2, local_window=0, tree=tr_o, device=cpu)
    fr_o = select_priority_frontier_v80(q_o * (2.0 ** -0.5), k_o, tr_o, cov_o, b_open=0, priority_mode="P1")
    res_o = eval_peeled_bridge_attention_v80(q_o, k_o, v_o, tr_o, cov_o, fr_o, use_cross_moment=True)
    assert torch.isfinite(res_o["o_out"]).all()
    # Inject NaN into invalid closed slot -> must NEVER leak via 0*NaN!
    fr_nan = select_priority_frontier_v80(
        torch.ones((1, 1, 2, 2), dtype=torch.float64), k_o, tr_o, cov_o, b_open=1, priority_mode="P1"
    )
    nan_t = torch.full_like(fr_nan.closed_lo, float("nan"))
    fr_nan.closed_lo = torch.where(fr_nan.closed_valid, fr_nan.closed_lo, nan_t)
    y_nan = _eval_fitted_scores_on_tokens_v80(
        torch.ones((1, 1, 2, 2), dtype=torch.float64), torch.ones((1, 1, 2, 2), dtype=torch.bool), tr_o, fr_nan
    )
    assert torch.isfinite(y_nan).all()

    # 2B/2C/2D. Peeling 1e200 invariance, subnormal p_cap floor, whole-row exact-prefix rounding slack
    k_p1 = torch.tensor([[[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0]]]], dtype=torch.float64)
    tr_p1 = build_peeled_dyadic_tree_v80(k_p1, torch.ones_like(k_p1), sink_len=0, page_size=4, m_out=1)
    tr_p2 = build_peeled_dyadic_tree_v80(k_p1 * 1e200, torch.ones_like(k_p1), sink_len=0, page_size=4, m_out=1)
    assert torch.equal(tr_p1.outlier_idx, tr_p2.outlier_idx) and torch.equal(tr_p1.outlier_valid, tr_p2.outlier_valid)

    k_sub = torch.tensor([[[[-750.0], [-750.0], [-750.0], [-750.0], [0.0]]]], dtype=torch.float64)
    tr_sub = build_peeled_dyadic_tree_v80(k_sub, torch.ones_like(k_sub), sink_len=0, page_size=4, m_out=0)
    cov_sub = build_peeled_cover_v80(q_start=4, q_end=5, local_window=1, tree=tr_sub, device=cpu)
    fr_sub = select_priority_frontier_v80(
        torch.ones((1, 1, 1, 1), dtype=torch.float64), k_sub, tr_sub, cov_sub, b_open=0
    )
    assert float(fr_sub.closed_w_contrib.sum().item()) > 0.0

    k_wr = torch.tensor([[[[0.0], [0.0], [0.0], [0.0], [40.0], [41.0]]]], dtype=torch.float64)
    q_wr = torch.full((1, 1, 1, 1), 1.1, dtype=torch.float64)
    tr_wr = build_peeled_dyadic_tree_v80(k_wr, torch.ones_like(k_wr), sink_len=0, page_size=4, m_out=0)
    cov_wr = build_peeled_cover_v80(q_start=5, q_end=6, local_window=2, tree=tr_wr, device=cpu)
    fr_wr = select_priority_frontier_v80(q_wr, k_wr, tr_wr, cov_wr, b_open=0, priority_mode="P1")
    res_wr = eval_peeled_bridge_attention_v80(
        q_wr, k_wr, torch.ones_like(k_wr), tr_wr, cov_wr, fr_wr, use_cross_moment=False
    )
    lse_wr = torch.logsumexp((q_wr * k_wr).sum(dim=-1), dim=-1)
    assert abs(float(res_wr["lse_out"].item()) - float(lse_wr.item())) <= float(fr_wr.certified_w.item())

    # 3. BF16 FWHT [2e38, 2e38, 0, 0], constant K=[0.1]*4, exact 90% kv_r90 == 1
    assert torch.isfinite(fwht_last_dim_v80(torch.tensor([2e38, 2e38, 0.0, 0.0], dtype=torch.bfloat16))).all()
    k_const = torch.full((1, 1, 12, 4), 0.1, dtype=torch.float64)
    drv_c = compute_head_geometry_drivers_v80(k_const, sink_len=0, page_size=4)
    assert float(drv_c["r_eff"].item()) == 0.0 and float(drv_c["kv_r90"].item()) == 0.0
    k_90 = torch.tensor([[[[9.0, 12.0], [-9.0, -12.0], [-4.0, 3.0], [4.0, -3.0]]]], dtype=torch.float64)
    assert float(compute_head_geometry_drivers_v80(k_90, sink_len=0, page_size=2)["kv_r90"].item()) == 1.0

    # 4. F07: fallback spike, 1e18 baseline offset, tiny 1e-20/B KKT
    w_sp = torch.tensor([1.0, 1.0, 1.0e18, 10.0], dtype=torch.float64).view(1, 1, 4).expand(24, 32, 4).clone()
    pl_sp = solve_head_layer_allocation_v80(
        w_sp, torch.ones((24, 32), dtype=torch.float64), (1, 2, 28, 29), target_avg_b=3.0
    )
    assert not pl_sp.exact_dp_used and abs(float(pl_sp.expected_weighted_w.item()) - 768.0) < 1e-6
    w_bl = torch.tensor([[[1e18, 1e18, 1e18, 1e18], [10.0, 1.0, 1.0, 1.0]]], dtype=torch.float64)
    pl_bl = solve_head_layer_allocation_v80(
        w_bl, torch.ones((1, 2), dtype=torch.float64), (1, 2, 3, 4), target_avg_b=1.5
    )
    assert pl_bl.budgets_lh.tolist() == [[1, 2]]
    bt = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
    pl_t1 = solve_head_layer_allocation_v80(
        (1e-20 / bt).view(1, 1, 4), torch.ones((1, 1), dtype=torch.float64), (1, 2, 4, 8), target_avg_b=3.0
    )
    assert abs(float(pl_t1.kkt_mu.item()) - 1e-20 / 9.0) / (1e-20 / 9.0) < 1e-5
    w_t2 = torch.stack([1e-20 / bt, 4e-20 / bt]).view(1, 2, 4)
    pl_t2 = solve_head_layer_allocation_v80(
        w_t2, torch.ones((1, 2), dtype=torch.float64), (1, 2, 4, 8), target_avg_b=3.0
    )
    assert torch.allclose(pl_t2.continuous_b_lh, torch.tensor([[2.0, 4.0]], dtype=torch.float64), atol=1e-4)

    # 5. F08: Multi-batch B=2 HLT tie parity (0 overspend!) + valid zero-width leaf preservation
    k_b2 = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(8).view(1, 1, 16, 1).expand(2, 1, 16, 4).clone()
    tr_b2 = build_peeled_dyadic_tree_v80(k_b2, torch.ones_like(k_b2), sink_len=0, page_size=4, m_out=0)
    cov_b2 = build_peeled_cover_v80(q_start=15, q_end=16, local_window=0, tree=tr_b2, device=cpu)
    _, _, wsc_b2 = select_dual_threshold_frontier_v80(
        torch.ones((2, 2, 1, 4), dtype=torch.float64), k_b2, tr_b2, cov_b2,
        lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=2,
    )
    mu_b2, tf_b2 = calibrate_dual_threshold_v80(wsc_b2.reshape(4, -1), target_avg_b=0.75, max_per_row=2)
    _, r_b2, _ = select_dual_threshold_frontier_v80(
        torch.ones((2, 2, 1, 4), dtype=torch.float64), k_b2, tr_b2, cov_b2,
        lambda_h=torch.ones(2), mu_threshold=mu_b2, b_cap=2, tie_keep_frac=tf_b2,
    )
    assert int(r_b2.sum().item()) == 3
    _, pv_z = _pad_and_stack_hlt_pool([torch.tensor([[0.0, -1.0]]), torch.tensor([[0.0, 1.0, -1.0]])], cpu)
    assert pv_z[0].tolist() == [True, False, False] and pv_z[1].tolist() == [True, True, False]

    # 6. F09: 6-ratio equal-compute parity (register reads + 0/0 fail-closed)
    assert _safe_compute_ratio_v80(0.0, 0.0) == (None, True)
    st_reg = {
        "uniform_P2": {
            "total_open_page_splits": 100.0, "total_register_reads": 50.0,
            "two_hop_open_page_splits": 20.0, "two_hop_register_reads": 10.0,
            "grand_total_open_page_splits": 120.0, "grand_total_register_reads": 60.0,
        },
        "uniform_P0": {
            "total_open_page_splits": 100.0, "total_register_reads": 0.0,
            "two_hop_open_page_splits": 20.0, "two_hop_register_reads": 0.0,
            "grand_total_open_page_splits": 120.0, "grand_total_register_reads": 0.0,
        },
    }
    _annotate_stage1d_ratios_v80(st_reg, has_two_hop=True)
    assert st_reg["uniform_P2"]["equal_compute_matched_within_5pct"] is True
    assert st_reg["uniform_P0"]["equal_compute_matched_within_5pct"] is False
    st_zero = {"uniform_P2": {k: 0.0 for k in st_reg["uniform_P2"] if isinstance(st_reg["uniform_P2"][k], float)}}
    _annotate_stage1d_ratios_v80(st_zero, has_two_hop=False)
    assert st_zero["uniform_P2"]["equal_compute_matched_within_5pct"] is False

    # 7. F10: Unknown strategy fail-closed + strict 2D per-example needle_spec & bad shapes/dtypes
    q_n = torch.randn((2, 2, 16, 4), dtype=torch.float64)
    k_n = torch.randn((2, 1, 16, 4), dtype=torch.float64)
    v_n = torch.randn((2, 1, 16, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported strategy"):
        _eval_chunked_layer_strategy_v80(
            q_n, k_n, v_n, strategy="typo", b_bar=1, m_out_p2=0, sink_len=0, local_window=4, page_size=4, q_chunk=8
        )
    with pytest.raises(ValueError, match="Unsupported strategy"):
        _eval_strategy_fitted_probs_v80(
            q_n[:, :, -1:, :], k_n, v_n, torch.tensor([15]),
            strategy="typo", b_bar=1, m_out_p2=0, sink_len=0, local_window=4, page_size=4,
        )
    nm_2d = _normalize_needle_spec_v80(torch.tensor([[1], [14]]), 2, 16, cpu)
    assert bool(nm_2d[0, 1].item()) and not bool(nm_2d[0, 14].item())
    assert bool(nm_2d[1, 14].item()) and not bool(nm_2d[1, 1].item())
    r_2d = _compute_needle_mass_ratio_v80(
        q_n, k_n, v_n, torch.tensor([[1], [14]]),
        strategy="uniform_P1", b_bar=1, m_out_p2=0, sink_len=0, local_window=4, page_size=4,
    )
    assert math.isfinite(r_2d)
    with pytest.raises(ValueError, match="2D bool"):
        _normalize_needle_spec_v80(torch.tensor([1]), 2, 16, cpu, require_bool=True)
    bad_specs = (
        torch.tensor([[2]]), torch.tensor([[[2]]]), torch.zeros((1, 32), dtype=torch.bool), torch.tensor([-1]),
    )
    for bad_ns in bad_specs:
        with pytest.raises(ValueError):
            _normalize_needle_spec_v80(bad_ns, 2, 16, cpu)


def test_r6_audit_per_coord_scale_reachable_dp_and_global_hlt_ties() -> None:
    """Close all 5 #1830 Round 6 audit items: F03 per-coord/peel/slack, F06, F07 reachable, F08 global ties, F10."""
    from chord_v80.adaptive_compute.metadata_and_ledger import _nonempty_remote_page_counts_v80

    cpu = torch.device("cpu")

    # 1A. Rotated 1e200 -> fail-closed row_law_output_certified == False
    q_r = torch.tensor([[[[1e200, 1e200], [1e200, 1e200]]]], dtype=torch.float64)
    k_r = torch.tensor([[[[1e200, -1e200], [-1e200, 1e200]]]], dtype=torch.float64)
    v_r = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float64)
    tr_r = build_peeled_dyadic_tree_v80(k_r, v_r, sink_len=0, page_size=2, m_out=0)
    cov_r = build_peeled_cover_v80(q_start=0, q_end=2, local_window=0, tree=tr_r, device=cpu)
    fr_r = select_priority_frontier_v80(q_r * (2.0 ** -0.5), k_r, tr_r, cov_r, b_open=0, priority_mode="P1")
    res_r = eval_peeled_bridge_attention_v80(q_r, k_r, v_r, tr_r, cov_r, fr_r, use_cross_moment=True)
    assert res_r["row_law_output_certified"] is False

    # 1B. Mixed-scale per-coord c_sk: q=[1e200, 0], K=[[1e-200, 1e200], [-1e-200, -1e200]] -> exact ~0.8044!
    q_m = torch.tensor([[[[1e200, 0.0], [1e200, 0.0]]]], dtype=torch.float64)
    k_m = torch.tensor([[[[1e-200, 1e200], [-1e-200, -1e200]]]], dtype=torch.float64)
    v_m = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float64)
    tr_m = build_peeled_dyadic_tree_v80(k_m, v_m, sink_len=0, page_size=2, m_out=0)
    cov_m = build_peeled_cover_v80(q_start=1, q_end=2, local_window=0, tree=tr_m, device=cpu)
    fr_m = select_priority_frontier_v80(q_m[:, :, 1:2] * (2.0 ** -0.5), k_m, tr_m, cov_m, b_open=0, priority_mode="P1")
    res_m = eval_peeled_bridge_attention_v80(q_m[:, :, 1:2], k_m, v_m, tr_m, cov_m, fr_m, use_cross_moment=True)
    assert 0.75 < float(res_m["o_out"][0, 0, 0, 0].item()) < 0.85

    # 1C. Opened-page [0,0,1000,1001] & cancellation q=[2,2,2,0], K=[1e16,1,-1e16,0] rounding slack
    k_op = torch.tensor([[[[0.0], [0.0], [1000.0], [1001.0], [0.0], [0.0]]]], dtype=torch.float64)
    tr_op = build_peeled_dyadic_tree_v80(k_op, torch.ones_like(k_op), sink_len=0, page_size=2, m_out=0)
    cov_op = build_peeled_cover_v80(q_start=5, q_end=6, local_window=2, tree=tr_op, device=cpu)
    fr_op = select_priority_frontier_v80(torch.ones((1, 1, 1, 1), dtype=torch.float64), k_op, tr_op, cov_op, b_open=1)
    assert float(fr_op.certified_w.item()) > 1.0e-12
    k_can = torch.tensor([[[[1e16, 1.0, -1e16, 0.0], [0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    q_can = torch.tensor([[[[2.0, 2.0, 2.0, 0.0]]]], dtype=torch.float64)
    tr_can = build_peeled_dyadic_tree_v80(k_can, torch.ones_like(k_can), sink_len=0, page_size=1, m_out=0)
    cov_can = build_peeled_cover_v80(q_start=1, q_end=2, local_window=1, tree=tr_can, device=cpu)
    fr_can = select_priority_frontier_v80(q_can * 0.5, k_can, tr_can, cov_can, b_open=0, priority_mode="P1")
    assert float(fr_can.certified_w.item()) > 1.0

    # 1D. Multi-band causal peeling: [1e-200, 1, 2, 100] -> [1, 2, 3] & 1e±200 invariance
    k_cp = torch.tensor([[[[1e-200, 0.0], [1.0, 0.0], [2.0, 0.0], [100.0, 0.0]]]], dtype=torch.float64)
    tr_cp = build_peeled_dyadic_tree_v80(k_cp, torch.ones_like(k_cp), sink_len=0, page_size=4, m_out=3)
    assert tr_cp.outlier_idx[0, 0].tolist() == [1, 2, 3] and bool(tr_cp.outlier_valid[0, 0].all().item())
    k_cp2 = torch.tensor([[[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0]]]], dtype=torch.float64)
    tr_a = build_peeled_dyadic_tree_v80(k_cp2, torch.ones_like(k_cp2), sink_len=0, page_size=4, m_out=3)
    tr_b = build_peeled_dyadic_tree_v80(k_cp2 * 1e200, torch.ones_like(k_cp2), sink_len=0, page_size=4, m_out=3)
    tr_c = build_peeled_dyadic_tree_v80(k_cp2 * 1e-200, torch.ones_like(k_cp2), sink_len=0, page_size=4, m_out=3)
    assert torch.equal(tr_a.outlier_idx, tr_b.outlier_idx) and torch.equal(tr_a.outlier_idx, tr_c.outlier_idx)

    # 2. F06: 2**42 + [-1, 0, 1] -> (1, 1) & 1e±200 outlier count
    k_big = torch.full((1, 1, 3, 2), float(2**42), dtype=torch.float64)
    k_big[0, 0, :, 0] += torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    d_big = compute_head_geometry_drivers_v80(k_big, sink_len=0, page_size=1)
    assert abs(float(d_big["r_eff"].item()) - 1.0) < 1e-6 and float(d_big["kv_r90"].item()) == 1.0
    for sc in (1e-200, 1.0, 1e200):
        k_out = torch.zeros((1, 1, 16, 2), dtype=torch.float64)
        k_out[0, 0, 15, 0] = 10.0 * sc
        assert float(compute_head_geometry_drivers_v80(k_out, sink_len=0, page_size=4)["m_outlier"].item()) == 1.0

    # 3. F07: Reachable-budget shift, 2**80 fallback per-head diff, & 1e-20 relative gain_ratio
    w_r = torch.tensor([[[1e18, 1e18, 1e18, 1.0], [10.0, 1.0, 1.0, 1.0]]], dtype=torch.float64)
    pl_r = solve_head_layer_allocation_v80(w_r, torch.ones((1, 2), dtype=torch.float64), (1, 2, 3, 4), target_avg_b=2.0)
    assert pl_r.budgets_lh.tolist() == [[1, 2]]
    w_fb = torch.tensor([10.0, 1.0, 1.0, 1.0], dtype=torch.float64).view(1, 1, 4).repeat(28, 28, 1)
    w_fb[0, 0] = torch.tensor([float(2**80), float(2**80), float(2**80), 1.0], dtype=torch.float64)
    pl_fb = solve_head_layer_allocation_v80(
        w_fb, torch.ones((28, 28), dtype=torch.float64), (1, 2, 3, 4), target_avg_b=1.3
    )
    assert int(pl_fb.budgets_lh[0, 0].item()) == 4
    bt = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
    w_tiny = torch.stack([1e-20 / bt, 9e-20 / bt]).view(1, 2, 4)
    pl_tiny = solve_head_layer_allocation_v80(
        w_tiny, torch.ones((1, 2), dtype=torch.float64), (1, 2, 4, 8), target_avg_b=3.0
    )
    assert float(pl_tiny.gain_ratio.item()) > 1.05 and math.isfinite(float(pl_tiny.gain_ratio.item()))

    # 4. F08: Global (Q,B,H,C) tie Bresenham exact across varying per-q counts + non-empty remote bulk page count
    k_q6 = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(16).view(1, 1, 32, 1).expand(1, 1, 32, 4).clone()
    tr_q6 = build_peeled_dyadic_tree_v80(k_q6, torch.ones_like(k_q6), sink_len=0, page_size=4, m_out=0)
    q_pos6 = torch.tensor([11, 15, 19, 23, 27, 31], dtype=torch.int64)
    cov_q6 = _build_sampled_cover_v80(q_pos6, local_window=4, tree=tr_q6)
    q6 = torch.ones((1, 2, 6, 4), dtype=torch.float64)
    _, _, wsc6 = select_dual_threshold_frontier_v80(
        q6, k_q6, tr_q6, cov_q6, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=6, q_positions=q_pos6
    )
    for tgt_k in (5, 11, 12, 17, 23, 35):
        mu6, tf6 = calibrate_dual_threshold_v80(wsc6.reshape(12, -1), target_avg_b=tgt_k / 12.0, max_per_row=6)
        _, r6, _ = select_dual_threshold_frontier_v80(
            q6, k_q6, tr_q6, cov_q6, lambda_h=torch.ones(2), mu_threshold=mu6,
            b_cap=6, tie_keep_frac=tf6, q_positions=q_pos6,
        )
        assert int(r6.sum().item()) == tgt_k
    k_emp = torch.zeros((1, 1, 12, 2), dtype=torch.float64)
    k_emp[0, 0, 2, 0], k_emp[0, 0, 3, 0] = 100.0, 1000.0
    tr_emp = build_peeled_dyadic_tree_v80(k_emp, torch.ones_like(k_emp), sink_len=0, page_size=2, m_out=2)
    cov_emp = build_peeled_cover_v80(q_start=11, q_end=12, local_window=0, tree=tr_emp, device=cpu)
    assert float(_nonempty_remote_page_counts_v80(tr_emp, cov_emp, h_q=2)[0].item()) == 5.0
    tr_zero = build_peeled_dyadic_tree_v80(k_emp[:, :, :1], torch.ones((1, 1, 1, 2), dtype=torch.float64), page_size=4)
    cov_zero = build_peeled_cover_v80(q_start=0, q_end=1, local_window=0, tree=tr_zero, device=cpu)
    assert float(_nonempty_remote_page_counts_v80(tr_zero, cov_zero, h_q=2).sum().item()) == 0.0

    # 5. F10: Empty integer needle_positions in sweep & 3D integer tensor in _extract_needle_mask_v80
    q_e = torch.randn((1, 2, 16, 4), dtype=torch.float64)
    k_e = torch.randn((1, 1, 16, 4), dtype=torch.float64)
    v_e = torch.randn((1, 1, 16, 4), dtype=torch.float64)
    with pytest.raises(ValueError):
        sweep_layer_rate_distortion_v80(
            q_e, k_e, v_e, budgets=(1,), needle_positions=torch.empty((0,), dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        _extract_needle_mask_v80({"needle_positions": torch.zeros((1, 1, 1), dtype=torch.int64)}, 1, 16, cpu)


def test_r7_audit_frexp_enclosure_causal_hlt_dd_dp_and_shifted_pca() -> None:
    """Close all 5 #1840 Round 7 items: R6-01 frexp, R6-02 causal/chunk HLT, R6-03 dd-DP, R6-04 P2, R6-05 PCA."""
    cpu = torch.device("cpu")

    # R6-01: Mixed-scale mean-key enclosure q=[1e200,0], K=[[1e-200,1e200],[1e-200,1e200],[0,0],[-1e-200,0]], b_open=1
    q1 = torch.tensor([[[[1e200, 0.0]]]], dtype=torch.float64)
    k1 = torch.tensor([[[[1e-200, 1e200], [1e-200, 1e200], [0.0, 0.0], [-1e-200, 0.0]]]], dtype=torch.float64)
    v1 = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]]], dtype=torch.float64)
    tr1 = build_peeled_dyadic_tree_v80(k1, v1, sink_len=0, page_size=2, m_out=0)
    cov1 = build_peeled_cover_v80(q_start=3, q_end=4, local_window=0, tree=tr1, device=cpu)
    fr1 = select_priority_frontier_v80(q1 * (2.0 ** -0.5), k1, tr1, cov1, b_open=1, priority_mode="P1")
    res1 = eval_peeled_bridge_attention_v80(q1, k1, v1, tr1, cov1, fr1, use_cross_moment=True)
    assert abs(float(fr1.closed_bar_x[fr1.closed_valid][0].item()) - (2.0 ** -0.5)) < 1.0e-12
    assert abs(float(res1["o_out"][0, 0, 0, 0].item()) - 0.7309446140309424) < 1.0e-12
    assert res1["row_law_output_certified"] is True

    # R6-02: Strict causality (mutating K[14:] changes q<14 by 0.0) & chunk invariance (q_chunk=1 == q_chunk=6)
    k2 = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(16).view(1, 1, 32, 1).expand(1, 1, 32, 4).clone()
    v2 = torch.randn((1, 1, 32, 4), generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    q2 = torch.ones((1, 2, 32, 4), dtype=torch.float64)
    tr2 = build_peeled_dyadic_tree_v80(k2, v2, sink_len=0, page_size=4, m_out=0)
    cov2 = build_peeled_cover_v80(q_start=8, q_end=14, local_window=0, tree=tr2, device=cpu)
    _, _, wsc2 = select_dual_threshold_frontier_v80(
        q2[:, :, 8:14], k2, tr2, cov2, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=6
    )
    mu2, tf2 = calibrate_dual_threshold_v80(wsc2.reshape(12, -1), target_avg_b=1.0, max_per_row=6)
    k2_mut, v2_mut = k2.clone(), v2.clone()
    k2_mut[:, :, 14:, :], v2_mut[:, :, 14:, :] = 999.0, -777.0
    o_c1, op_c1, _, _ = _eval_chunked_layer_strategy_v80(
        q2, k2, v2, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=0, local_window=0,
        page_size=4, q_chunk=1, lambda_h=torch.ones(2), mu_threshold=mu2, tie_keep_frac=tf2, hlt_b_cap=6,
    )
    o_c2, _, _, _ = _eval_chunked_layer_strategy_v80(
        q2, k2_mut, v2_mut, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=0, local_window=0,
        page_size=4, q_chunk=1, lambda_h=torch.ones(2), mu_threshold=mu2, tie_keep_frac=tf2, hlt_b_cap=6,
    )
    o_c6, op_c6, _, _ = _eval_chunked_layer_strategy_v80(
        q2, k2, v2, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=0, local_window=0,
        page_size=4, q_chunk=6, lambda_h=torch.ones(2), mu_threshold=mu2, tie_keep_frac=tf2, hlt_b_cap=6,
    )
    assert torch.equal(o_c1[:, :, :14], o_c2[:, :, :14])
    assert torch.equal(o_c1, o_c6) and float(op_c1.item()) == float(op_c6.item())

    # R6-03: Pre-interpolated integer grid [3,1] + 106-bit Knuth TwoSum double-double DP + single-knot rem_cap=0
    w3a = torch.tensor([[[12.0, 7.0, 1.0], [3.0, 1.0, 1.0]]], dtype=torch.float64)
    assert solve_head_layer_allocation_v80(
        w3a, torch.ones((1, 2), dtype=torch.float64), (1, 2, 4), target_avg_b=2.0
    ).budgets_lh.tolist() == [[3, 1]]
    w3b = torch.tensor([[[1e18, 1e18, 1.0, 1.0], [1e18, 1e18, 1.0, 1.0], [10.0, 1.0, 1.0, 1.0]]], dtype=torch.float64)
    p3b = solve_head_layer_allocation_v80(
        w3b, torch.ones((1, 3), dtype=torch.float64), (1, 2, 3, 4), target_avg_b=2.0
    )
    assert int(p3b.budgets_lh[0, 2].item()) == 2 and sorted(p3b.budgets_lh[0, :2].tolist()) == [1, 3]
    p3z = solve_head_layer_allocation_v80(
        w3a, torch.ones((1, 2), dtype=torch.float64), (1, 2, 4), target_avg_b=1.0
    )
    assert p3z.budgets_lh.tolist() == [[1, 1]]

    # R6-05: Shifted two-pass exact centering up to 2**52 and mixed-axis 2**50
    b52, b50 = float(2**52), float(2**50)
    for k_t, exp in (
        (torch.tensor([[[[b52 - 1.0, 0.0], [b52, 0.0], [b52 + 1.0, 0.0]]]], dtype=torch.float64), 1.0),
        (torch.tensor([[[[-1.0, b50], [0.0, b50], [1.0, b50]]]], dtype=torch.float64), 1.0),
        (torch.full((1, 1, 3, 2), 0.1, dtype=torch.float64), 0.0),
    ):
        drv = compute_head_geometry_drivers_v80(k_t, sink_len=0, page_size=1)
        assert abs(float(drv["r_eff"].item()) - exp) < 1.0e-6 and float(drv["kv_r90"].item()) == exp


def test_r8_audit_dd_shift_sampled_hlt_parity_and_exact_rational_ties() -> None:
    """Close all 4 #1852 Round 8 items: R7-01 2**80 DP, R7-02 sampled HLT parity, R7-03 int Bresenham, R7-04 scale."""
    from chord_v80.adaptive_compute.global_allocator import calibrate_dual_threshold_exact_v80
    from chord_v80.adaptive_compute.strategy_eval import _eval_strategy_fitted_probs_v80

    cpu = torch.device("cpu")

    # R7-01: Asymmetric 2**80 & 2**200 DP minima preserve exact TwoSum shift residuals -> [[1, 3, 2]]!
    for big_h in (float(2**80), float(2**200)):
        w_h = torch.tensor(
            [[[big_h, big_h, 10.0, 10.0], [big_h, big_h, 1.0, 1.0], [10.0, 1.0, 1.0, 1.0]]], dtype=torch.float64
        )
        p_h = solve_head_layer_allocation_v80(
            w_h, torch.ones((1, 3), dtype=torch.float64), (1, 2, 3, 4), target_avg_b=2.0
        )
        assert p_h.budgets_lh.tolist() == [[1, 3, 2]]

    # R7-02: Sampled vs executed HLT frontier & fitted-prob parity via recorded per-query tie_rank_offset!
    k2 = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(16).view(1, 1, 32, 1).expand(1, 1, 32, 8).clone()
    v2 = torch.randn((1, 1, 32, 8), generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    q2 = torch.ones((1, 2, 32, 8), dtype=torch.float64)
    sc8 = 1.0 / math.sqrt(8.0)
    tr2 = build_peeled_dyadic_tree_v80(k2, v2, sink_len=0, page_size=4, m_out=0)
    cov2 = build_peeled_cover_v80(q_start=0, q_end=32, local_window=0, tree=tr2, device=cpu)
    _, _, wsc2 = select_dual_threshold_frontier_v80(
        q2 * sc8, k2, tr2, cov2, lambda_h=torch.ones(2), mu_threshold=torch.zeros(()), b_cap=6
    )
    mu2, tf2, tn2, td2 = calibrate_dual_threshold_exact_v80(wsc2.reshape(64, -1), target_avg_b=0.75, max_per_row=6)
    offs_list: list[torch.Tensor] = []
    _ = _eval_chunked_layer_strategy_v80(
        q2, k2, v2, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=0, local_window=0, page_size=4,
        q_chunk=5, lambda_h=torch.ones(2), mu_threshold=mu2, tie_keep_frac=tf2, tie_ratio=(tn2, td2),
        tie_offsets_out=offs_list, hlt_b_cap=6,
    )
    fr_full, _, _ = select_dual_threshold_frontier_v80(
        q2 * sc8, k2, tr2, cov2, lambda_h=torch.ones(2), mu_threshold=mu2, b_cap=6,
        tie_keep_frac=tf2, tie_ratio=(tn2, td2), tie_rank_offset=0,
    )
    q_idx = torch.tensor([9, 15, 22, 31], dtype=torch.int64)
    cov_s = _build_sampled_cover_v80(q_idx, local_window=0, tree=tr2)
    fr_samp, _, _ = select_dual_threshold_frontier_v80(
        q2.index_select(2, q_idx) * sc8, k2, tr2, cov_s, lambda_h=torch.ones(2), mu_threshold=mu2, b_cap=6,
        tie_keep_frac=tf2, tie_ratio=(tn2, td2), tie_rank_offset=offs_list[0].index_select(0, q_idx), q_positions=q_idx,
    )
    assert torch.equal(fr_full.open_pages.index_select(2, q_idx), fr_samp.open_pages)
    assert torch.equal(fr_full.open_valid.index_select(2, q_idx), fr_samp.open_valid)
    _, p_br_s = _eval_strategy_fitted_probs_v80(
        q2.index_select(2, q_idx), k2, v2, q_idx, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0,
        sink_len=0, local_window=0, page_size=4, lambda_h=torch.ones(2), mu_threshold=mu2,
        tie_keep_frac=tf2, tie_ratio=(tn2, td2), hlt_tie_offsets=offs_list[0], hlt_b_cap=6,
    )
    assert torch.isfinite(p_br_s).all()

    # R7-03: Exact 199,192-tie / 55,104-target integer Bresenham + calibrate_dual_threshold_exact_v80 edge cases
    n_t, k_t = 199192, 55104
    _, _, tn_0, td_0 = calibrate_dual_threshold_exact_v80(torch.ones((2, 4)), target_avg_b=1.0, max_per_row=0)
    assert int(tn_0.item()) == 0 and int(td_0.item()) == 1
    _, _, tn_z, td_z = calibrate_dual_threshold_exact_v80(torch.ones((2, 4)), target_avg_b=0.0, max_per_row=2)
    assert int(tn_z.item()) == 0 and int(td_z.item()) == 1
    # Exercise tie_ratio=None with Python float and Tensor on select_dual_threshold_frontier_v80 at large rank offset
    _, r_int, _ = select_dual_threshold_frontier_v80(
        q2[:, :, 31:32] * sc8, k2, tr2, _build_sampled_cover_v80(torch.tensor([31]), local_window=0, tree=tr2),
        lambda_h=torch.ones(2), mu_threshold=mu2, b_cap=6,
        tie_ratio=(torch.tensor(k_t), torch.tensor(n_t)), tie_rank_offset=n_t - 12, q_positions=torch.tensor([31]),
    )
    _, r_flt, _ = select_dual_threshold_frontier_v80(
        q2[:, :, 31:32] * sc8, k2, tr2, _build_sampled_cover_v80(torch.tensor([31]), local_window=0, tree=tr2),
        lambda_h=torch.ones(2), mu_threshold=mu2, b_cap=6,
        tie_keep_frac=k_t / n_t, tie_rank_offset=n_t - 12, q_positions=torch.tensor([31]),
    )
    _, r_ten, _ = select_dual_threshold_frontier_v80(
        q2[:, :, 31:32] * sc8, k2, tr2, _build_sampled_cover_v80(torch.tensor([31]), local_window=0, tree=tr2),
        lambda_h=torch.ones(2), mu_threshold=mu2, b_cap=6,
        tie_keep_frac=torch.tensor(k_t / n_t, dtype=torch.float64), tie_rank_offset=n_t - 12,
        q_positions=torch.tensor([31]),
    )
    assert torch.equal(r_int, r_flt) and torch.equal(r_int, r_ten)
    # Full 199,192 cumulative exact check
    r_ar = torch.arange(n_t, dtype=torch.int64)
    assert int(((((r_ar + 1) * k_t) // n_t) > ((r_ar * k_t) // n_t)).sum().item()) == k_t

    # R7-04 + R6-04: Observatory run with D=8 and m_out_p2=4 confirms exact realized P2 calibration & D=8 scale parity
    torch.manual_seed(808)
    m_d8 = MiniDenseGqaModelV80(vocab_size=64, d_model=32, n_layers=1, num_heads=4, num_kv_heads=2)
    ids_d8 = torch.randint(0, 64, (1, 48), dtype=torch.int64)
    obs_d8 = run_adaptive_compute_observatory_v80(
        m_d8, {"prose": ids_d8}, cal_batches={"prose": ids_d8}, budgets=(1, 2, 4), alloc_avg_budgets=(2,),
        m_out_sweep=(0,), m_out_p2=4, sink_len=0, local_window=0, page_size=4, sample_q=47, q_chunk=16,
        chunk_v=32, token_chunk=16,
    )
    b2_d8 = obs_d8["stage1d_global_allocation"]["B2"]
    assert abs(float(b2_d8["strategies"]["unified_hub_hlt"]["realized_open_ratio_vs_uniform_p2"]) - 1.0) <= 0.05

    # R8-01: Bit-identical local-prefix reduction (matmul) between calibration, executed forward, and sampled diag!
    from chord_v80.adaptive_compute.rate_distortion import _exact_prefix_bounds_for_indices_v80
    from chord_v80.dense_bridge.adaptive_frontier import compute_exact_prefix_bounds_v80

    for d_h, q_val in ((8, 9.0 / 64.0), (128, 3.0 / 64.0)):
        k_base = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64).repeat(3).view(1, 1, 9, 1)
        k_p = k_base.expand(1, 1, 9, d_h).clone()
        v_p = torch.ones_like(k_p)
        q_p = torch.full((1, 1, 9, d_h), q_val, dtype=torch.float64)
        sc_d = 1.0 / math.sqrt(float(d_h))
        tr_p = build_peeled_dyadic_tree_v80(k_p, v_p, sink_len=0, page_size=3, m_out=0)
        qi = torch.tensor([8], dtype=torch.int64)
        cov_sp = _build_sampled_cover_v80(qi, local_window=1, tree=tr_p)
        qs_sp = q_p.index_select(2, qi) * sc_d
        ex_sp = _exact_prefix_bounds_for_indices_v80(qs_sp, k_p, qi, cov_sp)
        _, _, lsc_cal = select_dual_threshold_frontier_v80(
            qs_sp, k_p, tr_p, cov_sp, lambda_h=torch.ones(1), mu_threshold=torch.zeros(()),
            b_cap=4, priority_mode="P2", q_positions=qi, exact_prefix_bounds=ex_sp,
        )
        mu_p, tf_p, tn_p, td_p = calibrate_dual_threshold_exact_v80(
            lsc_cal.reshape(1, -1), target_avg_b=1.0, max_per_row=4
        )
        cov_ex = build_peeled_cover_v80(q_start=8, q_end=9, local_window=1, tree=tr_p, device=cpu)
        qs_ex = q_p[:, :, 8:9, :] * sc_d
        ex_ex = compute_exact_prefix_bounds_v80(qs_ex, k_p, cov_ex)
        assert torch.equal(ex_sp[1], ex_ex[1])
        fr_ex, ro_ex, lsc_ex = select_dual_threshold_frontier_v80(
            qs_ex, k_p, tr_p, cov_ex, lambda_h=torch.ones(1), mu_threshold=mu_p,
            b_cap=4, priority_mode="P2", tie_keep_frac=tf_p, tie_ratio=(tn_p, td_p),
        )
        fr_sp, ro_sp, lsc_sp = select_dual_threshold_frontier_v80(
            qs_sp, k_p, tr_p, cov_sp, lambda_h=torch.ones(1), mu_threshold=mu_p,
            b_cap=4, priority_mode="P2", tie_keep_frac=tf_p, tie_ratio=(tn_p, td_p),
            q_positions=qi, exact_prefix_bounds=ex_sp,
        )
        assert torch.equal(lsc_ex, lsc_sp)
        assert torch.equal(fr_ex.open_pages, fr_sp.open_pages) and torch.equal(fr_ex.open_valid, fr_sp.open_valid)
        assert int(ro_ex.sum().item()) == 1 and int(ro_sp.sum().item()) == 1
        assert fr_ex.open_pages[fr_ex.open_valid].tolist() == [1]

    # R9->R10: Multi-row sink M=1 GEMV invariance (Q=1 sampled vs Q=8 executed chunk across D=8/128, S=2/3/16!)
    from dataclasses import replace as dc_replace

    for d_h, t_n, s_n, q_val in ((128, 10, 2, 3.0 / 64.0), (128, 10, 3, 3.0 / 64.0), (8, 23, 16, 9.0 / 64.0)):
        g_s = torch.Generator().manual_seed(d_h * 100 + t_n * 10 + s_n)
        k_b = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64).repeat((t_n + 2) // 3)[:t_n].view(1, 1, t_n, 1)
        k_m = k_b.expand(1, 1, t_n, d_h).clone()
        v_m = torch.randn((1, 1, t_n, d_h), generator=g_s, dtype=torch.float64)
        q_m = torch.full((1, 1, t_n, d_h), q_val, dtype=torch.float64)
        sc_m = 1.0 / math.sqrt(float(d_h))
        tr_m = build_peeled_dyadic_tree_v80(k_m, v_m, sink_len=s_n, page_size=3, m_out=0)
        qi_m = torch.tensor([t_n - 1], dtype=torch.int64)
        cov_ms = _build_sampled_cover_v80(qi_m, local_window=1, tree=tr_m)
        qs_ms = q_m.index_select(2, qi_m) * sc_m
        ex_ms = _exact_prefix_bounds_for_indices_v80(qs_ms, k_m, qi_m, cov_ms)
        _, _, lsc_c = select_dual_threshold_frontier_v80(
            qs_ms, k_m, tr_m, cov_ms, lambda_h=torch.ones(1), mu_threshold=torch.zeros(()),
            b_cap=4, priority_mode="P2", q_positions=qi_m, exact_prefix_bounds=ex_ms,
        )
        mu_m, tf_m, tn_m, td_m = calibrate_dual_threshold_exact_v80(
            lsc_c.reshape(1, -1), target_avg_b=1.0, max_per_row=4
        )
        q0_m = ((t_n - 1) // 8) * 8
        cov_mm = build_peeled_cover_v80(q_start=q0_m, q_end=t_n, local_window=1, tree=tr_m, device=cpu)
        qs_mm = q_m[:, :, q0_m:t_n, :] * sc_m
        ex_mm = _exact_prefix_bounds_for_indices_v80(qs_mm, k_m, torch.arange(q0_m, t_n, dtype=torch.int64), cov_mm)
        assert torch.equal(ex_ms[1][:, :, 0], ex_mm[1][:, :, -1])
        t_offs: list[torch.Tensor] = []
        _ = _eval_chunked_layer_strategy_v80(
            q_m, k_m, v_m, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=s_n, local_window=1,
            page_size=3, q_chunk=8, lambda_h=torch.ones(1), mu_threshold=mu_m, tie_keep_frac=tf_m,
            tie_ratio=(tn_m, td_m), tie_offsets_out=t_offs, hlt_b_cap=4,
        )
        fr_mm, ro_mm, lsc_mm = select_dual_threshold_frontier_v80(
            qs_mm, k_m, tr_m, cov_mm, lambda_h=torch.ones(1), mu_threshold=mu_m, b_cap=4,
            priority_mode="P2", tie_keep_frac=tf_m, tie_ratio=(tn_m, td_m), tie_rank_offset=t_offs[0][q0_m],
        )
        fr_ms, ro_ms, lsc_ms = select_dual_threshold_frontier_v80(
            qs_ms, k_m, tr_m, cov_ms, lambda_h=torch.ones(1), mu_threshold=mu_m, b_cap=4,
            priority_mode="P2", tie_keep_frac=tf_m, tie_ratio=(tn_m, td_m),
            tie_rank_offset=t_offs[0].index_select(0, qi_m), q_positions=qi_m, exact_prefix_bounds=ex_ms,
        )
        assert torch.equal(lsc_mm[:, :, -1:], lsc_ms)
        assert torch.equal(fr_mm.open_pages[:, :, -1:], fr_ms.open_pages)
        assert torch.equal(fr_mm.open_valid[:, :, -1:], fr_ms.open_valid)
        assert int(ro_mm[:, :, -1:].sum().item()) == 1 and int(ro_ms.sum().item()) == 1
        assert fr_ms.open_pages[fr_ms.open_valid].tolist() == [1]
        tv_m = _compute_sampled_routing_tv_v80(
            q_m, k_m, q_m, k_m, v_m, strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=s_n,
            local_window=1, page_size=3, sample_q=1, lambda_h=torch.ones(1), mu_threshold=mu_m,
            tie_keep_frac=tf_m, tie_ratio=(tn_m, td_m), hlt_tie_offsets=t_offs[0], hlt_b_cap=4,
        )
        nr_m = _compute_needle_mass_ratio_v80(
            q_m, k_m, v_m, torch.tensor([s_n]), strategy="unified_hub_hlt", b_bar=1, m_out_p2=0, sink_len=s_n,
            local_window=1, page_size=3, lambda_h=torch.ones(1), mu_threshold=mu_m,
            tie_keep_frac=tf_m, tie_ratio=(tn_m, td_m), hlt_tie_offsets=t_offs[0], hlt_b_cap=4,
        )
        fr_ex_last = dc_replace(
            fr_mm,
            q_start=t_n - 1,
            q_end=t_n,
            closed_nodes=fr_mm.closed_nodes[:, :, -1:],
            closed_valid=fr_mm.closed_valid[:, :, -1:],
            closed_lo=fr_mm.closed_lo[:, :, -1:],
            closed_width=fr_mm.closed_width[:, :, -1:],
        )
        x_last = torch.matmul(qs_ms, k_m.transpose(-1, -2))
        causal_last = torch.ones((1, 1, 1, t_n), dtype=torch.bool)
        p_dn_last = torch.softmax(x_last, dim=-1)
        y_ex_last = _eval_fitted_scores_on_tokens_v80(x_last, causal_last, tr_m, fr_ex_last)
        p_ex_last = torch.softmax(y_ex_last, dim=-1)
        tv_exec = float((0.5 * (p_ex_last - p_dn_last).abs().sum(dim=-1)).mean().item())
        nr_exec = float((p_ex_last[0, 0, 0, s_n] / p_dn_last[0, 0, 0, s_n]).item())
        assert tv_m == tv_exec and nr_m == nr_exec
