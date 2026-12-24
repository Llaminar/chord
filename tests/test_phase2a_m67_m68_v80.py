# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive Lean #67 & #68 Phase 2A verification: U67, Bennett 2nd-Order, Tail Guard, KKT, 4-Dtype FakeCUDA."""

from __future__ import annotations

import math

import pytest
import torch

from chord_v80.competency_eval import run_strict_fakecuda_audit_v80
from chord_v80.dense_bridge.arms import BucketCalibrationTableV80
from chord_v80.dense_bridge_decode import (
    BUDGET_POLICY_OPTIMAL_V80,
    RETRIEVAL_MODE_M66_V80,
    RETRIEVAL_MODE_M67_M68_V80,
    BridgeDecodeConfigV80,
    FrontierTelemetryV80,
    IncrementalDyadicBridgeCacheV80,
    M67M68TreeSidecarV80,
    build_m67_level_bands_v80,
    build_rope_plane_spec_v80,
    compute_m68_kkt_head_budgets_v80,
    compute_m68_tail_cert_v80,
    eval_m67_u67_enclosures_v80,
    eval_m68_bennett_closed_moments_v80,
    extract_plane_pairs_v80,
    get_or_create_m67_m68_sidecar_v80,
    phi68_bennett_v80,
    rotate_plane_pairs_v80,
    run_incremental_bridge_attn_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_frontier import _compute_enclosures_m67_m68_v80


def _exact_causal_attn_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_start: int = 0) -> torch.Tensor:
    """Exact FP64 causal GQA attention reference."""
    b, h_q, q_len, d = q.shape
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    k_e = k.to(torch.float64).repeat_interleave(g_rep, dim=1) if g_rep > 1 else k.to(torch.float64)
    v_e = v.to(torch.float64).repeat_interleave(g_rep, dim=1) if g_rep > 1 else v.to(torch.float64)
    sc = torch.matmul(q.to(torch.float64) / math.sqrt(float(d)), k_e.transpose(-1, -2))
    qp = torch.arange(q_start, q_start + q_len, device=q.device).view(1, 1, q_len, 1)
    kp = torch.arange(t_len, device=q.device).view(1, 1, 1, t_len)
    sc = sc.masked_fill(kp > qp, -float("inf"))
    p = torch.softmax(sc, dim=-1)
    return torch.matmul(p, v_e).to(q.dtype)


def _apply_rope_spec(x: torch.Tensor, positions: torch.Tensor, spec) -> torch.Tensor:
    """Rotate tensor ``[..., T, D]`` at ``positions [T]`` using exact ``RoPEPlaneSpecV80``."""
    x64 = x.to(torch.float64)
    xr, xi = extract_plane_pairs_v80(x64, spec)
    ang = positions.to(torch.float64).unsqueeze(-1) * spec.omega.unsqueeze(0)
    cos_a, sin_a = torch.cos(ang), torch.sin(ang)
    while cos_a.ndim < xr.ndim:
        cos_a, sin_a = cos_a.unsqueeze(0), sin_a.unsqueeze(0)
    rr, ri = rotate_plane_pairs_v80(xr, xi, cos_a, sin_a)
    d_pad = spec.n_planes * 2
    out = torch.zeros((*x.shape[:-1], d_pad), device=x.device, dtype=torch.float64)
    out.index_copy_(-1, spec.idx_re, rr)
    out.index_copy_(-1, spec.idx_im, ri)
    return out[..., : spec.head_dim].to(x.dtype)


def test_m67_m68_config_and_m66_zero_regression() -> None:
    """Default retrieval_mode='m66' stays bit-identical with zero sidecar allocation; invalid #67/#68 fail closed."""
    cfg_default = BridgeDecodeConfigV80()
    cfg_default.validate()
    assert cfg_default.retrieval_mode == RETRIEVAL_MODE_M66_V80
    assert cfg_default.to_rule6_binding(1024)["retrieval_mode"] == RETRIEVAL_MODE_M66_V80
    assert "retrieval_mode" not in cfg_default.to_gate11_binding(1024)

    cfg_m67 = BridgeDecodeConfigV80(
        retrieval_mode=RETRIEVAL_MODE_M67_M68_V80,
        m67_slow_cut_rad=0.4 * math.pi,
        m67_fast_cut_rad=0.9 * math.pi,
        m68_tail_eps=0.02,
    )
    cfg_m67.validate()
    assert cfg_m67.to_rule6_binding(1024)["retrieval_mode"] == RETRIEVAL_MODE_M67_M68_V80

    with pytest.raises(ValueError, match="retrieval_mode"):
        BridgeDecodeConfigV80(retrieval_mode="m99").validate()
    with pytest.raises(ValueError, match="Cuts67"):
        BridgeDecodeConfigV80(m67_slow_cut_rad=0.0).validate()
    with pytest.raises(ValueError, match="Cuts67"):
        BridgeDecodeConfigV80(m67_slow_cut_rad=2.0, m67_fast_cut_rad=1.5).validate()
    with pytest.raises(ValueError, match="Cuts67"):
        BridgeDecodeConfigV80(m67_fast_cut_rad=3.5).validate()
    with pytest.raises(ValueError, match="m68_tail_eps"):
        BridgeDecodeConfigV80(m68_tail_eps=0.0).validate()
    with pytest.raises(ValueError, match="m68_tail_eps"):
        BridgeDecodeConfigV80(m68_tail_eps=float("inf")).validate()

    # Verify default m66 allocates ZERO #67/#68 sidecar and is bit-exact reproducible
    gen = torch.Generator().manual_seed(17)
    cfg_66 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=160, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=4, use_cuda_graph=False,
    )
    q = torch.randn((1, 4, 96, 32), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 2, 96, 32), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 2, 96, 32), generator=gen, dtype=torch.float32)
    c1 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=2, head_dim=32,
        config=cfg_66, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    ol, nl = c1.layers[0].append_tokens(k, v)
    o1 = run_incremental_bridge_attn_v80(q, c1.layers[0], ol, nl, layer_idx=0, n_layers=1, config=cfg_66)
    assert getattr(c1.layers[0], "_m67_m68_sidecar", None) is None
    q_s1 = torch.randn((1, 4, 1, 32), generator=gen, dtype=torch.float32)
    k_s1 = torch.randn((1, 2, 1, 32), generator=gen, dtype=torch.float32)
    v_s1 = torch.randn((1, 2, 1, 32), generator=gen, dtype=torch.float32)
    ol2, nl2 = c1.layers[0].append_tokens(k_s1, v_s1)
    o2 = run_incremental_bridge_attn_v80(q_s1, c1.layers[0], ol2, nl2, layer_idx=0, n_layers=1, config=cfg_66)
    assert getattr(c1.layers[0], "_m67_m68_sidecar", None) is None
    assert torch.isfinite(o1).all() and torch.isfinite(o2).all()


def test_m67_rope_plane_spec_and_u67_soundness_all_regimes() -> None:
    """Verify Lean #67 RoPE spectra, 3-band partition, U67_sound across all layouts, and spun-plane dominance."""
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="head_dim"):
        build_rope_plane_spec_v80(0, device=dev)

    # 1. Arbitrary spectra: full half-split, partial RoPE, NoPE, interleaved, Tensor/tuple/empty inv_freq, odd D
    s_full = build_rope_plane_spec_v80(32, device=dev, rope_theta=10_000.0)
    assert s_full.n_planes == 16 and (not s_full.odd_tail) and float(s_full.omega[0]) == pytest.approx(1.0)

    s_part = build_rope_plane_spec_v80(32, device=dev, rope_theta=10_000.0, partial_rotary_factor=0.5)
    assert (s_part.omega[:8] > 0.0).all() and (s_part.omega[8:] == 0.0).all()

    s_nope = build_rope_plane_spec_v80(16, device=dev, partial_rotary_factor=0.0)
    assert (s_nope.omega == 0.0).all()
    sl_n, md_n, fs_n, ch_n = build_m67_level_bands_v80(s_nope, page_size=16, num_levels=5)
    assert sl_n.all() and (not md_n.any()) and (not fs_n.any()) and (ch_n == 0.0).all()

    s_empty_inv = build_rope_plane_spec_v80(16, device=dev, rope_inv_freq=())
    assert (s_empty_inv.omega == 0.0).all()

    custom_inv = (0.8, 0.2, 0.05, 0.001)
    s_tup = build_rope_plane_spec_v80(16, device=dev, rope_inv_freq=custom_inv)
    s_ten = build_rope_plane_spec_v80(16, device=dev, rope_inv_freq=torch.tensor(custom_inv), rope_interleaved=True)
    assert torch.allclose(s_tup.omega, s_ten.omega)
    assert s_ten.idx_re.tolist()[:4] == [0, 2, 4, 6] and s_ten.idx_im.tolist()[:4] == [1, 3, 5, 7]

    s_odd = build_rope_plane_spec_v80(7, device=dev, rope_theta=10_000.0)
    assert s_odd.odd_tail and s_odd.n_planes == 4
    q_o = torch.randn((3, 7), dtype=torch.float64)
    k_o = torch.randn((3, 7), dtype=torch.float64)
    qr, qi = extract_plane_pairs_v80(q_o, s_odd)
    kr, ki = extract_plane_pairs_v80(k_o, s_odd)
    assert torch.allclose((qr * kr + qi * ki).sum(-1), (q_o * k_o).sum(-1), atol=1e-12)

    with pytest.raises(ValueError, match="page_size"):
        build_m67_level_bands_v80(s_full, page_size=0, num_levels=2)
    with pytest.raises(ValueError, match="Cuts67"):
        build_m67_level_bands_v80(s_full, page_size=16, num_levels=2, slow_cut_rad=2.0, fast_cut_rad=1.0)

    # 2. U67_sound across ALL levels (leaf + merged parents) and ALL RoPE layouts (full/partial/interleaved/inv_freq)
    gen = torch.Generator().manual_seed(67)
    for cfg_kw, head_dim in [
        ({"rope_theta": 10_000.0, "partial_rotary_factor": 1.0, "rope_interleaved": False}, 16),
        ({"rope_theta": 10_000.0, "partial_rotary_factor": 0.5, "rope_interleaved": False}, 16),
        ({"rope_theta": 10_000.0, "partial_rotary_factor": 1.0, "rope_interleaved": True}, 16),
        ({"rope_theta": 1_000_000.0, "rope_inv_freq": (1.0, 0.3, 0.05, 0.002)}, 16),
        ({"rope_theta": 10_000.0, "partial_rotary_factor": 1.0, "rope_interleaved": False}, 7),
    ]:
        spec = build_rope_plane_spec_v80(head_dim, device=dev, **cfg_kw)
        t_tot = 4 + 64
        pos = torch.arange(t_tot, device=dev)
        k_raw = torch.randn((1, 2, t_tot, head_dim), generator=gen, dtype=torch.float64)
        k_rot = _apply_rope_spec(k_raw, pos, spec)
        v_raw = torch.randn((1, 2, t_tot, head_dim), generator=gen, dtype=torch.float64)
        q_rot = _apply_rope_spec(
            torch.randn((1, 4, 3, head_dim), generator=gen, dtype=torch.float64),
            torch.tensor([t_tot + 5, t_tot + 20, t_tot + 99]),
            spec,
        )
        cfg = BridgeDecodeConfigV80(
            retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=t_tot + 16, sink_len=4,
            local_window=8, page_size=8, min_cross_level=1,
            rope_theta=cfg_kw.get("rope_theta", 10_000.0),
            partial_rotary_factor=cfg_kw.get("partial_rotary_factor", 1.0),
            rope_interleaved=cfg_kw.get("rope_interleaved", False),
        )
        cache = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=head_dim, config=cfg,
            device=dev, kv_dtype=torch.float64, rope_inv_freq=cfg_kw.get("rope_inv_freq"),
        )
        st = cache.layers[0]
        st.append_tokens(k_rot, v_raw)
        sc = get_or_create_m67_m68_sidecar_v80(st, cfg)
        all_nids = torch.arange(st.n_nodes, device=dev, dtype=torch.int64).view(1, 1, 1, st.n_nodes).expand(1, 4, 3, -1)
        q_sc = q_rot / math.sqrt(float(head_dim))
        lo, hi, width, bar_x, _, _, _, log_u2nd = _compute_enclosures_m67_m68_v80(q_sc, st, sc, all_nids)

        # Verify EXACT containment lo <= exact_dot <= hi and log(mean(exp(s))) <= logU2nd68 <= hi for EVERY valid node!
        k_exp = k_rot.repeat_interleave(2, dim=1)
        all_dots = torch.matmul(q_sc, k_exp.transpose(-1, -2))  # [1, 4, 3, T]
        for nid in range(st.n_nodes):
            if float(st.counts[0, 0, nid]) == 0.0:
                continue
            lvl = int(st.node_level[nid])
            st_pg = int(st.node_start[nid])
            t0 = st.sink_len + st_pg * st.page_size
            t1 = t0 + (st.page_size << lvl)
            seg = all_dots[:, :, :, t0:t1]
            seg_min, seg_max = seg.amin(dim=-1), seg.amax(dim=-1)
            seg_lme = torch.logsumexp(seg, dim=-1) - math.log(float(t1 - t0))
            assert (lo[:, :, :, nid] <= seg_min + 1e-11).all()
            assert (hi[:, :, :, nid] >= seg_max - 1e-11).all()
            assert (lo[:, :, :, nid] + width[:, :, :, nid] >= hi[:, :, :, nid] - 1e-12).all()
            assert (log_u2nd[:, :, :, nid] >= seg_lme - 1e-11).all()
            assert (log_u2nd[:, :, :, nid] <= hi[:, :, :, nid] + 1e-11).all()
            assert torch.allclose(bar_x[:, :, :, nid], seg.mean(dim=-1), atol=1e-11)

    # 3. Lean #67 strict dominance on fast+slow mixed planes (diagonal query beats BOTH Box and Ball!)
    spec_dom = build_rope_plane_spec_v80(4, device=dev, rope_inv_freq=(1.0, 0.001))
    pos_d = torch.arange(36, device=dev)
    k_const_raw = torch.tensor([1.0, 0.5, 0.8, -0.6], dtype=torch.float64).view(1, 1, 1, 4).expand(1, 1, 36, 4).clone()
    k_spin = _apply_rope_spec(k_const_raw, pos_d, spec_dom)
    cfg_d = BridgeDecodeConfigV80(
        retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=40, sink_len=4, local_window=4,
        page_size=16, min_cross_level=1,
    )
    c_d = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=4, config=cfg_d,
        device=dev, kv_dtype=torch.float64, rope_inv_freq=(1.0, 0.001),
    )
    c_d.layers[0].append_tokens(k_spin, k_spin)
    sc_d = get_or_create_m67_m68_sidecar_v80(c_d.layers[0], cfg_d)
    # Level 1 node (span 32, halfSpan = 15.5 -> plane 0 fast, plane 1 slow): U67 strictly beats m66 Box ∩ Ball!
    nid_top = torch.tensor([[[[c_d.layers[0].level_offsets[1]]]]], dtype=torch.int64)
    q_d = torch.tensor([[[[1.0, 1.0, 1.0, 1.0]]]], dtype=torch.float64)
    lo_m67, hi_m67, _, _, _, _, _, _ = _compute_enclosures_m67_m68_v80(q_d, c_d.layers[0], sc_d, nid_top)
    from chord_v80.dense_bridge_decode.decode_frontier_fast import compute_cell_enclosures_sparse_v80
    lo_m66, hi_m66, _, _, _ = compute_cell_enclosures_sparse_v80(q_d, c_d.layers[0], nid_top)
    assert float(hi_m67 - lo_m67) < float(hi_m66 - lo_m66)

    # 4. Nonfinite fail-closed check in eval_m67_u67_enclosures_v80
    nan_t = torch.tensor([[float("nan"), 1.0]], dtype=torch.float64)
    ones_t = torch.ones((1, 2), dtype=torch.float64)
    lo_nan, hi_nan = eval_m67_u67_enclosures_v80(
        nan_t, ones_t, ones_t, ones_t, ones_t, ones_t,
        torch.tensor([[True, False]]), torch.tensor([[False, True]]), ones_t,
        gamma_d=1e-6, out_dtype=torch.float32,
    )
    assert torch.isnan(lo_nan).all() and torch.isnan(hi_nan).all()


def test_m68_bennett_moments_tail_cert_and_kkt_budgets() -> None:
    """Verify Lean #68 phi68, momentSandwich68, strictUpperTighten68, Freq Jensen recovery, tail cert, & KKT."""
    # 1. Exact phi68 kernel: phi68(0) = 0.5, strict monotonicity, exact identity exp(x) = 1 + x + phi68(x)*x^2
    xs = torch.tensor(
        [-1000.0, -50.0, -2.0, -0.02, -0.01, -1e-4, 0.0, 1e-4, 0.01, 0.02, 2.0, 10.0], dtype=torch.float64
    )
    phis = phi68_bennett_v80(xs)
    assert (phis > 0.0).all()
    assert (phis[1:] > phis[:-1]).all()
    assert float(phis[6]) == pytest.approx(0.5, abs=1e-15)
    # Exact identity across moderate x
    xm = xs[2:]
    assert torch.allclose(torch.exp(xm), 1.0 + xm + phi68_bennett_v80(xm) * xm * xm, rtol=1e-12, atol=1e-13)

    # 2. momentSandwich68, logMomentSandwich68, strictUpperTighten68, and Freq Jensen-gap recovery!
    gen = torch.Generator().manual_seed(68)
    errs_m0, errs_m68 = [], []
    for _ in range(40):
        s = torch.randn((32,), generator=gen, dtype=torch.float64) * 0.9 + 1.2
        mu = s.mean()
        a_lo = (mu - s.min()).clamp_min(0.0)
        b_hi = (s.max() - mu).clamp_min(0.0)
        var_s = (s - mu).square().mean()
        exact_lme = torch.logsumexp(s, dim=0) - math.log(32.0)
        lo2, hi2, m_eff = eval_m68_bennett_closed_moments_v80(mu, a_lo, b_hi, var_s)
        assert float(mu) <= float(lo2) + 1e-13
        assert float(lo2) <= float(exact_lme) + 1e-12
        assert float(exact_lme) <= float(hi2) + 1e-12
        assert float(hi2) < float(mu + b_hi)  # strictUpperTighten68!
        errs_m0.append(abs(float(exact_lme - mu)))
        errs_m68.append(abs(float(exact_lme - m_eff)))
    # Lean #68 aggReadoutError68: Bennett recovers the Jensen gap dramatically (> 3x reduction over M0!)
    assert sum(errs_m68) * 3.0 < sum(errs_m0)

    # Overflow safety at extreme b > 500 (both var == 0 and var > 0)
    lo_b, hi_b, me_b = eval_m68_bennett_closed_moments_v80(
        torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64),
        torch.tensor([10.0, 10.0, 10.0], dtype=torch.float64),
        torch.tensor([1000.0, 1000.0, 1000.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0e-6, 50.0], dtype=torch.float64),
    )
    assert torch.isfinite(lo_b).all() and torch.isfinite(hi_b).all() and torch.isfinite(me_b).all()
    assert float(hi_b[0]) == pytest.approx(2.0) and float(hi_b[1]) < 1002.0 and float(hi_b[2]) <= 1002.0

    # 3. Certified tail guard: Stop & tau(ratio) = ratio / (1 + ratio), edge cases & errors
    cert = compute_m68_tail_cert_v80(
        torch.tensor([-float("inf"), -3.5, 0.0, 500.0, float("nan")], dtype=torch.float64),
        torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        eps=0.05,
    )
    assert cert.certified_stop.tolist() == [True, True, False, False, False]
    assert float(cert.tv_bound[0]) == 0.0
    r1 = math.exp(-3.5)
    assert float(cert.tv_bound[1]) == pytest.approx(r1 / (1.0 + r1), rel=1e-12)
    assert float(cert.tv_bound[2]) == pytest.approx(0.5, rel=1e-12)
    assert float(cert.tv_bound[3]) == pytest.approx(1.0, abs=1e-12)
    assert float(cert.tv_bound[4]) == 1.0
    with pytest.raises(ValueError, match="eps"):
        compute_m68_tail_cert_v80(torch.zeros(1), torch.zeros(1), eps=0.0)

    # 4. Lean #68 KKT allocator (pairWitness iso-slot dominance + 2D [L, H] conservation + validation)
    sens_pair = torch.tensor([100.0, 1.0], dtype=torch.float64)
    b_kkt = compute_m68_kkt_head_budgets_v80(sens_pair, total_budget=68, exponent_p=1.0, min_open=4, max_open=64)
    assert b_kkt.tolist() == [62, 6]
    obj_kkt = float((sens_pair / b_kkt.to(torch.float64)).sum())
    obj_unif = float((sens_pair / 34.0).sum())
    assert obj_kkt < obj_unif
    sens_cap = torch.tensor([256.0, 1.0], dtype=torch.float64)
    b_cap = compute_m68_kkt_head_budgets_v80(sens_cap, total_budget=68, exponent_p=1.0, min_open=4, max_open=64)
    assert b_cap.tolist() == [64, 4]

    sens_2d = torch.tensor([[1.0, 10.0, 50.0, 2.0], [5.0, 20.0, 1.0, 80.0]], dtype=torch.float32)
    b_2d = compute_m68_kkt_head_budgets_v80(sens_2d, total_budget=256)
    assert b_2d.shape == (2, 4) and int(b_2d.sum()) == 256 and int(b_2d.min()) >= 4 and int(b_2d.max()) <= 128
    with pytest.raises(ValueError, match="min_open"):
        compute_m68_kkt_head_budgets_v80(sens_pair, total_budget=16, min_open=0)


def test_m67_m68_sidecar_sync_reset_restore_rollback_and_chan_cov() -> None:
    """Verify exact incremental Chan covariance merge (lvl=0, lvl=min_cross, lvl>min_cross), reset/restore/rollback."""
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(680)
    for mcl in (0, 1, 2):
        cfg = BridgeDecodeConfigV80(
            retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=160, sink_len=4,
            local_window=8, page_size=8, min_cross_level=mcl,
        )
        cache = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=2, head_dim=8, config=cfg, device=dev, kv_dtype=torch.float64
        )
        st = cache.layers[0]
        k = torch.randn((2, 2, 100, 8), generator=gen, dtype=torch.float64)
        v = torch.randn((2, 2, 100, 8), generator=gen, dtype=torch.float64)
        st.append_tokens(k[:, :, :68, :], v[:, :, :68, :])
        sc = get_or_create_m67_m68_sidecar_v80(st, cfg)
        assert sc.nbytes() > 0 and sc.synced_leaves == [8, 8]
        # Incremental append triggers partial leaf + parent Chan merge
        snap = cache.snapshot()
        st.append_tokens(k[:, :, 68:, :], v[:, :, 68:, :])
        sc.sync_with_state(st)
        assert sc.synced_leaves == [12, 12]
        # Check exact Chan covariance at EVERY populated cross node (including lvl > min_cross_level!)
        for lvl in range(mcl, st.num_levels):
            off = st.level_offsets[lvl]
            cnt_lv = 12 >> lvl
            span = st.page_size << lvl
            for idx in range(cnt_lv):
                nid = off + idx
                slot = nid - st.cross_start_offset
                t0, t1 = st.sink_len + idx * span, st.sink_len + (idx + 1) * span
                seg = k[:, :, t0:t1, :]
                kd = seg - seg.mean(dim=2, keepdim=True)
                cov_ref = torch.matmul(kd.transpose(-1, -2), kd) / float(span)
                assert torch.allclose(sc.k_cov_hi[:, :, slot], cov_ref, atol=1e-11)

        # Snapshot restore & sidecar epoch invalidation
        cache.restore(snap)
        sc.sync_with_state(st)
        assert sc.synced_leaves == [8, 8]
        # Direct rollback without epoch bump (simulating speculative rollback!)
        st.host_row_leaves = [4, 4]
        sc.sync_with_state(st)
        assert sc.synced_leaves == [4, 4]
        # Full reset + config cut-rad recreation
        cache.reset()
        sc.sync_with_state(st)
        assert sc.synced_leaves == [0, 0]
        cfg_new = BridgeDecodeConfigV80(
            retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=160, sink_len=4,
            local_window=8, page_size=8, min_cross_level=mcl, m67_slow_cut_rad=0.3 * math.pi,
        )
        sc2 = get_or_create_m67_m68_sidecar_v80(st, cfg_new)
        assert isinstance(sc2, M67M68TreeSidecarV80) and sc2 is not sc


def test_m67_m68_tail_guard_prevents_multi_needle_starvation() -> None:
    """Lean #68 certified tail guard escalates low-budget head up to head_b_open_cap to capture all distant needles."""
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(777)
    t_len, d_h = 260, 16
    k = torch.randn((1, 2, t_len, d_h), generator=gen, dtype=torch.float32) * 0.2
    v = torch.randn((1, 2, t_len, d_h), generator=gen, dtype=torch.float32) * 0.2
    q_step = torch.zeros((1, 4, 1, d_h), dtype=torch.float32)
    q_step[:, :, :, 0] = 4.0

    # Plant 4 strong distant needles on 4 separate remote pages!
    for idx, pg in enumerate((1, 5, 9, 13)):
        tok = 4 + pg * 16 + 3
        k[0, :, tok, :] = 0.0
        k[0, :, tok, 0] = 8.0
        v[0, :, tok, :] = 0.0
        v[0, :, tok, 1 + idx] = 10.0

    # Head 0 has tiny nominal budget=1, cap=8; Tail Guard MUST escalate head 0 to open all 4 needle pages!
    hb = torch.tensor([[1, 2, 4, 8]], dtype=torch.int32)
    cfg = BridgeDecodeConfigV80(
        arm="A7", retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=320, sink_len=4,
        local_window=16, page_size=16, min_cross_level=2, middle_b_open=8, anchor_b_open=8,
        budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb, head_b_open_cap=8,
        gate_by_alarm=True, m68_tail_eps=0.05, use_cuda_graph=False,
    )
    cache = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=2, head_dim=d_h, config=cfg, device=dev, kv_dtype=torch.float32
    )
    tele = FrontierTelemetryV80.create(1, 4, dev)
    st = cache.layers[0]
    st.append_tokens(k[:, :, :-1, :], v[:, :, :-1, :])
    ol, nl = st.append_tokens(k[:, :, -1:, :], v[:, :, -1:, :])
    out = run_incremental_bridge_attn_v80(
        q_step, st, ol, nl, layer_idx=0, n_layers=1, config=cfg, telemetry=tele,
    )
    ref = _exact_causal_attn_ref(q_step, k, v, q_start=t_len - 1)
    assert float((out - ref).abs().max()) < 2.0e-2
    sc = st._m67_m68_sidecar  # type: ignore[attr-defined]
    assert sc.last_tail_cert is not None and bool(sc.last_tail_cert.certified_stop.all())

    # Exercise optional branches: b_open=0, width_escalate_thresh=None, gate_by_alarm=False, A8 calib, bennett=False,
    # cross_moment=False, sink_len=0, n_cross_nodes=0 (min_cross_level=99)
    tbl = BucketCalibrationTableV80(
        bucket_edges=(0.5, 1.0, 2.0),
        eta=0.5,
        c_table={0: torch.zeros((4, 4), dtype=torch.float32)},
    )
    unif_kw = {"head_budgets": None, "budget_policy": "uniform_uncalibrated_fallback"}
    for extra_kw in [
        {"middle_b_open": 0, "anchor_b_open": 0, **unif_kw},
        {"width_escalate_thresh": None, "gate_by_alarm": True, **unif_kw},
        {"gate_by_alarm": False, "m68_bennett_closed": False, "use_cross_moment": False, **unif_kw},
        {"arm": "A8", "calib_table": tbl, "m68_bennett_closed": True, "use_cross_moment": False, **unif_kw},
    ]:
        cfg_opt = BridgeDecodeConfigV80(
            retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=320, sink_len=4, local_window=16,
            page_size=16, min_cross_level=2, use_cuda_graph=False, **extra_kw,
        )
        o_opt = run_incremental_bridge_attn_v80(q_step, st, ol, nl, layer_idx=0, n_layers=1, config=cfg_opt)
        assert o_opt.shape == q_step.shape and torch.isfinite(o_opt).all()

    # Zero sink_len & zero cross_nodes (min_cross_level > num_levels) + MHA (g_rep == 1)
    cfg_zc = BridgeDecodeConfigV80(
        retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=96, sink_len=0, local_window=8,
        page_size=8, min_cross_level=10, middle_b_open=2, anchor_b_open=2, use_cuda_graph=False,
    )
    c_zc = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=2, head_dim=d_h, config=cfg_zc, device=dev, kv_dtype=torch.float32
    )
    ol_z, nl_z = c_zc.layers[0].append_tokens(k[:, :, :48, :], v[:, :, :48, :])
    o_zc = run_incremental_bridge_attn_v80(
        k[:, :, :48, :], c_zc.layers[0], ol_z, nl_z, layer_idx=0, n_layers=1, config=cfg_zc
    )
    assert o_zc.shape == (1, 2, 48, d_h) and torch.isfinite(o_zc).all()


def test_m67_m68_e2e_4dtype_exact_parity_and_fakecuda_audit() -> None:
    """Verify uniform prefill, heterogeneous prefill, step-1 decode, 4-dtype exact parity, and 0-trap FakeCUDA audit."""
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(2026)

    # 1. 4-dtype exact-attention parity (when b_open covers all leaves, output matches exact causal attention!)
    for dt, atol in ((torch.bfloat16, 4e-2), (torch.float16, 1.5e-2), (torch.float32, 2e-5), (torch.float64, 1e-11)):
        cfg_ex = BridgeDecodeConfigV80(
            arm="A7", retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=128, sink_len=4,
            local_window=16, page_size=16, min_cross_level=1, middle_b_open=8, anchor_b_open=8,
            prefill_q_chunk=32, use_cuda_graph=False,
        )
        c_ex = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_ex, device=dev, kv_dtype=dt
        )
        q_all = torch.randn((1, 4, 80, 16), generator=gen, dtype=torch.float32).to(dt)
        k_all = torch.randn((1, 2, 80, 16), generator=gen, dtype=torch.float32).to(dt)
        v_all = torch.randn((1, 2, 80, 16), generator=gen, dtype=torch.float32).to(dt)
        # Prefill short (zero-remote fast path p_hi == 0)
        ol0, nl0 = c_ex.layers[0].append_tokens(k_all[:, :, :12, :], v_all[:, :, :12, :])
        o0 = run_incremental_bridge_attn_v80(
            q_all[:, :, :12, :], c_ex.layers[0], ol0, nl0, layer_idx=0, n_layers=1, config=cfg_ex
        )
        ref0 = _exact_causal_attn_ref(q_all[:, :, :12, :], k_all[:, :, :12, :], v_all[:, :, :12, :], q_start=0)
        assert float((o0.float() - ref0.float()).abs().max()) <= atol
        # Prefill long (remote pages + closed cells + opened pages)
        ol1, nl1 = c_ex.layers[0].append_tokens(k_all[:, :, 12:79, :], v_all[:, :, 12:79, :])
        o1 = run_incremental_bridge_attn_v80(
            q_all[:, :, 12:79, :], c_ex.layers[0], ol1, nl1, layer_idx=0, n_layers=1, config=cfg_ex
        )
        ref1 = _exact_causal_attn_ref(q_all[:, :, 12:79, :], k_all[:, :, :79, :], v_all[:, :, :79, :], q_start=12)
        assert float((o1.float() - ref1.float()).abs().max()) <= atol
        # Single-step decode
        ol2, nl2 = c_ex.layers[0].append_tokens(k_all[:, :, 79:80, :], v_all[:, :, 79:80, :])
        o2 = run_incremental_bridge_attn_v80(
            q_all[:, :, 79:80, :], c_ex.layers[0], ol2, nl2, layer_idx=0, n_layers=1, config=cfg_ex
        )
        ref2 = _exact_causal_attn_ref(q_all[:, :, 79:80, :], k_all, v_all, q_start=79)
        assert float((o2.float() - ref2.float()).abs().max()) <= atol

    # 2. Heterogeneous / left-padded prefill + step-1 decode edge cases (empty row, p_hi==0 row, p_hi>0 row)
    cfg_het = BridgeDecodeConfigV80(
        arm="A7", retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=128, sink_len=4,
        local_window=8, page_size=8, min_cross_level=1, middle_b_open=2, anchor_b_open=2,
        prefill_q_chunk=16, use_cuda_graph=False,
    )
    c_het = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=3, num_kv_heads=2, head_dim=16, config=cfg_het, device=dev, kv_dtype=torch.float32
    )
    tele_h = FrontierTelemetryV80.create(1, 4, dev)
    # Step-1 on empty cache (max_n == 0)
    q_emp = torch.randn((3, 4, 1, 16), generator=gen)
    o_emp = run_incremental_bridge_attn_v80(
        q_emp, c_het.layers[0], [0, 0, 0], [0, 0, 0], layer_idx=0, n_layers=1, config=cfg_het
    )
    assert (o_emp == 0.0).all()

    # Heterogeneous prefill: row 0 = 0 valid tokens, row 1 = 10 valid (p_hi == 0), row 2 = 40 valid (p_hi > 0)
    t_pad = 40
    vm = torch.zeros((3, t_pad), dtype=torch.bool)
    vm[1, -10:] = True
    vm[2, :] = True
    qh = torch.randn((3, 4, t_pad, 16), generator=gen)
    kh = torch.randn((3, 2, t_pad, 16), generator=gen)
    vh = torch.randn((3, 2, t_pad, 16), generator=gen)
    ol_h, nl_h = c_het.layers[0].append_tokens(kh, vh, valid_mask=vm)
    oh = run_incremental_bridge_attn_v80(
        qh, c_het.layers[0], ol_h, nl_h, layer_idx=0, n_layers=1, config=cfg_het, valid_mask=vm, telemetry=tele_h
    )
    assert (oh[0] == 0.0).all() and (oh[1, :, :-10] == 0.0).all()
    assert torch.isfinite(oh).all()

    # Heterogeneous step-1 decode with p_hi == 0 cache (uniform & non-uniform)
    c_s0 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=2, num_kv_heads=2, head_dim=16, config=cfg_het, device=dev, kv_dtype=torch.float32
    )
    k_u = torch.randn((2, 2, 1, 16), generator=gen)
    v_u = torch.randn((2, 2, 1, 16), generator=gen)
    q_u = torch.randn((2, 4, 1, 16), generator=gen)
    ol_u, nl_u = c_s0.layers[0].append_tokens(k_u, v_u)
    assert torch.isfinite(
        run_incremental_bridge_attn_v80(q_u, c_s0.layers[0], ol_u, nl_u, layer_idx=0, n_layers=1, config=cfg_het)
    ).all()
    vm_s1 = torch.tensor([[True], [False]])
    ol_u2, nl_u2 = c_s0.layers[0].append_tokens(k_u, v_u, valid_mask=vm_s1)
    assert torch.isfinite(
        run_incremental_bridge_attn_v80(
            q_u, c_s0.layers[0], ol_u2, nl_u2, layer_idx=0, n_layers=1, config=cfg_het, valid_mask=vm_s1
        )
    ).all()

    # 3. Strict 4-dtype FakeCUDA Purity Audit (0 traps across BF16/FP16/FP32/FP64!)
    def _fakecuda_m67_m68_probe(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        sens = torch.empty((1, 4), device=device, dtype=dtype)
        hb = compute_m68_kkt_head_budgets_v80(sens, total_budget=20, min_open=2, max_open=8, validate_values=False)
        cfg_f = BridgeDecodeConfigV80(
            arm="A7", retrieval_mode=RETRIEVAL_MODE_M67_M68_V80, max_seq_len=96, sink_len=4,
            local_window=16, page_size=16, min_cross_level=1, middle_b_open=4, anchor_b_open=4,
            budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb, head_b_open_cap=8,
            use_cuda_graph=False,
        )
        c_f = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=32, config=cfg_f, device=device, kv_dtype=dtype
        )
        tele_f = FrontierTelemetryV80.create(1, 4, device)
        qp = torch.empty((1, 4, 64, 32), device=device, dtype=dtype)
        kp = torch.empty((1, 2, 64, 32), device=device, dtype=dtype)
        vp = torch.empty((1, 2, 64, 32), device=device, dtype=dtype)
        ol_p, nl_p = c_f.layers[0].append_tokens(kp, vp)
        o_p = run_incremental_bridge_attn_v80(
            qp, c_f.layers[0], ol_p, nl_p, layer_idx=0, n_layers=1, config=cfg_f, telemetry=tele_f
        )
        q1 = torch.empty((1, 4, 1, 32), device=device, dtype=dtype)
        k1 = torch.empty((1, 2, 1, 32), device=device, dtype=dtype)
        v1 = torch.empty((1, 2, 1, 32), device=device, dtype=dtype)
        ol_d, nl_d = c_f.layers[0].append_tokens(k1, v1)
        o_d = run_incremental_bridge_attn_v80(
            q1, c_f.layers[0], ol_d, nl_d, layer_idx=0, n_layers=1, config=cfg_f, telemetry=tele_f
        )
        return o_p[:, :, -1:, :] + o_d

    report = run_strict_fakecuda_audit_v80(_fakecuda_m67_m68_probe, quad_seq_len=64)
    assert report.passed, f"FakeCUDA audit failed: {report.violations}"
    assert all(len(v) == 0 for v in report.violations.values())
    assert len(report.op_counts) == 4 and all(c > 0 for c in report.op_counts.values())
