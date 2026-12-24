# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean Module #66 unit tests: clipped secant-minimax tilt, additive slow-band, coupled key-ball & Best-First B&B."""

from __future__ import annotations

import math

import pytest
import torch

from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import dual_priority_select_per_head_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import frontier_workspace_dims_v80
from chord_v80.phase2b_megakernel.config import (
    Phase2BMegakernelConfigV80,
    compute_rope_cos_sin_half_v80,
    estimate_phase2b_memory_and_roofline_v80,
)
from chord_v80.phase2b_megakernel.key_envelope import (
    build_key_envelope_basis_v80,
    compute_leaf_key_envelope_v80,
    eval_clipped_secant_tilt_v80,
    eval_lean_m66_u_bound_v80,
    merge_key_envelope_v80,
)
from chord_v80.phase2b_megakernel.megakernel_ops import (
    Phase2BLayerWeightsV80,
    _sparse_projected_attn_ref_v80,
    run_phase2b_layer_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import ProjectedDyadicStateV80


def test_m66_clipped_secant_minimax_tv_worse_and_floor() -> None:
    """Verify Lean #66 clippedMinimax66, tvWorse66 witness, affineTilt66 overflow safety, and 1/64 floor."""
    # Exact tvWorse66 witness: 4-token cell (-1, 1/3, 1/3, 1/3) -> a=1, h=1/3, w=4/3
    cnt = torch.tensor([4.0], dtype=torch.float64)
    lo = torch.tensor([-1.0], dtype=torch.float64)
    bx = torch.tensor([0.0], dtype=torch.float64)
    w = torch.tensor([4.0 / 3.0], dtype=torch.float64)
    b_star = eval_clipped_secant_tilt_v80(cnt, lo, bx, w)
    b64 = 63.0 / 64.0
    p_true = 1.0 / (1.0 + 3.0 * math.exp(4.0 / 3.0))
    q_star = (1.0 - float(b_star.item())) / 4.0
    q_64 = (1.0 - b64) / 4.0
    assert float(b_star.item()) < b64
    assert abs(q_star - p_true) < 1.0e-12
    assert abs(q_star - p_true) < abs(q_64 - p_true)

    # Overflow/underflow safety & universal 1/64 floor across degenerate + extreme wide cells (fp32 & fp64)
    for dt in (torch.float32, torch.float64):
        a_vals = torch.tensor([0.0, 1.0e-15, 1.0e-6, 0.25, 1.0, 5.0, 50.0, 500.0, 1.0e4], dtype=dt)
        h_vals = torch.tensor([0.0, 1.0e-15, 1.0e-6, 0.25, 1.0, 5.0, 50.0, 500.0, 1.0e4], dtype=dt)
        cnt_v = torch.full_like(a_vals, 64.0)
        bx_v = torch.zeros_like(a_vals)
        lo_v = -a_vals
        w_v = a_vals + h_vals
        bs = eval_clipped_secant_tilt_v80(cnt_v, lo_v, bx_v, w_v)
        b64_v = 1.0 / ((64.0 / 63.0) * a_vals).clamp_min(1.0)
        assert bool(torch.isfinite(bs).all().item())
        assert bool((bs >= 0.0).all().item())
        assert bool((bs <= b64_v + 1.0e-6).all().item())
        assert bool((1.0 - bs * a_vals >= (1.0 / 64.0) - 1.0e-6).all().item())


def test_m66_phase2a_additive_slow_band_quota_and_1m_capacity() -> None:
    """Verify Lean #66 quota66 (additive k_low never steals k_sm) and additiveCapacity66 (<= 97 at 1M)."""
    # k=4 and k=5 with 8 candidates: k_retr=(k+1)//2, k_sm=k//2, PLUS additive k_low=1 -> k+1 selected!
    for k_base in (4, 5):
        f_cnt = 8
        pri_rt = torch.tensor([[[[10.0, 9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0]]]], dtype=torch.float64)
        pri_lo = torch.tensor([[[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99.0]]]], dtype=torch.float64)
        pri_sm = torch.tensor([[[[0.0, 0.0, 0.0, 50.0, 49.0, 1.0, 1.0, 0.0]]]], dtype=torch.float64)
        elig = torch.ones((1, 1, 1, f_cnt), dtype=torch.bool)
        starts = torch.arange(f_cnt, dtype=torch.int64).view(1, 1, 1, f_cnt)
        hk = torch.tensor([k_base], dtype=torch.int64)
        sel, _, ok = dual_priority_select_per_head_v80(
            pri_sm, pri_rt, elig, starts, k_base, hk,
            pri_slow=pri_lo, slow_active=torch.tensor(True),
        )
        assert int(sel.sum().item()) == k_base + 1
        assert int(ok.sum().item()) == k_base + 1
        # Both top-2 k_sm nodes (indices 3 and 4) AND top-1 slow node (index 7) survive!
        assert bool(sel[0, 0, 0, 3].item()) and bool(sel[0, 0, 0, 4].item()) and bool(sel[0, 0, 0, 7].item())

    # Exact Lean #66 policyTuple66.addClosed16 = 97 at 1M (lvl_top=16, beam_width=5, B in 1..64)
    max_cl_16 = max(frontier_workspace_dims_v80(16, b_op, 5)[1] for b_op in range(1, 65))
    max_bc_16 = max(frontier_workspace_dims_v80(16, b_op, 5)[0] for b_op in range(1, 65))
    assert max_cl_16 == 97 and max_bc_16 <= 128


def test_m66_coupled_key_ball_strict_joint_merge_and_soundness() -> None:
    """Verify Lean #66 strictJoint66 (1.4 < min(sqrt(2), 1.6)), merge66 associativity, & universal soundness."""
    # 1. Exact strictJoint66 witness: a=1, b=1, R=1, r_perp=1, cap_par=3/5 -> U_coupled = 1.4 < min(sqrt(2), 1.6)!
    q = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    w_k = torch.tensor([[[1.0], [0.0]]], dtype=torch.float64)
    anc = torch.zeros((1, 2), dtype=torch.float64)
    u_old = torch.tensor([10.0], dtype=torch.float64)
    kp_min = torch.tensor([[-1.0]], dtype=torch.float64)
    kp_max = torch.tensor([[0.6]], dtype=torch.float64)
    r_par = torch.tensor([1.0], dtype=torch.float64)
    r_perp = torch.tensor([1.0], dtype=torch.float64)
    r_full = torch.tensor([1.0], dtype=torch.float64)
    u66 = eval_lean_m66_u_bound_v80(q, w_k, anc, u_old, kp_min, kp_max, r_par, r_perp, r_full)
    assert abs(float(u66.item()) - 1.4) < 1.0e-12
    assert float(u66.item()) < min(math.sqrt(2.0), 1.6)

    # 2. Pure-device Jacobi key basis (0 torch.linalg!), merge66 exact associativity, & soundness with nonzero anchor
    g = torch.Generator().manual_seed(66)
    h_kv, d_h, r_k = 2, 16, 4
    k_samp = torch.randn((h_kv, 32, d_h), generator=g, dtype=torch.float64)
    w_jac = build_key_envelope_basis_v80(h_kv, d_h, r_k, k_samples=k_samp, dtype=torch.float64)
    gram_w = torch.matmul(w_jac.transpose(-1, -2), w_jac)
    assert torch.allclose(gram_w, torch.eye(r_k, dtype=torch.float64).unsqueeze(0).expand(h_kv, -1, -1), atol=1.0e-10)
    anc_nz = torch.randn((h_kv, d_h), generator=g, dtype=torch.float64) * 0.3

    k_leaves = torch.randn((1, h_kv, 2, 16, d_h), generator=g, dtype=torch.float64)
    kp_mn, kp_mx, rp, re, rf = compute_leaf_key_envelope_v80(
        k_leaves, w_jac, anc_nz, box_dtype=torch.bfloat16, acc_dtype=torch.float64
    )
    m_mn, m_mx, m_rp, m_re, m_rf = merge_key_envelope_v80(
        kp_mn[:, :, 0:1], kp_mn[:, :, 1:2], kp_mx[:, :, 0:1], kp_mx[:, :, 1:2],
        rp[:, :, 0:1], rp[:, :, 1:2], re[:, :, 0:1], re[:, :, 1:2], rf[:, :, 0:1], rf[:, :, 1:2],
    )
    k_union = k_leaves.reshape(1, h_kv, 1, 32, d_h)
    u_mn, u_mx, u_rp, u_re, u_rf = compute_leaf_key_envelope_v80(
        k_union, w_jac, anc_nz, box_dtype=torch.bfloat16, acc_dtype=torch.float64
    )
    assert torch.equal(m_mn, u_mn) and torch.equal(m_mx, u_mx)
    assert torch.allclose(m_rp, u_rp, atol=1.0e-12)
    assert torch.allclose(m_re, u_re, atol=1.0e-12)
    assert torch.allclose(m_rf, u_rf, atol=1.0e-12)

    # Soundness over 16 random queries: max_{t in union} <q, k_t> <= U_66 <= u_old
    for _ in range(16):
        qv = torch.randn((1, h_kv, 1, d_h), generator=g, dtype=torch.float64)
        true_max = torch.einsum("bhnd,bhntd->bhnt", qv, k_union).amax(dim=-1)
        u_inf = torch.full_like(true_max, 1.0e9)
        u_b = eval_lean_m66_u_bound_v80(
            qv, w_jac.unsqueeze(0).unsqueeze(2), anc_nz.unsqueeze(0).unsqueeze(2),
            u_inf, m_mn, m_mx, m_rp, m_re, m_rf,
        )
        assert bool((true_max <= u_b + 1.0e-10).all().item())

    # Error validation branches in key_envelope.py, config.py, and projected_moments.py
    with pytest.raises(ValueError, match="Invalid key basis dims"):
        build_key_envelope_basis_v80(0, 16, 4)
    with pytest.raises(ValueError, match="k_samples shape"):
        build_key_envelope_basis_v80(2, 16, 4, k_samples=torch.zeros((1, 8, 16)))
    with pytest.raises(ValueError, match="key_rank_r"):
        Phase2BMegakernelConfigV80(key_rank_r=0).validate()
    with pytest.raises(ValueError, match="key_rank_r"):
        Phase2BMegakernelConfigV80(key_rank_r=17).validate()
    with pytest.raises(ValueError, match="max_splits"):
        Phase2BMegakernelConfigV80(max_splits=-1).validate()
    with pytest.raises(ValueError, match="max_splits"):
        Phase2BMegakernelConfigV80(max_splits=113).validate()

    cfg = Phase2BMegakernelConfigV80(max_seq_len=64, sink_len=4, local_window=16, page_size=16, key_rank_r=4)
    with pytest.raises(ValueError, match="w_k_basis shape"):
        ProjectedDyadicStateV80(
            batch_size=1, num_kv_heads=1, head_dim=16, config=cfg, w_k_basis=torch.zeros((1, 16, 2))
        )
    with pytest.raises(ValueError, match="k_anchor shape"):
        ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg, k_anchor=torch.zeros((2, 16)))
    rep = estimate_phase2b_memory_and_roofline_v80(config=Phase2BMegakernelConfigV80(max_seq_len=32768))
    assert rep.fits_24gb_l4 and rep.launches_per_layer == 2


def test_m66_global_best_first_beats_arbitrary_lockstep_beam_example66() -> None:
    """Verify Lean #66 example66: 6 phantom-corner distractor parents collapse, Global Best-First rescues needle!"""
    # Construct 16 remote pages (8 lvl-1 parents):
    # - Parents 0..5 (6 distractors > beam_width=4!): left child (+10, 0, ...) and right child (0, +10, ...)
    #   Wait: with q = (1, 1, 0, ...), every true key in parents 0..5 has <q, k> <= 10,
    #   yet AABB parent corner is (+10, +10) -> U_AABB = 20! When split, each child collapses to 10!
    # - Parent 7 (page 15): contains needle key (7, 7, 0, ...) -> true score 14 > 10, parent U = 14 < 20!
    # Lockstep beam=4 would permanently evict Parent 7 behind the 6 distractors; Global Best-First rescues it!
    d_h = 16
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=320, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        b_open=2, beam_width=4, rank_r=4, key_rank_r=4, max_splits=64,
        force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=d_h, config=cfg, kv_dtype=torch.float32)
    t_tot = 4 + 16 * 16 + 16  # 276 tokens -> 16 remote pages!
    k = torch.zeros((1, 1, t_tot, d_h), dtype=torch.float32)
    v = torch.zeros((1, 1, t_tot, d_h), dtype=torch.float32)
    for par in range(6):
        t_left = 4 + (2 * par) * 16
        t_right = 4 + (2 * par + 1) * 16
        k[0, 0, t_left : t_left + 16, 0] = 10.0
        k[0, 0, t_right : t_right + 16, 1] = 10.0
        v[0, 0, t_left : t_right + 16, 2] = -3.0
    # Needle in page 15 (parent 7, right child): true score 18.0 > 10.0 (< 20.0 AABB phantom!), value +9.0 on dim 3
    t_ndl = 4 + 15 * 16 + 5
    k[0, 0, t_ndl, 0] = 9.0
    k[0, 0, t_ndl, 1] = 9.0
    v[0, 0, t_ndl, 3] = 9.0
    st.append_tokens(k, v)

    q_sc = torch.zeros((1, 1, 1, d_h), dtype=torch.float32)
    q_sc[0, 0, 0, 0] = 1.0
    q_sc[0, 0, 0, 1] = 1.0
    out_sp = _sparse_projected_attn_ref_v80(q_sc, k, v, st, t_tot - 1, t_tot, cfg, 1)
    # Exact attention reference
    sc_ex = torch.matmul(k[0, 0], q_sc[0, 0, 0])
    out_ex = torch.matmul(torch.softmax(sc_ex, dim=0), v[0, 0])
    # Needle dominates softmax -> dim 3 must match exact closely (would be ~0 if evicted!)
    assert float(out_ex[3].item()) > 4.0
    assert float((out_sp[0, 0, 0] - out_ex).abs().max().item()) < 5.0e-2

    # 4-dtype FakeCUDA check with Global Best-First + coupled key-ball (0 traps!)
    from torch._subclasses.fake_tensor import FakeTensorMode

    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        acc = torch.float64 if dt == torch.float64 else torch.float32
        with FakeTensorMode():
            dev = torch.device("cuda")
            cfg_f = Phase2BMegakernelConfigV80(
                max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
                b_open=2, rank_r=4, key_rank_r=4, max_splits=16, force_sparse=True,
                acc_dtype=acc, proj_dtype=acc, use_cuda_megakernel=False, use_cuda_graph=False,
            )
            st_f = ProjectedDyadicStateV80(
                batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_f, device=dev, kv_dtype=dt
            )
            w_f = Phase2BLayerWeightsV80(
                rms_attn_w=torch.ones((16,), device=dev, dtype=dt),
                w_qkv=torch.zeros((48, 16), device=dev, dtype=dt),
                b_qkv=None,
                w_o=torch.zeros((16, 16), device=dev, dtype=dt),
                rms_mlp_w=torch.ones((16,), device=dev, dtype=dt),
                w_gate=torch.zeros((32, 16), device=dev, dtype=dt),
                w_up=torch.zeros((32, 16), device=dev, dtype=dt),
                w_down=torch.zeros((16, 32), device=dev, dtype=dt),
                num_q_heads=1, num_kv_heads=1, head_dim=16,
            )
            x_f = torch.zeros((1, 68, 16), device=dev, dtype=dt)
            c_f, s_f = compute_rope_cos_sin_half_v80(torch.arange(68, device=dev), 16)
            y_f = run_phase2b_layer_v80(x_f, w_f, st_f, c_f, s_f, cfg_f)
            assert y_f.shape == (1, 68, 16) and y_f.dtype == dt and y_f.device.type == "cuda"


def test_m66_audit_p1_to_p5_regressions_v80() -> None:
    """Lock down Astra #2718 P1-P5 runtime proof-to-code fixes (direct residual, W check, 128 cap, partial RoPE)."""
    import pytest

    from chord_v80.phase2b_megakernel.cuda_helpers_src import CUDA_HELPERS_SRC
    from chord_v80.phase2b_megakernel.cuda_sparse_m63_src import CUDA_SPARSE_M63_SRC
    from chord_v80.phase2b_megakernel.megakernel_ops import _apply_rope_half_v80

    # P1: warp_sum_f32 & warp_max_f32 MUST broadcast from lane 0; __grid_constant__ Phase2BTreeArgsV80 packs args
    assert "return __shfl_sync(0xffffffffu, v, 0);" in CUDA_HELPERS_SRC
    assert "struct Phase2BTreeArgsV80" in CUDA_HELPERS_SRC
    assert "CHORD_GRID_CONST" in CUDA_HELPERS_SRC
    assert "xr0 = fmaf(-z_ri, w0, xr0)" in CUDA_HELPERS_SRC
    assert "const float d0 = q0 - qr0" in CUDA_SPARSE_M63_SRC
    # P4: full frontier capacity (stride 1056 -> <=256 open, <=544 cur, <=1024 closed nodes, 0 silent drops!)
    assert "c_n < 128" in CUDA_SPARSE_M63_SRC
    assert "2048LL * 1056LL" in CUDA_SPARSE_M63_SRC

    # P2: FP32 cancellation witness k = e_0 + 2^-13 e_1 (BF16/FP32) must NOT yield r_perp = 0 or U_split < true!
    d_h = 8
    w_k = torch.zeros((1, d_h, 1), dtype=torch.float32)
    w_k[0, 0, 0] = 1.0
    anc = torch.zeros((1, d_h), dtype=torch.float32)
    k_leaf = torch.zeros((1, 1, 1, 16, d_h), dtype=torch.float32)
    k_leaf[0, 0, 0, :, 0] = 1.0
    k_leaf[0, 0, 0, 0, 1] = 2.0 ** -13
    kp_min, kp_max, r_par, r_perp, r_full = compute_leaf_key_envelope_v80(
        k_leaf, w_k, anc, box_dtype=torch.float32, acc_dtype=torch.float32
    )
    assert float(r_perp.item()) == pytest.approx(2.0 ** -13, rel=1.0e-5)
    q = torch.zeros((1, d_h), dtype=torch.float32)
    q[0, 1] = 1.0
    u66 = eval_lean_m66_u_bound_v80(
        q, w_k, anc, torch.tensor([10.0]), kp_min[0, 0], kp_max[0, 0], r_par[0, 0], r_perp[0, 0], r_full[0, 0]
    )
    assert float(u66.item()) >= (2.0 ** -13) - 1.0e-9

    # P2: non-orthonormal external w_k_basis must be rejected
    cfg_w = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, key_rank_r=2, rank_r=2,
        use_cuda_megakernel=False, use_cuda_graph=False,
    )
    bad_w = torch.ones((1, 8, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="orthonormal"):
        ProjectedDyadicStateV80(
            batch_size=1, num_kv_heads=1, head_dim=8, config=cfg_w, w_k_basis=bad_w, kv_dtype=torch.float32
        )

    # P5: partial RoPE (head_dim=64, rotary_dim=32 -> rot_half=16) rotates (0,16), leaves [32:] untouched!
    inv_p = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16.0))
    cos_p, sin_p = compute_rope_cos_sin_half_v80(torch.tensor([3]), 64, rope_inv_freq=inv_p)
    assert tuple(cos_p.shape) == (1, 16)
    t_in = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
    t_in[0, 0, 0, 0] = 1.0
    t_in[0, 0, 0, 40] = 7.0
    t_rot = _apply_rope_half_v80(t_in, cos_p, sin_p)
    assert abs(float(t_rot[0, 0, 0, 0].item()) - float(cos_p[0, 0].item())) < 1.0e-6
    assert abs(float(t_rot[0, 0, 0, 16].item()) - float(sin_p[0, 0].item())) < 1.0e-6
    assert float(t_rot[0, 0, 0, 32].item()) == 0.0
    assert float(t_rot[0, 0, 0, 40].item()) == 7.0


def test_m66_32k_rope_five_depth_no_bfs_collapse_v80() -> None:
    """Verify U_66 >= true_score at EVERY ancestor AND 5/5 32K RoPE needle recall with <=64 closed cells!"""
    from chord_v80.phase2b_megakernel.key_envelope import score_tree_nodes_m66_v80, select_m66_frontier_ref_v80

    t_len, d_h = 32768, 128
    pos = torch.arange(t_len)
    cos_h, sin_h = compute_rope_cos_sin_half_v80(pos, d_h, rope_theta=1_000_000.0)

    def _rope(x: torch.Tensor, cc: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
        hd = x.size(-1) // 2
        return torch.cat((x[..., :hd] * cc - x[..., hd:] * ss, x[..., hd:] * cc + x[..., :hd] * ss), dim=-1)

    torch.manual_seed(0)
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=t_len + 64, sink_len=4, local_window=128, page_size=16, min_cross_level=4,
        b_open=32, beam_width=4, rank_r=8, key_rank_r=8, max_splits=112,
        force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    hits = 0
    for depth in (0.1, 0.3, 0.5, 0.7, 0.9):
        st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=d_h, config=cfg, kv_dtype=torch.bfloat16)
        k_raw = torch.randn((1, 1, t_len, d_h), dtype=torch.float32) * 1.2 + torch.randn((1, 1, 1, d_h)) * 1.5
        v_raw = torch.randn((1, 1, t_len, d_h), dtype=torch.float32) * 0.5
        q_raw = torch.randn((d_h,), dtype=torch.float32)
        q_raw[:32] *= 0.25
        q_raw[64:96] *= 0.25
        q_raw = q_raw / q_raw.norm() * 10.0
        k_rot = _rope(k_raw, cos_h.view(1, 1, t_len, 64), sin_h.view(1, 1, t_len, 64))
        q_rot = _rope(q_raw.view(1, 1, 1, d_h), cos_h[-1:].view(1, 1, 1, 64), sin_h[-1:].view(1, 1, 1, 64)).view(d_h)
        q_rot = q_rot / math.sqrt(float(d_h))
        needle_pos = int(t_len * depth)
        k_rot[0, 0, needle_pos] = q_rot / q_rot.norm() * 20.0
        st.append_tokens(k_rot.to(torch.bfloat16), v_raw.to(torch.bfloat16))

        n_rem = ((t_len - 1) - cfg.local_window + 1 - cfg.sink_len) // cfg.page_size
        needle_pg = (needle_pos - cfg.sink_len) // cfg.page_size
        true_sc = float((k_rot[0, 0, needle_pos].to(torch.bfloat16).float() * q_rot).sum().item())
        qn_t = q_rot.norm()
        # Verify U_66 >= true_score at EVERY ancestor level 0..num_levels-1
        for lv in range(st.num_levels):
            idx = needle_pg >> lv
            if idx < (n_rem >> lv):
                u66, _ = score_tree_nodes_m66_v80(
                    st, 0, 0, torch.tensor([st.level_offsets[lv] + idx]), torch.tensor([lv]),
                    q_rot, qn_t, st.w_k_basis[0], st.k_anchor[0],
                )
                assert float(u66.item()) >= true_sc - 1.0e-3
        op_pg, op_val, _, cl_val = select_m66_frontier_ref_v80(
            st, 0, 0, n_rem, q_rot, qn_t, st.w_k_basis[0], st.k_anchor[0], torch.tensor(cfg.b_open),
            beam_width=cfg.beam_width, max_splits=cfg.max_splits,
        )
        opened = set(op_pg[op_val].tolist())
        assert len(opened) == cfg.b_open
        assert int(cl_val.sum().item()) <= 64
        hits += int(needle_pg in opened)
    assert hits == 5
