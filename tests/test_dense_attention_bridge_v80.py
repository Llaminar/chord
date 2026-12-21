# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, theorem-parity & B01–B14 regression test suite for ``chord_v80.dense_bridge`` (Lean #48)."""

from __future__ import annotations

import gc
import io
import json
import math
import os
import subprocess
import sys
import types
import weakref
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.attention_anatomy.corpus import MiniDenseGqaModelV80
from chord_v80.attention_anatomy.operator_decomp import discover_gqa_attention_layers_v80
from chord_v80.dense_bridge import (
    CANONICAL_BRIDGE_ARMS_V80,
    DENSE_BRIDGE_SCHEMA_V80,
    SUBQUADRATIC_BRIDGE_ARMS_V80,
    BucketCalibrationTableV80,
    build_dyadic_moment_tree_v80,
    build_per_query_cover_v80,
    can_use_triton_bridge_v80,
    clear_a9_projection_cache_v80,
    clear_bridge_cuda_graph_cache_v80,
    compact_tree_slots_v80,
    compute_band_sink_local_exact_v80,
    compute_bridge_arm_layer_output_v80,
    compute_bridge_needle_mass_v80,
    compute_cell_enclosures_v80,
    compute_dense_vs_bridge_routing_tv_chunk_v80,
    compute_exact_prefix_bounds_v80,
    default_anchor_layers_v80,
    evaluate_certificate_bounds_v80,
    evaluate_stage4_acceptance_gates_v80,
    fit_layer_bucket_calibration_v80,
    fit_model_bucket_calibration_v80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
    minimax_dyadic_bridge_attn_v80,
    minimax_fitted_score_v80,
    minimax_slope_v80,
    node_bytes_v80,
    positive_feature_state_attn_v80,
    run_chunked_minimax_bridge_v80,
    run_dense_bridge_ablation_v80,
    run_live_hf_dense_bridge_v80,
    run_self_test_v80,
    run_smoke_v80,
    select_adaptive_frontier_v80,
    verify_exact_cell_parity_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import _dual_priority_select_v80
from chord_v80.dense_bridge.arms import _build_mgs2_orthogonal_features_v80
from chord_v80.dense_bridge.diagnostics import (
    _evaluate_layer_bridge_diagnostics_v80,
    _forward_with_direct_attn_replacement_v80,
    _scalar_f64,
)
from chord_v80.dense_bridge.triton_bridge_kernels import (
    _CUDAGraphBridgeCacheV80,
    _load_triton_bridge_module_v80,
)


def _rand_qkv(
    *, b: int = 1, h_q: int = 2, h_kv: int = 1, t: int = 64, d: int = 16,
    dtype: torch.dtype = torch.float64, seed: int = 42, scale: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn((b, h_q, t, d), generator=g) * scale).to(dtype)
    k = (torch.randn((b, h_kv, t, d), generator=g) * scale).to(dtype)
    v = torch.randn((b, h_kv, t, d), generator=g).to(dtype)
    return q, k, v


def test_lean48_minimax_math_b06_b13_b14_and_self_test() -> None:
    """Verify Lean #48 math, compact slots (`B14`), Higham cancellation (`B06`), FP64 stability (`B13`) & self-test."""
    # Exact Lean `nodeBytes` & `slots` recurrence (`B14`)
    assert node_bytes_v80(64) == 17_672
    assert node_bytes_v80(128) == 68_104
    assert compact_tree_slots_v80(0) == 0
    assert compact_tree_slots_v80(18) == 34
    assert compact_tree_slots_v80(256) == 511
    with pytest.raises(ValueError, match="d_head"):
        node_bytes_v80(0)
    assert higham_gamma_v80(64, torch.float64) < higham_gamma_v80(64, torch.float32)
    assert (
        higham_gamma_v80(64, torch.float32)
        < higham_gamma_v80(64, torch.float16)
        < higham_gamma_v80(64, torch.bfloat16)
    )

    # B13: FP32 E(D) has ZERO downward steps across [0.001, 0.003] & exact L=x=0, D=5000 in FP32 and FP64!
    d_sw = torch.linspace(0.0008, 0.003, 2001, dtype=torch.float32)
    _, gap_sw = minimax_alpha_and_gap_v80(d_sw)
    assert bool((gap_sw[1:] >= gap_sw[:-1]).all().item()), "FP32 E(D) had a downward step!"
    for dt in (torch.float32, torch.float64):
        f5k = float(
            minimax_fitted_score_v80(
                torch.zeros((), dtype=dt), torch.tensor(5000.0, dtype=dt), torch.zeros((), dtype=dt)
            ).item()
        )
        assert f5k == pytest.approx(-2495.2414034, rel=1e-6)
        assert float(minimax_slope_v80(torch.tensor(0.5, dtype=dt)).item()) == pytest.approx(
            math.expm1(0.5) / 0.5, rel=1e-6
        )

    # Boolean-masked logaddexp_safe_v80 with valid flags & -inf
    a_v = torch.tensor([-float("inf"), -2.0e29, 1.0], dtype=torch.float64)
    b_v = torch.tensor([-float("inf"), -2.0e29, 2.0], dtype=torch.float64)
    la_u = logaddexp_safe_v80(a_v, b_v)
    assert torch.isneginf(la_u[0]) and float(la_u[1].item()) == pytest.approx(-2.0e29 + math.log(2.0), rel=1e-12)
    la_m = logaddexp_safe_v80(
        a_v, b_v, torch.tensor([False, True, True]), torch.tensor([False, False, True])
    )
    assert torch.isneginf(la_m[0]) and float(la_m[1].item()) == pytest.approx(-2.0e29)

    # B13: Extreme negative scores (-2e29) with all-one values -> exact 1.0 (NO -1e29 sentinel drop!)
    q_n = torch.zeros((1, 1, 32, 16), dtype=torch.float64)
    k_n = torch.zeros((1, 1, 32, 16), dtype=torch.float64)
    v_n = torch.ones((1, 1, 32, 16), dtype=torch.float64)
    q_n[:, :, :, 0] = -4.0e15
    k_n[:, :, :, 0] = 2.0e14  # score = -8e29 / 4 = -2e29!
    t_n = build_dyadic_moment_tree_v80(k_n, v_n, sink_len=4, page_size=8, acc_dtype=torch.float64)
    c_n = build_per_query_cover_v80(q_start=0, q_end=32, local_window=8, tree=t_n, device=q_n.device)
    f_n = select_adaptive_frontier_v80(q_n * 0.25, k_n, t_n, c_n, b_open=0)
    b_n = minimax_dyadic_bridge_attn_v80(q_n, k_n, v_n, t_n, c_n, f_n, return_split=True, use_cuda_graph=False)
    assert float((b_n["o_out"] - 1.0).abs().max().item()) < 1e-12
    assert bool(torch.isfinite(b_n["lse_out"]).all().item())

    # B06: Exact 64-D box dot-product cancellation witnesses (1e8 FP32, 1e16 FP64, positive AND mirrored negative!)
    for dt, mag in ((torch.float32, 1.0e8), (torch.float64, 1.0e16)):
        for sign in (1.0, -1.0):
            qc = torch.zeros((1, 1, 1, 64), dtype=dt)
            qc[0, 0, 0, 0] = 1.0
            qc[0, 0, 0, 1] = -1.0
            qc[0, 0, 0, 2] = sign
            kc = torch.zeros((1, 1, 16, 64), dtype=dt)
            kc[0, 0, :, 0] = mag
            kc[0, 0, :, 1] = mag
            kc[0, 0, 3, 2] = 1.0
            vc = torch.ones_like(kc)
            tr_c = build_dyadic_moment_tree_v80(kc, vc, sink_len=0, page_size=16, acc_dtype=dt)
            lo_c, hi_c, w_c, bx_c, _ = compute_cell_enclosures_v80(
                qc, tr_c, torch.zeros((1, 1, 1, 1), dtype=torch.int64)
            )
            true_x = float(sign)
            assert float(lo_c.item()) <= true_x <= float(hi_c.item()), f"B06 failed dt={dt} sign={sign}"
            assert float(lo_c.item()) <= 0.0 <= float(hi_c.item())
            assert float(w_c.item()) >= 0.0
            # Zero query -> exact width 0.0!
            _, _, w_z, _, _ = compute_cell_enclosures_v80(
                torch.zeros_like(qc), tr_c, torch.zeros((1, 1, 1, 1), dtype=torch.int64)
            )
            assert float(w_z.item()) == 0.0

        # B06 R3: Constant-cell dot-product cancellation `q=(1,1,1,0..), k=(M,1,-M,0..)` MUST enclose 1.0!
        qc_k = torch.zeros((1, 1, 1, 64), dtype=dt)
        qc_k[0, 0, 0, :3] = 1.0
        kc_k = torch.zeros((1, 1, 16, 64), dtype=dt)
        kc_k[0, 0, :, 0] = mag
        kc_k[0, 0, :, 1] = 1.0
        kc_k[0, 0, :, 2] = -mag
        tr_ck = build_dyadic_moment_tree_v80(kc_k, torch.ones_like(kc_k), sink_len=0, page_size=16, acc_dtype=dt)
        lo_ck, hi_ck, _, _, err_ck = compute_cell_enclosures_v80(
            qc_k, tr_ck, torch.zeros((1, 1, 1, 1), dtype=torch.int64)
        )
        assert float(lo_ck.item()) <= 1.0 <= float(hi_ck.item()) and float(err_ck.item()) > 1.0
        # B06 R4: Single-product constant cell q0=k0=1.1 MUST enclose exact real product (0.5-ULP sound)!
        q_sp = torch.zeros((1, 1, 1, 64), dtype=dt)
        k_sp = torch.zeros((1, 1, 16, 64), dtype=dt)
        q_sp[0, 0, 0, 0] = 1.1
        k_sp[0, 0, :, 0] = 1.1
        tr_sp = build_dyadic_moment_tree_v80(k_sp, torch.ones_like(k_sp), sink_len=0, page_size=16, acc_dtype=dt)
        lo_sp, hi_sp, w_sp, _, _ = compute_cell_enclosures_v80(
            q_sp, tr_sp, torch.zeros((1, 1, 1, 1), dtype=torch.int64)
        )
        from decimal import Decimal
        exact_real = Decimal.from_float(float(q_sp[0, 0, 0, 0].item())) * Decimal.from_float(
            float(k_sp[0, 0, 0, 0].item())
        )
        assert Decimal.from_float(float(lo_sp.item())) < exact_real < Decimal.from_float(float(hi_sp.item()))
        assert float(w_sp.item()) > 0.0
        # B06 R5: Underflowing constant-cell product (tiny * 2^-25 FP32 / tiny * 2^-54 FP64) MUST enclose exact > 0!
        q_uf = torch.zeros((1, 1, 1, 64), dtype=dt)
        k_uf = torch.zeros((1, 1, 16, 64), dtype=dt)
        q_uf[0, 0, 0, 0] = float(torch.finfo(dt).tiny)
        k_uf[0, 0, :, 0] = 2.0 ** (-54 if dt == torch.float64 else -25)
        tr_uf = build_dyadic_moment_tree_v80(k_uf, torch.ones_like(k_uf), sink_len=0, page_size=16, acc_dtype=dt)
        lo_uf, hi_uf, _, _, _ = compute_cell_enclosures_v80(
            q_uf, tr_uf, torch.zeros((1, 1, 1, 1), dtype=torch.int64)
        )
        ex_uf = Decimal.from_float(float(q_uf[0, 0, 0, 0].item())) * Decimal.from_float(float(k_uf[0, 0, 0, 0].item()))
        assert Decimal.from_float(float(lo_uf.item())) <= ex_uf <= Decimal.from_float(float(hi_uf.item()))
        assert float(hi_uf.item()) > 0.0
        # B06/B07 R6: MIN_SUBNORMAL 2-coord norm MUST be >= sqrt(2)*min_subnormal (no downward subnormal rounding!)
        from chord_v80.dense_bridge.minimax_math import _safe_l2_norm_v80
        ms = float(torch.nextafter(torch.zeros((), dtype=dt), torch.ones((), dtype=dt)).item())
        x_ms = torch.tensor([ms, ms], dtype=dt)
        assert float(_safe_l2_norm_v80(x_ms).item()) >= math.sqrt(2.0) * ms

    # Sink-aligned Chan parallel-axis merge parity vs naive moments + error branches
    q, k, v = _rand_qkv(b=2, h_q=4, h_kv=2, t=44, d=16, dtype=torch.float64, seed=101)
    tree = build_dyadic_moment_tree_v80(k, v, sink_len=4, page_size=8, acc_dtype=torch.float64)
    assert tree.n_leaves_valid == 5 and tree.compact_slots == compact_tree_slots_v80(5)
    for lvl in range(tree.num_levels):
        off = tree.level_offsets[lvl]
        span = 8 << lvl
        for idx in range(tree.n_leaves_pow2 >> lvl):
            nid = off + idx
            t0 = 4 + idx * span
            t1 = min(4 + tree.n_leaves_valid * 8, t0 + span)
            if t0 >= t1:
                assert float(tree.counts[:, :, nid].abs().max().item()) == 0.0
                continue
            k_seg, v_seg = k[:, :, t0:t1, :], v[:, :, t0:t1, :]
            km = k_seg.mean(dim=2)
            kc = k_seg - km.unsqueeze(2)
            cc_ref = torch.matmul(kc.transpose(-1, -2), v_seg)
            assert float((tree.c_cent[:, :, nid] - cc_ref).abs().max().item()) < 1e-13
            r_ref = torch.sqrt((kc * kc).sum(dim=-1)).amax(dim=-1)
            assert float((tree.radius[:, :, nid] + 1e-12 - r_ref).amin().item()) >= 0.0

    t_small = build_dyadic_moment_tree_v80(k[:, :, :3, :], v[:, :, :3, :], sink_len=4, page_size=8)
    assert t_small.n_leaves_valid == 0 and t_small.compact_slots == 0
    with pytest.raises(ValueError, match="power of 2"):
        build_dyadic_moment_tree_v80(k, v, page_size=6)
    with pytest.raises(ValueError, match="sink_len"):
        build_dyadic_moment_tree_v80(k, v, sink_len=-1, page_size=8)
    with pytest.raises(ValueError, match="share 4D"):
        build_dyadic_moment_tree_v80(k, v[:, :, :10, :], page_size=8)

    certs = evaluate_certificate_bounds_v80(
        torch.tensor([1.0], dtype=torch.float64), torch.tensor([2.0], dtype=torch.float64)
    )
    assert float(certs["eps"].item()) <= 1.0 / 16.0 + 1e-15

    st = run_self_test_v80(device="cpu")
    assert st["self_test_passed"] is True and st["fit_5k_ok"] is True


def test_b02_causality_b05_sentinel_b07_wake_and_cover_invariant() -> None:
    """Close B02 (per-query causality), B05 (-1e30 sentinel), B07 (cached & cancellation wake FN=0) & cover."""
    # B02: Within-tile future query q[t+1] *= -100 MUST produce 0.0 drift at t (B_open=32 & 64!)
    q_c, k_c, v_c = _rand_qkv(b=1, h_q=2, h_kv=1, t=129, d=16, dtype=torch.float32, seed=202)
    t_idx = 112  # inside a 16-query tile!
    q_pert = q_c.clone()
    q_pert[:, :, t_idx + 1 :, :] *= -100.0
    for b_op in (4, 32):
        r1 = compute_bridge_arm_layer_output_v80(
            "A5", q_c, k_c, v_c, sink_len=4, local_window=16, page_size=16,
            middle_b_open=b_op, use_cuda_graph=False, q_chunk=64,
        )
        r2 = compute_bridge_arm_layer_output_v80(
            "A5", q_pert, k_c, v_c, sink_len=4, local_window=16, page_size=16,
            middle_b_open=b_op, use_cuda_graph=False, q_chunk=64,
        )
        assert float((r1["o_out"][:, :, : t_idx + 1, :] - r2["o_out"][:, :, : t_idx + 1, :]).abs().max().item()) == 0.0
        # Exact prefix-vs-prefill equivalence (0.0 drift!)
        r_pref = compute_bridge_arm_layer_output_v80(
            "A5", q_c[:, :, : t_idx + 1, :], k_c[:, :, : t_idx + 1, :], v_c[:, :, : t_idx + 1, :],
            sink_len=4, local_window=16, page_size=16, middle_b_open=b_op, use_cuda_graph=False, q_chunk=64,
        )
        assert float((r1["o_out"][:, :, : t_idx + 1, :] - r_pref["o_out"]).abs().max().item()) == 0.0

    # B02 R3: Tied-priority identical pages across power-of-2 tree transition (`T=1036 vs 1044`, `B_open=32`) -> 0.0!
    q_t = torch.zeros((1, 1, 1044, 64), dtype=torch.float32)
    k_t = torch.zeros((1, 1, 1044, 64), dtype=torch.float32)
    v_t = torch.zeros((1, 1, 1044, 64), dtype=torch.float32)
    q_t[:, :, :, 0] = 8.0
    k_t[:, :, 4::16, 0] = 6.0
    v_t[:, :, 4, 0] = 1.0
    for arm_t in ("A5", "A7"):
        r_short = compute_bridge_arm_layer_output_v80(
            arm_t, q_t[:, :, :1036, :], k_t[:, :, :1036, :], v_t[:, :, :1036, :],
            sink_len=4, local_window=64, page_size=16, middle_b_open=32, use_cuda_graph=False, q_chunk=128,
        )
        r_long = compute_bridge_arm_layer_output_v80(
            arm_t, q_t, k_t, v_t,
            sink_len=4, local_window=64, page_size=16, middle_b_open=32, use_cuda_graph=False, q_chunk=128,
        )
        assert float((r_short["o_out"][0, 0, 1035] - r_long["o_out"][0, 0, 1035]).abs().max().item()) == 0.0
    # B02 R4: Short-prefix seed-944 FP32 [1,1,97,64] (T=2,31,63 vs T=97) MUST have exact 0.0 drift across A5-A8!
    g944 = torch.Generator().manual_seed(944)
    q944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)
    k944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)
    v944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)
    for arm_t in ("A5", "A6", "A7", "A8"):
        r_full = compute_bridge_arm_layer_output_v80(
            arm_t, q944, k944, v944,
            sink_len=4, local_window=64, page_size=16, middle_b_open=32, use_cuda_graph=False, q_chunk=128,
        )
        for tp in (2, 31, 63):
            r_pre = compute_bridge_arm_layer_output_v80(
                arm_t, q944[:, :, :tp, :], k944[:, :, :tp, :], v944[:, :, :tp, :],
                sink_len=4, local_window=64, page_size=16, middle_b_open=32, use_cuda_graph=False, q_chunk=128,
            )
            assert float((r_pre["o_out"] - r_full["o_out"][:, :, :tp, :]).abs().max().item()) == 0.0

    # B05: Exact T=256, D=4, k=-1e30 sentinel witness -> ZERO dropped pages!
    q_s = torch.ones((1, 1, 256, 4), dtype=torch.float64) * 2.0
    k_s = torch.full((1, 1, 256, 4), -1.0e30, dtype=torch.float64)
    v_s = torch.ones((1, 1, 256, 4), dtype=torch.float64)
    tr_s = build_dyadic_moment_tree_v80(k_s, v_s, sink_len=4, page_size=16, acc_dtype=torch.float64)
    cv_s = build_per_query_cover_v80(q_start=240, q_end=256, local_window=64, tree=tr_s, device=q_s.device)
    fr_s = select_adaptive_frontier_v80(q_s[:, :, 240:256, :] * 0.5, k_s, tr_s, cv_s, b_open=4)
    # Check exact disjoint cover of [S, S + p_hi(t)*P) at t=255!
    p_hi = int(cv_s.p_hi_q[-1].item())
    expected = set(range(4, 4 + p_hi * 16))
    seen: list[int] = []
    for oi in range(int(fr_s.open_pages.size(-1))):
        if bool(fr_s.open_valid[0, 0, -1, oi].item()):
            pg = int(fr_s.open_pages[0, 0, -1, oi].item())
            seen.extend(range(4 + pg * 16, 4 + (pg + 1) * 16))
    for fi in range(int(fr_s.closed_nodes.size(-1))):
        if bool(fr_s.closed_valid[0, 0, -1, fi].item()):
            nid = int(fr_s.closed_nodes[0, 0, -1, fi].item())
            lvl = int(tr_s.node_level[nid].item())
            loc = nid - tr_s.level_offsets[lvl]
            seen.extend(range(4 + (loc << lvl) * 16, 4 + ((loc + 1) << lvl) * 16))
    assert len(seen) == len(set(seen)) and set(seen) == expected
    # Also cover budget=0 and k_sm=0 branches of _dual_priority_select_v80 + b_open > f_final padding
    dm = torch.zeros((1, 1, 1, 4))
    ns = torch.arange(4, dtype=torch.int64).reshape(1, 1, 1, 4)
    m0, i0, o0 = _dual_priority_select_v80(dm, dm, torch.ones((1, 1, 1, 4), dtype=torch.bool), ns, 0)
    assert not bool(m0.any().item()) and i0.size(-1) == 0 and o0.size(-1) == 0
    m1, _, _ = _dual_priority_select_v80(dm, dm, torch.ones((1, 1, 1, 4), dtype=torch.bool), ns, 1)
    assert int(m1.sum().item()) == 1
    fr_pad = select_adaptive_frontier_v80(q_s[:, :, 240:256, :] * 0.5, k_s, tr_s, cv_s, b_open=32)
    assert fr_pad.open_pages.size(-1) == 32

    # B07a: Cached exact_prefix_bounds at T=130, S=4, W=64 with score 5,000 at positions 7, 16, 35, 65 -> ALL Alarm!
    for pos in (7, 16, 35, 65):
        qw = torch.zeros((1, 1, 130, 16), dtype=torch.float64)
        kw = torch.zeros((1, 1, 130, 16), dtype=torch.float64)
        vw = torch.ones((1, 1, 130, 16), dtype=torch.float64)
        qw[:, :, 129, 0] = 200.0
        kw[:, :, pos, 0] = 100.0  # score = 200*100/4 = 5000!
        tw = build_dyadic_moment_tree_v80(kw, vw, sink_len=4, page_size=16, acc_dtype=torch.float64)
        cw = build_per_query_cover_v80(q_start=129, q_end=130, local_window=64, tree=tw, device=qw.device)
        eb = compute_exact_prefix_bounds_v80(qw[:, :, 129:130, :] * 0.25, kw, cw)
        fw = select_adaptive_frontier_v80(
            qw[:, :, 129:130, :] * 0.25, kw, tw, cw, b_open=0, tau_wake=0.20, exact_prefix_bounds=eb
        )
        assert bool(fw.alarm_mask[0, 0, 0].item()) is True

    # B06/B07 R4: Sub-`tiny` normal representable queries (FP32 a=1.2e-38 64-coord, FP64 a=1e-302 1-coord) -> 0 FN!
    for dt_s, a_s, n_c, tgt_sc in ((torch.float32, 1.2e-38, 64, 7.0), (torch.float64, 1.0e-302, 1, 20.0)):
        q_u = torch.zeros((1, 1, 133, 64), dtype=dt_s)
        k_u = torch.zeros((1, 1, 133, 64), dtype=dt_s)
        v_u = torch.ones((1, 1, 133, 64), dtype=dt_s)
        q_u[:, :, 132, :n_c] = a_s * 8.0  # scaled q = a_s
        k_u[:, :, 5, :n_c] = tgt_sc / (float(n_c) * a_s)
        tr_u = build_dyadic_moment_tree_v80(k_u, v_u, sink_len=4, page_size=16, acc_dtype=dt_s)
        cv_u = build_per_query_cover_v80(q_start=132, q_end=133, local_window=64, tree=tr_u, device=q_u.device)
        eb_u = compute_exact_prefix_bounds_v80(q_u[:, :, 132:133, :] * 0.125, k_u, cv_u)
        fr_u = select_adaptive_frontier_v80(
            q_u[:, :, 132:133, :] * 0.125, k_u, tr_u, cv_u, b_open=0, tau_wake=0.20, exact_prefix_bounds=eb_u
        )
        assert float(fr_u.max_init_u.item()) >= tgt_sc - 1e-3 and bool(fr_u.alarm_mask[0, 0, 0].item()) is True

    # B07b: Cancellation wake witness at T=80 in BOTH FP32 and FP64 -> 0 FN!
    for dt, mag in ((torch.float32, 1.0e7), (torch.float64, 1.0e15)):
        qw2 = torch.zeros((1, 1, 80, 64), dtype=dt)
        kw2 = torch.zeros((1, 1, 80, 64), dtype=dt)
        vw2 = torch.ones((1, 1, 80, 64), dtype=dt)
        qw2[:, :, 79, 0] = 8.0
        qw2[:, :, 79, 1] = -8.0
        qw2[:, :, 79, 2] = 8.0
        kw2[:, :, :, 0] = mag
        kw2[:, :, :, 1] = mag
        kw2[:, :, 15, 2] = 20.0  # true score = 20 at boundary remote pos 15!
        tw2 = build_dyadic_moment_tree_v80(kw2, vw2, sink_len=4, page_size=16, acc_dtype=dt)
        cw2 = build_per_query_cover_v80(q_start=79, q_end=80, local_window=64, tree=tw2, device=qw2.device)
        fw2 = select_adaptive_frontier_v80(qw2[:, :, 79:80, :] * 0.125, kw2, tw2, cw2, b_open=0, tau_wake=0.20)
        assert bool(fw2.alarm_mask[0, 0, 0].item()) is True, f"B07b cancellation FN in {dt}"

    # B07c R3: Nonzero-query norm underflow (`1e-25` FP32, `1e-170` FP64) with needle score=20 -> 0 FN!
    for dt, a_val in ((torch.float32, 1.0e-25), (torch.float64, 1.0e-170)):
        qu = torch.zeros((1, 1, 133, 64), dtype=dt)
        ku = torch.zeros((1, 1, 133, 64), dtype=dt)
        vu = torch.ones((1, 1, 133, 64), dtype=dt)
        qu[:, :, 132, 0] = a_val
        ku[:, :, 5, 0] = 20.0 / a_val
        tu = build_dyadic_moment_tree_v80(ku, vu, sink_len=4, page_size=16, acc_dtype=dt)
        cu = build_per_query_cover_v80(q_start=132, q_end=133, local_window=64, tree=tu, device=qu.device)
        fu = select_adaptive_frontier_v80(qu[:, :, 132:133, :], ku, tu, cu, b_open=0, tau_wake=0.20)
        assert bool(fu.alarm_mask[0, 0, 0].item()) is True, f"B07c underflow FN in {dt}"

    # B06/B07 R5: Zero-centroid non-constant cell (k[5,0]=+20, k[6,0]=-20 -> centroid 0) MUST alarm & open page!
    for dt in (torch.float32, torch.float64):
        qz = torch.zeros((1, 1, 133, 64), dtype=dt)
        kz = torch.zeros((1, 1, 133, 64), dtype=dt)
        vz = torch.zeros((1, 1, 133, 64), dtype=dt)
        qz[:, :, 132, 0] = 8.0
        kz[:, :, 5, 0] = 20.0
        kz[:, :, 6, 0] = -20.0
        vz[:, :, 5, 0] = 1.0
        tz = build_dyadic_moment_tree_v80(kz, vz, sink_len=4, page_size=16, acc_dtype=dt)
        cz = build_per_query_cover_v80(q_start=132, q_end=133, local_window=64, tree=tz, device=qz.device)
        fz = select_adaptive_frontier_v80(qz[:, :, 132:133, :] * 0.125, kz, tz, cz, b_open=1, tau_wake=0.20)
        assert float(fz.max_init_u.item()) >= 20.0 - 1e-4 and bool(fz.alarm_mask[0, 0, 0].item()) is True
        ra8_z = compute_bridge_arm_layer_output_v80(
            "A8", qz, kz, vz, sink_len=4, local_window=64, page_size=16, middle_b_open=1, use_cuda_graph=False
        )
        assert float(ra8_z["o_out"][0, 0, 132, 0].item()) > 0.999
    # B06/B07 R5: FP32 a=5e-39 reciprocal key norm -> ZERO spurious Inf entries in tree.radius!
    k_big = torch.zeros((1, 1, 133, 64), dtype=torch.float32)
    k_big[:, :, 5, :64] = 7.0 / (64.0 * 5.0e-39)
    tr_big = build_dyadic_moment_tree_v80(k_big, torch.ones_like(k_big), sink_len=4, page_size=16)
    assert bool(torch.isfinite(tr_big.radius).all().item()) is True
    # B06/B07 R6: Leaf/parent key-sum overflow witness (2^126 FP32 / 2^1022 FP64, true score 8) -> finite, alarm=True!
    for dt_ov, k_exp, q_exp in ((torch.float32, 126, -123), (torch.float64, 1022, -1019)):
        q_ov = torch.zeros((1, 1, 133, 64), dtype=dt_ov)
        k_ov = torch.zeros((1, 1, 133, 64), dtype=dt_ov)
        v_ov = torch.zeros((1, 1, 133, 64), dtype=dt_ov)
        q_ov[:, :, 132, 0] = 8.0 * (2.0 ** q_exp)
        k_ov[:, :, 5:9, 0] = 2.0 ** k_exp
        v_ov[:, :, 5:9, 0] = 1.0
        tr_ov = build_dyadic_moment_tree_v80(k_ov, v_ov, sink_len=4, page_size=16, acc_dtype=dt_ov)
        assert bool(torch.isfinite(tr_ov.k_mean).all().item()) is True
        cv_ov = build_per_query_cover_v80(q_start=132, q_end=133, local_window=64, tree=tr_ov, device=q_ov.device)
        fr_ov = select_adaptive_frontier_v80(
            q_ov[:, :, 132:133, :] * 0.125, k_ov, tr_ov, cv_ov, b_open=1, tau_wake=0.20
        )
        assert bool(fr_ov.alarm_mask[0, 0, 0].item()) is True
        r_ov = compute_bridge_arm_layer_output_v80(
            "A8", q_ov, k_ov, v_ov, sink_len=4, local_window=64, page_size=16, middle_b_open=1, use_cuda_graph=False
        )
        exp_ov = (4.0 * math.exp(8.0)) / (4.0 * math.exp(8.0) + 129.0)
        assert bool(torch.isfinite(r_ov["o_out"]).all().item())
        assert float(r_ov["o_out"][0, 0, 132, 0].item()) == pytest.approx(exp_ov, abs=1e-5)
    # B07 R7: Overflowing rem_ex_max_hi (+inf from cancelling remote boundary keys [2^127,-2^127]) MUST alarm (0 FN)!
    for dt_rb, k_exp_rb in ((torch.float32, 127), (torch.float64, 1023)):
        q_rb = torch.zeros((1, 1, 134, 64), dtype=dt_rb)
        k_rb = torch.zeros((1, 1, 134, 64), dtype=dt_rb)
        v_rb = torch.ones((1, 1, 134, 64), dtype=dt_rb)
        q_rb[:, :, 133, :3] = 8.0  # q_sc[:3] = 1.0
        k_rb[:, :, 69, 0] = 2.0 ** k_exp_rb
        k_rb[:, :, 69, 1] = -(2.0 ** k_exp_rb)
        k_rb[:, :, 69, 2] = 20.0
        tr_rb = build_dyadic_moment_tree_v80(k_rb, v_rb, sink_len=4, page_size=16, acc_dtype=dt_rb)
        cv_rb = build_per_query_cover_v80(q_start=133, q_end=134, local_window=64, tree=tr_rb, device=q_rb.device)
        fr_rb = select_adaptive_frontier_v80(
            q_rb[:, :, 133:134, :] * 0.125, k_rb, tr_rb, cv_rb, b_open=0, tau_wake=0.20
        )
        assert bool(fr_rb.alarm_mask[0, 0, 0].item()) is True

    # L4 Pre-flight GEMM precompute parity vs compute_cell_enclosures_v80 + causal/straddling/memory (`#1683/#1690`)!
    from chord_v80.dense_bridge.minimax_math import precompute_chunk_node_enclosures_v80
    for h_q_p, h_kv_p, ql_p, dt_p in ((4, 2, 32, torch.float64), (2, 2, 19, torch.float32)):
        qp_m, kp_m, vp_m = _rand_qkv(b=1, h_q=h_q_p, h_kv=h_kv_p, t=128, d=16, dtype=dt_p, seed=717)
        tr_p = build_dyadic_moment_tree_v80(kp_m, vp_m, sink_len=4, page_size=16, acc_dtype=dt_p)
        cv_p = build_per_query_cover_v80(q_start=128 - ql_p, q_end=128, local_window=16, tree=tr_p, device=qp_m.device)
        q_sc_p = qp_m[:, :, 128 - ql_p :, :] * 0.25
        pre_p = precompute_chunk_node_enclosures_v80(q_sc_p, tr_p, cv_p)
        assert pre_p is not None and precompute_chunk_node_enclosures_v80(q_sc_p, tr_p, cv_p, max_nodes=0) is None
        cv_zero = build_per_query_cover_v80(q_start=0, q_end=16, local_window=16, tree=tr_p, device=qp_m.device)
        pre_z = precompute_chunk_node_enclosures_v80(qp_m[:, :, :16, :] * 0.25, tr_p, cv_zero)
        assert pre_z is not None and pre_z[0].shape == (1, h_q_p, 16, 1) and bool(pre_z[5].all().item())
        nid_slot = pre_p[6]
        # Verify exact parity on every valid node in cv_p.init_nodes!
        v_mask = cv_p.init_valid.reshape(1, 1, ql_p, -1).expand(1, h_q_p, ql_p, -1)
        q_nids = cv_p.init_nodes.reshape(1, 1, ql_p, -1).expand(1, h_q_p, ql_p, -1)
        slots_q = nid_slot[q_nids.clamp(0, tr_p.n_nodes - 1)]
        ref_enc = compute_cell_enclosures_v80(q_sc_p, tr_p, q_nids)
        tol_p = 1e-13 if dt_p == torch.float64 else 1e-5
        for idx_e in range(5):
            got_e = torch.gather(pre_p[idx_e], -1, slots_q)
            assert float((torch.where(v_mask, got_e - ref_enc[idx_e], 0.0)).abs().max().item()) < tol_p
        fr_fast = select_adaptive_frontier_v80(q_sc_p, kp_m, tr_p, cv_p, b_open=2, max_precompute_nodes=1024)
        fr_slow = select_adaptive_frontier_v80(q_sc_p, kp_m, tr_p, cv_p, b_open=2, max_precompute_nodes=0)
        assert torch.equal(fr_fast.open_pages, fr_slow.open_pages)
        assert torch.equal(fr_fast.alarm_mask, fr_slow.alarm_mask)
        assert float((fr_fast.closed_lo - fr_slow.closed_lo).abs().max().item()) < tol_p

    # Straddling chunk (`pre_q_len < q_len`) matches un-precomputed fallback identically!
    qs_s, ks_s, vs_s = _rand_qkv(b=1, h_q=4, h_kv=2, t=128, d=16, dtype=torch.float64, seed=718)
    tr_s = build_dyadic_moment_tree_v80(ks_s, vs_s, sink_len=4, page_size=16, acc_dtype=torch.float64)
    cv_s = build_per_query_cover_v80(q_start=32, q_end=128, local_window=16, tree=tr_s, device=qs_s.device)
    q_sc_s = qs_s[:, :, 32:128, :] * 0.25
    fr_str = select_adaptive_frontier_v80(q_sc_s, ks_s, tr_s, cv_s, b_open=2, max_precompute_nodes=4)
    fr_ref = select_adaptive_frontier_v80(q_sc_s, ks_s, tr_s, cv_s, b_open=2, max_precompute_nodes=0)
    assert torch.equal(fr_str.open_pages, fr_ref.open_pages)
    assert torch.equal(fr_str.alarm_mask, fr_ref.alarm_mask)
    assert float((fr_str.closed_lo - fr_ref.closed_lo).abs().max().item()) < 1e-13

    # `#1690` Blocker #1: Exact `0.0` prefix invariance across `max_precompute_nodes=1024` cutoff (`T=8196 vs 8212`)!
    for dt_cut, m_cut in ((torch.float32, 1.0e8), (torch.float64, 1.0e16)):
        q_c = torch.zeros((1, 1, 8212, 64), dtype=dt_cut)
        k_c = torch.zeros((1, 1, 8212, 64), dtype=dt_cut)
        v_c = torch.ones((1, 1, 8212, 64), dtype=dt_cut)
        q_c[:, :, 8195, :3] = 8.0
        k_c[:, :, 4:4100, 0] = m_cut
        k_c[:, :, 4:4100, 1] = 1.0
        k_c[:, :, 4:4100, 2] = -m_cut
        v_c[:, :, 0:4, 0] = -1.0
        v_c[:, :, 4:4100, 0] = 2.0
        outs_cut = []
        for t_cut in (8196, 8212):
            tr_cut = build_dyadic_moment_tree_v80(
                k_c[:, :, :t_cut], v_c[:, :, :t_cut], sink_len=4, page_size=16, acc_dtype=dt_cut
            )
            cv_cut = build_per_query_cover_v80(
                q_start=8192, q_end=t_cut, local_window=64, tree=tr_cut, device=q_c.device
            )
            q_sl = q_c[:, :, 8192:t_cut, :]
            fr_cut = select_adaptive_frontier_v80(
                q_sl * 0.125, k_c[:, :, :t_cut], tr_cut, cv_cut, b_open=32
            )
            o_cut = minimax_dyadic_bridge_attn_v80(
                q_sl, k_c[:, :, :t_cut], v_c[:, :, :t_cut], tr_cut, cv_cut, fr_cut,
                use_cross_moment=False, use_cuda_graph=False,
            )["o_out"]
            v_lo = fr_cut.closed_lo[0, 0, 3][fr_cut.closed_valid[0, 0, 3]]
            outs_cut.append((v_lo, o_cut[:, :, 3]))
        assert float((outs_cut[0][0] - outs_cut[1][0]).abs().max().item()) == 0.0
        assert float((outs_cut[0][1] - outs_cut[1][1]).abs().max().item()) == 0.0

    # `#1690` Blocker #2: FakeCUDA temporary peak `< 45 MiB` (excl. outputs) & `0` `lift_fresh` on 7B/1.5B/0.5B!
    class _TempPeakTracker(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.live: dict[int, int] = {}
            self.cur_b = 0
            self.peak_b = 0
            self.lift_ops: list[str] = []

        def _track(self, t: torch.Tensor) -> None:
            if not isinstance(t, torch.Tensor):
                return
            st = t.untyped_storage()
            sid = id(st)
            if sid in self.live:
                return
            nb = int(st.nbytes())
            self.live[sid] = nb
            self.cur_b += nb
            if self.cur_b > self.peak_b:
                self.peak_b = self.cur_b
            def _drop(_ref: Any, _sid: int = sid) -> None:
                b_rm = self.live.pop(_sid, 0)
                self.cur_b -= b_rm
            weakref.finalize(st, _drop, None)

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            if "lift_fresh" in str(func):
                self.lift_ops.append(str(func))
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                self._track(out)
            elif isinstance(out, (tuple, list)):
                for item in out:
                    if isinstance(item, torch.Tensor):
                        self._track(item)
            return out

    with FakeTensorMode():
        for b_m, hq_m, hkv_m, d_m in ((1, 28, 4, 128), (2, 12, 2, 128), (4, 14, 2, 64)):
            q_f = torch.empty((b_m, hq_m, 128, d_m), device="cuda", dtype=torch.float32)
            k_f = torch.empty((b_m, hkv_m, 4096, d_m), device="cuda", dtype=torch.bfloat16)
            v_f = torch.empty((b_m, hkv_m, 4096, d_m), device="cuda", dtype=torch.bfloat16)
            tr_f = build_dyadic_moment_tree_v80(k_f, v_f, sink_len=4, page_size=16)
            cv_f = build_per_query_cover_v80(q_start=3968, q_end=4096, local_window=64, tree=tr_f, device=q_f.device)
            trk = _TempPeakTracker()
            with trk:
                res_f = precompute_chunk_node_enclosures_v80(q_f, tr_f, cv_f)
            assert res_f is not None and not trk.lift_ops
            out_b = sum(int(t.untyped_storage().nbytes()) for t in res_f if isinstance(t, torch.Tensor))
            temp_mib = (trk.peak_b - out_b) / (1024.0 * 1024.0)
            assert temp_mib < 45.0, f"temp_mib={temp_mib:.2f} >= 45 MiB for {(b_m, hq_m, hkv_m, d_m)}"


def test_b14_triton_12of12_ptxas_spills_3dtype_interpret_and_b08_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 12/12 sm_89 ptxas 0/0 spills (`B14`), BF16/FP16/FP32 TRITON_INTERPRET parity & B08 cache."""
    assert can_use_triton_bridge_v80(torch.zeros((1, 1, 16, 64))) is False
    clear_bridge_cuda_graph_cache_v80()

    # Subprocess TRITON_INTERPRET=1 parity across BF16, FP16, AND FP32 + extreme -2e29 score (`B13`, `B14`)!
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    script = "\n".join([
        "import math, torch",
        "from chord_v80.dense_bridge import (",
        "    build_dyadic_moment_tree_v80, build_per_query_cover_v80,",
        "    select_adaptive_frontier_v80, minimax_dyadic_bridge_attn_v80,",
        ")",
        "from chord_v80.dense_bridge.triton_bridge_kernels import _load_triton_bridge_module_v80",
        "tmod = _load_triton_bridge_module_v80()",
        "assert tmod is not None",
        "g = torch.Generator().manual_seed(77)",
        "for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-3), (torch.bfloat16, 2e-2)):",
        "    for d_h in (64, 128):",
        "        q = (torch.randn((1, 2, 48, d_h), generator=g, dtype=torch.float32) * 0.25).to(dt)",
        "        k = (torch.randn((1, 1, 48, d_h), generator=g, dtype=torch.float32) * 0.25).to(dt)",
        "        v = torch.randn((1, 1, 48, d_h), generator=g, dtype=torch.float32).to(dt)",
        "        tr = build_dyadic_moment_tree_v80(k, v, sink_len=4, page_size=16)",
        "        cv = build_per_query_cover_v80(q_start=32, q_end=48, local_window=16, tree=tr, device=q.device)",
        "        q_sc = q[:, :, 32:48, :].float() / math.sqrt(float(d_h))",
        "        fr = select_adaptive_frontier_v80(q_sc, k, tr, cv, b_open=1)",
        "        cal = torch.full_like(fr.closed_lo, 0.05)",
        "        for uc, cb in ((True, cal), (False, None)):",
        "            kw = dict(use_cross_moment=uc, calib_log_bias=cb, use_cuda_graph=False)",
        "            ref = minimax_dyadic_bridge_attn_v80(q[:, :, 32:48, :], k, v, tr, cv, fr, **kw)",
        "            got = minimax_dyadic_bridge_attn_v80(q[:, :, 32:48, :], k, v, tr, cv, fr, triton_mod=tmod, **kw)",
        "            assert float((got['o_out'] - ref['o_out']).abs().max().item()) < tol, (dt, d_h, uc)",
        "            assert float((got['lse_out'] - ref['lse_out']).abs().max().item()) < tol, (dt, d_h, uc)",
        "# B02 R5: Stock Triton interpreter chunked arm wrapper exact 0.0 short-prefix drift (T=2,31,63 vs 97)!",
        "import chord_v80.dense_bridge.triton_bridge_kernels as tbk",
        "from chord_v80.dense_bridge.arms import compute_bridge_arm_layer_output_v80",
        "tbk.can_use_triton_bridge_v80 = lambda *_a, **_kw: True",
        "g944 = torch.Generator().manual_seed(944)",
        "q944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)",
        "k944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)",
        "v944 = torch.randn((1, 1, 97, 64), generator=g944, dtype=torch.float32)",
        "kw9 = dict(sink_len=4, local_window=64, page_size=16, middle_b_open=32, use_cuda_graph=False, q_chunk=128)",
        "r_f = compute_bridge_arm_layer_output_v80('A5', q944, k944, v944, **kw9)",
        "for tp in (2, 31, 63):",
        "    r_p = compute_bridge_arm_layer_output_v80('A5', q944[:,:,:tp,:], k944[:,:,:tp,:], v944[:,:,:tp,:], **kw9)",
        "    assert float((r_p['o_out'] - r_f['o_out'][:,:,:tp,:]).abs().max().item()) == 0.0, tp",
    ])
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TRITON_INTERPRET 3-dtype parity failed:\n{proc.stderr}"

    # ALL 6/6 Phase-1 TC (`mma.sync >= 24`, `0/0` spills) + ALL 12/12 Phase-2+3 (`0/0` spills) on `sm_89` (`B14`)!
    # Run offline `triton_compile` in a clean TRITON_INTERPRET=0 subprocess to insulate against upstream
    # Triton 3.9.0 `InterpretedFunction.__call__` global `_patch_lang` leaks from unrelated earlier tests.
    assert _load_triton_bridge_module_v80() is not None
    env_compile = dict(os.environ, TRITON_INTERPRET="0", PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    compile_script = "\n".join([
        "import os, re, subprocess, tempfile",
        "from pathlib import Path",
        "import triton",
        "from triton.backends.compiler import GPUTarget",
        "from triton.compiler import ASTSource",
        "from triton.compiler import compile as triton_compile",
        "from chord_v80.dense_bridge.triton_bridge_kernels import _load_triton_bridge_module_v80",
        "tmod = _load_triton_bridge_module_v80()",
        "assert tmod is not None",
        "ptxas = Path(triton.__file__).parent / 'backends' / 'nvidia' / 'bin' / 'ptxas'",
        "target = GPUTarget('cuda', 89, 32)",
        "p1_checked, p23_checked = 0, 0",
        "for dt_s in ('*bf16', '*fp16', '*fp32'):",
        "    for d_h in (64, 128):",
        "        sig_p1 = {",
        "            'Q_ptr': dt_s, 'K_ptr': dt_s, 'V_ptr': dt_s, 'PHI_Q_ptr': '*i64', 'Q_START_ptr': '*i64',",
        "            'O_OUT_ptr': '*fp32', 'M_OUT_ptr': '*fp32', 'L_OUT_ptr': '*fp32', 'HAS_OUT_ptr': '*i8',",
        "            'Q_len': 'i32', 'T_len': 'i32', 'H_q': 'i32', 'H_kv': 'i32', 'G_rep': 'i32',",
        "            'Sink_len': 'i32', 'Page_sz': 'i32', 'scale_f': 'fp32',",
        "        }",
        "        c_p1 = triton_compile(",
        "            ASTSource(fn=tmod._triton_bridge_phase1_tc_kernel, signature=sig_p1,",
        "                      constexprs={'BLOCK_M': 16, 'BLOCK_N': 16, 'D_HEAD': d_h}),",
        "            target=target, options={'num_warps': 4},",
        "        )",
        "        assert c_p1.asm['ptx'].count('mma.sync') >= 24, (dt_s, d_h)",
        "        ptx1 = Path(tempfile.gettempdir()) / f'chord_p1_{dt_s[1:]}_{d_h}.ptx'",
        "        ptx1.write_text(c_p1.asm['ptx'], encoding='utf-8')",
        "        rp1 = subprocess.run([str(ptxas), '-v', '--gpu-name=sm_89', str(ptx1), '-o', os.devnull],",
        "                             capture_output=True, text=True, check=False)",
        "        m1 = re.search(r'(\\d+) bytes spill stores, (\\d+) bytes spill loads', rp1.stderr)",
        "        assert rp1.returncode == 0 and m1 and int(m1.group(1)) == 0 and int(m1.group(2)) == 0, rp1.stderr",
        "        p1_checked += 1",
        "        for uc in (False, True):",
        "            sig = {",
        "                'Q_ptr': dt_s, 'K_ptr': dt_s, 'V_ptr': dt_s,",
        "                'CNT_ptr': '*fp32', 'VSUM_ptr': '*fp32', 'CCENT_ptr': '*fp32',",
        "                'CNODES_ptr': '*i64', 'CVALID_ptr': '*i8',",
        "                'CLO_ptr': '*fp32', 'CWIDTH_ptr': '*fp32', 'CBARX_ptr': '*fp32', 'CCAL_ptr': '*fp32',",
        "                'OPAGES_ptr': '*i64', 'OVALID_ptr': '*i8', 'Q_START_ptr': '*i64', 'HAS_IN_ptr': '*i8',",
        "                'O_OUT_ptr': '*fp32', 'LSE_OUT_ptr': '*fp64', 'M_OUT_ptr': '*fp32', 'L_OUT_ptr': '*fp32',",
        "                'Q_len': 'i32', 'T_len': 'i32', 'H_q': 'i32', 'H_kv': 'i32', 'G_rep': 'i32',",
        "                'N_nodes': 'i32', 'F_closed': 'i32', 'B_open': 'i32', 'Sink_len': 'i32',",
        "                'Page_sz': 'i32', 'scale_f': 'fp32',",
        "            }",
        "            compiled = triton_compile(",
        "                ASTSource(fn=tmod._triton_minimax_dyadic_bridge_tc_kernel, signature=sig,",
        "                          constexprs={'USE_CROSS': uc, 'BLOCK_N': 16, 'BLOCK_K': 16, 'D_HEAD': d_h}),",
        "                target=target, options={'num_warps': 4},",
        "            )",
        "            ptx_p = Path(tempfile.gettempdir()) / f'chord_b14_{dt_s[1:]}_{d_h}_{int(uc)}.ptx'",
        "            ptx_p.write_text(compiled.asm['ptx'], encoding='utf-8')",
        "            res_p = subprocess.run([str(ptxas), '-v', '--gpu-name=sm_89', str(ptx_p), '-o', os.devnull],",
        "                                   capture_output=True, text=True, check=False)",
        "            assert res_p.returncode == 0, res_p.stderr",
        "            m_sp = re.search(r'(\\d+) bytes spill stores, (\\d+) bytes spill loads', res_p.stderr)",
        "            assert m_sp is not None and int(m_sp.group(1)) == 0 and int(m_sp.group(2)) == 0, res_p.stderr",
        "            p23_checked += 1",
        "assert p1_checked == 6 and p23_checked == 12",
    ])
    cproc = subprocess.run(
        [sys.executable, "-c", compile_script], env=env_compile, capture_output=True, text=True, check=False
    )
    assert cproc.returncode == 0, f"sm_89 18/18 ptxas compile/spill check failed:\n{cproc.stderr}"

    # B08: Byte-capped thread-safe _CUDAGraphBridgeCacheV80 validation, byte eviction & oversized skip
    with pytest.raises(ValueError, match="max_entries"):
        _CUDAGraphBridgeCacheV80(max_entries=0)
    with pytest.raises(ValueError, match="max_bytes"):
        _CUDAGraphBridgeCacheV80(max_bytes=0)
    cache = _CUDAGraphBridgeCacheV80(max_entries=4, max_bytes=48)
    x_cpu = torch.ones((2, 2))
    assert float(cache.run_or_capture(("k",), (x_cpu,), lambda a: (a + 1.0,))[0].sum().item()) == pytest.approx(8.0)

    class _MockStream:
        cuda_stream = 7
        def __init__(self, device: Any = None) -> None:
            _ = device
        def wait_stream(self, _other: Any) -> None:
            return None

    class _MockGraph:
        def replay(self) -> None:
            return None

    class _Ctx:
        def __init__(self, _obj: Any) -> None:
            pass
        def __enter__(self) -> None:
            return None
        def __exit__(self, *_a: Any) -> None:
            return None

    class _MockCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    t_in = _MockCudaTensor(torch.ones((2, 2), dtype=torch.float32))  # 16 B -> in+out = 32 B <= 48 B
    t_big = _MockCudaTensor(torch.ones((4, 4), dtype=torch.float32))  # 64 B > 48 B -> skipped!
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _MockStream(device))
    monkeypatch.setattr(torch.cuda, "Stream", _MockStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _Ctx(s))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _MockGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g: _Ctx(g))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    calls = {"n": 0}
    def _fn_m(a: torch.Tensor) -> tuple[torch.Tensor]:
        calls["n"] += 1
        return (a * 2.0,)

    _ = cache.run_or_capture(("g1",), (t_in,), _fn_m)
    _ = cache.run_or_capture(("g1",), (t_in,), _fn_m)
    assert calls["n"] == 3 and cache.total_bytes == 32
    _ = cache.run_or_capture(("g2",), (t_in,), _fn_m)  # 32+32 > 48 -> evicts g1!
    assert len(cache._slots) == 1 and cache.total_bytes == 32
    _ = cache.run_or_capture(("big",), (t_big,), _fn_m)  # > max_bytes -> eager, not retained!
    assert len(cache._slots) == 1 and cache.total_bytes == 32
    sk = next(iter(cache._slots.keys()))
    g_o, _si, so, eb = cache._slots[sk]
    cache._slots[sk] = (g_o, (torch.zeros((3, 3), dtype=torch.float32),), so, eb)
    with pytest.raises(ValueError, match="Dynamic input mismatch"):
        cache.run_or_capture(("g2",), (t_in,), _fn_m)
    sp = type("_FakeSparse", (), {"is_cuda": True, "layout": torch.sparse_coo, "device": t_in.device})()
    with pytest.raises(ValueError, match="strided"):
        cache.run_or_capture(("g3",), (sp,), _fn_m)  # type: ignore[arg-type]
    od = type("_FakeDev", (), {"is_cuda": True, "layout": torch.strided, "device": torch.device("cuda:1")})()
    with pytest.raises(ValueError, match="share device"):
        cache.run_or_capture(("g4",), (t_in, od), _fn_m)  # type: ignore[arg-type]
    cache.clear()
    assert cache.total_bytes == 0

    q_cu = _MockCudaTensor(torch.zeros((1, 2, 16, 64), dtype=torch.bfloat16))
    assert can_use_triton_bridge_v80(q_cu, page_size=16) is True
    with FakeTensorMode():
        assert _load_triton_bridge_module_v80() is None
    from chord_v80.dense_bridge import triton_bridge_kernels as _tbk
    uniq_src = f"BRIDGE_TAG = {os.getpid()}\n"
    assert _load_triton_bridge_module_v80(uniq_src).BRIDGE_TAG == os.getpid()
    _tbk._TRITON_BRIDGE_MOD_CACHE.clear()
    assert _load_triton_bridge_module_v80(uniq_src).BRIDGE_TAG == os.getpid()

    launched: list[tuple[Any, ...]] = []
    class _FakeP1K:
        def __getitem__(self, grid: Any) -> Any:
            def _call(*args: Any, **kw: Any) -> None:
                args[5].zero_()
                args[6].zero_()
                args[7].zero_()
                args[8].zero_()
                launched.append(("p1", grid, kw["D_HEAD"]))
            return _call

    class _FakeBK:
        def __getitem__(self, grid: Any) -> Any:
            def _call(*args: Any, **kw: Any) -> None:
                args[16].zero_()
                args[17].zero_()
                args[18].zero_()
                args[19].fill_(1.0)
                launched.append(("p23", grid, kw["USE_CROSS"], kw["D_HEAD"]))
            return _call

    mock_bmod = type(
        "_MockBMod",
        (),
        {"_triton_bridge_phase1_tc_kernel": _FakeP1K(), "_triton_minimax_dyadic_bridge_tc_kernel": _FakeBK()},
    )()
    q32, k32, v32 = _rand_qkv(b=1, h_q=2, h_kv=1, t=32, d=64, dtype=torch.float32, seed=91)
    tr32 = build_dyadic_moment_tree_v80(k32, v32, sink_len=4, page_size=16)
    cv32 = build_per_query_cover_v80(q_start=0, q_end=32, local_window=16, tree=tr32, device=q32.device)
    fr32 = select_adaptive_frontier_v80(q32 / 8.0, k32, tr32, cv32, b_open=0)
    res_mock = minimax_dyadic_bridge_attn_v80(
        q32, k32, v32, tr32, cv32, fr32, use_cuda_graph=False, triton_mod=mock_bmod
    )
    assert len(launched) == 2 and res_mock["o_out"].shape == q32.shape

    # B08 R3: 32-chunk sweep through reusable graph cache (q_start omitted from g_key!) -> 32/32 hits on sweep 2!
    cache_32 = _CUDAGraphBridgeCacheV80(max_entries=8, max_bytes=1024 * 1024)
    for _sweep in range(2):
        for q0 in range(0, 4096, 128):
            qs_t = _MockCudaTensor(torch.full((1,), q0, dtype=torch.int64))
            _ = cache_32.run_or_capture(("bridge_mmx_tc2", 128, 4096), (t_in, qs_t), lambda a, _q: (a * 2.0,))
    assert cache_32.misses == 1 and cache_32.hits == 63 and len(cache_32._slots) == 1
    # Also cover return_split on run_chunked_minimax_bridge_v80
    rs = run_chunked_minimax_bridge_v80(
        q32, k32, v32, tr32, local_window=16, b_open=0, return_split=True, use_cuda_graph=False, q_chunk=16
    )
    assert "o_exact_cond" in rs and "lse_closed" in rs


def test_b09_a3_b10_a8_b11_tv_and_b12_a9_witnesses() -> None:
    """Close B09 (A3 smooth-only & 4e-10 FP32 mass), B10 (pooled A8), B11 (true routing TV & 2nd peak) & B12 (A9)."""
    # B09a: Closed page with scores 20 (v=1) & 19 (v=0) -> A3 matches dense A0 (0.73105847)!
    q9 = torch.zeros((1, 1, 64, 16), dtype=torch.float32)
    k9 = torch.zeros((1, 1, 64, 16), dtype=torch.float32)
    v9 = torch.zeros((1, 1, 64, 16), dtype=torch.float32)
    q9[:, :, 63, 0] = 4.0  # q_sc[0] = 1.0
    k9[:, :, 6, 0] = 20.0
    v9[:, :, 6, 0] = 1.0
    k9[:, :, 10, 0] = 19.0
    r_a0 = compute_bridge_arm_layer_output_v80("A0", q9, k9, v9, sink_len=4, local_window=16, page_size=16)
    r_a3 = compute_bridge_arm_layer_output_v80("A3", q9, k9, v9, sink_len=4, local_window=16, page_size=16)
    assert float(r_a0["o_out"][0, 0, 63, 0].item()) == pytest.approx(0.7310585, abs=1e-5)
    assert float(r_a3["o_out"][0, 0, 63, 0].item()) == pytest.approx(float(r_a0["o_out"][0, 0, 63, 0].item()), abs=1e-5)

    # B09b: Tiny smooth mass (~4.07e-10) preserved in FP32 without 1-exp cancellation!
    q9b = torch.zeros((1, 1, 64, 16), dtype=torch.float32)
    k9b = torch.zeros((1, 1, 64, 16), dtype=torch.float32)
    v9b = torch.ones((1, 1, 64, 16), dtype=torch.float32)
    q9b[:, :, 63, 0] = 4.0
    k9b[:, :, 0, 0] = 25.0  # sink dominates by ~25 nats; smooth tokens have score 0 -> mass ~ 36 * exp(-25) ~ 5e-10!
    r_a3b = compute_bridge_arm_layer_output_v80("A3", q9b, k9b, v9b, sink_len=4, local_window=16, page_size=16)
    assert float(r_a3b["m_smooth_true"][0, 0, 63].item()) > 1.0e-10

    # B09c + B11 R3: All-scores=-2e29 at T=97 -> A3 == 1.0, routing TV == 0.0, needle mass == 1/97, unique peak fires!
    for dt in (torch.float32, torch.float64):
        qn = torch.zeros((1, 1, 97, 64), dtype=dt)
        kn = torch.zeros((1, 1, 97, 64), dtype=dt)
        vn = torch.ones((1, 1, 97, 64), dtype=dt)
        qn[:, :, :, 0] = -8.0e15
        kn[:, :, :, 0] = 2.0e14  # score = -2e29 everywhere!
        ra3_n = compute_bridge_arm_layer_output_v80("A3", qn, kn, vn, sink_len=4, local_window=64, page_size=16)
        assert float((ra3_n["o_out"][0, 0, 96] - 1.0).abs().max().item()) < 1e-5
        trn = build_dyadic_moment_tree_v80(kn, vn, sink_len=4, page_size=16, acc_dtype=dt)
        cvn = build_per_query_cover_v80(q_start=96, q_end=97, local_window=64, tree=trn, device=qn.device)
        frn = select_adaptive_frontier_v80(qn[:, :, 96:97, :] * 0.125, kn, trn, cvn, b_open=0)
        bn = minimax_dyadic_bridge_attn_v80(qn[:, :, 96:97, :], kn, vn, trn, cvn, frn, use_cuda_graph=False)
        tv_sn, tv_nn = compute_dense_vs_bridge_routing_tv_chunk_v80(
            torch.zeros_like(qn[:, :, 96:97, :]), torch.zeros_like(kn), torch.zeros((1, 1, 1), dtype=torch.float64),
            qn[:, :, 96:97, :], kn, bn["lse_out"], frn, trn,
        )
        assert float((tv_sn / tv_nn).item()) < 1e-6
        nm_n = compute_bridge_needle_mass_v80(
            qn, kn, bn["lse_out"], frn, trn, query_pos=96, target_pos=10, m_bridge=bn["m_out"], l_bridge=bn["l_out"]
        )
        assert float(nm_n.item()) == pytest.approx(1.0 / 97.0, rel=1e-4)
        # B09/B11/B13 R4: Equivalent -2e29 via q=-456, k=2e29/57 -> A3=1, A4=1, TV=0, closed & open public needle=1/97!
        qn2 = torch.zeros((1, 1, 97, 64), dtype=dt)
        kn2 = torch.zeros((1, 1, 97, 64), dtype=dt)
        qn2[:, :, :, 0] = -456.0
        kn2[:, :, :, 0] = 2.0e29 / 57.0
        ra3_2 = compute_bridge_arm_layer_output_v80("A3", qn2, kn2, vn, sink_len=4, local_window=64, page_size=16)
        ra4_2 = compute_bridge_arm_layer_output_v80("A4", qn2, kn2, vn, sink_len=4, local_window=64, page_size=16)
        assert float((ra3_2["o_out"][0, 0, 96] - 1.0).abs().max().item()) < 1e-5
        assert float((ra4_2["o_out"][0, 0, 96] - 1.0).abs().max().item()) < 1e-5
        trn2 = build_dyadic_moment_tree_v80(kn2, vn, sink_len=4, page_size=16, acc_dtype=dt)
        cvn2 = build_per_query_cover_v80(q_start=96, q_end=97, local_window=64, tree=trn2, device=qn2.device)
        for b_op_2 in (0, 4):
            frn2 = select_adaptive_frontier_v80(qn2[:, :, 96:97, :] * 0.125, kn2, trn2, cvn2, b_open=b_op_2)
            bn2 = minimax_dyadic_bridge_attn_v80(qn2[:, :, 96:97, :], kn2, vn, trn2, cvn2, frn2, use_cuda_graph=False)
            tv_s2, tv_n2 = compute_dense_vs_bridge_routing_tv_chunk_v80(
                torch.zeros_like(qn2[:, :, 96:97, :]), torch.zeros_like(kn2),
                torch.zeros((1, 1, 1), dtype=torch.float64),
                qn2[:, :, 96:97, :], kn2, bn2["lse_out"], frn2, trn2,
            )
            assert float((tv_s2 / tv_n2).item()) < 1e-6
            nm_ml = compute_bridge_needle_mass_v80(
                qn2, kn2, bn2["lse_out"], frn2, trn2, query_pos=96, target_pos=10,
                m_bridge=bn2["m_out"], l_bridge=bn2["l_out"],
            )
            nm_pub = compute_bridge_needle_mass_v80(
                qn2, kn2, bn2["lse_out"], frn2, trn2, query_pos=96, target_pos=10,
            )
            assert float(nm_ml.item()) == pytest.approx(1.0 / 97.0, rel=1e-4)
            assert float(nm_pub.item()) == pytest.approx(1.0 / 97.0, rel=1e-4)
        # B09/B11/B13 R5 (Counterexample A): Orthogonal key perturbation k[0,0,5,1]=1.0 where q[...,1]=0 -> exact 1.0!
        kn_orth = kn2.clone()
        kn_orth[0, 0, 5, 1] = 1.0
        ra3_o = compute_bridge_arm_layer_output_v80("A3", qn2, kn_orth, vn, sink_len=4, local_window=64, page_size=16)
        ra4_o = compute_bridge_arm_layer_output_v80("A4", qn2, kn_orth, vn, sink_len=4, local_window=64, page_size=16)
        assert float((ra3_o["o_out"][0, 0, 96] - 1.0).abs().max().item()) < 1e-5
        assert float((ra4_o["o_out"][0, 0, 96] - 1.0).abs().max().item()) < 1e-5
        tro = build_dyadic_moment_tree_v80(kn_orth, vn, sink_len=4, page_size=16, acc_dtype=dt)
        cvo = build_per_query_cover_v80(q_start=96, q_end=97, local_window=64, tree=tro, device=qn2.device)
        fro = select_adaptive_frontier_v80(qn2[:, :, 96:97, :] * 0.125, kn_orth, tro, cvo, b_open=0)
        bo = minimax_dyadic_bridge_attn_v80(qn2[:, :, 96:97, :], kn_orth, vn, tro, cvo, fro, use_cuda_graph=False)
        nm_o = compute_bridge_needle_mass_v80(
            qn2, kn_orth, bo["lse_out"], fro, tro, query_pos=96, target_pos=10,
            m_bridge=bo["m_out"], l_bridge=bo["l_out"],
        )
        assert float(nm_o.item()) == pytest.approx(1.0 / 97.0, rel=1e-4)
        # Unique remote peak at -2e29 vs -3e29 elsewhere -> MUST fire!
        kn_pk = kn.clone()
        kn_pk[:, :, :, 0] = 3.0e14  # -3e29
        kn_pk[:, :, 10, 0] = 2.0e14  # -2e29 peak!
        ld_pk = _evaluate_layer_bridge_diagnostics_v80(
            qn, kn_pk, qn, kn_pk, vn, arm="A4", layer_idx=1, anchor_layers=(0,),
            sink_len=4, local_window=64, page_size=16, middle_b_open=0, anchor_b_open=0, tau_wake=0.20, q_chunk=97,
        )
        assert ld_pk["fire_count"] >= 1.0 and ld_pk["alarm_fn_count"] == 0.0

    # `#1704`: Exact `0.0` bit-parity of vectorized page-grid routing TV vs reference `for fi` loop + skip-TV flag!
    def _ref_routing_tv_for_fi(
        q_rs: torch.Tensor, k_r: torch.Tensor, q_bs: torch.Tensor, k_b: torch.Tensor,
        fr: Any, tr: Any, cal: torch.Tensor | None,
    ) -> float:
        b_z, hq_z, ql_z, d_z = q_rs.shape
        g_z = hq_z // int(k_r.size(1))
        sc_f = 1.0 / math.sqrt(float(d_z))
        cn_z = fr.closed_nodes.clamp(0, tr.n_nodes - 1)
        lv_z = tr.node_level[cn_z]
        li_z = cn_z - tr.level_offsets_t[lv_z]
        tlo_z = tr.sink_len + (li_z << lv_z) * tr.page_size
        thi_z = tr.sink_len + ((li_z + 1) << lv_z) * tr.page_size
        cal_z = torch.zeros_like(fr.closed_lo, dtype=torch.float64) if cal is None else cal.to(torch.float64)
        kr_e = (k_r.repeat_interleave(g_z, dim=1) if g_z > 1 else k_r).to(torch.float64)
        kb_e = (k_b.repeat_interleave(g_z, dim=1) if g_z > 1 else k_b).to(tr.k_mean.dtype)
        sr = torch.matmul(q_rs.to(torch.float64) * sc_f, kr_e.transpose(-1, -2))
        sb = torch.matmul(q_bs.to(tr.k_mean.dtype) * sc_f, kb_e.transpose(-1, -2)).to(torch.float64)
        k_all = torch.arange(int(k_r.size(2)), dtype=torch.int64).reshape(1, 1, 1, -1)
        q_all = torch.arange(fr.q_start, fr.q_end, dtype=torch.int64).reshape(1, 1, -1, 1)
        c_m = k_all <= q_all
        eff = sb.clone()
        for fi in range(int(fr.closed_valid.size(-1))):
            in_f = fr.closed_valid[..., fi : fi + 1] & (k_all >= tlo_z[..., fi : fi + 1]) & (
                k_all < thi_z[..., fi : fi + 1]
            )
            fit_f = (
                minimax_fitted_score_v80(
                    fr.closed_lo[..., fi : fi + 1].to(torch.float64),
                    fr.closed_width[..., fi : fi + 1].to(torch.float64).clamp_min(0.0),
                    sb,
                )
                + cal_z[..., fi : fi + 1]
            )
            eff = torch.where(in_f, fit_f, eff)
        mr = torch.where(c_m, sr, -float("inf")).amax(dim=-1, keepdim=True)
        mb = torch.where(c_m, eff, -float("inf")).amax(dim=-1, keepdim=True)
        pr = torch.where(c_m, torch.exp((sr - mr).clamp_max(0.0)), 0.0)
        pb = torch.where(c_m, torch.exp((eff - mb).clamp_max(0.0)), 0.0)
        pr = pr / pr.sum(dim=-1, keepdim=True).clamp_min(1.0e-300)
        pb = pb / pb.sum(dim=-1, keepdim=True).clamp_min(1.0e-300)
        return float((0.5 * (pr - pb).abs().sum(dim=-1)).sum().item())

    q_tv, k_tv, v_tv = _rand_qkv(b=1, h_q=4, h_kv=2, t=128, d=16, dtype=torch.float64, seed=1704)
    q_tv2, k_tv2, _ = _rand_qkv(b=1, h_q=4, h_kv=2, t=128, d=16, dtype=torch.float64, seed=1705)
    tr_tv = build_dyadic_moment_tree_v80(k_tv, v_tv, sink_len=4, page_size=16, acc_dtype=torch.float64)
    cv_tv = build_per_query_cover_v80(q_start=64, q_end=128, local_window=16, tree=tr_tv, device=q_tv.device)
    fr_tv = select_adaptive_frontier_v80(q_tv[:, :, 64:128, :] * 0.25, k_tv, tr_tv, cv_tv, b_open=2)
    cal_tv = torch.linspace(-0.2, 0.2, fr_tv.closed_lo.numel(), dtype=torch.float64).reshape_as(fr_tv.closed_lo)
    z_lse = torch.zeros((1, 4, 64), dtype=torch.float64)
    ref_tv_val = _ref_routing_tv_for_fi(
        q_tv2[:, :, 64:128, :], k_tv2, q_tv[:, :, 64:128, :], k_tv, fr_tv, tr_tv, cal_tv
    )
    for ks_t in (4, 17, 256):  # ks_t=4 hits pure-sink n_p==0 tile; ks_t=17 hits straddling page boundaries!
        got_tv_s, got_tv_n = compute_dense_vs_bridge_routing_tv_chunk_v80(
            q_tv2[:, :, 64:128, :], k_tv2, z_lse, q_tv[:, :, 64:128, :], k_tv, z_lse,
            fr_tv, tr_tv, calib_bias_slice=cal_tv, q_sub=16, k_sub=ks_t,
        )
        assert float(got_tv_n.item()) == float(1 * 4 * 64)
        assert abs(float(got_tv_s.item()) - ref_tv_val) < 1e-13
    # `F01`: Exact default `k_sub=256` bit-equality on `T=513` (multi-tile reduction order preserved vs `9eedf76`!)
    q513, k513, v513 = _rand_qkv(b=1, h_q=2, h_kv=1, t=513, d=16, dtype=torch.float64, seed=1709)
    q513r, k513r, _ = _rand_qkv(b=1, h_q=2, h_kv=1, t=513, d=16, dtype=torch.float64, seed=1710)
    tr513 = build_dyadic_moment_tree_v80(k513, v513, sink_len=4, page_size=16, acc_dtype=torch.float64)
    cv513 = build_per_query_cover_v80(q_start=497, q_end=513, local_window=64, tree=tr513, device=q513.device)
    fr513 = select_adaptive_frontier_v80(q513[:, :, 497:513, :] * 0.25, k513, tr513, cv513, b_open=4)
    z513 = torch.zeros((1, 2, 16), dtype=torch.float64)
    tv_def, _ = compute_dense_vs_bridge_routing_tv_chunk_v80(
        q513r[:, :, 497:513, :], k513r, z513, q513[:, :, 497:513, :], k513, z513, fr513, tr513,
    )
    tv_256, _ = compute_dense_vs_bridge_routing_tv_chunk_v80(
        q513r[:, :, 497:513, :], k513r, z513, q513[:, :, 497:513, :], k513, z513, fr513, tr513, k_sub=256,
    )
    assert float(tv_def.item()) == float(tv_256.item())
    assert abs(float(tv_def.item()) - _ref_routing_tv_for_fi(
        q513r[:, :, 497:513, :], k513r, q513[:, :, 497:513, :], k513, fr513, tr513, None
    )) < 1e-13
    # Counterexample A (`-2e29` + orthogonal key) exact TV == 0.0!
    tv_so, tv_no = compute_dense_vs_bridge_routing_tv_chunk_v80(
        torch.zeros_like(qn2[:, :, 96:97, :]), torch.zeros_like(kn_orth), torch.zeros((1, 1, 1), dtype=torch.float64),
        qn2[:, :, 96:97, :], kn_orth, bo["lse_out"], fro, tro,
    )
    assert float((tv_so / tv_no).item()) == 0.0
    # `compute_routing_tv=False` skips TV cleanly (`0.0` count) while preserving ALL other diagnostics bit-identically!
    ld_with = _evaluate_layer_bridge_diagnostics_v80(
        q_tv2, k_tv2, q_tv, k_tv, v_tv, arm="A5", layer_idx=1, anchor_layers=(0,),
        sink_len=4, local_window=16, page_size=16, middle_b_open=2, anchor_b_open=2,
        tau_wake=0.20, q_chunk=64, compute_routing_tv=True,
    )
    ld_skip = _evaluate_layer_bridge_diagnostics_v80(
        q_tv2, k_tv2, q_tv, k_tv, v_tv, arm="A5", layer_idx=1, anchor_layers=(0,),
        sink_len=4, local_window=16, page_size=16, middle_b_open=2, anchor_b_open=2,
        tau_wake=0.20, q_chunk=64, compute_routing_tv=False,
    )
    assert ld_with["routing_tv_count"] > 0.0 and ld_skip["routing_tv_count"] == 0.0 and ld_skip["routing_tv_sum"] == 0.0
    for k_d in ld_with:
        if k_d not in ("routing_tv_sum", "routing_tv_count"):
            assert ld_with[k_d] == ld_skip[k_d]
    # 4-dtype FakeCUDA dispatch purity on vectorized `compute_dense_vs_bridge_routing_tv_chunk_v80` (`0` traps!)
    class _TvFakeGuard(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.bad: list[str] = []
        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            s = str(func)
            if any(b in s for b in ("lift_fresh", "_local_scalar_dense", "nonzero", "bincount", "linalg")):
                self.bad.append(s)
            return func(*args, **(kwargs or {}))
    with FakeTensorMode():
        for dt_tv in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            qf_t = torch.empty((1, 4, 64, 16), device="cuda", dtype=dt_tv)
            kf_t = torch.empty((1, 2, 64, 16), device="cuda", dtype=dt_tv)
            vf_t = torch.empty((1, 2, 64, 16), device="cuda", dtype=dt_tv)
            gd_t = _TvFakeGuard()
            with gd_t:
                trf = build_dyadic_moment_tree_v80(kf_t, vf_t, sink_len=4, page_size=16)
                cvf = build_per_query_cover_v80(q_start=32, q_end=64, local_window=16, tree=trf, device=qf_t.device)
                frf = select_adaptive_frontier_v80(qf_t[:, :, 32:64, :] * 0.25, kf_t, trf, cvf, b_open=2)
                zlf = torch.empty((1, 4, 32), device="cuda", dtype=torch.float64)
                tvs_f, tvn_f = compute_dense_vs_bridge_routing_tv_chunk_v80(
                    qf_t[:, :, 32:64, :], kf_t, zlf, qf_t[:, :, 32:64, :], kf_t, zlf, frf, trf
                )
            assert not gd_t.bad and tvs_f.device.type == "cuda" and tvn_f.device.type == "cuda"

    # B10: Two-domain pooled A8 (non-empty domain + empty domain -> equals non-empty mean, NOT halved!) & q=0 -> 0 bias
    q10, k10, v10 = _rand_qkv(b=1, h_q=2, h_kv=1, t=64, d=16, dtype=torch.float64, seed=303)
    s1, c1 = fit_layer_bucket_calibration_v80(
        q10, k10, v10, sink_len=4, local_window=8, page_size=8, b_open=0, gate_by_alarm=False, return_stats=True
    )
    s0, c0 = fit_layer_bucket_calibration_v80(
        torch.zeros_like(q10), k10, v10, sink_len=4, local_window=8, page_size=8, b_open=0, gate_by_alarm=False,
        return_stats=True,
    )
    assert float(c0.sum().item()) == 0.0
    pooled = torch.where((c1 + c0) > 0.0, (s1 + s0) / (c1 + c0).clamp_min(1.0), 0.0).clamp(-2.0, 2.0)
    direct = fit_layer_bucket_calibration_v80(
        q10, k10, v10, sink_len=4, local_window=8, page_size=8, b_open=0, gate_by_alarm=False, eta=2.0
    )
    assert float((pooled - direct).abs().max().item()) < 1e-12
    # Zero query with non-zero calibration table must produce exact mean (ZERO calibration bias!)
    cal_big = BucketCalibrationTableV80(
        bucket_edges=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), eta=2.0, c_table={0: torch.full((1, 7), 2.0, dtype=torch.float64)}
    )
    r_z0 = compute_bridge_arm_layer_output_v80(
        "A0", torch.zeros_like(q10), k10, v10, layer_idx=0, sink_len=4, local_window=8, page_size=8
    )
    r_z8 = compute_bridge_arm_layer_output_v80(
        "A8", torch.zeros_like(q10), k10, v10, layer_idx=0, sink_len=4, local_window=8, page_size=8,
        middle_b_open=0, calib_table=cal_big, use_cuda_graph=False,
    )
    assert float((r_z8["o_out"] - r_z0["o_out"]).abs().max().item()) < 1e-12

    # B11: Exact boundary top-1 score 20 + closed 2nd peak 19 -> true routing TV ~ 0.2687 & missed weight ~ 0.2689!
    q11 = torch.zeros((1, 1, 80, 16), dtype=torch.float64)
    k11 = torch.zeros((1, 1, 80, 16), dtype=torch.float64)
    v11 = torch.ones((1, 1, 80, 16), dtype=torch.float64)
    q11[:, :, 79, 0] = 4.0
    k11[:, :, 25, 0] = 20.0  # right-boundary remote exact (S=4, W=48 -> [4,20) closed, [20,32) exact!)
    k11[:, :, 10, 0] = 19.0  # inside closed leaf [4, 20)!
    ld11 = _evaluate_layer_bridge_diagnostics_v80(
        q11, k11, q11, k11, v11, arm="A4", layer_idx=1, anchor_layers=(0,),
        sink_len=4, local_window=48, page_size=16, middle_b_open=0, anchor_b_open=0, tau_wake=0.20, q_chunk=80,
    )
    # Check routing TV on query 79 directly via compute_dense_vs_bridge_routing_tv_chunk_v80
    tr11 = build_dyadic_moment_tree_v80(k11, v11, sink_len=4, page_size=16, acc_dtype=torch.float64)
    cv11 = build_per_query_cover_v80(q_start=79, q_end=80, local_window=48, tree=tr11, device=q11.device)
    fr11 = select_adaptive_frontier_v80(q11[:, :, 79:80, :] * 0.25, k11, tr11, cv11, b_open=0)
    b11 = minimax_dyadic_bridge_attn_v80(q11[:, :, 79:80, :], k11, v11, tr11, cv11, fr11, use_cuda_graph=False)
    lse_d79 = torch.logsumexp(torch.matmul(q11[:, :, 79:80, :] * 0.25, k11.transpose(-1, -2)), dim=-1)
    tv_s, tv_n = compute_dense_vs_bridge_routing_tv_chunk_v80(
        q11[:, :, 79:80, :], k11, lse_d79, q11[:, :, 79:80, :], k11, b11["lse_out"], fr11, tr11
    )
    assert float((tv_s / tv_n).item()) == pytest.approx(0.26874, abs=5e-3)
    assert ld11["budget_kl_fire_missed"] / ld11["budget_kl_fire_total"] == pytest.approx(0.26894, abs=5e-3)

    # B12 + B14: A9 strict causality, score=5000 -> 1.0, cached MGS2 cos < 1e-12!
    clear_a9_projection_cache_v80()
    for d_orth in (64, 128):
        w_m = _build_mgs2_orthogonal_features_v80(d_orth, d_orth, 20260801, torch.device("cpu"))
        w_m2 = _build_mgs2_orthogonal_features_v80(d_orth, d_orth, 20260801, torch.device("cpu"))
        assert w_m is w_m2
        wn = w_m / torch.sqrt((w_m * w_m).sum(dim=0, keepdim=True))
        gram = wn.T @ wn - torch.eye(d_orth, dtype=torch.float64)
        assert float(gram.abs().max().item()) < 1e-12
    for dt in (torch.float32, torch.float64):
        qa, ka, va = _rand_qkv(b=1, h_q=2, h_kv=1, t=100, d=16, dtype=dt, seed=1212)
        ka_fut = ka.clone()
        ka_fut[:, :, 99, :] = 50.0
        ra0 = positive_feature_state_attn_v80(qa, ka, va, sink_len=4, local_window=12, num_features=16)
        raf = positive_feature_state_attn_v80(qa, ka_fut, va, sink_len=4, local_window=12, num_features=16)
        assert float((ra0["o_out"][:, :, 85, :] - raf["o_out"][:, :, 85, :]).abs().max().item()) == 0.0
        # Score 5000 remote needle + all-one values -> exact 1.0 in BOTH FP32 & FP64!
        q5 = torch.zeros((1, 1, 64, 16), dtype=dt)
        k5 = torch.zeros((1, 1, 64, 16), dtype=dt)
        v5 = torch.ones((1, 1, 64, 16), dtype=dt)
        q5[:, :, :, 0] = 200.0
        k5[:, :, 12, 0] = 100.0
        r5 = positive_feature_state_attn_v80(q5, k5, v5, sink_len=4, local_window=8, num_features=16)
        assert bool(torch.isfinite(r5["o_out"]).all().item())
        assert float((r5["o_out"] - 1.0).abs().max().item()) < 1e-5

    # Subquadratic band helper standalone check
    sl_res = compute_band_sink_local_exact_v80(q10, k10, v10, sink_len=4, local_window=8)
    assert sl_res["o_sl_cond"].shape == q10.shape and bool(torch.isfinite(sl_res["lse_sl"]).all().item())


def test_all_10_arms_and_needle_mass() -> None:
    """Verify all 10 arms A0-A9, anchor defaults, error checks & needle mass helper."""
    assert default_anchor_layers_v80(1) == (0,)
    assert default_anchor_layers_v80(2) == (0, 1)
    assert default_anchor_layers_v80(24) == (0, 1, 2, 23)
    assert default_anchor_layers_v80(28) == (0, 1, 27)
    with pytest.raises(ValueError, match="n_layers"):
        default_anchor_layers_v80(0)
    q, k, v = _rand_qkv(b=1, h_q=4, h_kv=2, t=64, d=16, dtype=torch.float64, seed=202)
    c_l = fit_layer_bucket_calibration_v80(q, k, v, sink_len=4, local_window=8, page_size=8, b_open=2, eta=1.5)
    cal_tbl = BucketCalibrationTableV80(bucket_edges=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), eta=1.5, c_table={0: c_l})
    for arm in CANONICAL_BRIDGE_ARMS_V80:
        r0 = compute_bridge_arm_layer_output_v80(
            arm, q, k, v, layer_idx=0, anchor_layers=(0,), sink_len=4, local_window=8,
            page_size=8, middle_b_open=2, anchor_b_open=2, calib_table=cal_tbl,
            num_features_a9=16, use_cuda_graph=False, q_chunk=32,
        )
        assert r0["o_out"].shape == q.shape and bool(torch.isfinite(r0["o_out"]).all().item())
    with pytest.raises(ValueError, match="Unsupported bridge arm"):
        compute_bridge_arm_layer_output_v80("A99", q, k, v)

    from chord_v80.dense_bridge.arms import _lookup_calib_bias_v80

    assert _lookup_calib_bias_v80(torch.zeros((1, 1, 1, 1)), None, (1.0,)) is None
    q_mha, k_mha, v_mha = _rand_qkv(b=1, h_q=1, h_kv=1, t=8, d=16, dtype=torch.float64, seed=203)
    c_empty = fit_layer_bucket_calibration_v80(q_mha, k_mha, v_mha, sink_len=4, page_size=16)
    assert float(c_empty.abs().max().item()) == 0.0
    s_e, c_e = fit_layer_bucket_calibration_v80(
        q_mha, k_mha, v_mha, sink_len=4, page_size=16, return_stats=True
    )
    assert float(s_e.abs().max().item()) == 0.0 and float(c_e.abs().max().item()) == 0.0
    q_m32, k_m32, v_m32 = _rand_qkv(b=1, h_q=1, h_kv=1, t=32, d=16, dtype=torch.float64, seed=204)
    _ = fit_layer_bucket_calibration_v80(q_m32, k_m32, v_m32, sink_len=4, local_window=8, page_size=8, b_open=0)
    _ = compute_bridge_arm_layer_output_v80("A3", q_m32, k_m32, v_m32, sink_len=4, local_window=8, page_size=8)

    tree = build_dyadic_moment_tree_v80(k, v, sink_len=4, page_size=8, acc_dtype=torch.float64)
    cover = build_per_query_cover_v80(q_start=48, q_end=64, local_window=8, tree=tree, device=q.device)
    fr = select_adaptive_frontier_v80(q[:, :, 48:64, :] * 0.25, k, tree, cover, b_open=0)
    b_o = minimax_dyadic_bridge_attn_v80(q[:, :, 48:64, :], k, v, tree, cover, fr, use_cuda_graph=False)
    nm = compute_bridge_needle_mass_v80(
        q, k, b_o["lse_out"], fr, tree, query_pos=63, target_pos=10, calib_layer=c_l
    )
    lse_full = torch.zeros((1, 4, 64), dtype=torch.float64)
    lse_full[:, :, 48:64] = b_o["lse_out"]
    nm_full = compute_bridge_needle_mass_v80(q, k, lse_full, fr, tree, query_pos=63, target_pos=10)
    nm_fut = compute_bridge_needle_mass_v80(q, k, b_o["lse_out"], fr, tree, query_pos=50, target_pos=55)
    assert nm.shape == (1, 4) and bool((nm > 0.0).all().item()) and bool((nm_full > 0.0).all().item())
    assert float(nm_fut.abs().max().item()) == 0.0
    # Also cover MHA (g_rep == 1) in compute_bridge_needle_mass_v80
    tm32 = build_dyadic_moment_tree_v80(k_m32, v_m32, sink_len=4, page_size=8, acc_dtype=torch.float64)
    cm32 = build_per_query_cover_v80(q_start=16, q_end=32, local_window=8, tree=tm32, device=q_m32.device)
    fm32 = select_adaptive_frontier_v80(q_m32[:, :, 16:32, :] * 0.25, k_m32, tm32, cm32, b_open=0)
    bm32 = minimax_dyadic_bridge_attn_v80(q_m32[:, :, 16:32, :], k_m32, v_m32, tm32, cm32, fm32, use_cuda_graph=False)
    nm_mha = compute_bridge_needle_mass_v80(q_m32, k_m32, bm32["lse_out"], fm32, tm32, query_pos=31, target_pos=6)
    assert nm_mha.shape == (1, 1) and bool((nm_mha > 0.0).all().item())


def test_b01_real_monitor_b03_gates_b04_two_hop_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close B01 (real GPUMonitorThreadV80), B03 (non-vacuous 11 gates + RC=2), B04 (two-hop) & B10 (doc split)."""
    sm = run_smoke_v80(device="cpu")
    assert sm["smoke_passed"] is True and sm["sound_alarm_fn_total"] == 0.0
    assert sm["schema_version"] == DENSE_BRIDGE_SCHEMA_V80 and sm["exact_cell_parity_ok"] is True

    # B03: Astra's vacuous T=32 {A3, A4, A7} witness MUST have all_gates_passed == False!
    mini = MiniDenseGqaModelV80(vocab_size=128, d_model=64, num_heads=4, num_kv_heads=2, n_layers=2)
    rep_vac = run_dense_bridge_ablation_v80(
        mini, {"prose": torch.arange(1, 33).unsqueeze(0)}, arms=("A3", "A4", "A7"),
        sink_len=4, local_window=64, page_size=16, middle_b_open=1, anchor_b_open=1,
        chunk_v=32, token_chunk=16, q_chunk=16, use_cuda_graph=False,
    )
    assert rep_vac["acceptance_gates"]["all_gates_passed"] is False
    assert rep_vac["acceptance_gates"]["calibrated_terminal_kl_le_0p10"]["status"] == "unevaluated"
    assert rep_vac["acceptance_gates"]["two_hop_needle_mass_ge_0p95_dense"]["status"] == "unevaluated"
    assert rep_vac["acceptance_gates"]["protected_free_generation_no_regression"]["status"] == "unevaluated"
    assert rep_vac["arms"]["A3"]["subquadratic_all_layers"] is False
    assert rep_vac["arms"]["A4"]["subquadratic_all_layers"] is True

    # B03: Negative KL/TV/leak & string "false" parity MUST fail; valid 11/11 passes!
    bad_summary = {
        "calibration": {"fitted": True},
        "arms": {"A3": {"mean_terminal_kl": -0.01}, "A4": {"mean_terminal_kl": 0.0},
                 "A8": {"mean_terminal_kl": -0.01, "worst_domain_terminal_kl": -0.01}},
        "diagnostics": {
            "sound_alarm_fn_total": 0.0, "fire_total": 10.0,
            "budget_truncated_kl_firing_leak": -0.01, "budget_kl_fire_total": 1.0,
            "mean_downstream_routing_tv": -0.01, "routing_tv_count": 10.0,
            "multidecoy_needle_mass_ratio_vs_dense": 1.0, "multidecoy_needle_mass_dense_sum": 1.0,
            "two_hop_evaluated": True, "two_hop_needle_mass_ratio_vs_dense": 1.0, "two_hop_needle_mass_dense_sum": 1.0,
        },
        "exact_cell_parity_ok": "false",
        "free_generation_no_regression": True,
    }
    g_bad = evaluate_stage4_acceptance_gates_v80(bad_summary)
    assert g_bad["all_gates_passed"] is False and g_bad["exact_cell_parity_ok"]["pass"] is None
    assert g_bad["calibrated_terminal_kl_le_0p10"]["evaluated"] is False
    good_summary = {
        "config": {
            "seq_len": 64, "sink_len": 4, "local_window": 16, "page_size": 16,
            "middle_b_open": 1, "anchor_b_open": 2,
        },
        "cal_eval_disjoint_verified": True,
        "calibration": {"fitted": True, "total_count": 100.0},
        "arms": {"A3": {"mean_terminal_kl": 0.02}, "A4": {"mean_terminal_kl": 0.03},
                 "A8": {"mean_terminal_kl": 0.04, "worst_domain_terminal_kl": 0.08}},
        "diagnostics": {
            "evaluated_arm": "A8", "closed_cells_mean": 2.0,
            "sound_alarm_fn_total": 0.0, "fire_total": 10.0,
            "budget_truncated_kl_firing_leak": 0.01, "budget_kl_fire_total": 1.0,
            "mean_downstream_routing_tv": 0.02, "routing_tv_count": 10.0,
            "multidecoy_needle_mass_ratio_vs_dense": 0.99, "multidecoy_needle_mass_dense_sum": 1.0,
            "two_hop_evaluated": True, "two_hop_distinct_from_multidecoy": True,
            "two_hop_needle_mass_ratio_vs_dense": 0.98, "two_hop_needle_mass_dense_sum": 1.0,
        },
        "exact_cell_parity_ok": True,
        "free_generation_no_regression": True,
        "free_generation_evidence": {
            "evaluated_arm": "A8", "seq_len": 64, "sink_len": 4, "local_window": 16, "page_size": 16,
            "middle_b_open": 1, "anchor_b_open": 2, "num_prompts": 16,
            "dense_pass_rate": 0.90, "bridge_pass_rate": 0.90, "no_regression": True,
        },
    }
    g_good = evaluate_stage4_acceptance_gates_v80(good_summary)
    assert g_good["offline_10_gates_passed"] is True and g_good["all_gates_passed"] is True
    # B03/B10 R4+R5: Bare bool, mismatched config (W=256 vs 16), OR cal_eval_disjoint_verified=False MUST fail!
    bad_fg = json.loads(json.dumps(good_summary))
    bad_fg["free_generation_evidence"] = None
    assert evaluate_stage4_acceptance_gates_v80(bad_fg)["all_gates_passed"] is False
    bad_fg_cfg = json.loads(json.dumps(good_summary))
    bad_fg_cfg["free_generation_evidence"]["local_window"] = 256
    assert evaluate_stage4_acceptance_gates_v80(bad_fg_cfg)["all_gates_passed"] is False
    # B03 R6: Python bool True == 1 MUST NOT spoof integer opening budget!
    bad_fg_bool = json.loads(json.dumps(good_summary))
    bad_fg_bool["free_generation_evidence"]["middle_b_open"] = True
    assert evaluate_stage4_acceptance_gates_v80(bad_fg_bool)["all_gates_passed"] is False
    bad_dj = json.loads(json.dumps(good_summary))
    bad_dj["cal_eval_disjoint_verified"] = False
    assert evaluate_stage4_acceptance_gates_v80(bad_dj)["offline_10_gates_passed"] is False
    # B03 R3: Empty calibration (`total_count=0`), non-A8 `evaluated_arm="A7"`, or `closed_cells_mean=0` MUST fail!
    bad_a7 = json.loads(json.dumps(good_summary))
    bad_a7["diagnostics"]["evaluated_arm"] = "A7"
    assert evaluate_stage4_acceptance_gates_v80(bad_a7)["all_gates_passed"] is False
    bad_c0 = json.loads(json.dumps(good_summary))
    bad_c0["calibration"]["total_count"] = 0.0
    assert evaluate_stage4_acceptance_gates_v80(bad_c0)["all_gates_passed"] is False
    # B03/B04/B10 R3-R5: Reject competition.repeat, prose reuse, hop2==query, bad flags, 16-gram overlap!
    ev_r3 = {
        "prose": torch.arange(1, 33).unsqueeze(0),
        "multi_decoy_retrieval": torch.arange(33, 65).unsqueeze(0),
    }
    with pytest.raises(ValueError, match="identical rows"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=ev_r3["multi_decoy_retrieval"].repeat(2, 1),
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="identical rows"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=ev_r3["prose"],
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="strict int positions"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=torch.arange(65, 97).unsqueeze(0),
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 31},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="must be bool True"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=torch.arange(65, 97).unsqueeze(0),
            two_hop_meta={
                "probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18,
                "hops_separated": 0,
            },
            arms=("A4",), use_cuda_graph=False,
        )
    # B03/B04/B10 R6: Reject non-uniform eval seq_len, needle_pos == query_pos, & eval key named 'two_hop_associative'!
    with pytest.raises(ValueError, match="uniform seq_len"):
        run_dense_bridge_ablation_v80(
            mini, {"prose": torch.arange(1, 33).unsqueeze(0), "code": torch.arange(33, 57).unsqueeze(0)},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="strict int positions"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, retrieval_meta={"probe_mode": "competition", "query_pos": 31, "needle_pos": 31},
            arms=("A4",), use_cuda_graph=False,
        )
    th_col = torch.arange(65, 97).unsqueeze(0)
    th_col_1 = th_col.clone()
    th_col_1[0, 0] = 120
    with pytest.raises(ValueError, match="16-gram"):
        run_dense_bridge_ablation_v80(
            mini, {**ev_r3, "two_hop_associative": th_col}, two_hop_batch=th_col_1,
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
            arms=("A4",), use_cuda_graph=False,
        )
    th_1tok = ev_r3["multi_decoy_retrieval"].clone()
    th_1tok[0, 0] = 99
    with pytest.raises(ValueError, match="16-gram"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=th_1tok,
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="strict int positions"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=torch.arange(65, 97).unsqueeze(0),
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6},
            arms=("A4",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="two_hop_associative"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, two_hop_batch=torch.arange(65, 97).unsqueeze(0),
            two_hop_meta={"probe_mode": "competition", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
            arms=("A4",), use_cuda_graph=False,
        )
    cal_r3 = {"prose": torch.arange(97, 113).unsqueeze(0)}
    with pytest.raises(ValueError, match="16-gram overlap"):
        run_dense_bridge_ablation_v80(
            mini, ev_r3, cal_batches=cal_r3, two_hop_batch=cal_r3["prose"],
            two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 15, "needle_pos": 5, "hop2_pos": 10},
            arms=("A8",), use_cuda_graph=False,
        )
    # Empty calibration (seq_len=16, S=4, P=16 -> 0 complete pages!) MUST set fitted=False & fail all_gates_passed!
    rep_empty_cal = run_dense_bridge_ablation_v80(
        mini, ev_r3, cal_batches=cal_r3,
        two_hop_batch=torch.arange(65, 97).unsqueeze(0),
        two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
        arms=("A3", "A4", "A8"), sink_len=4, local_window=16, page_size=16,
        middle_b_open=1, anchor_b_open=1, chunk_v=32, token_chunk=16, q_chunk=16,
        free_generation_no_regression=True, use_cuda_graph=False,
    )
    assert rep_empty_cal["calibration"]["fitted"] is False and rep_empty_cal["calibration"]["total_count"] == 0.0
    assert rep_empty_cal["acceptance_gates"]["all_gates_passed"] is False
    # B10 R4: verify_cal_eval_disjoint=False MUST record cal_eval_disjoint_verified=False & fail acceptance!
    rep_nodisj = run_dense_bridge_ablation_v80(
        mini, ev_r3, cal_batches=cal_r3, verify_cal_eval_disjoint=False,
        two_hop_batch=torch.arange(65, 97).unsqueeze(0),
        two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 31, "needle_pos": 6, "hop2_pos": 18},
        arms=("A8",), sink_len=4, local_window=8, page_size=8,
        middle_b_open=1, anchor_b_open=1, chunk_v=32, token_chunk=16, q_chunk=16, use_cuda_graph=False,
    )
    assert rep_nodisj["cal_eval_disjoint_verified"] is False
    assert rep_nodisj["acceptance_gates"]["all_gates_passed"] is False

    # B10: Overlapping cal/eval & short < 16 splits MUST be rejected by observatory!
    ev_b = {"prose": torch.arange(1, 33).unsqueeze(0)}
    with pytest.raises(ValueError, match="16-gram overlap"):
        run_dense_bridge_ablation_v80(mini, ev_b, cal_batches=ev_b, arms=("A8",), use_cuda_graph=False)
    with pytest.raises(ValueError, match="< 16"):
        run_dense_bridge_ablation_v80(
            mini, {"prose": torch.arange(1, 13).unsqueeze(0)},
            cal_batches={"prose": torch.arange(20, 32).unsqueeze(0)}, arms=("A8",), use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="non-empty"):
        run_dense_bridge_ablation_v80(mini, {})
    with pytest.raises(ValueError, match="Unsupported arm"):
        run_dense_bridge_ablation_v80(mini, ev_b, arms=("A99",))
    # B03 R7: Reject bool runtime budgets (e.g. middle_b_open=True) before any int(...) coercion!
    with pytest.raises(TypeError, match="exact int"):
        run_dense_bridge_ablation_v80(mini, ev_b, arms=("A4",), middle_b_open=True)
    mini_nolm = MiniDenseGqaModelV80(vocab_size=64, d_model=32, num_heads=2, num_kv_heads=1, n_layers=1)
    del mini_nolm.lm_head
    with pytest.raises(ValueError, match="lm_head"):
        run_dense_bridge_ablation_v80(mini_nolm, ev_b)

    # Transactional .training restoration on exception inside direct-replacement hook
    refs = discover_gqa_attention_layers_v80(mini)
    mini.train(True)
    mini.model.norm.train(False)
    with pytest.raises(RuntimeError, match="hook_boom"):
        _forward_with_direct_attn_replacement_v80(
            mini, torch.arange(16).unsqueeze(0), refs,
            {0: lambda *_a: (_ for _ in ()).throw(RuntimeError("hook_boom"))},
        )
    assert mini.training is True and mini.model.norm.training is False
    # Cover q_norm/k_norm + single-pass calibration + _scalar_f64 & verify_exact_cell_parity in FakeTensorMode
    refs_n = [dc_replace(r, q_norm=nn.Identity(), k_norm=nn.Identity()) for r in refs]
    _, qkv_n = _forward_with_direct_attn_replacement_v80(
        mini, torch.arange(16).unsqueeze(0), refs_n, {}, capture_qkv_layers=(0,)
    )
    assert 0 in qkv_n
    cal_n = fit_model_bucket_calibration_v80(
        mini, refs_n, {"prose": torch.arange(1, 33).unsqueeze(0)},
        anchor_layers=(0,), sink_len=2, local_window=8, page_size=8, middle_b_open=1, anchor_b_open=1, q_chunk=16,
    )
    assert 0 in cal_n.c_table
    with FakeTensorMode():
        assert _scalar_f64(torch.empty((), device="cuda")) == 0.0
        assert verify_exact_cell_parity_v80(device=torch.device("cuda"), dtype=torch.bfloat16, d_head=16) == (True, 0.0)

    # Rule 1 CPU fail-closed refusal
    with pytest.raises(RuntimeError, match="physical CUDA GPU"):
        run_live_hf_dense_bridge_v80(model_id="Qwen/Qwen2.5-0.5B", device="cpu")

    # B01 + B04 + B10: Live runner with REAL GPUMonitorThreadV80 (mocking ONLY nvidia-smi) + 2-doc JSONL split!
    class _CharTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [ord(c) % 120 + 1 for c in txt]

    tok = _CharTok()
    jsonl_2doc = tmp_path / "corpus_2doc.jsonl"
    recs_2 = [
        {"domain": "prose", "text": " ".join(f"calprose{i} aa{i*3} bb{i*7}" for i in range(180))},
        {"domain": "prose", "text": " ".join(f"evalprose{i} cc{i*5} dd{i*11}" for i in range(180))},
        {"domain": "code", "text": " ".join(f"def calfn_{i}(x): return x + {i*13}" for i in range(180))},
        {"domain": "code", "text": " ".join(f"def evalfn_{i}(y): return y * {i*17}" for i in range(180))},
        {"domain": "math", "text": " ".join(f"AlphaAdd {i*19+1} plus {i*23+2} gives {i*42+3}." for i in range(180))},
        {"domain": "math", "text": " ".join(f"BetaMul {i*29+4} times {i*31+5} makes {i*60+9}." for i in range(180))},
        {"domain": "multi_decoy_retrieval", "text": " ".join(f"station_{i} platform_{i*5}" for i in range(220))},
        {"domain": "multi_decoy_retrieval", "text": " ".join(f"harbor_{i} vessel_{i*7}" for i in range(220))},
    ]
    jsonl_2doc.write_text("\n\n" + "\n".join(json.dumps(r) for r in recs_2) + "\n", encoding="utf-8")

    mini_live = MiniDenseGqaModelV80(vocab_size=128, d_model=64, num_heads=4, num_kv_heads=2, n_layers=2)
    rev_hex = "a" * 40
    mini_live.config._commit_hash = rev_hex
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=staticmethod(lambda _m, revision=None: tok))  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=staticmethod(lambda _m, revision=None, dtype=None, attn_implementation="sdpa": mini_live)
    )  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nn.Module, "to", lambda self, *_a, **_kw: self)

    from chord_v80.attention_anatomy.corpus import load_real_4domain_corpus_v80 as _orig_load
    def _cpu_load(t_arg: Any, **kw: Any) -> Any:
        kw["device"] = torch.device("cpu")
        return _orig_load(t_arg, **kw)
    monkeypatch.setattr("chord_v80.dense_bridge.cli.load_real_4domain_corpus_v80", _cpu_load)
    # Mock ONLY sample_nvidia_smi_v80 inside live_loader so REAL GPUMonitorThreadV80 executes end-to-end (`B01`)!
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda label="", host_cpu_util_pct=0.0, step_time_s=None: {
            "label": label,
            "available": True,
            "gpu_util_pct": 88.0,
            "mem_util_pct": 42.0,
            "vram_used_mib": 1200.0,
            "vram_total_mib": 22560.0,
            "power_w": 55.0,
            "host_cpu_util_pct": host_cpu_util_pct,
            "step_time_s": step_time_s,
        },
    )

    out_p = tmp_path / "live_bridge.json"
    buf_err, buf_out = io.StringIO(), io.StringIO()
    with redirect_stderr(buf_err), redirect_stdout(buf_out):
        res_live = run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=1, num_decoys=1, arms=("A0", "A4", "A8"),
            sink_len=4, local_windows=(8, 16), page_size=8, middle_b_open=1, anchor_b_open=2,
            chunk_v=32, token_chunk=32, q_chunk=32, corpus_jsonl=jsonl_2doc, output_path=out_p,
            monitor_interval_s=0.05,
        )
    assert buf_out.getvalue() == "" and "[DB] W=8 arm=A8" in buf_err.getvalue()
    assert out_p.is_file() and Path(f"{out_p}.partial.json").is_file()
    assert res_live["cal_eval_split_mode"] == "document_level_before_packing"
    assert res_live["primary_report"]["diagnostics"]["two_hop_evaluated"] is True
    assert res_live["gpu_telemetry"]["stop_and_fix_triggered"] is False
    assert len(res_live["gpu_telemetry"]["step_timings"]) >= 3
    # Verify batch-scaled extra_bytes_per_layer (`B14`)
    cfg_w8 = res_live["primary_report"]["config"]
    exp_eb = cfg_w8["eval_batch_size"] * cfg_w8["compact_tree_slots_per_layer"] * 2 * node_bytes_v80(16)
    assert cfg_w8["extra_bytes_per_layer"] == exp_eb

    # Fast mock of self_test for remaining CLI edge-branch checks (full self_test already ran above!)
    monkeypatch.setattr(
        "chord_v80.dense_bridge.cli.run_self_test_v80",
        lambda device="cpu": {"self_test_passed": True, "triton_bridge_kernel_src_sha256": "0" * 64},
    )
    # B10 R3: 1-doc JSONL with cal_batch_size > 0 MUST fail closed (mandatory doc-level split before packing!)
    jsonl_1doc = tmp_path / "corpus_1doc.jsonl"
    recs_1 = [
        {"domain": "prose", "text": " ".join(f"p{i}a{i*3}b{i*7}" for i in range(260))},
        {"domain": "code", "text": " ".join(f"f{i}(x{i})=x{i}+{i*13}" for i in range(260))},
        {"domain": "math", "text": " ".join(f"m{i}:{i*19}+{i*23}={i*42}" for i in range(260))},
        {"domain": "multi_decoy_retrieval", "text": " ".join(f"h{i}g{i*5}t{i*11}" for i in range(260))},
    ]
    jsonl_1doc.write_text("\n".join(json.dumps(r) for r in recs_1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="document-level"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=1, num_decoys=1, arms=("A0", "A4"),
            sink_len=4, local_windows=(8,), page_size=8, corpus_jsonl=jsonl_1doc, output_path=None,
        )
    # Cover HF dataset whole-article doc-level split path (`corpus_jsonl=None`, `cal_batch_size=1`, `B10` R4)!
    from chord_v80.dense_bridge.cli import _build_hf_doc_disjoint_jsonl_v80, _group_wikitext_articles_v80
    arts_grouped = _group_wikitext_articles_v80([
        "preamble ignored", " = Art One = ", "para1a", " = = Sub = = ", "para1b",
        " = Art Two = ", "para2a", "para2b",
    ])
    assert len(arts_grouped) == 2 and "para1a" in arts_grouped[0] and "para1b" in arts_grouped[0]
    assert "preamble" not in arts_grouped[0]
    assert _group_wikitext_articles_v80(["p1", "p2", "p3", "p4"]) == []
    fake_ds = types.ModuleType("datasets")
    def _mock_ld(name: str, *_a: Any, **_kw: Any) -> list[dict[str, str]]:
        if "wikitext" in name:
            return [
                {"text": " = Article One = "},
                {"text": " ".join(f"wp{j}q{j*3}z{j*5}" for j in range(100))},
                {"text": " ".join(f"wpb{j}r{j*3}m{j*5}" for j in range(100))},
                {"text": " = Article Two = "},
                {"text": " ".join(f"we{j}k{j*7}v{j*11}" for j in range(180))},
                {"text": " = Article Three = "},
                {"text": " ".join(f"wr{j}u{j*13}n{j*17}" for j in range(180))},
                {"text": " = Article Four = "},
                {"text": " ".join(f"wt{j}y{j*19}s{j*23}" for j in range(180))},
            ]
        if "mbpp" in name:
            # `#1696/#1697`: Simulate real MBPP boilerplate collision in eval half (3 cal + 3 eval; 2 clean needed)!
            shared_bp = " ".join(f"cp{j}a{j*3}" for j in range(10, 32))
            return [
                {"text": " ".join(f"cp{j}a{j*3}" for j in range(100)), "code": "r=1"},
                {"text": " ".join(f"cp{j}a{j*3}" for j in range(100, 200)), "code": "r=2"},
                {"text": " ".join(f"cp{j}a{j*3}" for j in range(200, 300)), "code": "r=3"},
                {"text": f"boiler {shared_bp} tail", "code": "s=0"},                 # intra-doc collision (dropped!)
                {"text": " ".join(f"ce{j}b{j*5}" for j in range(55)), "code": "s=1"},  # clean part 1 (<96 tok)
                {"text": " ".join(f"ce{j}b{j*5}" for j in range(55, 130)), "code": "s=2"},  # clean part 2
            ]
        return [
            {"question": " ".join(f"mp{j}c{j*7}" for j in range(180)), "answer": "a1"},
            {"question": " ".join(f"me{j}d{j*11}" for j in range(180)), "answer": "a2"},
        ]
    fake_ds.load_dataset = _mock_ld  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    cal_hf_p, eval_hf_p, th_hf_docs = _build_hf_doc_disjoint_jsonl_v80()
    cal_txt = cal_hf_p.read_text(encoding="utf-8")
    eval_txt = eval_hf_p.read_text(encoding="utf-8")
    assert "para" not in cal_txt and len(th_hf_docs) == 1
    assert "Article One" in cal_txt and "Article One" not in eval_txt
    res_hf_split = run_live_hf_dense_bridge_v80(
        model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
        seq_len=96, eval_batch_size=1, cal_batch_size=1, num_decoys=1, arms=("A0", "A4"),
        sink_len=4, local_windows=(8,), page_size=8, middle_b_open=1, anchor_b_open=1,
        chunk_v=32, token_chunk=32, q_chunk=32, corpus_jsonl=None, output_path=None,
        monitor_interval_s=0.05,
    )
    assert res_hf_split["cal_eval_split_mode"] == "document_level_before_packing"
    assert res_hf_split["corpus_disjointness"]["disjoint_ok"] is True
    # `F02/F03`: Direct tests for intra-row boundary, prefix truncation, row-boundary reset, blank lines & retrieval!
    from chord_v80.dense_bridge.cli import _filter_hf_eval_16gram_clean_v80
    class _IntTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [int(x) for x in txt.split()]
    cal_b = {"code": torch.arange(1, 33, dtype=torch.int64).reshape(1, 32)}
    # (a) Intra-row 8+8 boundary dropped, blank lines skipped, retrieval passed through, tail beyond need skipped
    ev_raw = tmp_path / "ev_boundary.jsonl"
    d_head = " ".join(str(x) for x in [100, 101, 102, 103, 1, 2, 3, 4, 5, 6, 7, 8])          # 12 tok, ends 1..8
    d_bad = " ".join(str(x) for x in [9, 10, 11, 12, 13, 14, 15, 16, 200, 201])              # hits 1..16 intra-row!
    d_ok = " ".join(str(x) for x in list(range(301, 321)) + list(range(1, 17)))              # collision BEYOND 32!
    d_tail = "401 402 403 404"                                                                # beyond need=32
    d_prose = " ".join(str(x) for x in list(range(501, 533)) + list(range(301, 317)))        # unused suffix hits code
    ev_raw.write_text(
        "\n".join([
            "",
            json.dumps({"domain": "prose", "text": d_prose}),
            json.dumps({"domain": "code", "text": d_head}),
            "   ",
            json.dumps({"domain": "code", "text": d_bad}),
            json.dumps({"domain": "code", "text": d_ok}),
            json.dumps({"domain": "code", "text": d_tail}),
            json.dumps({"domain": "multi_decoy_retrieval", "text": "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"}),
        ]) + "\n",
        encoding="utf-8",
    )
    ev_dedup = _filter_hf_eval_16gram_clean_v80(_IntTok(), cal_b, ev_raw, seq_len=32, batch_size=1, ngram=16)
    kept_recs = [json.loads(ln) for ln in ev_dedup.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in kept_recs if r["domain"] == "code"] == [d_head, d_ok]
    assert [r["domain"] for r in kept_recs].count("multi_decoy_retrieval") == 1
    # (b) Cross-row boundary collision straddling [0:32] and [32:64] MUST be kept!
    ev_row = tmp_path / "ev_rowbound.jsonl"
    r1 = " ".join(str(x) for x in list(range(600, 624)) + list(range(1, 9)))                 # row 0 ends with 1..8
    r2 = " ".join(str(x) for x in list(range(9, 17)) + list(range(700, 724)))                # row 1 starts with 9..16
    ev_row.write_text(
        "\n".join(json.dumps({"domain": "code", "text": t}) for t in (r1, r2)) + "\n", encoding="utf-8"
    )
    ev_row_d = _filter_hf_eval_16gram_clean_v80(_IntTok(), cal_b, ev_row, seq_len=32, batch_size=2, ngram=16)
    assert [json.loads(ln)["text"] for ln in ev_row_d.read_text(encoding="utf-8").splitlines()] == [r1, r2]
    # Explicit user-supplied `--corpus-jsonl` with 16-gram overlap MUST STILL fail closed (`B10`)!
    jsonl_ov = tmp_path / "corpus_overlap.jsonl"
    ov_txt = " ".join(f"dup{i}x{i*7}" for i in range(180))
    jsonl_ov.write_text(
        "\n".join(json.dumps(r) for r in (
            {"domain": "prose", "text": ov_txt}, {"domain": "prose", "text": ov_txt},
            {"domain": "code", "text": " ".join(f"uc{i}" for i in range(180))},
            {"domain": "code", "text": " ".join(f"ud{i}" for i in range(180))},
            {"domain": "math", "text": " ".join(f"um{i}" for i in range(180))},
            {"domain": "math", "text": " ".join(f"un{i}" for i in range(180))},
            {"domain": "multi_decoy_retrieval", "text": " ".join(f"uh{i}" for i in range(180))},
            {"domain": "multi_decoy_retrieval", "text": " ".join(f"uj{i}" for i in range(180))},
        )) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="16-gram overlap"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=1, num_decoys=1, arms=("A0",),
            sink_len=4, local_windows=(8,), page_size=8, corpus_jsonl=jsonl_ov, output_path=None,
        )
    # Cover cal_batch_size == 0 HF disjoint eval_only path (`B10` R5)
    res_hf_ev0 = run_live_hf_dense_bridge_v80(
        model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
        seq_len=96, eval_batch_size=1, cal_batch_size=0, num_decoys=1, arms=("A0",),
        sink_len=4, local_windows=(8,), page_size=8, middle_b_open=1, anchor_b_open=1,
        chunk_v=32, token_chunk=32, q_chunk=32, corpus_jsonl=None, output_path=None,
        monitor_interval_s=0.05,
    )
    assert res_hf_ev0["cal_eval_split_mode"] == "eval_only_no_calibration"
    # Verify < 4 whole articles (and headerless/preamble-only) raises ValueError fail-closed (`B10` R5)
    fake_ds.load_dataset = lambda *_a, **_kw: [  # type: ignore[attr-defined]
        {"text": "preamble"}, {"text": " = One = "}, {"text": " = Two = "}, {"text": " = Three = "}
    ]
    with pytest.raises(ValueError, match=">= 4 whole articles"):
        _build_hf_doc_disjoint_jsonl_v80()

    # B10 R6: 1-doc JSONL with cal_batch_size == 0 MUST ALSO fail closed (disjoint two_hop split required!)
    with pytest.raises(ValueError, match=">= 2 docs"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=0, num_decoys=1, arms=("A0",),
            local_windows=(8,), corpus_jsonl=jsonl_1doc,
        )
    # Cover fail-closed missing two_hop_associative & overlapping 16-gram error paths in cli.py
    def _no_2h_load(t_arg: Any, **kw: Any) -> Any:
        kw["device"] = torch.device("cpu")
        kw.pop("decoy_sweep_counts", None)
        return _orig_load(t_arg, **kw)
    monkeypatch.setattr("chord_v80.dense_bridge.cli.load_real_4domain_corpus_v80", _no_2h_load)
    with pytest.raises(RuntimeError, match="two_hop_associative"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=0, num_decoys=1, arms=("A0",),
            local_windows=(8,), corpus_jsonl=jsonl_2doc,
        )
    monkeypatch.setattr("chord_v80.dense_bridge.cli.load_real_4domain_corpus_v80", _cpu_load)
    monkeypatch.setattr(
        "chord_v80.dense_bridge.cli.verify_global_16gram_disjointness_v80",
        lambda _m: {"disjoint_ok": False, "split_hashes": {}},
    )
    with pytest.raises(RuntimeError, match="16-gram overlap"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="float32",
            seq_len=96, eval_batch_size=1, cal_batch_size=0, num_decoys=1, arms=("A0",),
            local_windows=(8,), corpus_jsonl=jsonl_2doc,
        )
    from chord_v80.attention_anatomy.corpus import verify_global_16gram_disjointness_v80 as _orig_disj
    monkeypatch.setattr("chord_v80.dense_bridge.cli.verify_global_16gram_disjointness_v80", _orig_disj)

    # Also test facade CLI main() returns RC=2 and ok=false when gates fail/unevaluated while writing --output (`B03`)!
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "v7_0_transport"))
    import dense_attention_bridge_v80 as facade_mod
    out_cli = tmp_path / "cli_out.json"
    buf_cli = io.StringIO()
    with redirect_stdout(buf_cli):
        rc = facade_mod.main([
            "--live-hf", "--model-id", "mock/qwen25-bridge", "--model-revision", rev_hex,
            "--device", "cuda", "--dtype", "float32", "--seq-len", "96", "--eval-batch-size", "1",
            "--cal-batch-size", "0", "--num-decoys", "1", "--arms", "A0", "A4",
            "--sink-len", "4", "--local-windows", "8", "--page-size", "8", "--middle-b-open", "1",
            "--anchor-b-open", "1", "--chunk-v", "32", "--token-chunk", "32", "--q-chunk", "32",
            "--corpus-jsonl", str(jsonl_2doc), "--output", str(out_cli), "--monitor-interval-s", "0.05",
        ])
    cli_json = json.loads(buf_cli.getvalue())
    assert rc == 2 and cli_json["ok"] is False and out_cli.is_file()

    with pytest.raises(ValueError, match="Unsupported dtype"):
        run_live_hf_dense_bridge_v80(
            model_id="mock/qwen25-bridge", model_revision=rev_hex, device="cuda", dtype_str="int8"
        )


def test_b08_4dtype_fakecuda_small_t_and_3scale_peak_memory() -> None:
    """Verify 4-dtype tiny T in {2, 8} FakeCUDA purity AND < 0.85 GiB live peak across ALL 3 scales (0.5B/1.5B/7B)!"""
    # Note: full 4-dtype FakeCUDA audit (`run_fakecuda_4dtype_bridge_audit_v80`) is already verified in test 1!

    class _PeakAndQuadGuard(TorchDispatchMode):
        def __init__(self, check_t: int, track_peak: bool = False) -> None:
            self.check_t = check_t
            self.track_peak = track_peak
            self.storage_nbytes: dict[int, int] = {}
            self.cur_bytes = 0
            self.peak_bytes = 0
            self.hits: list[str] = []

        def _release_storage(self, sid: int, nb: int) -> None:
            if self.storage_nbytes.pop(sid, None) is not None:
                self.cur_bytes = max(0, self.cur_bytes - nb)

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            name = str(func)
            if any(b in name for b in ("_local_scalar_dense", "nonzero", "lift_fresh", "linalg")):
                self.hits.append(f"trap:{name}")
            out = func(*args, **(kwargs or {}))
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(o, torch.Tensor):
                    if o.ndim == 4 and o.shape[-2] == self.check_t and o.shape[-1] == self.check_t:
                        self.hits.append(f"quad:{name}:{tuple(o.shape)}")
                    if self.track_peak:
                        st = o.untyped_storage()
                        sid = id(st)
                        if sid not in self.storage_nbytes:
                            nb = int(st.nbytes())
                            self.storage_nbytes[sid] = nb
                            self.cur_bytes += nb
                            weakref.finalize(st, self._release_storage, sid, nb)
                            if self.cur_bytes > self.peak_bytes:
                                self.peak_bytes = self.cur_bytes
            return out

    # Tiny T in (2, 8) across all 4 dtypes -> 0 [B,H,T,T], 0 traps!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for t_s in (2, 8):
            with FakeTensorMode(), torch.device("cuda"):
                qf = torch.empty((1, 1, t_s, 16), device="cuda", dtype=dt)
                kf = torch.empty((1, 1, t_s, 16), device="cuda", dtype=dt)
                vf = torch.empty((1, 1, t_s, 16), device="cuda", dtype=dt)
                with _PeakAndQuadGuard(check_t=t_s) as gd:
                    for arm in SUBQUADRATIC_BRIDGE_ARMS_V80:
                        _ = compute_bridge_arm_layer_output_v80(
                            arm, qf, kf, vf, sink_len=0, local_window=2, page_size=4,
                            middle_b_open=1, anchor_b_open=1, num_features_a9=12, use_cuda_graph=False, q_chunk=4,
                        )
            assert gd.hits == [], f"Small-T violation dt={dt} T={t_s}: {gd.hits}"

    # B08: Peak live storage on ALL 3 North Star scales (0.5B B=8, 1.5B B=4, 7B B=1) with chunked frontier (< 0.5 GiB!)
    for label, b_s, h_q, h_kv, d_h, b_op in (
        ("0.5B_B8_B64", 8, 14, 2, 64, 64),
        ("1.5B_B4_B64", 4, 12, 2, 128, 64),
        ("7B_B1_B64", 1, 28, 4, 128, 64),
    ):
        gc.collect()
        with FakeTensorMode(), torch.device("cuda"):
            qm = torch.empty((b_s, h_q, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            km = torch.empty((b_s, h_kv, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            vm = torch.empty((b_s, h_kv, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            with _PeakAndQuadGuard(check_t=4096, track_peak=True) as gdm:
                tr_m = build_dyadic_moment_tree_v80(km, vm, sink_len=4, page_size=16)
                cv_m = build_per_query_cover_v80(q_start=0, q_end=128, local_window=64, tree=tr_m, device=qm.device)
                _ = select_adaptive_frontier_v80(
                    qm[:, :, 0:128, :].to(torch.float32) * (float(d_h) ** -0.5), km, tr_m, cv_m, b_open=b_op
                )
        assert gdm.hits == [], f"{label} hits: {gdm.hits}"
        assert gdm.peak_bytes < int(0.85 * (1024**3)), f"{label} peak {gdm.peak_bytes / (1024**3):.3f} GiB!"
