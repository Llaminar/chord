# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive zero-TF verification suite for Phase 2B Lean #67 (U67) & #68 (KKT/Tail/Bennett)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.competency_eval import SyntheticByteTokenizerV80
from chord_v80.phase2b_megakernel import (
    CUDA_PHASE2B_MEGAKERNEL_SRC,
    VALID_OBSERVATORY_ARMS_V80,
    Phase2BMegakernelConfigV80,
    Phase2BObservatoryAdapterV80,
    Phase2BQwen2RunnerV80,
    ProjectedDyadicStateV80,
    allocate_kkt_head_b_open_v80,
    build_rope_band_table_v80,
    classify_rope_three_bands_v80,
    collect_phase2b_whitebox_probe_v80,
    compute_leaf_m67_m68_stats_v80,
    compute_rope_frequencies_v80,
    eval_bennett_closed_cell_m68_v80,
    eval_u67_anchor_envelope_v80,
    format_observatory_l4_commands_v80,
    merge_m67_m68_stats_v80,
    phi68_bennett_v80,
    run_phase2b_layer_v80,
    score_tree_nodes_m67_v80,
    select_m67_m68_frontier_ref_v80,
)
from chord_v80.phase2b_megakernel import megakernel_ops as _mops
from chord_v80.phase2b_megakernel.config import Phase2BLayerWeightsV80
from chord_v80.phase2b_megakernel.m67_m68_cert import _cast_outward_m67_v80
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80


def _make_mini_model(*, seed: int = 17, n_layers: int = 2) -> torch.nn.Module:
    return build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=260, hidden_size=32, intermediate_size=64,
            num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rope_theta=1_000_000.0,
        ),
        seed=seed,
    ).eval()


def test_m67_frequencies_three_bands_and_separation67_witness_v80() -> None:
    """Verify exact Lean #67 geomFreq, 3-band partition, horizon witnesses, and separation67 (sqrt(2) < 2 < 2.5 < 5)."""
    om_1m = compute_rope_frequencies_v80(128, rope_theta=10_000_000.0)
    assert om_1m.shape == (64,) and abs(float(om_1m[0].item()) - 1.0) < 1e-12
    om_part = compute_rope_frequencies_v80(128, rope_theta=10_000.0, partial_rotary_factor=0.25)
    assert float(om_part[16:].abs().max().item()) == 0.0 and float(om_part[0].item()) == 1.0
    om_nope = compute_rope_frequencies_v80(128, rope_theta=10_000.0, partial_rotary_factor=0.0)
    assert float(om_nope.abs().max().item()) == 0.0
    om_yarn = compute_rope_frequencies_v80(128, rope_theta=1_000_000.0, rope_scaling_factor=4.0)
    assert abs(float(om_yarn[0].item()) - 0.25) < 1e-12

    for bad_kw in (
        {"head_dim": 3}, {"head_dim": 64, "rope_theta": 1.0},
        {"head_dim": 64, "partial_rotary_factor": 1.5}, {"head_dim": 64, "rope_scaling_factor": 0.0},
    ):
        with pytest.raises(ValueError):
            compute_rope_frequencies_v80(**bad_kw)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid Cuts67"):
        classify_rope_three_bands_v80(om_1m, 10.0, slow_cut=0.0)
    with pytest.raises(ValueError, match="Invalid Cuts67"):
        classify_rope_three_bands_v80(om_1m, 10.0, slow_cut=2.0, fast_cut=1.0)

    # Disjoint 3-band partition at 1M horizon (delta = 524,288) on native 1M theta=10M
    b_1m = classify_rope_three_bands_v80(om_1m, 524_288.0)
    assert bool((b_1m == 0).any().item()) and bool((b_1m == 1).any().item()) and bool((b_1m == 2).any().item())
    # Pure NoPE stays 100% slow across all tree levels
    bt_nope, hs_nope = build_rope_band_table_v80(64, 16, 8, rope_theta=10_000.0, partial_rotary_factor=0.0)
    assert bool((bt_nope == 0).all().item()) and bool((hs_nope == 1).all().item())

    # Exact Lean #67 separation67 witness: L = sqrt(2) < B = 2 < ball_mu = 5/2 < D = 2 + sqrt(2) < ball_anc = 5
    omega_sep = torch.tensor([0.0, math.pi / 2.0, math.pi / 2.0 + 2.0 * math.pi], dtype=torch.float64)
    c_sep = torch.tensor([-1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    q_sep = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    pair_r = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    pair_rho = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    u67_val = float(eval_u67_anchor_envelope_v80(q_sep, c_sep, pair_r, pair_rho, omega_sep, half_span=1.0).item())
    assert abs(u67_val - math.sqrt(2.0)) < 1e-12
    assert u67_val < 2.0 < 2.5 < (2.0 + math.sqrt(2.0)) < 5.0

    # Exercise outward rounding helper (up and down on bfloat16, plus float32 pass-through)
    x_t = torch.tensor([1.0 + 1.0e-4, -1.0 - 1.0e-4, 0.0], dtype=torch.float32)
    up_bf = _cast_outward_m67_v80(x_t, torch.bfloat16, up=True).float()
    dn_bf = _cast_outward_m67_v80(x_t, torch.bfloat16, up=False).float()
    assert bool((up_bf >= x_t).all().item()) and bool((dn_bf <= x_t).all().item())
    assert torch.equal(_cast_outward_m67_v80(x_t, torch.float32, up=True), x_t)


def test_m68_kkt_allocation_and_bennett_exact_sandwich_v80() -> None:
    """Verify Lean #68 §1 KKT pairWitness & §3 Bennett clipped moment sandwich + associative Chan merge."""
    # Exact Lean #68 pairWitness: (64, 4) vs (34, 34) and (128, 4) vs (66, 66)
    assert allocate_kkt_head_b_open_v80([256.0, 1.0], target_mean_b_open=34, b_min=4, b_max=64) == [64, 4]
    assert allocate_kkt_head_b_open_v80([1024.0, 1.0], target_mean_b_open=66, b_min=4, b_max=128) == [128, 4]
    # Tensor input, zero-weight uniform fallback, and rem == 0 clamp
    z_alloc = allocate_kkt_head_b_open_v80(torch.zeros(4), target_mean_b_open=8, b_min=4, b_max=16)
    assert z_alloc == [8, 8, 8, 8]
    assert allocate_kkt_head_b_open_v80([1.0, 2.0], target_mean_b_open=4, b_min=4, b_max=4) == [4, 4]
    # Verify exact integerKKT optimality on 8 heterogeneous heads
    w8 = [0.01, 5.0, 0.2, 40.0, 1.0, 0.05, 12.0, 0.5]
    a8 = allocate_kkt_head_b_open_v80(w8, target_mean_b_open=16, b_min=4, b_max=48, exponent_p=1.0)
    assert sum(a8) == 8 * 16 and all(4 <= x <= 48 for x in a8)
    for i in range(8):
        for j in range(8):
            if a8[i] < 48 and a8[j] > 4:
                gain_buy_i = w8[i] * (1.0 / a8[i] - 1.0 / (a8[i] + 1))
                gain_sell_j = w8[j] * (1.0 / (a8[j] - 1) - 1.0 / a8[j])
                assert gain_buy_i <= gain_sell_j + 1e-12

    with pytest.raises(ValueError, match="non-empty"):
        allocate_kkt_head_b_open_v80([])
    with pytest.raises(ValueError, match="Invalid KKT"):
        allocate_kkt_head_b_open_v80([1.0], b_min=0)

    # Bennett kernel phi68(t) continuity + monotonicity
    ts = torch.tensor([-5.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 5.0], dtype=torch.float64)
    phis = phi68_bennett_v80(ts)
    assert abs(float(phis[3].item()) - 0.5) < 1e-12
    assert bool((phis[1:] > phis[:-1]).all().item())

    # Associative Chan merge (both r_k=6 >= 4 and r_k=2 < 4) + certified Bennett sandwich soundness!
    g = torch.Generator().manual_seed(2026)
    for rk in (6, 2):
        b, hkv, d, p_sz = 1, 2, 16, 16
        k_full = torch.randn((b, hkv, 2, p_sz, d), generator=g, dtype=torch.float64)
        w_eye = torch.eye(d, dtype=torch.float64)[:, :rk].unsqueeze(0).expand(hkv, d, rk).contiguous()
        km_l = k_full.mean(dim=3)
        pr_l, rho_l, cov_l, vp_l = compute_leaf_m67_m68_stats_v80(
            k_full, km_l, w_eye, box_dtype=torch.float64, acc_dtype=torch.float64
        )
        # Merge leaves 0 and 1 -> compare against direct 32-token computation
        k_32 = k_full.reshape(b, hkv, 1, 2 * p_sz, d)
        km_32 = k_32.mean(dim=3)
        pr_dir, _, cov_dir, vp_dir = compute_leaf_m67_m68_stats_v80(
            k_32, km_32, w_eye, box_dtype=torch.float64, acc_dtype=torch.float64
        )
        nl = torch.full((b, hkv, 1), float(p_sz), dtype=torch.float64)
        dl, dr = km_l[:, :, 0:1, :] - km_32, km_l[:, :, 1:2, :] - km_32
        pr_m, _, cov_m, vp_m = merge_m67_m68_stats_v80(
            pr_l[:, :, 0:1], pr_l[:, :, 1:2], rho_l[:, :, 0:1], rho_l[:, :, 1:2],
            cov_l[:, :, 0:1], cov_l[:, :, 1:2], vp_l[:, :, 0:1], vp_l[:, :, 1:2],
            dl, dr, nl, nl, w_eye, box_dtype=torch.float64, acc_dtype=torch.float64,
        )
        assert torch.allclose(pr_m, pr_dir, atol=1e-11)
        assert torch.allclose(cov_m, cov_dir, atol=1e-11)
        assert torch.allclose(vp_m, vp_dir, atol=1e-11)

        # Verify certified Bennett sandwich log_lo <= log(mean(exp(s))) <= log_hi <= u_cap on 20 random queries!
        qs = torch.randn((20, d), generator=g, dtype=torch.float64) * 0.4
        scores = torch.matmul(qs, k_32[0, 0, 0].T)  # [20, 32]
        true_lse = torch.logsumexp(scores, dim=-1) - math.log(32.0)
        bar_x = scores.mean(dim=-1)
        lo_x = scores.amin(dim=-1)
        u_cap = scores.amax(dim=-1)
        log_lo, log_hi, m_ben = eval_bennett_closed_cell_m68_v80(
            qs, w_eye[0], cov_m[0, 0, 0:1].expand(20, -1), vp_m[0, 0, 0:1].expand(20), bar_x, lo_x, u_cap
        )
        assert bool((log_lo <= true_lse + 1e-10).all().item())
        assert bool((true_lse <= log_hi + 1e-10).all().item())
        assert bool((log_hi <= u_cap + 1e-10).all().item())
        assert bool((m_ben >= log_lo - 1e-12).all().item() and (m_ben <= log_hi + 1e-12).all().item())

    # Bug #2: Wide closed cell (a + b > 1.0) MUST use log_lo (zero fake exp(+25) blowup!); tight cell uses midpoint.
    q_w = torch.zeros((2, 16), dtype=torch.float64)
    q_w[:, 0] = 1.0
    w_w = torch.eye(16, dtype=torch.float64)[:, :4]
    cov_w = torch.zeros((2, 10), dtype=torch.float64)
    cov_w[:, 0] = 1.0
    vp_w = torch.full((2,), 0.25, dtype=torch.float64)
    bar_w = torch.tensor([2.0, 2.0], dtype=torch.float64)
    lo_w = torch.tensor([1.7, -5.0], dtype=torch.float64)
    hi_w = torch.tensor([2.3, 52.0], dtype=torch.float64)  # row 0: width=0.6 <= 1.0; row 1: width=57.0 > 1.0
    llo_w, lhi_w, m_w = eval_bennett_closed_cell_m68_v80(q_w, w_w, cov_w, vp_w, bar_w, lo_w, hi_w)
    assert abs(float(m_w[0].item()) - 0.5 * (float(llo_w[0].item()) + float(lhi_w[0].item()))) < 1e-12
    assert abs(float(m_w[1].item()) - float(llo_w[1].item())) < 1e-12
    assert float(m_w[1].item()) < float(bar_w[1].item()) + 1.0  # zero fake +25 nat blowup!


def test_m67_m68_tree_soundness_multineedle_and_4dtype_fakecuda_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify U67 0-violation soundness, multi-needle recall, tail early-stop, 4-dtype FakeCUDA, & config errors."""
    # Config validation checks
    for bad_kw in (
        {"envelope_mode": "m99"}, {"tail_eps": -0.1}, {"rope_scaling_factor": 0.0},
    ):
        with pytest.raises(ValueError):
            Phase2BMegakernelConfigV80(**bad_kw).validate()  # type: ignore[arg-type]

    # Multi-needle remote recall + U67 0-violation soundness across levels 0..3
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=384, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        b_open=6, beam_width=4, max_splits=16, rank_r=4, key_rank_r=4,
        t_cross=32, force_sparse=True, kv_quant="bf16", envelope_mode="m67_m68",
        tail_eps=0.02, bennett_closed_cells=True, rope_theta=10_000.0,
        use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg, kv_dtype=torch.float32)
    g = torch.Generator().manual_seed(77)
    t_len = 260
    k = torch.randn((1, 1, t_len, 16), generator=g, dtype=torch.float32) * 0.1
    v = torch.randn((1, 1, t_len, 16), generator=g, dtype=torch.float32) * 0.1
    # Inject 2 strong remote needles at pages 2 and 11 (tokens 38 and 182)
    for tok_idx in (38, 182):
        k[0, 0, tok_idx] = 0.0
        k[0, 0, tok_idx, 0] = 10.0
        v[0, 0, tok_idx] = 0.0
        v[0, 0, tok_idx, 2] = 6.0
    st.append_tokens(k, v)
    q_v = torch.zeros((16,), dtype=torch.float32)
    q_v[0] = 3.0
    qn = torch.sqrt((q_v * q_v).sum())
    n_rem = (t_len - 1 - cfg.local_window + 1 - cfg.sink_len) // cfg.page_size
    # Soundness check across ALL tree levels (0 violations!)
    for lv in range(st.num_levels):
        cnt_lv = n_rem >> lv
        if cnt_lv <= 0:
            continue
        nids = st.level_offsets[lv] + torch.arange(cnt_lv, dtype=torch.int64)
        lvs_t = torch.full((cnt_lv,), lv, dtype=torch.int64)
        u67, _, _ = score_tree_nodes_m67_v80(st, 0, 0, nids, lvs_t, q_v, qn)
        span = cfg.page_size << lv
        for ni in range(cnt_lv):
            t0 = cfg.sink_len + ni * span
            true_max = float(torch.matmul(k[0, 0, t0 : t0 + span], q_v).amax().item())
            assert float(u67[ni].item()) >= true_max - 1e-4

    # Both remote needle pages (2 and 11) must be opened by U67 + #68 tail guard!
    op_pg, op_val, _, _ = select_m67_m68_frontier_ref_v80(
        st, 0, 0, n_rem, q_v, qn, torch.tensor(6, dtype=torch.int64),
        beam_width=4, max_splits=16, tail_eps=0.02,
    )
    opened_set = set(int(x) for x in op_pg[op_val].tolist())
    assert 2 in opened_set and 11 in opened_set

    # Bug #3 leaf-widening + Stage-2 early-stop: on n_rem=32 (top_lv=5), b_open=16 with beam_width=4 opens all 16;
    # with b_open=10 and beam_width=1 (only 1 lv=3 node -> 8 lv=0 leaves < 10), Stage 2 stops at 8 when base_m=80!
    cfg_w = Phase2BMegakernelConfigV80(
        max_seq_len=640, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        b_open=16, beam_width=4, max_splits=16, rank_r=4, key_rank_r=4,
        t_cross=32, force_sparse=True, kv_quant="bf16", envelope_mode="m67_m68",
        tail_eps=0.05, bennett_closed_cells=True, rope_theta=10_000.0,
        use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_w = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_w, kv_dtype=torch.float32)
    t_w = 540  # n_rem = (540 - 1 - 16 + 1 - 4) // 16 = 32 remote pages
    st_w.append_tokens(
        torch.randn((1, 1, t_w, 16), generator=g, dtype=torch.float32) * 0.1,
        torch.randn((1, 1, t_w, 16), generator=g, dtype=torch.float32) * 0.1,
    )
    _, op_val_wide, _, _ = select_m67_m68_frontier_ref_v80(
        st_w, 0, 0, 32, q_v, qn, torch.tensor(16, dtype=torch.int64),
        beam_width=4, max_splits=0, tail_eps=0.5,
    )
    assert int(op_val_wide.sum().item()) == 16  # leaf-widening opens all 16 leaves in Stage 1 (not starved to 8!)
    _, op_val2, _, _ = select_m67_m68_frontier_ref_v80(
        st_w, 0, 0, 32, q_v, qn, torch.tensor(10, dtype=torch.int64),
        beam_width=1, max_splits=16, tail_eps=0.5,
        base_m=torch.tensor(80.0), base_z=torch.tensor(10.0),
    )
    _, op_val3, _, _ = select_m67_m68_frontier_ref_v80(
        st_w, 0, 0, 32, q_v, qn, torch.tensor(10, dtype=torch.int64),
        beam_width=1, max_splits=16, tail_eps=0.001,
    )
    assert int(op_val2.sum().item()) == 8 and int(op_val3.sum().item()) > int(op_val2.sum().item())

    # Also verify opt-in hybrid_routing=True + non-zero k_kv_anchor (exact softmax invariance + >4x smaller k_scale)
    op_hyb, op_hyb_val, _, _ = select_m67_m68_frontier_ref_v80(
        st, 0, 0, n_rem, q_v, qn, torch.tensor(6, dtype=torch.int64),
        beam_width=4, max_splits=16, tail_eps=0.02, hybrid_routing=True,
    )
    assert int(op_hyb_val.sum().item()) == 6 and 2 in set(int(x) for x in op_hyb[op_hyb_val].tolist())
    k_out_bias = k + 50.0  # static +50 outlier offset!
    st_i8_raw = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=1, head_dim=16,
        config=Phase2BMegakernelConfigV80(
            max_seq_len=384, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
            kv_quant="int8", envelope_mode="m67_m68", use_cuda_megakernel=False, use_cuda_graph=False,
        ),
        kv_dtype=torch.float32,
    )
    st_i8_anc = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=1, head_dim=16,
        config=st_i8_raw.config, kv_dtype=torch.float32,
        k_kv_anchor=torch.full((1, 16), 50.0, dtype=torch.float32),
    )
    st_i8_raw.append_tokens(k_out_bias, v)
    st_i8_anc.append_tokens(k_out_bias, v)
    raw_sc = float(st_i8_raw.k_scale[:, :, 4:t_len].mean().item())
    assert float(st_i8_anc.k_scale[:, :, 4:t_len].mean().item()) < 0.25 * raw_sc

    # Full PyTorch layer ref with bennett_closed_cells=True and False
    out_ben = _mops._sparse_projected_attn_ref_v80(
        q_v.view(1, 1, 1, 16), k, v, st, t_len - 1, t_len, cfg, g_rep=1
    )
    assert abs(float(out_ben[0, 0, 0, 2].item()) - 6.0) < 1e-2
    cfg_noben = Phase2BMegakernelConfigV80(
        max_seq_len=384, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        b_open=6, beam_width=4, max_splits=16, rank_r=4, key_rank_r=4,
        t_cross=32, force_sparse=True, kv_quant="bf16", envelope_mode="m67_m68",
        tail_eps=0.02, bennett_closed_cells=False, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    out_noben = _mops._sparse_projected_attn_ref_v80(
        q_v.view(1, 1, 1, 16), k, v, st, t_len - 1, t_len, cfg_noben, g_rep=1
    )
    assert abs(float(out_noben[0, 0, 0, 2].item()) - 6.0) < 1e-2

    # 4-dtype FakeTensorMode purity check (0 traps!)
    for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        with FakeTensorMode():
            f_cfg = Phase2BMegakernelConfigV80(
                max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
                b_open=2, beam_width=2, max_splits=4, rank_r=4, key_rank_r=4,
                t_cross=32, force_sparse=True, kv_quant="bf16", envelope_mode="m67_m68",
                use_cuda_megakernel=False, use_cuda_graph=False,
            )
            f_st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=f_cfg, kv_dtype=dt)
            fk = torch.zeros((1, 1, 64, 16), dtype=dt)
            fv = torch.zeros((1, 1, 64, 16), dtype=dt)
            f_st.append_tokens(fk, fv)
            fq = torch.zeros((1, 1, 1, 16), dtype=torch.float32)
            _ = _mops._sparse_projected_attn_ref_v80(fq, fk.float(), fv.float(), f_st, 63, 64, f_cfg, g_rep=1)

    # Verify mocked CUDA launch_a_attn_m67_v80 dispatch & CUDA source symbols
    assert "launch_a_attn_m67_v80" in CUDA_PHASE2B_MEGAKERNEL_SRC
    assert "score_node_u67_f32" in CUDA_PHASE2B_MEGAKERNEL_SRC
    assert "phi68_f32" in CUDA_PHASE2B_MEGAKERNEL_SRC
    called: dict[str, int] = {"m67": 0, "b": 0}

    class _FakeExt:
        def launch_a_attn_m67_v80(self, *a: Any) -> None:
            del a
            called["m67"] += 1

        def launch_b_mlp_v80(self, *a: Any) -> None:
            del a
            called["b"] += 1

    monkeypatch.setattr(_mops, "can_use_cuda_megakernel_v80", lambda x: True)
    monkeypatch.setattr(_mops, "load_cuda_megakernel_ext_v80", lambda **kw: _FakeExt())
    w_d = Phase2BLayerWeightsV80(
        rms_attn_w=torch.ones(16), w_qkv=torch.zeros(48, 16), b_qkv=None, w_o=torch.zeros(16, 16),
        rms_mlp_w=torch.ones(16), w_gate=torch.zeros(32, 16), w_up=torch.zeros(32, 16),
        w_down=torch.zeros(16, 32), num_q_heads=1, num_kv_heads=1, head_dim=16,
    )
    cfg_cu = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, key_rank_r=4, envelope_mode="m67_m68", use_cuda_megakernel=True, use_cuda_graph=False,
    )
    st_cu = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_cu, kv_dtype=torch.float32)
    _ = run_phase2b_layer_v80(
        torch.zeros((1, 1, 16)), w_d, st_cu, torch.ones((1, 1, 8)), torch.zeros((1, 1, 8)), cfg_cu
    )
    assert called == {"m67": 1, "b": 1}


def test_observatory_4arm_m67_m68_kkt_and_m66_bitexact_v80() -> None:
    """Verify 4-arm adapter (exact_bf16/m66/m67_m68/exact_int8_kv), KKT b_open, whitebox m67 probe, & bit-exact m66."""
    tok = SyntheticByteTokenizerV80()
    model = _make_mini_model(seed=31, n_layers=2)
    ad = Phase2BObservatoryAdapterV80(
        model, tok, max_seq_len=256, kv_quant="int8", b_open=4, beam_width=2, max_splits=16, t_cross=256,
        min_cross_level=0, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False, envelope_mode="m66", tail_eps=0.05,
    )
    runners = ad.make_arm_runners(VALID_OBSERVATORY_ARMS_V80)
    assert set(runners.keys()) == {
        "exact_bf16", "phase2b_sparse", "phase2b_m67_m68", "phase2b_m69_calibrated",
        "anchor_centered_int8_kv", "exact_int8_kv",
    }

    ids = torch.randint(4, 200, (1, 128), dtype=torch.int64, generator=torch.Generator().manual_seed(99))
    out_m66_before = runners["phase2b_sparse"](ids, None, max_new_tokens=3)
    # Switch to m67_m68 in place (no KV duplication!) -> verify output & whitebox m67 probe
    out_m67 = runners["phase2b_m67_m68"](ids, None, max_new_tokens=3)
    assert out_m67["gen_lengths"].tolist() == [3]
    probe_m67 = collect_phase2b_whitebox_probe_v80(
        ad.ensure_phase2b_runner(envelope_mode="m67_m68"),
        ids, needle_token_spans=[(24, 30)], decoy_token_spans=[(56, 62)], probe_layers=[0, 1],
    )
    assert probe_m67["metadata"]["envelope_mode"] == "m67_m68"
    assert probe_m67["total_envelope_soundness_violations"] == 0
    with pytest.raises(ValueError, match="batch=1"):
        collect_phase2b_whitebox_probe_v80(
            ad.ensure_phase2b_runner(envelope_mode="m67_m68"), torch.zeros((2, 8), dtype=torch.int64)
        )

    # Toggle back to m66 -> MUST remain bit-for-bit identical!
    out_m66_after = runners["phase2b_sparse"](ids, None, max_new_tokens=3)
    assert torch.equal(out_m66_before["generated_ids"], out_m66_after["generated_ids"])

    # Apply #68 KKT per-head b_open across 2 layers x 4 heads at iso-slot total budget
    budgets = ad.apply_kkt_head_b_open_v80(
        [[10.0, 0.1, 0.1, 1.0], [20.0, 0.1, 0.2, 0.5]], b_min=2, b_max=8
    )
    assert sum(sum(r) for r in budgets) == 2 * 4 * 4
    assert budgets[1][0] >= budgets[0][1]

    # Verify CLI 4-arm command format
    cmds = format_observatory_l4_commands_v80()
    assert "phase2b_m67_m68" in cmds["native_1m_m67_m68_4arm"]
    assert "phase2b_m67_m68" in cmds["native_1m_m67_m68_128k"]

    # Verify direct Phase2BQwen2RunnerV80 creation with m67_m68 & rope_scaling factor forwarding
    model.config = SimpleNamespace(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_theta=1_000_000.0, rope_scaling={"type": "yarn", "factor": 4.0},
    )
    r_direct = Phase2BQwen2RunnerV80(
        model,
        Phase2BMegakernelConfigV80(
            max_seq_len=256, envelope_mode="m67_m68", tail_eps=0.05,
            use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    assert r_direct.config.envelope_mode == "m67_m68" and r_direct.config.rope_scaling_factor == 4.0


def test_sdpa_exact_kv_prefill_parity_v_anchor_and_unclamped_kkt_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify #2943: sdpa_exact_kv prefill parity, v_kv_anchor shift-equivariance + v_scale, & b_max=256 KKT."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.competency_eval import SyntheticByteTokenizerV80
    from chord_v80.phase2b_megakernel import fast_prefill as _fp
    from chord_v80.phase2b_megakernel.hub_calibrator import allocate_m69_ucb_kkt_v80, extract_attention_hub_profile
    from chord_v80.phase2b_megakernel.megakernel_ops import (
        Phase2BLayerWeightsV80,
        compute_rope_cos_sin_half_v80,
        run_phase2b_layer_pytorch_ref_v80,
    )
    from chord_v80.phase2b_megakernel.observatory_probe import calibrate_kv_anchor_and_basis_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

    # 1. Fail-closed config guard on exact_prefill_backend
    with pytest.raises(ValueError, match="exact_prefill_backend"):
        Phase2BMegakernelConfigV80(exact_prefill_backend="bogus").validate()

    # 2. sdpa_exact_kv vs megakernel_2launch parity across BF16 & INT8, chunked & unchunked, with (k_anc, v_anc)
    model = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, rope_theta=1_000_000.0,
        ),
        seed=91,
    ).eval()
    ids = torch.randint(4, 200, (1, 96), dtype=torch.int64, generator=torch.Generator().manual_seed(92))
    g_anc = torch.Generator().manual_seed(93)
    k_ancs = [torch.randn((2, 8), generator=g_anc) * 3.0 for _ in range(2)]
    v_ancs = [torch.randn((2, 8), generator=g_anc) * 2.5 for _ in range(2)]

    for kv_q in ("bf16", "int8"):
        for ck in (None, 32):
            cfg_mk = Phase2BMegakernelConfigV80(
                max_seq_len=256, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
                b_open=4, beam_width=2, t_cross=256, force_sparse=False, kv_quant=kv_q, envelope_mode="m67_m68",
                exact_prefill_backend="megakernel_2launch", use_cuda_megakernel=False, use_cuda_graph=False,
            )
            cfg_sd = Phase2BMegakernelConfigV80(
                max_seq_len=256, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
                b_open=4, beam_width=2, t_cross=256, force_sparse=False, kv_quant=kv_q, envelope_mode="m67_m68",
                exact_prefill_backend="sdpa_exact_kv", use_cuda_megakernel=False, use_cuda_graph=False,
            )
            r_mk = Phase2BQwen2RunnerV80(model, cfg_mk)
            r_sd = Phase2BQwen2RunnerV80(model, cfg_sd)
            for li in range(2):
                r_mk.states[li].k_kv_anchor.copy_(k_ancs[li])
                r_mk.states[li].v_kv_anchor.copy_(v_ancs[li])
                r_sd.states[li].k_kv_anchor.copy_(k_ancs[li])
                r_sd.states[li].v_kv_anchor.copy_(v_ancs[li])
            h_mk = r_mk.prefill(ids, chunk_size=ck)
            h_sd = r_sd.prefill(ids, chunk_size=ck)
            assert float((h_mk.float() - h_sd.float()).abs().max().item()) < 5.0e-3
            for li in range(2):
                st_m, st_s = r_mk.states[li], r_sd.states[li]
                assert st_m.host_row_lens == st_s.host_row_lens == [96]
                assert st_m.host_row_leaves == st_s.host_row_leaves
                k_m, v_m = st_m.read_kv_slice(0, 96, dtype=torch.float32)
                k_s, v_s = st_s.read_kv_slice(0, 96, dtype=torch.float32)
                assert float((k_m - k_s).abs().max().item()) < 5.0e-3
                assert float((v_m - v_s).abs().max().item()) < 5.0e-3
                assert float((st_m.k_mean - st_s.k_mean).abs().max().item()) < 5.0e-3
                assert float((st_m.pair_r.float() - st_s.pair_r.float()).abs().max().item()) < 5.0e-3

    # Exercise fast_prefill guards + mocked CUDA launch_a_tree_only_v80 & short-return branches
    r_guard = Phase2BQwen2RunnerV80(
        model,
        Phase2BMegakernelConfigV80(
            max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
            kv_quant="int8", envelope_mode="m67_m68", exact_prefill_backend="sdpa_exact_kv",
            use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    with pytest.raises(ValueError, match="T >= 1"):
        _fp.run_phase2b_sdpa_exact_prefill_v80(r_guard, torch.empty((1, 0), dtype=torch.int64))
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        _fp.run_phase2b_sdpa_exact_prefill_v80(r_guard, torch.zeros((1, 80), dtype=torch.int64))
    _fp.update_dyadic_tree_only_v80(r_guard.states[0], 0, 8, use_cuda_megakernel=False)
    called_cuda = {"n": 0}
    fake_ext = SimpleNamespace(
        launch_a_tree_only_v80=lambda *args: called_cuda.__setitem__("n", called_cuda["n"] + 1)
    )
    monkeypatch.setattr(_fp, "can_use_cuda_megakernel_v80", lambda t: True)
    monkeypatch.setattr(_fp, "load_cuda_megakernel_ext_v80", lambda max_regs=80: fake_ext)
    _fp.update_dyadic_tree_only_v80(
        r_guard.states[0], 0, 48, use_cuda_megakernel=True, envelope_mode="m67_m68"
    )
    assert called_cuda["n"] == 1
    monkeypatch.setattr(_fp, "load_cuda_megakernel_ext_v80", lambda max_regs=80: None)
    _fp.update_dyadic_tree_only_v80(r_guard.states[0], 0, 48, use_cuda_megakernel=True)
    # Also test BF16 branch of mocked CUDA launch_a_tree_only_v80
    r_bf = Phase2BQwen2RunnerV80(
        model,
        Phase2BMegakernelConfigV80(
            max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
            kv_quant="bf16", envelope_mode="m66", use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    monkeypatch.setattr(_fp, "load_cuda_megakernel_ext_v80", lambda max_regs=80: fake_ext)
    _fp.update_dyadic_tree_only_v80(r_bf.states[0], 0, 48, use_cuda_megakernel=True, envelope_mode="m66")
    assert called_cuda["n"] == 2

    # 3. Exact v_kv_anchor shift-equivariance (< 1e-12 in pure FP64; < 2e-5 in FP32 sparse layer) + > 4x v_scale drop!
    g_v = torch.Generator().manual_seed(97)
    q64_e = torch.randn((1, 2, 16, 8), generator=g_v, dtype=torch.float64)
    k64_e = torch.randn((1, 2, 48, 8), generator=g_v, dtype=torch.float64)
    v64_e = torch.randn((1, 2, 48, 8), generator=g_v, dtype=torch.float64) + 50.0
    a64_e = v64_e.mean(dim=2, keepdim=True)
    p64_e = torch.softmax(torch.matmul(q64_e, k64_e.transpose(-1, -2)) / (8.0**0.5), dim=-1)
    assert float(((torch.matmul(p64_e, v64_e - a64_e) + a64_e) - torch.matmul(p64_e, v64_e)).abs().max().item()) < 1e-12
    cfg64 = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
        b_open=2, beam_width=2, t_cross=32, force_sparse=True, kv_quant="bf16", envelope_mode="m67_m68",
        use_cuda_megakernel=False, use_cuda_graph=False, acc_dtype=torch.float64, proj_dtype=torch.float64,
    )
    w_f64 = Phase2BLayerWeightsV80(
        rms_attn_w=torch.ones((16,), dtype=torch.float64),
        w_qkv=torch.randn((48, 16), generator=g_v, dtype=torch.float64) * 0.1,
        b_qkv=torch.cat([
            torch.zeros((32,), dtype=torch.float64), torch.full((16,), 50.0, dtype=torch.float64)
        ]),
        w_o=torch.randn((16, 16), generator=g_v, dtype=torch.float64) * 0.1,
        rms_mlp_w=torch.ones((16,), dtype=torch.float64),
        w_gate=torch.randn((32, 16), generator=g_v, dtype=torch.float64) * 0.1,
        w_up=torch.randn((32, 16), generator=g_v, dtype=torch.float64) * 0.1,
        w_down=torch.randn((16, 32), generator=g_v, dtype=torch.float64) * 0.1,
        num_q_heads=2, num_kv_heads=2, head_dim=8,
    )
    va_50 = torch.full((2, 8), 50.0, dtype=torch.float64)
    st_un = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=8, config=cfg64, kv_dtype=torch.float64)
    st_va = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=2, head_dim=8, config=cfg64, kv_dtype=torch.float64, v_kv_anchor=va_50
    )
    x64 = torch.randn((1, 72, 16), generator=g_v, dtype=torch.float64)
    c64, s64 = compute_rope_cos_sin_half_v80(torch.arange(72), 8)
    y_un = run_phase2b_layer_pytorch_ref_v80(x64, w_f64, st_un, c64, s64, cfg64)
    y_va = run_phase2b_layer_pytorch_ref_v80(x64, w_f64, st_va, c64, s64, cfg64)
    assert float((y_un - y_va).abs().max().item()) < 2.0e-5

    cfg_i8 = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
        kv_quant="int8", use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_i8_raw = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=8, config=cfg_i8)
    st_i8_cen = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=2, head_dim=8, config=cfg_i8, v_kv_anchor=torch.full((2, 8), 50.0)
    )
    k_syn = torch.randn((1, 2, 64, 8), generator=g_v)
    v_syn = torch.randn((1, 2, 64, 8), generator=g_v) + 50.0
    st_i8_raw.append_tokens(k_syn, v_syn)
    st_i8_cen.append_tokens(k_syn, v_syn)
    v_scale_ratio = float(st_i8_raw.v_scale[:, :, :64].mean().item() / st_i8_cen.v_scale[:, :, :64].mean().item())
    assert v_scale_ratio > 4.0

    # Verify calibrate_kv_anchor_and_basis_v80 populates v_anchors & mean_v_anchor_norm
    tok = SyntheticByteTokenizerV80()
    cal_r = calibrate_kv_anchor_and_basis_v80(r_bf, tok, cal_tokens=32, apply_to_runner=True)
    assert len(cal_r["v_anchors"]) == 2 and cal_r["mean_v_anchor_norm"] > 0.0

    # 4. Unclamped Empirical-Bernstein KKT: cal_b_max=256, cal_b_min=32, mean=128 yields active std(b_open) > 0!
    prof = extract_attention_hub_profile(
        SimpleNamespace(
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            hidden_size=256, head_dim=64, vocab_size=1024, rope_theta=1_000_000.0,
        )
    )
    s_hat = [[0.95, 0.85, 0.05, 0.01], [0.70, 0.40, 0.02, 0.00]]
    v_hat = [[0.002] * 4, [0.002] * 4]
    alloc256 = allocate_m69_ucb_kkt_v80(
        prof, s_hat, n_cal=16, delta=0.05, target_mean_b_open=128, b_min=32, b_max=256, var_hat=v_hat
    )
    flat_b = [b for row in alloc256.budgets_2d for b in row]
    assert sum(flat_b) == 8 * 128 and min(flat_b) >= 32 and max(flat_b) <= 256
    assert max(flat_b) > 128 and min(flat_b) < 128

    # 5. Strict 4-dtype FakeTensorMode(allow_non_fake_inputs=False) zero-trap audit on sdpa_exact_kv + v_kv_anchor
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(allow_non_fake_inputs=False):
            q_f = torch.empty((1, 4, 16, 8), dtype=dt)
            k_f = torch.empty((1, 2, 48, 8), dtype=dt)
            v_f = torch.empty((1, 2, 48, 8), dtype=dt)
            o0 = _fp._sdpa_causal_chunk_v80(q_f, k_f[:, :, :16, :], v_f[:, :, :16, :], abs0=0, abs1=16, h_q=4, h_kv=2)
            o1 = _fp._sdpa_causal_chunk_v80(q_f, k_f, v_f, abs0=32, abs1=48, h_q=4, h_kv=2)
            assert o0.shape == (1, 4, 16, 8) and o1.shape == (1, 4, 16, 8)
            assert o0.dtype == dt and o1.dtype == dt
            st_fk = ProjectedDyadicStateV80(
                batch_size=1, num_kv_heads=2, head_dim=8,
                config=Phase2BMegakernelConfigV80(
                    max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
                    b_open=256, kv_quant="bf16", envelope_mode="m67_m68",
                    use_cuda_megakernel=False, use_cuda_graph=False,
                ),
                kv_dtype=dt,
                v_kv_anchor=torch.zeros((2, 8), dtype=torch.float32),
            )
            st_fk.append_tokens(torch.zeros((1, 2, 32, 8), dtype=dt), torch.zeros((1, 2, 32, 8), dtype=dt))
            assert st_fk.v_kv_anchor.shape == (2, 8)


def test_astra_p0_partition_conservation_257_and_phi68_large_t_v80() -> None:
    """Lock down #2954 Astra P0 fixes: P=257/b_open=256 + P=1025/beam=64 100% partition conservation & |t|>40 phi68."""
    # P0-2: phi68 monotonicity & outward-safe log-domain Bennett bound past |t|=40 (no clamp underestimation!)
    p40 = float(phi68_bennett_v80(torch.tensor(40.0, dtype=torch.float64)).item())
    p50 = float(phi68_bennett_v80(torch.tensor(50.0, dtype=torch.float64)).item())
    p_ovf = float(phi68_bennett_v80(torch.tensor(90.0, dtype=torch.float32)).item())
    pm40 = float(phi68_bennett_v80(torch.tensor(-40.0, dtype=torch.float64)).item())
    pm100 = float(phi68_bennett_v80(torch.tensor(-100.0, dtype=torch.float64)).item())
    assert p50 > p40 * 1.0e3 and math.isinf(p_ovf) and pm100 < pm40

    # Verify Bennett upper/lower soundness at extreme logit spread (a=80, b=50 and b=500, zero inf/nan!)
    w_k = torch.eye(8, 4, dtype=torch.float64)
    q_b = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    cov_b = torch.zeros((1, 10), dtype=torch.float64)
    cov_b[0, 0] = 1.0  # var_x = 1.0
    vp_b = torch.zeros((1,), dtype=torch.float64)
    lo_50, hi_50, m_50 = eval_bennett_closed_cell_m68_v80(
        q_b, w_k, cov_b, vp_b,
        bar_x=torch.tensor([0.0], dtype=torch.float64),
        lo_x=torch.tensor([-80.0], dtype=torch.float64),
        u_cap=torch.tensor([50.0], dtype=torch.float64),
    )
    true_ben_50 = math.log(1.0 + 1.0 * (math.exp(50.0) - 51.0) / 2500.0)
    assert float(hi_50.item()) >= true_ben_50 - 1.0e-9 and float(hi_50.item()) <= 50.0
    assert float(lo_50.item()) <= math.log1p((math.exp(-80.0) + 79.0) / 6400.0) + 1.0e-9
    assert math.isfinite(float(m_50.item()))
    lo_500, hi_500, m_500 = eval_bennett_closed_cell_m68_v80(
        q_b, w_k, cov_b, vp_b,
        bar_x=torch.tensor([0.0], dtype=torch.float64),
        lo_x=torch.tensor([-500.0], dtype=torch.float64),
        u_cap=torch.tensor([500.0], dtype=torch.float64),
    )
    assert float(hi_500.item()) > float(hi_50.item()) and float(hi_500.item()) <= 500.0
    assert math.isfinite(float(lo_500.item())) and math.isfinite(float(m_500.item()))

    # P0-1 & P0-3: Exact 100% partition conservation on P=257 (b_open=256) AND P=1025 (b_open=256, beam_width=64)!
    def _assert_exact_partition(n_rem_pg: int, b_open: int, beam_width: int) -> None:
        sink, loc, pg = 4, 16, 16
        t_tot = sink + n_rem_pg * pg + loc
        cfg = Phase2BMegakernelConfigV80(
            max_seq_len=t_tot + 32, sink_len=sink, local_window=loc, page_size=pg, min_cross_level=4, rank_r=4,
            b_open=b_open, beam_width=beam_width, max_splits=64, kv_quant="bf16", envelope_mode="m67_m68",
            use_cuda_megakernel=False, use_cuda_graph=False,
        )
        st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=8, config=cfg, kv_dtype=torch.float32)
        g = torch.Generator().manual_seed(257 + n_rem_pg)
        st.append_tokens(torch.randn((1, 1, t_tot, 8), generator=g), torch.randn((1, 1, t_tot, 8), generator=g))
        qv = torch.randn((8,), generator=g)
        qn = torch.sqrt((qv * qv).sum())
        op_pg, op_val, cl_nids, cl_val = select_m67_m68_frontier_ref_v80(
            st, 0, 0, n_rem_pg, qv, qn, torch.tensor(b_open, dtype=torch.int64),
            beam_width=beam_width, max_splits=64, tail_eps=0.05,
        )
        covered: list[bool] = [False] * n_rem_pg
        open_toks = 0
        for p_idx in op_pg[op_val].tolist():
            assert 0 <= p_idx < n_rem_pg and not covered[p_idx]
            covered[p_idx] = True
            open_toks += pg
        closed_toks = 0
        for nid in cl_nids[cl_val].tolist():
            lv = 0
            while lv + 1 < st.num_levels and nid >= st.level_offsets[lv + 1]:
                lv += 1
            loc_i = nid - st.level_offsets[lv]
            span = 1 << lv
            for p_idx in range(loc_i * span, (loc_i + 1) * span):
                assert 0 <= p_idx < n_rem_pg and not covered[p_idx]
                covered[p_idx] = True
            closed_toks += span * pg
        assert open_toks + closed_toks == n_rem_pg * pg
        assert all(covered), f"Missing remote pages at P={n_rem_pg}: {covered.count(False)} dropped!"

    _assert_exact_partition(257, 256, 32)
    _assert_exact_partition(1025, 256, 64)
