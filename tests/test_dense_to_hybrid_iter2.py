# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for Dense-to-Hybrid Iteration 2 including B01-B12 & 4-dtype FakeCUDA (NO transformers)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import benchmarks.v7_0_transport.dense_to_hybrid_recipe_v80 as d2h_facade
import pytest
import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid import (
    ITER2_CANDIDATE_WINDOWS,
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    Iter2TrackSpecV80,
    _extract_model_final_hidden_v80,
    assert_strict_rfc8259_json_v80,
    build_diverse_disjoint_calibration_batches_v80,
    build_iter2_preregistered_tracks_v80,
    build_iter2_track_routing_plan_v80,
    build_protected_subspace_b_gpu_v80,
    calibrate_design_d_rank_p_group_v80,
    calibrate_iter2_design_d_bank_v80,
    capture_teacher_layer_targets_v80,
    design_d_group_bytes_iter2_v80,
    design_d_rank_p_attention_v80,
    evaluate_protected_em_gpu_v80,
    iter2_exact_streaming_cache_ledger_v80,
    iter2_track_exact_bytes_v80,
    make_default_design_d_params_v80,
    patch_hf_model_dense_to_hybrid_v80,
    plan_iter2_track_gpu_v80,
    restore_two_stage_ridge_weights_v80,
    run_iter2_dense_to_hybrid_pipeline_v80,
    run_sequential_two_stage_protected_ridge_gpu_v80,
    run_sequential_two_stage_protected_ridge_v80,
    snapshot_two_stage_ridge_weights_v80,
    solve_heterogeneous_window_dp_gpu_v80,
    solve_wired_pairwise_retained_selection_gpu_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
    verify_affine_window_conservation_v80,
    verify_batch_disjointness_v80,
)
from chord_v80.dense_to_hybrid.design_d_cal import _solve_box_constrained_partition_ols_v80
from chord_v80.dense_to_hybrid.seq_ridge import _capture_single_layer_stage_v80, _select_masked_rows_v80
from chord_v80.numerics.purity_spy import FOUR_DTYPES_V80


class _MockRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x / rms) * self.weight


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int) -> None:
        super().__init__()
        hd = d_model // n_q
        self.head_dim = hd
        self.num_heads = n_q
        self.scaling = 1.0 / math.sqrt(float(hd))
        self.q_proj = nn.Linear(d_model, n_q * hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.o_proj = nn.Linear(n_q * hd, d_model, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Any = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, None]:
        del position_embeddings, attention_mask, use_cache
        bsz, t_l, _ = hidden_states.shape
        hd = self.head_dim
        n_q = self.num_heads
        n_kv = self.k_proj.out_features // hd
        g_rep = n_q // n_kv
        q = self.q_proj(hidden_states).view(bsz, t_l, n_q, hd).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, t_l, n_kv, hd).transpose(1, 2).repeat_interleave(g_rep, dim=1)
        v = self.v_proj(hidden_states).view(bsz, t_l, n_kv, hd).transpose(1, 2).repeat_interleave(g_rep, dim=1)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(bsz, t_l, n_q * hd)), None


class _MockQwen2Layer(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int, ffn_dim: int, *, with_mlp: bool = True) -> None:
        super().__init__()
        self.attention_type = "full_attention"
        self.self_attn = _MockSelfAttn(d_model, n_q, n_kv)
        self.mlp = _MockSwiGLUMLP(d_model, ffn_dim) if with_mlp else None

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Any = None,
    ) -> Tensor:
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            use_cache=False,
        )
        h = hidden_states + attn_out
        return h + self.mlp(h) if self.mlp is not None else h


class _MockQwen2ForCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 32,
        n_layers: int = 2,
        n_q: int = 4,
        n_kv: int = 2,
        ffn_dim: int = 48,
        *,
        with_mlp: bool = True,
    ) -> None:
        super().__init__()
        hd = d_model // n_q
        self.config = SimpleNamespace(
            layer_types=["full_attention"] * n_layers,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
        )
        self.model = nn.Module()
        self.model.config = self.config
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList(
            [_MockQwen2Layer(d_model, n_q, n_kv, ffn_dim, with_mlp=with_mlp) for _ in range(n_layers)]
        )
        self.model.norm = _MockRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._head_dim = hd

        def _backbone_forward(
            input_ids: Tensor, attention_mask: Any = None, use_cache: bool = False
        ) -> SimpleNamespace:
            del use_cache
            bsz, t_l = input_ids.shape
            h = self.model.embed_tokens(input_ids)
            cos = torch.ones((bsz, t_l, hd), device=h.device, dtype=h.dtype)
            sin = torch.zeros((bsz, t_l, hd), device=h.device, dtype=h.dtype)
            am = attention_mask.get("full_attention") if isinstance(attention_mask, dict) else attention_mask
            for layer in self.model.layers:
                h = layer(h, position_embeddings=(cos, sin), attention_mask=am)
            return SimpleNamespace(last_hidden_state=self.model.norm(h))

        self.model.forward = _backbone_forward  # type: ignore[method-assign]

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head


class _ByteTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(b % 250) + 1 for b in text.encode("utf-8")]


def test_iter2_ledgers_and_lean_dhi16_dhi17_identities() -> None:
    raw = iter2_exact_streaming_cache_ledger_v80(8192, include_trace_cumulant=False)
    tau = iter2_exact_streaming_cache_ledger_v80(8192, include_trace_cumulant=True)
    # B03: verify 1.5B geometry parameterization (28L, 2 KV, d_h=128 -> 234,881,024 B dense at 8K).
    l_1p5b = iter2_exact_streaming_cache_ledger_v80(
        8192, n_layers=28, n_kv_heads=2, head_dim=128, include_trace_cumulant=True
    )
    assert l_1p5b["dense_bytes"] == 234_881_024
    assert "d18_bytes" not in l_1p5b

    assert raw["bounded_cap1024_1group_bytes"] == 386_768
    assert raw["bounded_cap512_1group_bytes"] == 191_568
    assert raw["tracks"]["Iter2_Bounded4_Het_32p8x"]["raw_affine_bytes"] == 3_068_064
    assert tau["tracks"]["Iter2_Bounded4_Het_32p8x"]["deployed_total_bytes"] == 3_068_240
    assert tau["tracks"]["Iter2_Bounded4_Het_32p8x"]["trace_cumulant_overhead_bytes"] == 176
    assert raw["tracks"]["Iter2_Bounded6_MixedCap_33p3x"]["raw_affine_bytes"] == 3_021_616
    assert raw["tracks"]["Iter2_Bounded4_D18Beat_39p1x"]["raw_affine_bytes"] == 2_576_544
    assert raw["tracks"]["Iter2_Bounded4_D18Beat_39p1x"]["raw_affine_bytes"] < raw["d18_bytes"]
    assert raw["tracks"]["Iter2_Bounded6_FullCap_30p0x"]["raw_affine_bytes"] == 3_354_672
    assert raw["tracks"]["Iter2_Split12_v2_Het_18p1x"]["raw_affine_bytes"] == 5_574_368
    assert raw["tracks"]["Iter2_Bounded4_D18Beat_39p1x"]["compression_ratio_128k"] > 625.0
    assert raw["tracks"]["Iter2_Bounded6_MixedCap_33p3x"]["compression_ratio_128k"] > 533.0
    assert raw["tracks"]["Iter2_Bounded4_Het_32p8x"]["compression_ratio_128k"] > 524.0
    assert raw["tracks"]["Iter2_Bounded6_FullCap_30p0x"]["compression_ratio_128k"] > 480.0
    assert raw["tracks"]["Iter2_Split12_v2_Het_18p1x"]["compression_ratio_128k"] > 288.0

    assert design_d_group_bytes_iter2_v80(64, include_trace_cumulant=True) == (
        design_d_group_bytes_iter2_v80(64, include_trace_cumulant=False) + 4
    )
    cons = verify_affine_window_conservation_v80(
        [64] * 44, [256] * 4 + [128] * 4 + [64] * 10 + [32] * 14 + [16] * 12, include_trace_cumulant=True
    )
    assert cons["conserved_equal_bytes"] is True

    tracks_1p5b = build_iter2_preregistered_tracks_v80(n_layers=28, n_kv_heads=2)
    assert len(tracks_1p5b) == 5
    for tr in tracks_1p5b:
        info = iter2_track_exact_bytes_v80(tr, n_sites=56, head_dim=128)
        assert info["deployed_total_bytes"] > 0
    tracks_tiny = build_iter2_preregistered_tracks_v80(n_layers=1, n_kv_heads=2)
    assert len(tracks_tiny) == 5
    for tr in tracks_tiny:
        assert tr.n_ab1024 + tr.n_ab512 <= 1

    with pytest.raises(ValueError, match="nonempty string"):
        Iter2TrackSpecV80(name=" ", n_ab1024=1, n_ab512=0, window_sum_budget=16)
    with pytest.raises(ValueError, match="nonempty"):
        Iter2TrackSpecV80(name="bad", n_ab1024=1, n_ab512=0, window_sum_budget=16, candidate_windows=())
    with pytest.raises(ValueError, match="strictly increasing"):
        Iter2TrackSpecV80(name="bad", n_ab1024=1, n_ab512=0, window_sum_budget=16, candidate_windows=(32, 32))
    with pytest.raises(ValueError, match="retained groups"):
        iter2_track_exact_bytes_v80(
            Iter2TrackSpecV80(name="too_big", n_ab1024=5, n_ab512=0, window_sum_budget=0), n_sites=4
        )


def test_design_d_cumulant_continuation_and_kkt_box_ols() -> None:
    # B04: stateful tau_st continuation parity in FP64 (< 1e-13 vs uninterrupted).
    torch.manual_seed(7)
    bsz, t_l, h_q, h_kv, d_k = 1, 24, 4, 2, 16
    q = torch.randn(bsz, t_l, h_q, d_k, dtype=torch.float64)
    k = torch.randn(bsz, t_l, h_kv, d_k, dtype=torch.float64)
    v = torch.randn(bsz, t_l, h_kv, d_k, dtype=torch.float64)
    p_cont = make_default_design_d_params_v80(
        h_kv, h_q // h_kv, window_size=0, sink_tokens=0, write_rank=2, device=q.device, dtype=torch.float64,
        include_trace_cumulant=True,
    )
    assert p_cont.s_z2 is not None
    p_cont.s_z2.fill_(0.75)
    p_cont.beta0.fill_(0.25)
    out_full, st_full = design_d_rank_p_attention_v80(q, k, v, p_cont, query_tile=8)
    assert len(st_full) == 4
    out_1, st_1 = design_d_rank_p_attention_v80(q[:, :10], k[:, :10], v[:, :10], p_cont, query_tile=8)
    assert len(st_1) == 4
    out_2, st_2 = design_d_rank_p_attention_v80(
        q[:, 10:],
        k[:, 10:],
        v[:, 10:],
        p_cont,
        init_state_b=st_1[0],
        init_state_u=st_1[1],
        init_state_j=st_1[2],
        init_state_tau=st_1[3],
        query_tile=8,
    )
    out_cat = torch.cat((out_1, out_2), dim=1)
    assert float((out_full - out_cat).abs().amax().item()) < 1e-13
    assert float((st_full[3] - st_2[3]).abs().amax().item()) < 1e-13

    # Empty continuation returns 4-tuple preserving init_state_tau.
    _, st_empty = design_d_rank_p_attention_v80(q[:, :0], k[:, :0], v[:, :0], p_cont, init_state_tau=st_1[3])
    assert len(st_empty) == 4 and float((st_empty[3] - st_1[3]).abs().amax().item()) == 0.0

    # B05: Exact KKT active-set box-constrained OLS hits true box boundary optimum (s_z2 = 4.0) vs clipped OLS!
    torch.manual_seed(127)
    w_z = torch.ones((1, 1, 1, 64), dtype=torch.float64)
    x1 = torch.randn((1, 1, 1, 64), dtype=torch.float64)
    x2 = 0.5 * x1 + 0.1 * torch.randn((1, 1, 1, 64), dtype=torch.float64)
    # True unconstrained s_z2 = 7.0 > 4.0 -> active box bound s_z2* = 4.0, s_z* refit with x2 pinned to 4.0!
    y_z = -0.5 + 0.2 * x1 + 7.0 * x2
    sz_kkt, sz2_kkt, bz_kkt = _solve_box_constrained_partition_ols_v80(
        w_z, x1, x2, y_z, work_dt=torch.float64, use_cumulant=True
    )
    assert abs(float(sz2_kkt.item()) - 4.0) < 1e-12
    # Refitted s_z should be ~ 0.2 + (7.0 - 4.0)*0.5 = 1.7 (NOT unconstrained 0.2!).
    assert float(sz_kkt.item()) > 1.2
    sse_kkt = float(((bz_kkt + sz_kkt * x1 + sz2_kkt * x2 - y_z).square()).sum().item())
    sse_clip = float(((-0.5 + 0.2 * x1 + 4.0 * x2 - y_z).square()).sum().item())
    assert sse_kkt < 0.25 * sse_clip

    # Full rho_weighted + include_trace_cumulant calibration with doc_ids.
    q32 = torch.randn(1, 36, 4, 16, dtype=torch.float32) * 1.3
    k32 = torch.randn(1, 36, 2, 16, dtype=torch.float32) * 1.2
    v32 = torch.randn(1, 36, 2, 16, dtype=torch.float32)
    doc_ids = torch.cat((torch.zeros((1, 18), dtype=torch.int64), torch.ones((1, 18), dtype=torch.int64)), dim=1)
    p_cal, loss_cal = calibrate_design_d_rank_p_group_v80(
        q32,
        k32,
        v32,
        window_size=8,
        sink_tokens=2,
        write_rank=3,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0, 0.25),
        gamma_extra_grid=(0.0, 0.15),
        doc_ids=doc_ids,
        query_tile=16,
        key_tile=16,
        rho_weighted=True,
        include_trace_cumulant=True,
    )
    assert p_cal.s_z2 is not None and bool((p_cal.s_z2 >= 0.0).all().item())
    assert bool(torch.isfinite(loss_cal).all().item())

    p_empty, l_empty = calibrate_design_d_rank_p_group_v80(
        q32[:, :0], k32[:, :0], v32[:, :0], write_rank=2, rho_weighted=True, include_trace_cumulant=True
    )
    assert p_empty.include_trace_cumulant is True and float(l_empty.sum().item()) == 0.0

    p_w0, l_w0 = calibrate_design_d_rank_p_group_v80(
        q32[:, :16],
        k32[:, :16],
        v32[:, :16],
        window_size=0,
        sink_tokens=0,
        write_rank=1,
        decay_grid=(0.0,),
        beta0_grid=(0.0,),
        rho_weighted=True,
        include_trace_cumulant=True,
    )
    assert bool(torch.isfinite(l_w0).all().item()) and p_w0.s_z2 is not None


def test_wired_pairwise_dp_and_heterogeneous_window_dp_b01_b02_b03() -> None:
    # B01: Nonfinite inputs MUST return feasible=False and inf costs (NEVER NaN with feasible=True!).
    kl_nan = torch.tensor([[float("nan"), 2.0]], dtype=torch.float64)
    ret_z = torch.zeros_like(kl_nan)
    f_n, _, pq_n, lq_n, _ = solve_wired_pairwise_retained_selection_gpu_v80(
        kl_nan, ret_z, (0,), torch.zeros((1, 1), dtype=torch.float64), n_retained_groups=1
    )
    assert bool(f_n.item()) is False
    assert not math.isnan(float(pq_n.item())) and not math.isnan(float(lq_n.item()))

    # DHI07 pairwise swap dominance.
    kl = torch.tensor([[0.4, 0.4], [0.5, 0.05]], dtype=torch.float64)
    ret = torch.zeros_like(kl)
    i_mat = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    feas, mask, pi_q, lin_q, swaps = solve_wired_pairwise_retained_selection_gpu_v80(
        kl, ret, (0, 1), i_mat, n_retained_groups=1, price_kl=1.0, price_ret=1.0
    )
    assert bool(feas.item()) is True and int(swaps.item()) == 1
    assert float(pi_q.item()) < float(lin_q.item()) - 0.5
    assert bool(mask[0, 0].item() or mask[0, 1].item())

    feas0, _, pi_q0, lin_q0, swaps0 = solve_wired_pairwise_retained_selection_gpu_v80(
        kl, ret, (), torch.zeros((0, 0), dtype=torch.float64), n_retained_groups=1
    )
    assert bool(feas0.item()) is True and int(swaps0.item()) == 0
    assert abs(float(pi_q0.item()) - float(lin_q0.item())) < 1e-12

    # Heterogeneous window DP + exact_window_sum=True on flat distortion (B02).
    win_kl = torch.tensor(
        [[2.0, 1.0, 0.1, 0.05], [0.1, 0.09, 0.08, 0.08], [0.1, 0.09, 0.08, 0.08]], dtype=torch.float64
    )
    win_ret = torch.zeros_like(win_kl)
    cert, sel_w, tot_w = solve_heterogeneous_window_dp_gpu_v80(
        win_kl, win_ret, (16, 32, 64, 128), window_sum_budget=96, exact_window_sum=True
    )
    assert bool(cert.feasible.item()) is True and int(tot_w.item()) == 96
    assert int(sel_w[0].item()) == 64

    cert_inf, _, _ = solve_heterogeneous_window_dp_gpu_v80(win_kl, win_ret, (16, 32, 64, 128), window_sum_budget=32)
    assert bool(cert_inf.feasible.item()) is False

    # Full plan with AB(1024) + AB(512) + het Design-D; check B02 exact sum & B03 AB window_size==32 parity!
    w_kl_3d = torch.zeros((3, 2, 3), dtype=torch.float64)
    w_ret_3d = torch.zeros((3, 2, 3), dtype=torch.float64)
    track_mix = Iter2TrackSpecV80(
        name="MixedFlat",
        n_ab1024=1,
        n_ab512=1,
        window_sum_budget=112,
        candidate_windows=(16, 32, 64),
        write_rank=3,
        include_trace_cumulant=True,
    )
    plan = build_iter2_track_routing_plan_v80(
        w_kl_3d,
        w_ret_3d,
        (16, 32, 64),
        track_mix,
        risk_site_indices=(0, 1, 2),
        interaction_matrix=torch.zeros((3, 3), dtype=torch.float64),
        head_dim=64,
        exact_window_sum=True,
    )
    assert plan["feasible"] is True
    assert plan["actual_window_sum"] == 112  # B02: exact even on flat zero distortion!
    assert plan["deployed_total_bytes"] == plan["budget_deployed_bytes"]  # B03: bit-exact!
    for row in plan["routing_grid"]:
        for spec in row:
            if spec.op_mode == "adaptive_bounded":
                assert spec.window_size == 32  # B03: matches Lean DHI16 accounting!

    # B02: All-retained track with nonzero window_sum_budget MUST be infeasible under exact_window_sum=True!
    track_all_bad = Iter2TrackSpecV80(
        name="AllRetBad", n_ab1024=4, n_ab512=2, window_sum_budget=16, candidate_windows=(16, 32, 64)
    )
    plan_all_bad = build_iter2_track_routing_plan_v80(
        w_kl_3d, w_ret_3d, (16, 32, 64), track_all_bad, exact_window_sum=True
    )
    assert plan_all_bad["feasible"] is False
    track_all_ok = Iter2TrackSpecV80(
        name="AllRetOk", n_ab1024=4, n_ab512=2, window_sum_budget=0, candidate_windows=(16, 32, 64)
    )
    assert build_iter2_track_routing_plan_v80(w_kl_3d, w_ret_3d, (16, 32, 64), track_all_ok)["feasible"] is True

    # Infeasible pairwise (NaN table) vs infeasible window budget.
    w_kl_bad = w_kl_3d.clone()
    w_kl_bad[0, 0, 1] = float("nan")
    p_nan = build_iter2_track_routing_plan_v80(w_kl_bad, w_ret_3d, (16, 32, 64), track_mix)
    assert p_nan["feasible"] is False and p_nan["reason"] == "pairwise_dp_infeasible"
    p_badw = build_iter2_track_routing_plan_v80(
        w_kl_3d,
        w_ret_3d,
        (16, 32, 64),
        Iter2TrackSpecV80(name="BadW", n_ab1024=1, n_ab512=0, window_sum_budget=16, candidate_windows=(16, 32, 64)),
    )
    assert p_badw["feasible"] is False and p_badw["reason"] == "heterogeneous_window_dp_infeasible"

    # Validation checks.
    with pytest.raises(ValueError, match="matching 2D"):
        solve_wired_pairwise_retained_selection_gpu_v80(kl[:, 0], ret, (), torch.zeros((0, 0)), n_retained_groups=0)
    with pytest.raises(ValueError, match="2D"):
        solve_heterogeneous_window_dp_gpu_v80(win_kl[:, 0], win_ret, (16, 32), 64)
    with pytest.raises(ValueError, match="Shape mismatch"):
        solve_heterogeneous_window_dp_gpu_v80(win_kl, win_ret[:, :2], (16, 32, 64, 128), 64)
    with pytest.raises(ValueError, match="N_conv >= 1"):
        solve_heterogeneous_window_dp_gpu_v80(torch.zeros((0, 2)), torch.zeros((0, 2)), (16, 32), 64)
    with pytest.raises(ValueError, match="candidate_windows len"):
        solve_heterogeneous_window_dp_gpu_v80(win_kl, win_ret, (16, 32), 64)
    with pytest.raises(ValueError, match="strictly increasing"):
        solve_heterogeneous_window_dp_gpu_v80(win_kl[:, :2], win_ret[:, :2], (32, 32), 64)
    with pytest.raises(ValueError, match="3D"):
        plan_iter2_track_gpu_v80(kl, ret, (16, 32), track_mix)
    with pytest.raises(ValueError, match="Shape mismatch"):
        plan_iter2_track_gpu_v80(w_kl_3d, w_ret_3d[:, :, :2], (16, 32, 64), track_mix)
    with pytest.raises(ValueError, match="candidate_windows len"):
        plan_iter2_track_gpu_v80(w_kl_3d, w_ret_3d, (16, 32), track_mix)
    with pytest.raises(ValueError, match="strictly increasing"):
        plan_iter2_track_gpu_v80(w_kl_3d[:, :, :2], w_ret_3d[:, :, :2], (32, 32), track_mix)
    with pytest.raises(ValueError, match="exceeds n_sites"):
        plan_iter2_track_gpu_v80(
            w_kl_3d,
            w_ret_3d,
            (16, 32, 64),
            Iter2TrackSpecV80(name="TooMany", n_ab1024=7, n_ab512=0, window_sum_budget=0),
        )


def test_sequential_ridge_b07_b08_b10_b11_and_rollback() -> None:
    torch.manual_seed(11)
    model = _MockQwen2ForCausalLM(vocab_size=128, d_model=32, n_layers=2, n_q=4, n_kv=2, ffn_dim=48).eval().double()
    cal_tr = torch.randint(1, 120, (2, 24), dtype=torch.int64)
    cal_va = torch.randint(1, 120, (2, 24), dtype=torch.int64)
    prot_va = torch.randint(1, 120, (2, 24), dtype=torch.int64)
    prot_m = torch.zeros((2, 24), dtype=torch.bool)
    prot_m[:, -3:] = True

    t_tr, _ = capture_teacher_layer_targets_v80(model, cal_tr, query_tile=8)
    t_va, h_t_va = capture_teacher_layer_targets_v80(model, cal_va, query_tile=8)
    t_pr, h_t_pr = capture_teacher_layer_targets_v80(model, prot_va, token_mask=prot_m, query_tile=8)
    snap0 = snapshot_two_stage_ridge_weights_v80(model)

    # B07: DHI10 exact B * P = 0 nullspace invariance in FP64 across BOTH W_o and W_down!
    b_prot = build_protected_subspace_b_gpu_v80(prot_va, prot_m, model.get_output_embeddings().weight.detach())
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.mul_(0.85)
            layer.mlp.down_proj.weight.mul_(0.85)
    w_before = snapshot_two_stage_ridge_weights_v80(model)
    res_accept = run_sequential_two_stage_protected_ridge_v80(
        model,
        cal_tr,
        cal_va,
        teacher_train_targets=t_tr,
        teacher_val_targets=t_va,
        h_teacher_val=h_t_va,
        prot_val_ids=prot_va,
        prot_pred_mask=prot_m,
        teacher_prot_targets=t_pr,
        h_teacher_prot=h_t_pr,
        protected_b=b_prot,
        eta_grid=(0.0, 0.5, 1.0),
        mu_grid=(1e-4, 1e-2),
        vocab_chunk_size=32,
    )
    assert res_accept["global_accepted"] is True
    assert res_accept["n_w_o_accepted"] >= 1 and res_accept["n_w_down_accepted"] >= 1
    assert res_accept["kl_val_final"] < res_accept["kl_val_before"]
    assert res_accept["protected_span_em_after"] >= res_accept["protected_span_em_before"]
    for layer, (wo_b, wd_b) in zip(model.model.layers, w_before, strict=True):
        dwo = layer.self_attn.o_proj.weight.detach() - wo_b
        dwd = layer.mlp.down_proj.weight.detach() - wd_b
        assert float((b_prot @ dwo).abs().amax().item()) < 1e-12
        assert float((b_prot @ dwd).abs().amax().item()) < 1e-12
    restore_two_stage_ridge_weights_v80(model, snap0)

    # B10: Exception-safe rollback if layer 1 fails mid-way after layer 0 was modified!
    with torch.no_grad():
        model.model.layers[0].self_attn.o_proj.weight.mul_(0.85)
    snap_pre_err = snapshot_two_stage_ridge_weights_v80(model)

    def _boom_hook(_mod: nn.Module, _inp: Any, _out: Any) -> None:
        raise RuntimeError("Injected mid-ridge failure (`B10`)")

    bad_h = model.model.layers[1].self_attn.o_proj.register_forward_hook(_boom_hook)
    try:
        with pytest.raises(RuntimeError, match="Injected mid-ridge"):
            run_sequential_two_stage_protected_ridge_v80(
                model,
                cal_tr,
                cal_va,
                teacher_train_targets=t_tr,
                teacher_val_targets=t_va,
                h_teacher_val=h_t_va,
                vocab_chunk_size=32,
            )
    finally:
        bad_h.remove()
    assert float((model.model.layers[0].self_attn.o_proj.weight - snap_pre_err[0][0]).abs().amax().item()) == 0.0
    restore_two_stage_ridge_weights_v80(model, snap0)

    # Unprotected & no-op branches.
    res_noop = run_sequential_two_stage_protected_ridge_v80(
        model,
        cal_tr,
        cal_va,
        teacher_train_targets=t_tr,
        teacher_val_targets=t_va,
        h_teacher_val=h_t_va,
        apply_w_o=False,
        apply_w_down=False,
        vocab_chunk_size=32,
    )
    assert res_noop["global_accepted"] is False

    # Edge / error branches in seq_ridge.py.
    model_nomlp = _MockQwen2ForCausalLM(
        vocab_size=128, d_model=16, n_layers=1, n_q=2, n_kv=1, ffn_dim=16, with_mlp=False
    ).eval()
    t_nm, _ = capture_teacher_layer_targets_v80(model_nomlp, cal_tr[:, :8], query_tile=4)
    assert t_nm[0].y_down is None
    b_t1 = build_protected_subspace_b_gpu_v80(
        torch.ones((1, 1), dtype=torch.int64), torch.ones((1, 1), dtype=torch.bool), model_nomlp.lm_head.weight.detach()
    )
    assert tuple(b_t1.shape) == (1, 16)
    with pytest.raises(ValueError, match="matching 2D"):
        build_protected_subspace_b_gpu_v80(torch.ones((2,), dtype=torch.int64), prot_m, model.lm_head.weight.detach())
    with pytest.raises(ValueError, match="no mlp.down_proj"):
        _capture_single_layer_stage_v80(model_nomlp, cal_tr[:, :8], 0, "down_proj")
    with pytest.raises(ValueError, match="Unsupported ridge stage"):
        _capture_single_layer_stage_v80(model_nomlp, cal_tr[:, :8], 0, "bad_stage")
    with pytest.raises(ValueError, match="mask_flat len"):
        _select_masked_rows_v80(torch.zeros((4, 2)), torch.ones((3,), dtype=torch.bool))
    with pytest.raises(ValueError, match="Snapshot len"):
        restore_two_stage_ridge_weights_v80(model_nomlp, snap0)
    with pytest.raises(ValueError, match="shorter than layer count"):
        run_sequential_two_stage_protected_ridge_v80(
            model, cal_tr, cal_va, teacher_train_targets=t_tr[:1], teacher_val_targets=t_va, h_teacher_val=h_t_va
        )


def test_iter2_pipeline_disjointness_b03_b06_b09_and_facade() -> None:
    torch.manual_seed(19)
    model = _MockQwen2ForCausalLM(vocab_size=256, d_model=32, n_layers=2, n_q=4, n_kv=2, ffn_dim=48).eval()
    tok = _ByteTokenizer()

    # B06: verify_batch_disjointness_v80 catches exact row AND 16-gram leakage fail-closed!
    cal_b = build_diverse_disjoint_calibration_batches_v80(tok, seqlen_cal=64, seed=7)
    assert cal_b["prose_source"] == "builtin_diverse_prose"
    with pytest.raises(ValueError, match="identical token sequence"):
        verify_batch_disjointness_v80({"a": cal_b["cal_train_ids"], "b": cal_b["cal_train_ids"].clone()})
    shifted = cal_b["cal_train_ids"].clone()
    shifted[:, 0] = 249
    with pytest.raises(ValueError, match="shared"):
        verify_batch_disjointness_v80({"a": cal_b["cal_train_ids"], "b": shifted})
    with pytest.raises(ValueError, match="2D"):
        verify_batch_disjointness_v80({"a": torch.zeros((8,), dtype=torch.int64)})
    with pytest.raises(ValueError, match="Split disjointness violated"):
        build_diverse_disjoint_calibration_batches_v80(
            tok,
            seqlen_cal=64,
            cal_train_texts=("Duplicate external paragraph repeated verbatim across both splits for leakage test.",),
            cal_val_texts=("Duplicate external paragraph repeated verbatim across both splits for leakage test.",),
        )

    cal_ext = build_diverse_disjoint_calibration_batches_v80(
        tok,
        seqlen_cal=64,
        cal_train_texts=(
            "Quantum electrodynamics computes scattering amplitudes using perturbative Feynman diagrams.",
        ),
        cal_val_texts=("Medieval stonemasons carved pointed vaults to channel lateral thrust into buttresses.",),
        seed=7,
    )
    assert cal_ext["prose_source"] == "external_prose"

    class _EmptyTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del text, add_special_tokens
            return []

    with pytest.raises(ValueError, match="empty segment"):
        build_diverse_disjoint_calibration_batches_v80(_EmptyTok(), seqlen_cal=64)
    with pytest.raises(ValueError, match="too short"):
        build_diverse_disjoint_calibration_batches_v80(tok, seqlen_cal=32)

    # Test pair_sites pure-device path & no-prot path in calibrate_iter2_design_d_bank_v80.
    cfg = DenseToHybridRecipeConfigV80(
        deployment_regime="adaptive_bounded", query_tile=16, key_tile=16, vocab_chunk_size=64
    )
    bank_nopro = calibrate_iter2_design_d_bank_v80(
        model,
        cal_b["cal_train_ids"][:, :32],
        cal_b["cal_val_ids"][:, :32],
        cfg,
        candidate_windows=(8, 16),
        write_rank=2,
        decay_grid=(0.0,),
        beta0_grid=(0.0,),
        gamma_extra_grid=(0.0,),
        pair_sites=((0, 0), (1, 1)),
    )
    assert tuple(bank_nopro["window_kl_table"].shape) == (2, 2, 2)

    # Full Iter-2 pipeline mixing include_trace_cumulant=True, include_trace_cumulant=False (B03!),
    # zero-drift all-retained (Newton rejection + B09 protected checks), and infeasible track!
    h_before = _extract_model_final_hidden_v80(model, cal_b["cal_val_ids"])
    tracks_test = (
        Iter2TrackSpecV80(
            name="Synth_Mix_TauTrue",
            n_ab1024=1,
            n_ab512=1,
            window_sum_budget=24,
            candidate_windows=(8, 16),
            write_rank=2,
            include_trace_cumulant=True,
        ),
        Iter2TrackSpecV80(
            name="Synth_Mix_TauFalse",
            n_ab1024=1,
            n_ab512=1,
            window_sum_budget=24,
            candidate_windows=(8, 16),
            write_rank=2,
            include_trace_cumulant=False,
        ),
        Iter2TrackSpecV80(
            name="Synth_AllRetained_ZeroDrift",
            n_ab1024=4,
            n_ab512=0,
            window_sum_budget=0,
            candidate_windows=(8, 16),
            write_rank=2,
            include_trace_cumulant=True,
        ),
        Iter2TrackSpecV80(
            name="Synth_Infeasible_Track",
            n_ab1024=1,
            n_ab512=0,
            window_sum_budget=8,
            candidate_windows=(8, 16),
            write_rank=2,
            include_trace_cumulant=True,
        ),
    )
    rep = run_iter2_dense_to_hybrid_pipeline_v80(
        model,
        tok,
        model_name="synthetic/mock-qwen2",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-unit-test",
        cc_str="0.0",
        seqlen_cal=64,
        seqlen_eval=64,
        target_cache_seqlen=8192,
        candidate_windows=(8, 16),
        write_rank=2,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0,),
        gamma_extra_grid=(0.0, 0.15),
        tracks=tracks_test,
        apply_sequential_ridge=True,
        apply_rmsnorm_newton=True,
        seed=19,
        synthetic_verification_only=True,
    )
    assert rep["schema_version"] == "chord_v80_dense_to_hybrid_iter2_v1"
    assert rep["iter2_cache_ledger"]["n_layers"] == 2 and rep["iter2_cache_ledger"]["head_dim"] == 8
    assert rep["tracks"][0]["feasible"] is True and rep["tracks"][0]["plan"]["trace_cumulant_overhead_bytes"] == 8
    assert rep["tracks"][1]["feasible"] is True and rep["tracks"][1]["plan"]["trace_cumulant_overhead_bytes"] == 0
    assert rep["tracks"][2]["ablation_step2_ridge_plus_newton"]["terminal_rmsnorm_newton_cg"]["accepted"] is False
    assert rep["tracks"][3]["feasible"] is False
    assert_strict_rfc8259_json_v80(rep)

    # Bit-exact model restoration after pipeline!
    h_after = _extract_model_final_hidden_v80(model, cal_b["cal_val_ids"])
    assert float((h_before - h_after).abs().amax().item()) == 0.0

    # Default auto-built tracks without ridge/newton.
    rep_def = run_iter2_dense_to_hybrid_pipeline_v80(
        model,
        tok,
        model_name="synthetic/mock-qwen2",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-unit-test",
        cc_str="0.0",
        seqlen_cal=64,
        seqlen_eval=64,
        candidate_windows=(8, 16),
        write_rank=1,
        decay_grid=(0.0,),
        beta0_grid=(0.0,),
        gamma_extra_grid=(0.0,),
        apply_sequential_ridge=False,
        apply_rmsnorm_newton=False,
        seed=23,
        synthetic_verification_only=True,
    )
    assert len(rep_def["tracks"]) == 5

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU"):
            d2h_facade.main(["--live-hf", "--iter2", "--model", "Qwen/Qwen2.5-0.5B"])
    assert hasattr(d2h_facade, "run_iter2_dense_to_hybrid_pipeline_v80")
    assert ITER2_CANDIDATE_WINDOWS == (16, 32, 64, 128, 256)


def test_iter2_four_dtype_fake_cuda_purity_b11_b12() -> None:
    """Hardened 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA spy across ALL Iter-2 GPU modules (0 traps)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    forbidden = ("_local_scalar_dense", "lift_fresh", "nonzero", "bincount", "aten.equal", "linalg_")

    class _Spy(TorchDispatchMode):
        def __init__(self, quad_t: int, quad_v: int) -> None:
            self.violations: list[str] = []
            self.quad_t = quad_t
            self.quad_v = quad_v

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            for bad in forbidden:
                if bad in name:
                    self.violations.append(f"{bad}:{name}")
            if "aten.index.Tensor" in name:
                for a in args:
                    if isinstance(a, (list, tuple)):
                        for sub in a:
                            if isinstance(sub, Tensor) and sub.dtype == torch.bool:
                                self.violations.append(f"bool_index:{name}")
            out = func(*args, **kwargs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for t in outs:
                if isinstance(t, Tensor):
                    if t.device.type != "cuda":
                        self.violations.append(f"non_cuda:{name}:{t.device}")
                    if t.ndim >= 2 and self.quad_t > 1 and t.shape[-1] == self.quad_t and t.shape[-2] == self.quad_t:
                        self.violations.append(f"quad_attn:{name}:{tuple(t.shape)}")
                    if t.ndim == 2 and self.quad_v > 1 and t.shape[-1] == self.quad_v and t.shape[0] > 1:
                        self.violations.append(f"full_vocab:{name}:{tuple(t.shape)}")
            return out

    prev_dt = torch.get_default_dtype()
    try:
        for dt_name, dt in FOUR_DTYPES_V80:
            torch.set_default_dtype(dt)
            with FakeTensorMode(allow_non_fake_inputs=False):
                with torch.device("cuda:0"):
                    dev = torch.device("cuda:0")
                    mdl = _MockQwen2ForCausalLM(
                        vocab_size=64, d_model=16, n_layers=2, n_q=2, n_kv=1, ffn_dim=24
                    ).eval()
                    ids_tr = torch.zeros((2, 12), device=dev, dtype=torch.int64)
                    ids_va = torch.zeros((2, 12), device=dev, dtype=torch.int64)
                    ids_pr = torch.zeros((2, 12), device=dev, dtype=torch.int64)
                    pm = torch.ones((2, 12), device=dev, dtype=torch.bool)
                    cfg = DenseToHybridRecipeConfigV80(query_tile=4, key_tile=4, vocab_chunk_size=16)

                    with _Spy(quad_t=12, quad_v=64) as sp:
                        t_tr, _ = capture_teacher_layer_targets_v80(mdl, ids_tr, query_tile=4)
                        t_va, h_t_va = capture_teacher_layer_targets_v80(mdl, ids_va, query_tile=4)
                        t_pr, h_t_pr = capture_teacher_layer_targets_v80(mdl, ids_pr, token_mask=pm, query_tile=4)
                        bank = calibrate_iter2_design_d_bank_v80(
                            mdl,
                            ids_tr,
                            ids_va,
                            cfg,
                            prot_val_ids=ids_pr,
                            prot_pred_mask=pm,
                            candidate_windows=(4, 6),
                            write_rank=2,
                            decay_grid=(0.0,),
                            beta0_grid=(0.0,),
                            gamma_extra_grid=(0.0,),
                            pair_sites=((0, 0), (1, 0)),
                        )
                        _ = plan_iter2_track_gpu_v80(
                            bank["window_kl_table"],
                            bank["window_ret_table"],
                            (4, 6),
                            Iter2TrackSpecV80(
                                name="FakeTr", n_ab1024=1, n_ab512=0, window_sum_budget=6, candidate_windows=(4, 6)
                            ),
                            risk_site_indices=(0, 1),
                            interaction_matrix=bank["interaction_matrix"],
                            head_dim=8,
                            cfg=cfg,
                        )
                        dd_spec = GroupRoutingSpecV80(
                            op_mode="design_d", window_size=4, sink_tokens=2, write_rank=2, rotary_dim=8
                        )
                        patch_hf_model_dense_to_hybrid_v80(mdl, [[dd_spec], [dd_spec]], query_tile=4)
                        try:
                            _ = evaluate_protected_em_gpu_v80(mdl, ids_pr, pm, h_teacher=h_t_pr, vocab_chunk_size=16)
                            _ = run_sequential_two_stage_protected_ridge_gpu_v80(
                                mdl,
                                ids_tr,
                                ids_va,
                                teacher_train_targets=t_tr,
                                teacher_val_targets=t_va,
                                h_teacher_val=h_t_va,
                                prot_val_ids=ids_pr,
                                prot_pred_mask=pm,
                                teacher_prot_targets=t_pr,
                                h_teacher_prot=h_t_pr,
                                eta_grid=(0.0, 0.5),
                                mu_grid=(1e-2,),
                                vocab_chunk_size=16,
                            )
                        finally:
                            unpatch_hf_model_dense_to_hybrid_v80(mdl)
                    assert sp.violations == [], f"FakeCUDA violations in {dt_name}: {sp.violations[:10]}"
    finally:
        torch.set_default_dtype(prev_dt)
