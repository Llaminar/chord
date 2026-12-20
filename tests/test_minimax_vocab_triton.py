# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tests for resident Triton Bregman megakernels, CUDAGraph caching, thin residual SVD, and 4-arm caching."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.minimax_vocab import (
    MinimaxVocabConfigV80,
    StratifiedVocabPlanV80,
    StreamedMultiDomainStatsV80,
    _score_cluster_catalog_domain_surrogate_f64,
    build_vocab_taxonomy_v80,
    clear_bregman_graph_caches,
    compile_stratified_vocab_from_plan_v80,
    device_spd_metric_factors_f64,
    evaluate_four_arm_vocab_swap_v80,
    evaluate_streamed_bregman_decomposition_v80,
    fit_cluster_semitied_residuals_v80,
    fit_tail_marginal_bias_minimax_v80,
    triton_bregman_pass1_tile_f64,
    triton_bregman_pass2_tile_f64,
)


def _make_multiscript_taxonomy(v_size: int = 192) -> Any:
    prefixes = ("tok_", "\u4e00", "\u0627", "\u0410", "\u0905", "###")
    tokens = [f"{prefixes[i % 6]}{i}" for i in range(v_size)]
    return build_vocab_taxonomy_v80(v_size, token_strings=tokens)


class _ToyLM(nn.Module):
    def __init__(self, v_size: int, d_hid: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn((v_size, d_hid), generator=g, dtype=torch.float64) * 0.25
        self.embed_tokens = nn.Embedding(v_size, d_hid, dtype=torch.float64)
        self.embed_tokens.weight.data.copy_(w)
        self.proj = nn.Linear(d_hid, d_hid, bias=False, dtype=torch.float64)
        self.proj.weight.data.copy_(
            torch.eye(d_hid, dtype=torch.float64) + 0.05 * torch.randn((d_hid, d_hid), generator=g, dtype=torch.float64)
        )
        self.lm_head = nn.Linear(d_hid, v_size, bias=False, dtype=torch.float64)
        self.lm_head.weight = self.embed_tokens.weight

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embed_tokens(input_ids))


def test_triton_bregman_end_to_end_parity_and_edge_cases() -> None:
    torch.manual_seed(42)
    v_size, d_hid, m_rows = 192, 16, 10
    tax = _make_multiscript_taxonomy(v_size)
    wt = torch.randn((v_size, d_hid), dtype=torch.float64)
    ws = wt + 0.08 * torch.randn((v_size, d_hid), dtype=torch.float64)
    bt = torch.randn((v_size,), dtype=torch.float64) * 0.1
    bs = bt + 0.02 * torch.randn((v_size,), dtype=torch.float64)
    ht = torch.randn((m_rows, d_hid), dtype=torch.float64)
    hs = ht + 0.05 * torch.randn((m_rows, d_hid), dtype=torch.float64)
    y = torch.randint(0, v_size, (m_rows,), dtype=torch.int64)
    vm = torch.tensor([True, True, False, True, True, True, False, True, True, True], dtype=torch.bool)
    cfg = MinimaxVocabConfigV80(vocab_chunk_size=80, context_chunk_size=6)

    ref = evaluate_streamed_bregman_decomposition_v80(
        wt, ws, [ht], [hs], [y], tax, cfg, teacher_bias=bt, student_bias=bs, valid_mask_batches=[vm]
    )
    tri = evaluate_streamed_bregman_decomposition_v80(
        wt, ws, [ht], [hs], [y], tax, cfg, teacher_bias=bt, student_bias=bs, valid_mask_batches=[vm],
        _force_triton_interpreter=True,
    )
    assert ref["decomposition_verified"] is True
    assert tri["decomposition_verified"] is True
    assert abs(tri["forward_kl"] - ref["forward_kl"]) < 1e-13
    assert abs(tri["excess_nll"] - ref["excess_nll"]) < 1e-14
    assert abs(tri["within_script_kl"] - ref["within_script_kl"]) < 1e-13
    assert abs(tri["script_mass_kl"] - ref["script_mass_kl"]) < 1e-13
    assert abs(tri["top1_agreement"] - ref["top1_agreement"]) < 1e-14
    assert abs(tri["exact_head_coverage_mass"] - ref["exact_head_coverage_mass"]) < 1e-14
    for s_name, decs in ref["script_frequency_breakdown"].items():
        for dec_k, cell in decs.items():
            assert abs(tri["script_frequency_breakdown"][s_name][dec_k]["kl"] - cell["kl"]) < 1e-13
            assert abs(tri["script_frequency_breakdown"][s_name][dec_k]["excess_nll"] - cell["excess_nll"]) < 1e-13

    # Extreme B23 (1e16 shift) & large-x (>16) & tiny-x (<=1e-2) & NaN fail-closed
    ht_ext = torch.zeros((4, d_hid), dtype=torch.float64)
    ht_ext[:, 0] = 1.0
    wt_ext = torch.zeros((v_size, d_hid), dtype=torch.float64)
    wt_ext[:, 0] = torch.linspace(-25.0, 25.0, v_size, dtype=torch.float64)
    ws_ext = wt_ext.clone()
    ws_ext[0, 0] += 1e-5
    ws_ext[1, 0] -= 30.0
    y_ext = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    bt_ext = torch.full((v_size,), 1.0e14, dtype=torch.float64)
    bs_ext = bt_ext.clone()
    ref_ext = evaluate_streamed_bregman_decomposition_v80(
        wt_ext, ws_ext, [ht_ext], [ht_ext], [y_ext], tax, cfg, teacher_bias=bt_ext, student_bias=bs_ext
    )
    tri_ext = evaluate_streamed_bregman_decomposition_v80(
        wt_ext, ws_ext, [ht_ext], [ht_ext], [y_ext], tax, cfg, teacher_bias=bt_ext, student_bias=bs_ext,
        _force_triton_interpreter=True,
    )
    assert tri_ext["decomposition_verified"] is True
    assert abs(tri_ext["forward_kl"] - ref_ext["forward_kl"]) < 1e-12
    assert abs(tri_ext["excess_nll"] - ref_ext["excess_nll"]) < 1e-11

    # Non-finite input must fail closed via row_ok
    bt_nan = bt_ext.clone()
    bt_nan[0] = float("nan")
    tri_nan = evaluate_streamed_bregman_decomposition_v80(
        wt_ext, ws_ext, [ht_ext], [ht_ext], [y_ext], tax, cfg, teacher_bias=bt_nan, student_bias=bs_ext,
        _force_triton_interpreter=True,
    )
    assert tri_nan["decomposition_verified"] is False


def test_triton_bregman_mocked_cuda_graph_capture_and_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    import chord_v80.minimax_vocab.triton_bregman as tb_mod

    clear_bregman_graph_caches()
    calls: list[str] = []

    def _fake_replay(
        cache: dict[Any, Any], key: Any, fn: Any, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        calls.append(f"{key[0]}x{key[1]}")
        cache[key] = {"mock": True}
        return fn(*inputs)

    orig_p1_fn = tb_mod._triton_bregman_pass1_kernel.fn
    orig_p2_fn = tb_mod._triton_bregman_pass2_kernel.fn

    def _fake_p1_launch(grid: tuple[int, ...]) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> None:
            from triton.runtime.interpreter import InterpretedFunction

            kwargs.pop("num_warps", None)
            with tb_mod._triton_interpreter_scope():
                InterpretedFunction(orig_p1_fn)[grid](*args, **kwargs)

        return _inner

    def _fake_p2_launch(grid: tuple[int, ...]) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> None:
            from triton.runtime.interpreter import InterpretedFunction

            with tb_mod._triton_interpreter_scope():
                InterpretedFunction(orig_p2_fn)[grid](*args, **kwargs)

        return _inner

    class _FakeKernel:
        def __init__(self, launcher: Any) -> None:
            self._launcher = launcher

        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            return self._launcher(grid)

    monkeypatch.setattr(tb_mod, "can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(tb_mod, "replay_or_capture_cuda_graph", _fake_replay)
    monkeypatch.setattr(tb_mod, "_triton_bregman_pass1_kernel", _FakeKernel(_fake_p1_launch))
    monkeypatch.setattr(tb_mod, "_triton_bregman_pass2_kernel", _FakeKernel(_fake_p2_launch))

    m_c, v_tile = 4, 32
    t = torch.randn((m_c, v_tile), dtype=torch.float64)
    s = t + 0.05 * torch.randn((m_c, v_tile), dtype=torch.float64)
    ids = torch.arange(v_tile, dtype=torch.int64)
    sc = ids % 6
    jg = (sc * 10) + (ids % 10)
    hm = torch.ones((v_tile,), dtype=torch.float64)
    y = torch.tensor([0, 5, 10, 15], dtype=torch.int64)
    vf = torch.ones((m_c,), dtype=torch.float64)
    state = {
        "zt_max": torch.full((m_c,), -torch.inf, dtype=torch.float64),
        "zt_sum": torch.zeros((m_c,), dtype=torch.float64),
        "zs_max": torch.full((m_c,), -torch.inf, dtype=torch.float64),
        "zs_sum": torch.zeros((m_c,), dtype=torch.float64),
        "max_t": torch.full((m_c,), -torch.inf, dtype=torch.float64),
        "arg_t": torch.full((m_c,), v_tile, dtype=torch.int64),
        "max_s": torch.full((m_c,), -torch.inf, dtype=torch.float64),
        "arg_s": torch.full((m_c,), v_tile, dtype=torch.int64),
        "t_sc_max": torch.full((m_c, 6), -torch.inf, dtype=torch.float64),
        "t_sc_sum": torch.zeros((m_c, 6), dtype=torch.float64),
        "s_sc_max": torch.full((m_c, 6), -torch.inf, dtype=torch.float64),
        "s_sc_sum": torch.zeros((m_c, 6), dtype=torch.float64),
        "row_ok": torch.ones((m_c,), dtype=torch.int32),
    }
    triton_bregman_pass1_tile_f64(t, s, ids, sc, state, v_size=v_tile, use_cuda_graph=True, use_interpreter=False)
    lse_t = torch.log(state["zt_sum"].clamp_min(1e-300))
    lse_s = torch.log(state["zs_sum"].clamp_min(1e-300))
    t_scm = torch.where(torch.isfinite(state["t_sc_max"]), state["t_sc_max"], torch.zeros_like(state["t_sc_max"]))
    s_scm = torch.where(torch.isfinite(state["s_sc_max"]), state["s_sc_max"], torch.zeros_like(state["s_sc_max"]))
    t_scl = torch.log(state["t_sc_sum"].clamp_min(1e-300))
    s_scl = torch.log(state["s_sc_sum"].clamp_min(1e-300))
    p_sc = torch.exp((t_scm - state["zt_max"].unsqueeze(-1)) + t_scl - lse_t.unsqueeze(-1))
    p1_stats = (state["zt_max"], lse_t, state["zs_max"], lse_s, t_scm, t_scl, s_scm, s_scl, p_sc)
    acc = {
        "kl_row": torch.zeros((m_c,), dtype=torch.float64),
        "nll_t_row": torch.zeros((m_c,), dtype=torch.float64),
        "nll_s_row": torch.zeros((m_c,), dtype=torch.float64),
        "dnll_row": torch.zeros((m_c,), dtype=torch.float64),
        "hm_row": torch.zeros((m_c,), dtype=torch.float64),
        "wkl_row": torch.zeros((m_c,), dtype=torch.float64),
        "min_breg_row": torch.zeros((m_c,), dtype=torch.float64),
        "joint_kl_row": torch.zeros((m_c, 60), dtype=torch.float64),
        "joint_dnll_row": torch.zeros((m_c, 60), dtype=torch.float64),
    }
    triton_bregman_pass2_tile_f64(
        t, s, ids, sc, jg, hm, y, vf, p1_stats, acc, v_size=v_tile, use_cuda_graph=True, use_interpreter=False
    )
    assert len(calls) == 2
    assert bool((state["row_ok"] == 1).all().item())
    assert float(acc["kl_row"].amin().item()) >= -1e-12
    clear_bregman_graph_caches()


def test_thin_semitied_residual_svd_top_k_fast_path_on_deflated_gram() -> None:
    torch.manual_seed(7)
    t_rows, d_hid, r_tied, u_res = 96, 72, 24, 6
    e_tail = torch.randn((t_rows, d_hid), dtype=torch.float64)
    u_t = torch.randn((t_rows, r_tied), dtype=torch.float64) * 0.2
    b_t = torch.randn((d_hid, r_tied), dtype=torch.float64) * 0.2
    w_out = torch.rand((t_rows,), dtype=torch.float64) + 0.1
    r_mat = torch.eye(d_hid, dtype=torch.float64)
    fast = fit_cluster_semitied_residuals_v80(e_tail, u_t, b_t, w_out, r_mat, r_mat, u_res, row_tile_size=32)
    ref = fit_cluster_semitied_residuals_v80(
        e_tail, u_t, b_t, w_out, r_mat, r_mat, u_res, row_tile_size=32, n_sweeps=25
    )
    assert bool(fast["ok"].item()) and bool(ref["ok"].item())
    rec_fast = fast["a"] @ fast["d"].T
    rec_ref = ref["a"] @ ref["d"].T
    assert float((rec_fast - rec_ref).abs().amax().item()) < 1e-10


def test_four_arm_cached_base_and_hedge_gram_contraction_parity() -> None:
    torch.manual_seed(11)
    v_size, d_hid = 120, 16
    tax = _make_multiscript_taxonomy(v_size)
    t_mod = _ToyLM(v_size, d_hid, seed=1)
    s_mod = _ToyLM(v_size, d_hid, seed=2)
    cfg = MinimaxVocabConfigV80(vocab_chunk_size=64, context_chunk_size=8, hedge_rounds=4)
    seqs = {"prose": [torch.randint(0, v_size, (2, 10), dtype=torch.int64)]}

    stats = StreamedMultiDomainStatsV80(2, v_size, d_hid, domain_names=("prose", "code"))
    h0 = torch.randn((16, d_hid), dtype=torch.float64)
    y0 = torch.randint(0, v_size, (16,), dtype=torch.int64)
    stats.update_domain_batch(0, h0, y0, t_mod.lm_head.weight.detach(), vocab_chunk_size=64, context_chunk_size=8)
    stats.update_domain_batch(1, h0 * 0.8, y0, t_mod.lm_head.weight.detach(), vocab_chunk_size=64, context_chunk_size=8)

    plan = StratifiedVocabPlanV80(
        name="cache_test",
        vocab_size=v_size,
        hidden_size=d_hid,
        cluster_names=tax.cluster_names,
        cluster_sizes=tax.cluster_sizes,
        head_sizes=tuple(min(2, s) for s in tax.cluster_sizes),
        tied_ranks=tuple(0 if s <= 2 else min(4, d_hid) for s in tax.cluster_sizes),
        residual_ranks=tuple(0 for _ in tax.cluster_sizes),
        tail_bias=True,
    )
    voc = compile_stratified_vocab_from_plan_v80(t_mod.lm_head.weight.detach(), tax, stats, plan, cfg)["vocab"]
    tb = fit_tail_marginal_bias_minimax_v80(voc, t_mod.lm_head.weight.detach(), [[h0], [h0 * 0.8]], cfg)
    assert bool(tb["ok"].item())

    # Same-backbone + cached_base parity
    cache_same: dict[str, dict[str, Any]] = {}
    r1 = evaluate_four_arm_vocab_swap_v80(t_mod, t_mod, voc, seqs, tax, cfg, cached_base=cache_same)
    r2 = evaluate_four_arm_vocab_swap_v80(t_mod, t_mod, voc, seqs, tax, cfg, cached_base=cache_same)
    r_uncached = evaluate_four_arm_vocab_swap_v80(t_mod, t_mod, voc, seqs, tax, cfg)
    assert "prose" in cache_same
    assert math.isclose(r1["prose"]["TS"]["excess_nll"], r_uncached["prose"]["TS"]["excess_nll"], abs_tol=1e-14)
    assert math.isclose(r2["prose"]["TS"]["excess_nll"], r_uncached["prose"]["TS"]["excess_nll"], abs_tol=1e-14)
    assert math.isclose(r1["prose"]["SS"]["excess_nll"], r1["prose"]["TS"]["excess_nll"], abs_tol=1e-14)

    # Distinct-backbone + cached_base parity
    cache_diff: dict[str, dict[str, Any]] = {}
    d1 = evaluate_four_arm_vocab_swap_v80(t_mod, s_mod, voc, seqs, tax, cfg, cached_base=cache_diff)
    d2 = evaluate_four_arm_vocab_swap_v80(t_mod, s_mod, voc, seqs, tax, cfg, cached_base=cache_diff)
    assert math.isclose(d1["prose"]["SS"]["excess_nll"], d2["prose"]["SS"]["excess_nll"], abs_tol=1e-14)

    # _score_cluster_catalog_domain_surrogate_f64 parity: r_dom_list vs h_dom_list + BF16 head quant delta
    rw = stats.domain_row_weights_f64()
    h_grams = stats.domain_hidden_second_moments_f64()
    w_ref = torch.full((2,), 0.5, dtype=torch.float64)
    a_ref = (w_ref.unsqueeze(0) @ rw["row_weights"]).squeeze(0)
    h_ref = torch.einsum("d,dij->ij", w_ref, h_grams)
    r_ref, r_ref_inv, _ = device_spd_metric_factors_f64(h_ref, reg=cfg.hidden_metric_reg)
    r_dom = [device_spd_metric_factors_f64(h_grams[i], reg=cfg.hidden_metric_reg)[0] for i in range(2)]
    eye_d = torch.eye(d_hid, dtype=torch.float64)
    h_dom = [0.5 * (h_grams[i] + h_grams[i].T) + cfg.hidden_metric_reg * eye_d for i in range(2)]
    opts = [[(min(2, s), 4, 0)] for s in tax.cluster_sizes]
    loss_r, ok_r = _score_cluster_catalog_domain_surrogate_f64(
        t_mod.lm_head.weight.detach(), tax, rw["f_in"], rw["f_upper"], a_ref, a_ref, r_ref, r_ref_inv, r_dom, opts, cfg,
        deploy_dtype=torch.bfloat16,
    )
    loss_h, ok_h = _score_cluster_catalog_domain_surrogate_f64(
        t_mod.lm_head.weight.detach(), tax, rw["f_in"], rw["f_upper"], a_ref, a_ref, r_ref, r_ref_inv, h_dom, opts, cfg,
        deploy_dtype=torch.bfloat16, h_dom_list=h_dom,
    )
    assert bool(ok_r.item()) and bool(ok_h.item())
    assert float((loss_r - loss_h).abs().amax().item()) < 1e-10
