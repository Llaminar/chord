# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tests for calibration Block-Woodbury update_batch, Lanczos spectral_audit, Triton D-opt, and HF caching."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.calibration import (
    CalibrationAxisSpec,
    CalibrationTokenBatchV80,
    MahalanobisSaturationMeterGPU,
    _build_hf_causal_lm_feature_provider_v80,
    _chord_v80_tiled_causal_attention_fn,
    _seed_mandatory_cell_rows_gpu_v80,
    clear_selection_graph_caches,
    greedy_d_optimal_select_gpu_v80,
    triton_dopt_downdate_argmax_f64,
    triton_dopt_downdate_f64,
)


def test_meter_update_batch_exact_sequential_parity_and_fail_closed() -> None:
    torch.manual_seed(101)
    d, n_rows = 12, 40
    x = torch.randn((n_rows, d), dtype=torch.float64) * 0.4
    w = torch.rand((n_rows,), dtype=torch.float64) + 0.25
    acc = torch.rand((n_rows,)) > 0.25

    m_seq = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=10.0, refresh_every=16, self_test_only=True
    )
    m_blk = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=10.0, refresh_every=16, self_test_only=True
    )
    for i in range(n_rows):
        m_seq.update(x[i], weight=w[i], accept=acc[i])
    m_blk.update_batch(x, weights=w, accept=acc, block_size=12)
    m_seq.refresh()
    m_blk.refresh()

    assert float((m_seq.M - m_blk.M).abs().amax().item()) < 1e-12
    assert float((m_seq.C - m_blk.C).abs().amax().item()) < 1e-11
    assert abs(float(m_seq.log_det.item()) - float(m_blk.log_det.item())) < 1e-11
    assert abs(float(m_seq.log_gain.item()) - float(m_blk.log_gain.item())) < 1e-11
    assert int(m_seq.n_selected.item()) == int(m_blk.n_selected.item())
    assert int(m_seq.high_innovation_count.item()) == int(m_blk.high_innovation_count.item())
    assert bool(m_seq.numerical_ok.item()) and bool(m_blk.numerical_ok.item())

    # Empty batch, validation errors, and fail-closed on NaN selected row
    m_blk.update_batch(torch.empty((0, d), dtype=torch.float64))
    with pytest.raises(ValueError, match="weights"):
        m_blk.update_batch(x[:4], weights=w[:2])
    with pytest.raises(ValueError, match="accept"):
        m_blk.update_batch(x[:4], accept=acc[:2])

    x_bad = x[:10].clone()
    x_bad[4, 0] = float("nan")
    acc_all = torch.ones((10,), dtype=torch.bool)
    m_seq2 = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=10.0, self_test_only=True
    )
    m_blk2 = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=10.0, self_test_only=True
    )
    for i in range(10):
        m_seq2.update(x_bad[i], accept=acc_all[i])
    m_blk2.update_batch(x_bad, accept=acc_all, block_size=8)
    assert not bool(m_seq2.numerical_ok.item()) and not bool(m_blk2.numerical_ok.item())
    assert int(m_seq2.n_selected.item()) == int(m_blk2.n_selected.item()) == 4


def test_meter_spectral_audit_lanczos_fast_path_d40() -> None:
    torch.manual_seed(7)
    d = 40
    m_lanc = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=100.0, self_test_only=True
    )
    x = torch.randn((96, d), dtype=torch.float64) * 0.5
    m_lanc.update_batch(x, block_size=32)
    m_lanc.refresh()
    q_mat = (x[:48].T @ x[:48]) / 48.0
    sp_l = m_lanc.spectral_audit(q_mat, rank_cap=16, jacobi_sweeps=None)
    sp_j = m_lanc.spectral_audit(q_mat, rank_cap=16, jacobi_sweeps=25)
    assert bool(sp_l["numerical_ok"].item()) and bool(sp_l["dom_verified"].item())
    assert abs(float(sp_l["kappa_est"].item()) - float(sp_j["kappa_est"].item())) < 1e-10
    # Also exercise full-rank Lanczos path (`r_cap >= d // 2`)
    sp_hi = m_lanc.spectral_audit(q_mat, rank_cap=24, jacobi_sweeps=None)
    sp_hi_j = m_lanc.spectral_audit(q_mat, rank_cap=24, jacobi_sweeps=25)
    assert bool(sp_hi["numerical_ok"].item()) and bool(sp_hi["dom_verified"].item())
    assert abs(float(sp_hi["kappa_est"].item()) - float(sp_hi_j["kappa_est"].item())) < 1e-6


def test_triton_dopt_single_and_multistage_parity_and_mocked_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    import chord_v80.calibration.triton_selection as ts_mod

    torch.manual_seed(21)
    n_cand, d = 64, 12
    x0 = torch.randn((n_cand, d), dtype=torch.float32) * 0.35
    x1 = torch.randn((n_cand, d), dtype=torch.float64) * 0.35

    # Single-stage Triton interpreter vs PyTorch downdate (including refresh boundary at step 4!)
    m_ref = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    m_tri = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    out_ref = greedy_d_optimal_select_gpu_v80(
        [m_ref], [x0], budget_k=7, stop_on_saturation=True, candidate_chunk_size=16
    )
    out_tri = greedy_d_optimal_select_gpu_v80(
        [m_tri], [x0], budget_k=7, stop_on_saturation=True, candidate_chunk_size=16, _force_triton_interpreter=True
    )
    assert torch.equal(out_ref["selected_indices"], out_tri["selected_indices"])
    assert float((out_ref["round_gains"] - out_tri["round_gains"]).abs().amax().item()) < 1e-12

    # Multi-stage Triton interpreter parity
    m0a = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    m1a = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    m0b = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    m1b = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.05, norm_bound=10.0, refresh_every=4, self_test_only=True
    )
    ms_ref = greedy_d_optimal_select_gpu_v80([m0a, m1a], [x0, x1], budget_k=6, stage_weights=[1.0, 0.5])
    ms_tri = greedy_d_optimal_select_gpu_v80(
        [m0b, m1b], [x0, x1], budget_k=6, stage_weights=[1.0, 0.5], _force_triton_interpreter=True
    )
    assert torch.equal(ms_ref["selected_indices"], ms_tri["selected_indices"])

    # Empty n_cand == 0 & non-contiguous tensor edge cases
    assert (
        int(
            triton_dopt_downdate_f64(
                torch.empty((0,), dtype=torch.float64),
                torch.empty((0,), dtype=torch.float64),
                torch.zeros((), dtype=torch.float64),
                use_interpreter=True,
            ).numel()
        )
        == 0
    )
    bg0, bi0, ab0 = triton_dopt_downdate_argmax_f64(
        torch.empty((0,), dtype=torch.float64),
        torch.empty((0,), dtype=torch.float64),
        torch.empty((0,), dtype=torch.bool),
        torch.zeros((), dtype=torch.float64),
        alpha=1.0,
        delta=0.1,
        use_interpreter=True,
    )
    assert not bool(torch.isfinite(bg0).item()) and int(bi0.item()) == 0 and not bool(ab0.item())

    # Non-contiguous lev slice copy-back path + tiny-lev Taylor branch (<= 1e-4)
    buf = torch.full((20,), 1.0e-5, dtype=torch.float64)
    lev_nc = buf[::2]
    pr_nc = torch.zeros((10,), dtype=torch.float64)
    triton_dopt_downdate_f64(
        lev_nc, pr_nc, torch.ones((), dtype=torch.float64), use_cuda_graph=False, use_interpreter=True
    )
    g_nc, i_nc, a_nc = triton_dopt_downdate_argmax_f64(
        lev_nc,
        pr_nc,
        torch.ones((10,), dtype=torch.bool),
        torch.zeros((), dtype=torch.float64),
        alpha=1.0,
        delta=1e-6,
        use_cuda_graph=False,
        use_interpreter=True,
    )
    assert abs(float(g_nc.item()) - float(torch.log1p(torch.tensor(1.0e-5, dtype=torch.float64)).item())) < 1e-14
    assert int(i_nc.item()) == 0 and bool(a_nc.item())

    # Mocked CUDAGraph capture/replay path
    clear_selection_graph_caches()
    orig_down = ts_mod._triton_dopt_downdate_kernel.fn
    orig_argm = ts_mod._triton_dopt_downdate_argmax_kernel.fn
    calls: list[int] = []

    def _fake_replay(
        cache: dict[Any, Any], key: Any, fn: Any, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        calls.append(len(inputs))
        cache[key] = {"mock": True}
        return fn(*inputs)

    class _WrapKern:
        def __init__(self, raw_fn: Any) -> None:
            self._raw = raw_fn

        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def _run(*a: Any, **kw: Any) -> None:
                from triton.runtime.interpreter import InterpretedFunction

                with ts_mod._triton_interpreter_scope():
                    InterpretedFunction(self._raw)[grid](*a, **kw)

            return _run

    monkeypatch.setattr(ts_mod, "can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(ts_mod, "replay_or_capture_cuda_graph", _fake_replay)
    monkeypatch.setattr(ts_mod, "_triton_dopt_downdate_kernel", _WrapKern(orig_down))
    monkeypatch.setattr(ts_mod, "_triton_dopt_downdate_argmax_kernel", _WrapKern(orig_argm))

    lv_g = torch.full((16,), 0.5, dtype=torch.float64)
    pr_g = torch.full((16,), 0.2, dtype=torch.float64)
    triton_dopt_downdate_f64(
        lv_g, pr_g, torch.tensor(0.5, dtype=torch.float64), use_cuda_graph=True, use_interpreter=False
    )
    bg_g, bi_g, ab_g = triton_dopt_downdate_argmax_f64(
        lv_g,
        pr_g,
        torch.ones((16,), dtype=torch.bool),
        torch.tensor(0.5, dtype=torch.float64),
        alpha=1.0,
        delta=0.1,
        use_cuda_graph=True,
        use_interpreter=False,
    )
    assert calls == [3, 4] and int(bi_g.item()) == 0 and bool(ab_g.item()) and float(bg_g.item()) > 0.0
    clear_selection_graph_caches()


def test_seed_mandatory_cell_rows_edge_cases() -> None:
    d = 6
    m = MahalanobisSaturationMeterGPU(
        d, device=torch.device("cpu"), mu=0.5, delta=0.1, norm_bound=10.0, self_test_only=True
    )
    ax0 = CalibrationAxisSpec(
        0, "prose", "en", "base", "short", 1, 8, target_mass=0.5, min_feature_rows=5, required=True
    )
    ax1 = CalibrationAxisSpec(
        1, "code", "py", "base", "short", 1, 8, target_mass=0.5, min_feature_rows=2, required=False
    )
    ax2 = CalibrationAxisSpec(
        2, "math", "en", "base", "short", 1, 8, target_mass=0.0, min_feature_rows=0, required=True
    )

    # Empty / zero budget
    s0, idx0, n0 = _seed_mandatory_cell_rows_gpu_v80(
        [m],
        [torch.zeros((4, d), dtype=torch.float64)],
        torch.zeros((4,), dtype=torch.int64),
        torch.ones((4,), dtype=torch.bool),
        (ax0,),
        eligible_mask=torch.ones((4,), dtype=torch.bool),
        budget_k=0,
    )
    assert int(n0.item()) == 0 and int(idx0.numel()) == 0 and not bool(s0.any().item())

    # Only non-required / zero-need axes
    _, idx_none, n_none = _seed_mandatory_cell_rows_gpu_v80(
        [m],
        [torch.zeros((4, d), dtype=torch.float64)],
        torch.zeros((4,), dtype=torch.int64),
        torch.ones((4,), dtype=torch.bool),
        (ax1, ax2),
        eligible_mask=torch.ones((4,), dtype=torch.bool),
        budget_k=4,
    )
    assert int(n_none.item()) == 0 and int(idx_none.numel()) == 0

    # need > n_cand padding path (ax0 needs 5 rows, only 3 exist)
    x3 = torch.randn((3, d), dtype=torch.float64) * 0.2
    s3, idx3, n3 = _seed_mandatory_cell_rows_gpu_v80(
        [m],
        [x3],
        torch.zeros((3,), dtype=torch.int64),
        torch.ones((3,), dtype=torch.bool),
        (ax0,),
        eligible_mask=torch.ones((3,), dtype=torch.bool),
        budget_k=5,
    )
    assert int(n3.item()) == 3 and idx3.tolist() == [0, 1, 2, -1, -1] and bool(s3.all().item())


def test_hf_provider_sdpa_dispatch_and_multistage_cache_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    import chord_v80.calibration.hf_provider as hf_mod

    # 1. SDPA real-CUDA dispatch branch parity vs block-tiled fallback
    torch.manual_seed(3)
    q = torch.randn((1, 4, 8, 16), dtype=torch.float32)
    k = torch.randn((1, 2, 8, 16), dtype=torch.float32)
    v = torch.randn((1, 2, 8, 16), dtype=torch.float32)
    ref_out, _ = _chord_v80_tiled_causal_attention_fn(None, q, k, v, None, scaling=0.25)
    monkeypatch.setattr(hf_mod, "can_use_cuda_triton", lambda _t: True)
    sdpa_out, _ = _chord_v80_tiled_causal_attention_fn(None, q, k, v, None, scaling=0.25)
    assert float((ref_out - sdpa_out).abs().amax().item()) < 1e-5
    monkeypatch.undo()

    # 2. Multi-stage capture cache hit + byte-budget eviction
    class _ToyLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.mlp = nn.Linear(d, d, bias=False)

        def forward(self, h: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return h + self.mlp(self.post_attention_layernorm(h))

    class _ToyBackbone(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=d)
            self.embed_tokens = nn.Embedding(32, d)
            self.layers = nn.ModuleList([_ToyLayer(d), _ToyLayer(d)])
            self.fwd_calls = 0

        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
            self.fwd_calls += 1
            h = self.embed_tokens(input_ids)
            for lay in self.layers:
                h = lay(h)
            return SimpleNamespace(last_hidden_state=h)

    class _ToyWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _ToyBackbone(8)
            self.lm_head = nn.Linear(8, 32, bias=False)

    mod = _ToyWrapper().eval()
    fake_tf = ModuleType("transformers")
    fake_mu = ModuleType("transformers.modeling_utils")
    fake_mu.ALL_ATTENTION_FUNCTIONS = {}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", fake_mu)
    prov = _build_hf_causal_lm_feature_provider_v80(
        mod, [0, 1, 2, 3, 4], device=torch.device("cpu"), cache_budget_bytes=2048
    )
    b1 = CalibrationTokenBatchV80(
        input_ids=torch.randint(0, 32, (2, 6), dtype=torch.int64),
        doc_ids=torch.zeros((2, 6), dtype=torch.int64),
        attention_mask=torch.ones((2, 6), dtype=torch.bool),
        score_mask=torch.ones((2, 5), dtype=torch.bool),
        cell_ids=torch.zeros((2, 6), dtype=torch.int64),
        behavior_ids=torch.zeros((2, 6), dtype=torch.int64),
        record_ids=("r1", "r2"),
        has_padding=False,
    )
    b2 = CalibrationTokenBatchV80(
        input_ids=torch.randint(0, 32, (2, 6), dtype=torch.int64),
        doc_ids=torch.zeros((2, 6), dtype=torch.int64),
        attention_mask=torch.ones((2, 6), dtype=torch.bool),
        score_mask=torch.ones((2, 5), dtype=torch.bool),
        cell_ids=torch.zeros((2, 6), dtype=torch.int64),
        behavior_ids=torch.zeros((2, 6), dtype=torch.int64),
        record_ids=("r3", "r4"),
        has_padding=False,
    )
    # One forward captures all 5 stages for b1!
    feats_b1 = [prov(s, b1) for s in (0, 1, 2, 3, 4)]
    assert mod.model.fwd_calls == 1
    assert all(tuple(f.shape) == (2, 6, 8) for f in feats_b1)
    # Second batch triggers LRU eviction cleanly (budget 2048 B < 10 * 384 B)
    _ = [prov(s, b2) for s in (0, 1, 2, 3, 4)]
    assert mod.model.fwd_calls == 2
