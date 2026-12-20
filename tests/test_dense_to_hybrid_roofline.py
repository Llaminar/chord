# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Roofline, resident Triton megakernel, CUDA Graph cache, blocked Cholesky, and O(L) streaming tests."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import math
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid import (
    TRITON_ADAPTIVE_BOUNDED_KERNEL_SRC,
    TRITON_CHOLESKY_KERNEL_SRC,
    TRITON_DESIGN_D_KERNEL_SRC,
    DenseToHybridRecipeConfigV80,
    DesignDRankPParamsV80,
    GroupRoutingSpecV80,
    adaptive_bounded_archive_attention_v80,
    calibrate_design_d_rank_p_group_v80,
    calibrate_iter2_design_d_bank_v80,
    can_use_triton_adaptive_bounded_v80,
    can_use_triton_cholesky_v80,
    can_use_triton_design_d_v80,
    capture_teacher_layer_targets_v80,
    clear_cuda_graph_cache_v80,
    design_d_rank_p_attention_v80,
    intra_layer_group_split_attention_v80,
    patch_hf_model_dense_to_hybrid_v80,
    run_sequential_two_stage_protected_ridge_v80,
    sequential_eta_adaptive_protected_ridge_v80,
    triton_adaptive_bounded_v80,
    triton_blocked_spd_cholesky_solve_f64_v80,
    triton_design_d_recurrence_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid import archive_split as archive_split_mod
from chord_v80.dense_to_hybrid import design_d as design_d_mod
from chord_v80.dense_to_hybrid import design_d_cal as design_d_cal_mod
from chord_v80.dense_to_hybrid import solvers as solvers_mod
from chord_v80.dense_to_hybrid import triton_archive as triton_archive_mod
from chord_v80.dense_to_hybrid import triton_cholesky as triton_chol_mod
from chord_v80.dense_to_hybrid import triton_design_d as triton_dd_mod
from chord_v80.dense_to_hybrid.design_d import (
    _fixed_rank_direction_transform,
    wy_fused_physical_delta_step_v80,
)
from chord_v80.dense_to_hybrid.design_d_cal import _solve_box_constrained_partition_ols_v80
from chord_v80.dense_to_hybrid.seq_ridge import (
    _embed_and_pos_emb_v80,
    _run_layer_attn_stage_v80,
    _run_layer_mlp_stage_v80,
)
from chord_v80.dense_to_hybrid.solvers import (
    _pure_spd_cholesky_solve_device_f64,
    _small_cholesky_factor_f64,
    _small_lower_solve_f64,
    _small_upper_t_solve_f64,
)
from chord_v80.dense_to_hybrid.triton_design_d import (
    _CUDAGraphSlotCacheV80,
    _load_triton_source_module_v80,
)
from chord_v80.dense_to_hybrid.validators import compute_doc_starts_device_v80


class _MockDesignDKernelLauncher:
    """Exact pure-PyTorch reference implementation of `_triton_design_d_recurrence_kernel` for CPU CI."""

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        del grid

        def _launch(
            q_ptr: Tensor,
            k_ptr: Tensor,
            v_ptr: Tensor,
            kfin_ptr: Tensor,
            seg_ptr: Tensor,
            nd_ptr: Tensor,
            lam_ptr: Tensor,
            b0_ptr: Tensor,
            gex0_ptr: Tensor,
            gex1_ptr: Tensor,
            tsc0_ptr: Tensor,
            tsc1_ptr: Tensor,
            ib_ptr: Tensor,
            iu_ptr: Tensor,
            ij_ptr: Tensor,
            itau_ptr: Tensor,
            gv_out: Tensor,
            g1_out: Tensor,
            mu_out: Tensor,
            ccnt_out: Tensor,
            sigk_out: Tensor,
            b_out: Tensor,
            u_out: Tensor,
            j_out: Tensor,
            tau_out: Tensor,
            t_len: int,
            *,
            W_sz: int,
            S_tok: int,
            P_RANK: int,
            USE_CUMULANT: bool,
            HAS_INIT: bool,
            SAVE_STATE: bool,
            N_CANDS: int,
            H_KV: int,
            G_REP: int,
            D_K: int,
            BLOCK_M: int,
            BLOCK_D: int,
            INV_SQRT_D: float,
            KEY_NORM_EPS: float,
            num_warps: int,
        ) -> None:
            del BLOCK_M, BLOCK_D, num_warps
            bsz = int(q_ptr.size(0))
            dev = q_ptr.device
            k_fin = kfin_ptr != 0
            is_nd = nd_ptr != 0
            ones_col = torch.ones((bsz, H_KV, 1), device=dev, dtype=torch.float32)

            for c_idx in range(N_CANDS):
                lam = lam_ptr[c_idx : c_idx + 1]
                alpha = torch.exp(-lam)
                b0 = b0_ptr[c_idx : c_idx + 1]
                gex = torch.stack((gex0_ptr[c_idx], gex1_ptr[c_idx]), dim=-1).unsqueeze(0)
                tsc = torch.stack((tsc0_ptr[c_idx], tsc1_ptr[c_idx]), dim=-1).unsqueeze(0)

                b_st = ib_ptr.clone() if HAS_INIT else torch.zeros((bsz, H_KV, D_K + 1, D_K), device=dev)
                u_st = iu_ptr.clone() if HAS_INIT else torch.zeros((bsz, H_KV, D_K + 1), device=dev)
                j_st = ij_ptr.clone() if HAS_INIT else torch.zeros((bsz, H_KV, D_K + 1), device=dev)
                tau_st = itau_ptr.clone() if HAS_INIT else torch.zeros((bsz, H_KV, 1), device=dev)

                a_b = alpha.unsqueeze(-1).unsqueeze(-1)
                a_u = alpha.unsqueeze(-1)
                b0_u = b0.unsqueeze(-1)
                lam_u = lam.unsqueeze(-1).unsqueeze(-1)

                for t in range(t_len):
                    rst = is_nd[:, t].view(bsz, 1, 1)
                    b_st = torch.where(rst.unsqueeze(-1), torch.zeros_like(b_st), b_st)
                    u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
                    j_st = torch.where(rst, torch.zeros_like(j_st), j_st)
                    if USE_CUMULANT:
                        tau_st = torch.where(rst, torch.zeros_like(tau_st), tau_st)

                    j_ev = t - W_sz
                    if j_ev >= 0:
                        do_ev = (j_ev >= (seg_ptr[:, t] + S_tok)).view(bsz, 1) & k_fin[:, :, j_ev]
                        do_u = do_ev.unsqueeze(-1)
                        do_b = do_u.unsqueeze(-1)
                        kj = k_ptr[:, :, j_ev, :]
                        vj = v_ptr[:, :, j_ev, :]
                        vbar = torch.cat((vj, ones_col), dim=-1)
                        k_sq = (kj * kj).sum(dim=-1, keepdim=True)
                        u0 = kj / torch.sqrt(k_sq + KEY_NORM_EPS)
                        u_new = a_u * u_st + vbar
                        j_new = a_u * (j_st + u_st)
                        if USE_CUMULANT:
                            tau_new = a_u * tau_st + k_sq
                            b_mom = a_u * b_st[:, :, -1, :] + kj
                        bu0 = torch.einsum("bhmd,bhd->bhm", b_st, u0)
                        b_step0 = a_b * (
                            b_st - b0_u.unsqueeze(-1) * torch.einsum("bhm,bhd->bhmd", bu0, u0)
                        ) + torch.einsum("bhm,bhd->bhmd", vbar, kj)
                        if P_RANK >= 2:
                            k1 = _fixed_rank_direction_transform(kj, 1)
                            u1 = k1 / torch.sqrt((k1 * k1).sum(dim=-1, keepdim=True) + KEY_NORM_EPS)
                            v1 = vbar * tsc[:, :, 0:1]
                            if P_RANK == 2:
                                b_step_p = wy_fused_physical_delta_step_v80(
                                    b_step0, u1.unsqueeze(-2), v1.unsqueeze(-2), gex[:, :, 0:1]
                                )
                            else:
                                k2 = _fixed_rank_direction_transform(kj, 2)
                                u2 = k2 / torch.sqrt((k2 * k2).sum(dim=-1, keepdim=True) + KEY_NORM_EPS)
                                v2 = vbar * tsc[:, :, 1:2]
                                b_step_p = wy_fused_physical_delta_step_v80(
                                    b_step0,
                                    torch.stack((u1, u2), dim=-2),
                                    torch.stack((v1, v2), dim=-2),
                                    gex[:, :, 0:2],
                                )
                        else:
                            b_step_p = b_step0
                        if USE_CUMULANT:
                            b_step_p = torch.cat((b_step_p[:, :, :-1, :], b_mom.unsqueeze(-2)), dim=-2)
                            tau_st = torch.where(do_u, tau_new, tau_st)
                        b_st = torch.where(do_b, b_step_p, b_st)
                        u_st = torch.where(do_u, u_new, u_st)
                        j_st = torch.where(do_u, j_new, j_st)

                    c_cnt = u_st[:, :, -1:]
                    c_safe = c_cnt.clamp_min(1e-12)
                    mu = u_st[:, :, :-1] / c_safe
                    mu_out[:, c_idx, :, t, :] = mu
                    ccnt_out[:, c_idx, :, t] = c_cnt.squeeze(-1)
                    if USE_CUMULANT:
                        k_bar = b_st[:, :, -1, :] / c_safe
                        sig_k = (tau_st / c_safe - (k_bar * k_bar).sum(dim=-1, keepdim=True)).clamp_min(0.0)
                        sigk_out[:, c_idx, :, t] = sig_k.squeeze(-1)
                    qt = q_ptr[:, :, :, t, :] * INV_SQRT_D
                    bq = torch.einsum("bhmd,bhgd->bhgm", b_st, qt)
                    g_vec = (bq + lam_u * j_st.unsqueeze(2)) / c_safe.unsqueeze(2)
                    gv_out[:, c_idx, :, :, t, :] = g_vec[:, :, :, :-1]
                    g1_out[:, c_idx, :, :, t] = g_vec[:, :, :, -1]

                if SAVE_STATE:
                    b_out[:, c_idx] = b_st
                    u_out[:, c_idx] = u_st
                    j_out[:, c_idx] = j_st
                    tau_out[:, c_idx] = tau_st

        return _launch


class _MockArchiveKernelLauncher:
    """Exact pure-PyTorch reference implementation of `_triton_adaptive_bounded_kernel` for CPU CI."""

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        del grid

        def _launch(
            q_ptr: Tensor,
            k_ptr: Tensor,
            v_ptr: Tensor,
            kf_ptr: Tensor,
            ks_ptr: Tensor,
            seg_ptr: Tensor,
            nd_ptr: Tensor,
            arc_k: Tensor,
            arc_v: Tensor,
            arc_val: Tensor,
            out_ptr: Tensor,
            t_len: int,
            *,
            W_EFF: int,
            S_EFF: int,
            REM_CAP: int,
            BLOCK_CAP: int,
            H_KV: int,
            G_REP: int,
            D_K: int,
            BLOCK_D: int,
            INV_SQRT_D: float,
            num_warps: int,
        ) -> None:
            del BLOCK_CAP, BLOCK_D, num_warps
            bsz = int(q_ptr.size(0))
            dev = q_ptr.device
            k_fin = kf_ptr != 0
            is_nd = nd_ptr != 0
            arc_sal = torch.full((bsz, H_KV, max(1, REM_CAP)), float("-inf"), device=dev, dtype=torch.float32)
            arc_occ = torch.zeros((bsz, H_KV, max(1, REM_CAP)), device=dev, dtype=torch.bool)

            arc_k_h = arc_k[:, :, 0]
            arc_v_h = arc_v[:, :, 0]
            arc_val_h = arc_val[:, :, 0]
            for t in range(t_len):
                rst = is_nd[:, t].view(bsz, 1, 1)
                arc_sal = torch.where(rst, torch.full_like(arc_sal, float("-inf")), arc_sal)
                arc_occ = torch.where(rst, torch.zeros_like(arc_occ), arc_occ)
                arc_val_h.copy_(arc_occ.to(dtype=torch.int8))
                seg_t = seg_ptr[:, t].view(bsz, 1)

                if REM_CAP > 0:
                    j_ev = t - W_EFF
                    if j_ev >= 0:
                        do_ev = (j_ev >= (seg_t + S_EFF)) & k_fin[:, :, j_ev]
                        sal_j = ks_ptr[:, :, j_ev]
                        min_sal, min_idx = arc_sal.min(dim=-1)
                        min_occ = arc_occ.gather(2, min_idx.unsqueeze(-1)).squeeze(-1)
                        insert = do_ev & ((~min_occ) | (sal_j > min_sal))
                        slot_m = (
                            torch.arange(REM_CAP, device=dev, dtype=torch.int64).view(1, 1, REM_CAP)
                            == min_idx.unsqueeze(-1)
                        ) & insert.unsqueeze(-1)
                        arc_k_h.copy_(torch.where(slot_m.unsqueeze(-1), k_ptr[:, :, j_ev, :].unsqueeze(2), arc_k_h))
                        arc_v_h.copy_(torch.where(slot_m.unsqueeze(-1), v_ptr[:, :, j_ev, :].unsqueeze(2), arc_v_h))
                        arc_sal = torch.where(slot_m, sal_j.unsqueeze(-1), arc_sal)
                        arc_occ = arc_occ | slot_m
                        arc_val_h.copy_(arc_occ.to(dtype=torch.int8))

                qt = q_ptr[:, :, :, t, :] * INV_SQRT_D
                m_c = torch.full((bsz, H_KV, G_REP, 1), float("-inf"), device=dev, dtype=torch.float32)
                z_c = torch.zeros((bsz, H_KV, G_REP, 1), device=dev, dtype=torch.float32)
                o_c = torch.zeros((bsz, H_KV, G_REP, D_K), device=dev, dtype=torch.float32)

                def _merge(k_c: Tensor, v_c: Tensor, m_ok: Tensor, q_cur: Tensor = qt) -> None:
                    nonlocal m_c, z_c, o_c
                    sc = torch.einsum("bhgd,bhcd->bhgc", q_cur, k_c)
                    ok = m_ok.unsqueeze(2).expand(bsz, H_KV, G_REP, int(k_c.size(2))) & torch.isfinite(sc)
                    sc_n = torch.where(ok, sc, torch.full_like(sc, float("-inf")))
                    ha = ok.any(dim=-1, keepdim=True)
                    mb = sc_n.amax(dim=-1, keepdim=True)
                    has_cur = z_c > 0.0
                    mn = torch.where(has_cur & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                    mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                    ac = torch.where(has_cur, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                    wt = torch.where(ok, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                    z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                    o_c = ac * o_c + torch.einsum("bhgc,bhcd->bhgd", wt, v_c)
                    m_c = mn_s

                if W_EFF > 0:
                    w_ar = torch.arange(W_EFF, device=dev, dtype=torch.int64).view(1, W_EFF)
                    lp = (t - W_EFF + 1) + w_ar
                    lv = (lp >= seg_t) & (lp <= t)
                    ls = lp.clamp(min=0, max=t_len - 1).expand(bsz, W_EFF)
                    kl = k_ptr.gather(2, ls.view(bsz, 1, W_EFF, 1).expand(bsz, H_KV, W_EFF, D_K))
                    vl = v_ptr.gather(2, ls.view(bsz, 1, W_EFF, 1).expand(bsz, H_KV, W_EFF, D_K))
                    kfl = k_fin.gather(2, ls.view(bsz, 1, W_EFF).expand(bsz, H_KV, W_EFF))
                    _merge(kl, vl, lv.unsqueeze(1) & kfl)
                if S_EFF > 0:
                    s_ar = torch.arange(S_EFF, device=dev, dtype=torch.int64).view(1, S_EFF)
                    sp = seg_t + s_ar
                    sv = (sp <= t) & ((t - sp) >= W_EFF)
                    ss = sp.clamp(min=0, max=t_len - 1)
                    ks = k_ptr.gather(2, ss.view(bsz, 1, S_EFF, 1).expand(bsz, H_KV, S_EFF, D_K))
                    vs = v_ptr.gather(2, ss.view(bsz, 1, S_EFF, 1).expand(bsz, H_KV, S_EFF, D_K))
                    kfs = k_fin.gather(2, ss.view(bsz, 1, S_EFF).expand(bsz, H_KV, S_EFF))
                    _merge(ks, vs, sv.unsqueeze(1) & kfs)
                if REM_CAP > 0:
                    _merge(arc_k_h, arc_v_h, arc_occ)

                out_ptr[:, :, :, t, :] = torch.where(z_c > 0.0, o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c))

        return _launch


def test_triton_kernel_sources_parse_and_cuda_graph_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both embedded Triton kernel sources are valid ASTs and test every CUDAGraphSlotCache branch."""
    tree_dd = ast.parse(TRITON_DESIGN_D_KERNEL_SRC)
    fn_dd = [n.name for n in tree_dd.body if isinstance(n, ast.FunctionDef)]
    assert "_triton_design_d_recurrence_kernel" in fn_dd

    tree_ab = ast.parse(TRITON_ADAPTIVE_BOUNDED_KERNEL_SRC)
    fn_ab = [n.name for n in tree_ab.body if isinstance(n, ast.FunctionDef)]
    assert "_triton_adaptive_bounded_kernel" in fn_ab

    # CPU / disabled / empty inputs fallbacks
    cache = _CUDAGraphSlotCacheV80(max_entries=1)
    x = torch.randn(2, 4)
    (y1,) = cache.run_or_capture(("k0",), (x,), lambda a: (a * 2.0,), enable_graph=False)
    assert torch.allclose(y1, x * 2.0)
    (y2,) = cache.run_or_capture(("k0",), (x,), lambda a: (a * 3.0,), enable_graph=True)
    assert torch.allclose(y2, x * 3.0)
    assert cache.run_or_capture(("empty",), (), lambda: ()) == ()

    # Mock CUDA graph capture, replay hit, LRU eviction, capturing fallback, and clear()
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cpu")
        dtype = torch.float32

        def __init__(self, t: Tensor) -> None:
            self.t = t

        def detach(self) -> _FakeCudaTensor:
            return _FakeCudaTensor(self.t.detach())

        def clone(self) -> _FakeCudaTensor:
            return _FakeCudaTensor(self.t.clone())

        def copy_(self, other: _FakeCudaTensor) -> None:
            self.t.copy_(other.t)

    events: list[str] = []

    class _FakeStream:
        def __init__(self, device: Any = None, cuda_stream: int = 101) -> None:
            del device
            self.cuda_stream = cuda_stream

        def wait_stream(self, other: Any) -> None:
            del other
            events.append("wait_stream")

    cur_sid = {"val": 101}

    class _FakeGraph:
        def __init__(self) -> None:
            self.fn_call: Any = None

        def replay(self) -> None:
            events.append("replay")
            if self.fn_call is not None:
                self.fn_call()

    capturing_flag = {"val": False}

    @contextlib.contextmanager
    def _fake_stream_ctx(_s: Any) -> Any:
        events.append("stream_ctx")
        yield

    @contextlib.contextmanager
    def _fake_graph_ctx(g: _FakeGraph) -> Any:
        events.append("graph_ctx")
        yield g

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(device, cur_sid["val"]))
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing_flag["val"])

    calls = {"n": 0}

    def _op(a: _FakeCudaTensor) -> tuple[_FakeCudaTensor]:
        calls["n"] += 1
        return (_FakeCudaTensor(a.t + 1.0),)

    fx1 = _FakeCudaTensor(torch.tensor([1.0, 2.0]))
    (fo1,) = cache.run_or_capture(("g1",), (fx1,), _op)  # type: ignore[arg-type]
    assert torch.allclose(fo1.t, torch.tensor([2.0, 3.0]))
    assert calls["n"] == 3  # 2 warmup + 1 capture
    # Cache hit -> replay without calling _op again
    fx2 = _FakeCudaTensor(torch.tensor([10.0, 20.0]))
    (fo2,) = cache.run_or_capture(("g1",), (fx2,), _op)  # type: ignore[arg-type]
    assert calls["n"] == 3 and events.count("replay") == 2
    # LRU eviction with max_entries=1 on second key + B02 stream-id isolation
    (fo3,) = cache.run_or_capture(("g2",), (fx2,), _op)  # type: ignore[arg-type]
    assert (("g2",), 101) in cache._slots and (("g1",), 101) not in cache._slots
    assert torch.allclose(fo3.t, torch.tensor([11.0, 21.0]))
    cur_sid["val"] = 202
    (fo3_s2,) = cache.run_or_capture(("g2",), (fx1,), _op)  # type: ignore[arg-type]
    assert (("g2",), 202) in cache._slots and (("g2",), 101) not in cache._slots
    assert torch.allclose(fo3_s2.t, torch.tensor([2.0, 3.0]))
    # Already capturing -> fallback to direct execution
    capturing_flag["val"] = True
    (fo4,) = cache.run_or_capture(("g2",), (fx1,), _op)  # type: ignore[arg-type]
    assert torch.allclose(fo4.t, torch.tensor([2.0, 3.0]))
    capturing_flag["val"] = False
    clear_cuda_graph_cache_v80()
    cache.clear()
    assert len(cache._slots) == 0


def test_triton_loader_and_availability_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _load_triton_source_module_v80 cache/ImportError/spec=None/FakeTensor and can_use_triton_*."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    q_cpu = torch.randn(1, 4, 2, 8)
    assert not can_use_triton_design_d_v80(q_cpu)
    assert not can_use_triton_adaptive_bounded_v80(q_cpu, 64)
    assert not can_use_triton_adaptive_bounded_v80(q_cpu, 4096)

    with FakeTensorMode():
        assert _load_triton_source_module_v80("test_fake", "x = 1\n") is None
        assert not can_use_triton_design_d_v80(torch.empty((1, 4, 2, 8)))

    # Missing triton -> None & RuntimeError on direct call
    monkeypatch.setitem(sys.modules, "triton", None)
    triton_dd_mod._TRITON_MOD_CACHE.clear()
    assert _load_triton_source_module_v80("test_notriton", "x = 1\n") is None
    with pytest.raises(RuntimeError, match="unavailable"):
        triton_design_d_recurrence_v80(
            torch.zeros(1, 1, 1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            torch.ones(1, 1, 2, dtype=torch.bool),
            torch.zeros(1, 2, dtype=torch.int64),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            torch.zeros(1, 1, 2),
            torch.zeros(1, 1, 2),
            window_size=1,
            sink_tokens=0,
            write_rank=1,
            use_cumulant=False,
            inv_sqrt_d=0.5,
            key_norm_eps=1e-6,
        )
    with pytest.raises(RuntimeError, match="unavailable"):
        triton_adaptive_bounded_v80(
            torch.zeros(1, 1, 1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            torch.ones(1, 1, 2, dtype=torch.bool),
            torch.zeros(1, 1, 2),
            torch.zeros(1, 2, dtype=torch.int64),
            torch.zeros(1, 2, dtype=torch.bool),
            w_eff=1,
            s_eff=0,
            rem_cap=1,
            inv_sqrt_d=0.5,
        )

    # Inject mock triton + exercise write, load, cache hit, spec=None, and can_use_triton_* True
    fake_triton = types.ModuleType("triton")
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    triton_dd_mod._TRITON_MOD_CACHE.clear()
    m1 = _load_triton_source_module_v80("test_mock_mod", "VAL_V80 = 42\n")
    assert m1 is not None and m1.VAL_V80 == 42
    m2 = _load_triton_source_module_v80("test_mock_mod", "VAL_V80 = 42\n")
    assert m2 is m1

    orig_spec = importlib.util.spec_from_file_location
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *_a, **_k: None)
    assert _load_triton_source_module_v80("test_nospec", "VAL_V80 = 99\n") is None
    monkeypatch.setattr(importlib.util, "spec_from_file_location", orig_spec)

    # Cover can_use_triton_* returning True for fake CUDA FP32 tensor
    fake_cuda_q = SimpleNamespace(is_cuda=True, dtype=torch.float32)
    monkeypatch.setattr(triton_dd_mod, "_load_triton_source_module_v80", lambda _t, _s: SimpleNamespace())
    monkeypatch.setattr(triton_archive_mod, "_load_triton_source_module_v80", lambda _t, _s: SimpleNamespace())
    assert can_use_triton_design_d_v80(fake_cuda_q) is True  # type: ignore[arg-type]
    assert can_use_triton_adaptive_bounded_v80(fake_cuda_q, 64) is True  # type: ignore[arg-type]
    triton_dd_mod._TRITON_MOD_CACHE.clear()


def test_triton_design_d_and_calibration_and_archive_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0-diff parity between Triton dispatch paths and eager PyTorch across Design-D, Cal, and Archive."""
    torch.manual_seed(101)
    bsz, t_len, h_q, h_kv, d_k = 2, 18, 4, 2, 8
    q = torch.randn(bsz, t_len, h_q, d_k, dtype=torch.float32)
    k = torch.randn(bsz, t_len, h_kv, d_k, dtype=torch.float32)
    v = torch.randn(bsz, t_len, h_kv, d_k, dtype=torch.float32)
    doc_ids = torch.tensor([[0] * 9 + [1] * 9, [0] * 18], dtype=torch.int64)

    mock_dd_mod = SimpleNamespace(_triton_design_d_recurrence_kernel=_MockDesignDKernelLauncher())
    mock_ab_mod = SimpleNamespace(_triton_adaptive_bounded_kernel=_MockArchiveKernelLauncher())

    # 1. Design-D full operator parity (P in {1,2,3}, use_cumulant True/False, with & without init_state, D=32)
    for p_rank in (1, 2, 3):
        for use_cum in (False, True):
            params = DesignDRankPParamsV80(
                window_size=4,
                sink_tokens=2,
                write_rank=p_rank,
                decay_lambda=torch.tensor([0.05, 0.12]),
                beta0=torch.tensor([0.2, 0.35]),
                gamma_extra=torch.tensor([[0.15, 0.1], [0.25, 0.08]]),
                target_scale_extra=torch.tensor([[0.5, 0.25], [0.4, 0.3]]),
                s_y=torch.full((h_kv, h_q // h_kv), 0.7),
                s_z=torch.full((h_kv, h_q // h_kv), 0.5),
                b_z=torch.full((h_kv, h_q // h_kv), -0.2),
                s_z2=torch.full((h_kv, h_q // h_kv), 0.3) if use_cum else None,
                include_trace_cumulant=use_cum,
            )
            out_ref, st_ref = design_d_rank_p_attention_v80(q, k, v, params, doc_ids=doc_ids, query_tile=8)

            monkeypatch.setattr(design_d_mod, "can_use_triton_design_d_v80", lambda _q: True)
            monkeypatch.setattr(triton_dd_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_dd_mod)
            out_tri, st_tri = design_d_rank_p_attention_v80(q, k, v, params, doc_ids=doc_ids, query_tile=8)
            assert float((out_ref - out_tri).abs().amax().item()) < 1e-5
            for a, b in zip(st_ref, st_tri, strict=True):
                assert float((a - b).abs().amax().item()) < 1e-5

            # Test exact W=0, S=0 init_state continuation on P=3, cumulant=True (`B03`)
            if p_rank == 3 and use_cum:
                p_w0 = DesignDRankPParamsV80(
                    window_size=0, sink_tokens=0, write_rank=3,
                    decay_lambda=params.decay_lambda, beta0=params.beta0,
                    gamma_extra=params.gamma_extra, target_scale_extra=params.target_scale_extra,
                    s_y=params.s_y, s_z=params.s_z, b_z=params.b_z, s_z2=params.s_z2,
                    include_trace_cumulant=True,
                )
                out_ref2, _ = design_d_rank_p_attention_v80(
                    q[:, :6], k[:, :6], v[:, :6], p_w0,
                    init_state_b=st_ref[0], init_state_u=st_ref[1],
                    init_state_j=st_ref[2], init_state_tau=st_ref[3],
                )
                monkeypatch.setattr(design_d_mod, "can_use_triton_design_d_v80", lambda _q: True)
                monkeypatch.setattr(triton_dd_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_dd_mod)
                out_tri2, _ = design_d_rank_p_attention_v80(
                    q[:, :6], k[:, :6], v[:, :6], p_w0,
                    init_state_b=st_tri[0], init_state_u=st_tri[1],
                    init_state_j=st_tri[2], init_state_tau=st_tri[3],
                )
                assert float((out_ref2 - out_tri2).abs().amax().item()) < 1e-5
            monkeypatch.undo()

    # Also exercise D=32 (block_m=32) direct triton_design_d_recurrence_v80 call
    q32 = torch.randn(1, 1, 1, 6, 32)
    k32 = torch.randn(1, 1, 6, 32)
    v32 = torch.randn(1, 1, 6, 32)
    gv32, *_ = triton_design_d_recurrence_v80(
        q32, k32, v32, torch.ones(1, 1, 6, dtype=torch.bool),
        torch.zeros(1, 6, dtype=torch.int64), torch.zeros(1, 6, dtype=torch.bool),
        torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
        window_size=2, sink_tokens=1, write_rank=2, use_cumulant=False,
        inv_sqrt_d=1.0 / math.sqrt(32.0), key_norm_eps=1e-6, save_state=False, triton_mod=mock_dd_mod,
    )
    assert gv32.shape == (1, 1, 1, 1, 6, 32)

    # 2. Calibration batched C-chunk Triton fast-path parity (> 16 candidates = 2 chunks!)
    for use_cum in (False, True):
        p_ref, s_ref = calibrate_design_d_rank_p_group_v80(
            q[:, :12], k[:, :12], v[:, :12],
            window_size=4, sink_tokens=2, write_rank=3,
            decay_grid=(0.0, 0.05, 0.2),
            beta0_grid=(0.0, 0.15, 0.4),
            gamma_extra_grid=(0.0, 0.2),  # 3*3*2 = 18 > 16 -> 2 chunks!
            include_trace_cumulant=use_cum,
        )
        monkeypatch.setattr(design_d_cal_mod, "can_use_triton_design_d_v80", lambda _q: True)
        monkeypatch.setattr(triton_dd_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_dd_mod)
        p_tri, s_tri = calibrate_design_d_rank_p_group_v80(
            q[:, :12], k[:, :12], v[:, :12],
            window_size=4, sink_tokens=2, write_rank=3,
            decay_grid=(0.0, 0.05, 0.2),
            beta0_grid=(0.0, 0.15, 0.4),
            gamma_extra_grid=(0.0, 0.2),
            include_trace_cumulant=use_cum,
        )
        monkeypatch.undo()
        assert float((p_ref.decay_lambda - p_tri.decay_lambda).abs().amax().item()) == 0.0
        assert float((p_ref.s_y - p_tri.s_y).abs().amax().item()) < 1e-4
        assert float((s_ref - s_tri).abs().amax().item()) < 1e-5

    # 3. Triton streaming adaptive_bounded archive parity (T > archive_capacity)
    out_ab_ref = adaptive_bounded_archive_attention_v80(
        q, k, v, archive_capacity=8, window_size=4, sink_tokens=2, doc_ids=doc_ids
    )
    monkeypatch.setattr(archive_split_mod, "can_use_triton_adaptive_bounded_v80", lambda _q, _rc: True)
    monkeypatch.setattr(triton_archive_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_ab_mod)
    out_ab_tri = adaptive_bounded_archive_attention_v80(
        q, k, v, archive_capacity=8, window_size=4, sink_tokens=2, doc_ids=doc_ids
    )
    monkeypatch.undo()
    assert float((out_ab_ref - out_ab_tri).abs().amax().item()) < 1e-5

    # Direct triton_adaptive_bounded_v80 call
    seg_s = compute_doc_starts_device_v80(bsz, t_len, q.device, doc_ids)
    is_nd = torch.zeros((bsz, t_len), dtype=torch.bool)
    is_nd[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    out_ab_dir = triton_adaptive_bounded_v80(
        q.transpose(1, 2).view(bsz, h_kv, h_q // h_kv, t_len, d_k),
        k.transpose(1, 2),
        v.transpose(1, 2),
        torch.ones((bsz, h_kv, t_len), dtype=torch.bool),
        (k.transpose(1, 2) ** 2).sum(dim=-1),
        seg_s,
        is_nd,
        w_eff=4,
        s_eff=2,
        rem_cap=2,
        inv_sqrt_d=1.0 / math.sqrt(float(d_k)),
        triton_mod=mock_ab_mod,
    )
    assert out_ab_dir.shape == (bsz, h_kv, h_q // h_kv, t_len, d_k)


def test_blocked_cholesky_large_batched_archive_fastpath_and_homogeneous_batching() -> None:
    """Test blocked Cholesky (n=70 > 32, batched & non-SPD), T<=cap archive parity, homogeneous batching, & FakeCUDA."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(202)
    # 1. Blocked Cholesky n=70 (> block_size=32) unbatched + batched [4, 70, 70]
    n_dim = 70
    m_raw = torch.randn(4, n_dim, n_dim, dtype=torch.float64)
    a_spd = torch.matmul(m_raw, m_raw.transpose(-1, -2)) + 2.0 * torch.eye(n_dim, dtype=torch.float64)
    b_rhs = torch.randn(4, n_dim, 6, dtype=torch.float64)
    x_bat, ok_bat = _pure_spd_cholesky_solve_device_f64(a_spd, b_rhs)
    assert bool(ok_bat.all().item())
    res_bat = float((torch.matmul(a_spd, x_bat) - b_rhs).abs().amax().item())
    assert res_bat < 1e-11
    x_one, ok_one = _pure_spd_cholesky_solve_device_f64(a_spd[0], b_rhs[0])
    assert bool(ok_one.item()) and float((x_one - x_bat[0]).abs().amax().item()) < 1e-12

    # Non-SPD failure at n=70 (branchless ok=False without host sync!)
    a_bad = a_spd[0].clone()
    a_bad[40, 40] = -10.0
    _, ok_bad = _pure_spd_cholesky_solve_device_f64(a_bad, b_rhs[0])
    assert not bool(ok_bad.item())

    # 2. Exact T <= archive_capacity fast-path vs streaming T > archive_capacity parity
    q = torch.randn(2, 12, 4, 8, dtype=torch.float64)
    k = torch.randn(2, 12, 2, 8, dtype=torch.float64)
    v = torch.randn(2, 12, 2, 8, dtype=torch.float64)
    doc_ids = torch.tensor([[0] * 6 + [1] * 6, [0] * 12], dtype=torch.int64)
    kv_mask = torch.ones((2, 12), dtype=torch.bool)
    kv_mask[0, 3] = False
    out_fast = adaptive_bounded_archive_attention_v80(
        q, k, v, archive_capacity=12, window_size=4, sink_tokens=2, doc_ids=doc_ids, key_valid_mask=kv_mask
    )
    # T=12 with cap=12 -> every key fits! Compare with exact dense attention via intra-layer exact spec
    sp_ex = GroupRoutingSpecV80(op_mode="exact", window_size=4, sink_tokens=2, page_size=16, rotary_dim=8)
    out_ex = intra_layer_group_split_attention_v80(q, k, v, [sp_ex, sp_ex], doc_ids=doc_ids, key_valid_mask=kv_mask)
    assert float((out_fast - out_ex).abs().amax().item()) < 1e-12

    # 3. Homogeneous design_d group batching parity vs single-group calls
    p0 = DesignDRankPParamsV80(
        window_size=4, sink_tokens=2, write_rank=2,
        decay_lambda=torch.tensor([0.05]), beta0=torch.tensor([0.1]),
        gamma_extra=torch.tensor([[0.2, 0.0]]), target_scale_extra=torch.tensor([[0.5, 0.0]]),
        s_y=torch.tensor([[0.8, 0.6]]), s_z=torch.tensor([[0.4, 0.3]]), b_z=torch.tensor([[-0.1, 0.0]]),
        s_z2=torch.tensor([[0.2, 0.1]]), include_trace_cumulant=True,
    )
    p1 = DesignDRankPParamsV80(
        window_size=4, sink_tokens=2, write_rank=2,
        decay_lambda=torch.tensor([0.15]), beta0=torch.tensor([0.25]),
        gamma_extra=torch.tensor([[0.1, 0.0]]), target_scale_extra=torch.tensor([[0.3, 0.0]]),
        s_y=torch.tensor([[0.5, 0.9]]), s_z=torch.tensor([[0.2, 0.6]]), b_z=torch.tensor([[0.1, -0.2]]),
        s_z2=torch.tensor([[0.0, 0.4]]), include_trace_cumulant=True,
    )
    sp_dd = GroupRoutingSpecV80(
        op_mode="design_d", window_size=4, sink_tokens=2, page_size=16, rotary_dim=8, write_rank=2
    )
    out_hom = intra_layer_group_split_attention_v80(
        q, k, v, [sp_dd, sp_dd], design_d_params_per_group=[p0, p1], doc_ids=doc_ids
    )
    o0, _ = design_d_rank_p_attention_v80(q[:, :, :2], k[:, :, :1], v[:, :, :1], p0, doc_ids=doc_ids)
    o1, _ = design_d_rank_p_attention_v80(q[:, :, 2:], k[:, :, 1:], v[:, :, 1:], p1, doc_ids=doc_ids)
    assert float((out_hom - torch.cat((o0, o1), dim=2)).abs().amax().item()) < 1e-12
    # Also test default-params homogeneous batching & mismatched write_rank fail-closed!
    out_def = intra_layer_group_split_attention_v80(q, k, v, [sp_dd, sp_dd], doc_ids=doc_ids)
    assert out_def.shape == q.shape
    sp_bad = GroupRoutingSpecV80(
        op_mode="design_d", window_size=4, sink_tokens=2, page_size=16, rotary_dim=8, write_rank=1
    )
    with pytest.raises(ValueError, match="Design-D params"):
        intra_layer_group_split_attention_v80(q, k, v, [sp_bad, sp_bad], design_d_params_per_group=[p0, p1])

    # 4. 4-dtype FakeCUDA purity on blocked Cholesky (n=40 > 32) and homogeneous Design-D batching
    with FakeTensorMode():
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            qf = torch.empty((1, 8, 4, 8), device="cuda", dtype=dt)
            kf = torch.empty((1, 8, 2, 8), device="cuda", dtype=dt)
            vf = torch.empty((1, 8, 2, 8), device="cuda", dtype=dt)
            pf0 = DesignDRankPParamsV80(
                window_size=4, sink_tokens=2, write_rank=2,
                decay_lambda=torch.empty((1,), device="cuda", dtype=torch.float32),
                beta0=torch.empty((1,), device="cuda", dtype=torch.float32),
                gamma_extra=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                target_scale_extra=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                s_y=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                s_z=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                b_z=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                s_z2=torch.empty((1, 2), device="cuda", dtype=torch.float32),
                include_trace_cumulant=True,
            )
            of = intra_layer_group_split_attention_v80(
                qf, kf, vf, [sp_dd, sp_dd], design_d_params_per_group=[pf0, pf0]
            )
            assert of.dtype == dt and of.device.type == "cuda"
        af = torch.empty((2, 40, 40), device="cuda", dtype=torch.float64)
        bf = torch.empty((2, 40, 4), device="cuda", dtype=torch.float64)
        xf, okf = _pure_spd_cholesky_solve_device_f64(af, bf)
        assert xf.shape == (2, 40, 4) and xf.device.type == "cuda" and okf.device.type == "cuda"


def test_streaming_seq_ridge_and_suffix_cal_bank_with_rotary_and_norms() -> None:
    """Verify O(L) streaming seq_ridge & prefix-cached suffix cal_bank on a model with rotary_emb + layernorms."""
    torch.manual_seed(303)

    class _RotaryEmb(nn.Module):
        def __init__(self, hd: int) -> None:
            super().__init__()
            self.hd = hd

        def forward(self, x: Tensor, pos_ids: Tensor) -> tuple[Tensor, Tensor]:
            ang = pos_ids.to(dtype=x.dtype).unsqueeze(-1) * 0.05
            cos = torch.cos(ang).expand(x.size(0), x.size(1), self.hd)
            sin = torch.sin(ang).expand(x.size(0), x.size(1), self.hd)
            return cos, sin

    class _NormLayer(nn.Module):
        def __init__(self, d_m: int, n_q: int, n_kv: int, ffn: int, *, with_down: bool = True) -> None:
            super().__init__()
            hd = d_m // n_q
            self.attention_type = "full_attention"
            self.input_layernorm = nn.LayerNorm(d_m)
            self.post_attention_layernorm = nn.LayerNorm(d_m)
            self.self_attn = nn.Module()
            self.self_attn.head_dim = hd
            self.self_attn.num_heads = n_q
            self.self_attn.scaling = 1.0 / math.sqrt(float(hd))
            self.self_attn.q_proj = nn.Linear(d_m, n_q * hd, bias=False)
            self.self_attn.k_proj = nn.Linear(d_m, n_kv * hd, bias=False)
            self.self_attn.v_proj = nn.Linear(d_m, n_kv * hd, bias=False)
            self.self_attn.o_proj = nn.Linear(n_q * hd, d_m, bias=False)

            def _attn_fwd(
                hidden_states: Tensor,
                position_embeddings: tuple[Tensor, Tensor] | None = None,
                attention_mask: Any = None,
                use_cache: bool = False,
            ) -> tuple[Tensor, None]:
                del position_embeddings, attention_mask, use_cache
                b, t, _ = hidden_states.shape
                q = self.self_attn.q_proj(hidden_states).view(b, t, n_q, hd).transpose(1, 2)
                k = (
                    self.self_attn.k_proj(hidden_states)
                    .view(b, t, n_kv, hd)
                    .transpose(1, 2)
                    .repeat_interleave(n_q // n_kv, dim=1)
                )
                v = (
                    self.self_attn.v_proj(hidden_states)
                    .view(b, t, n_kv, hd)
                    .transpose(1, 2)
                    .repeat_interleave(n_q // n_kv, dim=1)
                )
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                return self.self_attn.o_proj(o.transpose(1, 2).reshape(b, t, n_q * hd)), None

            self.self_attn.forward = _attn_fwd  # type: ignore[method-assign]
            if with_down:
                self.mlp = nn.Module()
                self.mlp.up = nn.Linear(d_m, ffn, bias=False)
                self.mlp.down_proj = nn.Linear(ffn, d_m, bias=False)
                self.mlp.forward = lambda x: self.mlp.down_proj(torch.relu(self.mlp.up(x)))  # type: ignore[method-assign]
            else:
                self.mlp = nn.Linear(d_m, d_m, bias=False)

        def forward(
            self, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor], attention_mask: Any = None
        ) -> Tensor:
            a_out, _ = self.self_attn(
                hidden_states=self.input_layernorm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            )
            h_mid = hidden_states + a_out
            return h_mid + self.mlp(self.post_attention_layernorm(h_mid))

    class _NormModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                layer_types=["full_attention", "full_attention"], num_attention_heads=4, num_key_value_heads=2
            )
            self.model = nn.Module()
            self.model.config = self.config
            self.model.embed_tokens = nn.Embedding(64, 16)
            self.model.rotary_emb = _RotaryEmb(4)
            self.model.layers = nn.ModuleList(
                [_NormLayer(16, 4, 2, 24, with_down=True), _NormLayer(16, 4, 2, 24, with_down=False)]
            )
            self.model.norm = nn.LayerNorm(16)
            self.lm_head = nn.Linear(16, 64, bias=False)

            def _fwd(input_ids: Tensor, attention_mask: Any = None, use_cache: bool = False) -> SimpleNamespace:
                del use_cache
                h = self.model.embed_tokens(input_ids)
                pos = torch.arange(input_ids.size(1), device=h.device).unsqueeze(0).expand_as(input_ids)
                pe = self.model.rotary_emb(h, pos)
                am = attention_mask.get("full_attention") if isinstance(attention_mask, dict) else attention_mask
                for lyr in self.model.layers:
                    h = lyr(h, position_embeddings=pe, attention_mask=am)
                return SimpleNamespace(last_hidden_state=self.model.norm(h))

            self.model.forward = _fwd  # type: ignore[method-assign]

        def get_output_embeddings(self) -> nn.Linear:
            return self.lm_head

    m = _NormModel().eval()
    ids_tr = torch.randint(0, 64, (2, 16))
    ids_va = torch.randint(0, 64, (2, 16))

    # Verify O(L) streaming stages match full backbone forward identically!
    h_cur, pe = _embed_and_pos_emb_v80(m.model, m.model.layers, ids_va)
    for lyr in m.model.layers:
        _, _, h_mid = _run_layer_attn_stage_v80(lyr, h_cur, pe)
        _, _, h_cur = _run_layer_mlp_stage_v80(lyr, h_mid)
    h_stream = m.model.norm(h_cur)
    h_full = m.model(input_ids=ids_va).last_hidden_state
    assert float((h_stream - h_full).abs().amax().item()) < 1e-6

    # Verify O(L) seq_ridge + prefix-cached cal_bank on model with rotary_emb + norms + mixed down_proj
    t_tr, _ = capture_teacher_layer_targets_v80(m, ids_tr, query_tile=4)
    t_va, h_t_va = capture_teacher_layer_targets_v80(m, ids_va, query_tile=4)
    sp_ex = GroupRoutingSpecV80(op_mode="exact", window_size=4, sink_tokens=2, page_size=16, rotary_dim=4)
    patch_hf_model_dense_to_hybrid_v80(m, [[sp_ex, sp_ex], [sp_ex, sp_ex]], query_tile=4)
    try:
        res_r = run_sequential_two_stage_protected_ridge_v80(
            m, ids_tr, ids_va,
            teacher_train_targets=t_tr, teacher_val_targets=t_va, h_teacher_val=h_t_va,
            vocab_chunk_size=32,
        )
        assert res_r["executed"] is True and res_r["n_layers_processed"] == 2
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(m)

    cfg = DenseToHybridRecipeConfigV80(
        deployment_regime="adaptive_bounded", query_tile=4, key_tile=4, vocab_chunk_size=32
    )
    bank = calibrate_iter2_design_d_bank_v80(
        m, ids_tr, ids_va, cfg,
        candidate_windows=(4, 8), write_rank=2,
        decay_grid=(0.0,), beta0_grid=(0.0,), gamma_extra_grid=(0.0,),
        pair_sites=((0, 0), (1, 1)),
    )
    assert tuple(bank["window_kl_table"].shape) == (2, 2, 2)


class _MockCholeskyTritonMod:
    """Exact pure-PyTorch reference mock for `TRITON_CHOLESKY_KERNEL_SRC` launchers."""

    class _PanelLauncher:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            del grid

            def _launch(
                a_ptr: Tensor, l_ptr: Tensor, ok_ptr: Tensor, n: int, j0: int,
                *, B_LEN: int, BLOCK_B: int, MIN_DIAG: float, num_warps: int,
            ) -> None:
                del n, BLOCK_B, num_warps
                j1 = j0 + B_LEN
                l_jj, ok_j = _small_cholesky_factor_f64(a_ptr[:, j0:j1, j0:j1], MIN_DIAG)
                l_ptr[:, j0:j1, j0:j1] = l_jj
                ok_ptr.copy_(((ok_ptr != 0) & ok_j).to(dtype=torch.int8))

            return _launch

    class _LowerLauncher:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            del grid

            def _launch(
                l_ptr: Tensor, rhs_ptr: Tensor, y_ptr: Tensor, n: int, m: int, j0: int,
                *, B_LEN: int, BLOCK_B: int, BLOCK_M: int, num_warps: int,
            ) -> None:
                del n, m, BLOCK_B, BLOCK_M, num_warps
                j1 = j0 + B_LEN
                y_ptr.copy_(_small_lower_solve_f64(l_ptr[:, j0:j1, j0:j1], rhs_ptr))

            return _launch

    class _UpperTLauncher:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            del grid

            def _launch(
                l_ptr: Tensor, rhs_ptr: Tensor, x_ptr: Tensor, n: int, m: int, j0: int,
                *, B_LEN: int, BLOCK_B: int, BLOCK_M: int, num_warps: int,
            ) -> None:
                del n, m, BLOCK_B, BLOCK_M, num_warps
                j1 = j0 + B_LEN
                x_ptr.copy_(_small_upper_t_solve_f64(l_ptr[:, j0:j1, j0:j1], rhs_ptr))

            return _launch

    _triton_chol_panel_f64_kernel = _PanelLauncher()
    _triton_trsm_lower_f64_kernel = _LowerLauncher()
    _triton_trsm_upper_t_f64_kernel = _UpperTLauncher()


def test_round2_astra_blockers_b02_to_b12_and_triton_cholesky(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit witness tests for EVERY Round 1 Astra finding (`B02`–`B12`) + Triton Cholesky coverage."""
    torch.manual_seed(404)

    # B12: Triton Cholesky kernel AST, availability guard, error branches, & exact [4, 70, 70] parity
    tree_ch = ast.parse(TRITON_CHOLESKY_KERNEL_SRC)
    fn_ch = {n.name for n in tree_ch.body if isinstance(n, ast.FunctionDef)}
    assert {
        "_triton_chol_panel_f64_kernel",
        "_triton_trsm_lower_f64_kernel",
        "_triton_trsm_upper_t_f64_kernel",
    } <= fn_ch
    assert not can_use_triton_cholesky_v80(torch.eye(64, dtype=torch.float64), 64)
    fake_cuda_f64 = SimpleNamespace(is_cuda=True, dtype=torch.float64)
    monkeypatch.setattr(triton_chol_mod, "_load_triton_source_module_v80", lambda _t, _s: _MockCholeskyTritonMod())
    assert can_use_triton_cholesky_v80(fake_cuda_f64, 64) is True  # type: ignore[arg-type]
    assert can_use_triton_cholesky_v80(fake_cuda_f64, 16) is False  # type: ignore[arg-type]
    monkeypatch.undo()

    monkeypatch.setattr(triton_chol_mod, "_load_triton_source_module_v80", lambda _t, _s: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        triton_blocked_spd_cholesky_solve_f64_v80(
            torch.eye(32, dtype=torch.float64).unsqueeze(0), torch.ones((1, 32, 2), dtype=torch.float64)
        )
    monkeypatch.undo()
    mock_ch = _MockCholeskyTritonMod()
    with pytest.raises(ValueError, match="3D"):
        triton_blocked_spd_cholesky_solve_f64_v80(
            torch.eye(32, dtype=torch.float64), torch.ones((32, 2), dtype=torch.float64), triton_mod=mock_ch
        )
    with pytest.raises(ValueError, match="Incompatible shapes"):
        triton_blocked_spd_cholesky_solve_f64_v80(
            torch.eye(32, dtype=torch.float64).unsqueeze(0),
            torch.ones((1, 16, 2), dtype=torch.float64),
            triton_mod=mock_ch,
        )

    m_raw = torch.randn(4, 70, 70, dtype=torch.float64)
    a_spd = torch.matmul(m_raw, m_raw.transpose(-1, -2)) + 2.0 * torch.eye(70, dtype=torch.float64)
    b_rhs = torch.randn(4, 70, 5, dtype=torch.float64)
    x_ref, ok_ref = _pure_spd_cholesky_solve_device_f64(a_spd, b_rhs)
    monkeypatch.setattr(solvers_mod, "can_use_triton_cholesky_v80", lambda _a, _n: True)
    monkeypatch.setattr(triton_chol_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_ch)
    x_tri, ok_tri = _pure_spd_cholesky_solve_device_f64(a_spd, b_rhs)
    monkeypatch.undo()
    assert bool(ok_ref.all().item()) and bool(ok_tri.all().item())
    assert float((x_ref - x_tri).abs().amax().item()) < 1e-12

    # B04: Strict shape/device/dtype validation on archive_split, design_d, triton_design_d, triton_archive
    q4 = torch.randn(1, 4, 2, 8)
    k1 = torch.randn(1, 1, 1, 8)
    v1 = torch.randn(1, 1, 1, 8)
    with pytest.raises(ValueError, match="mismatch"):
        adaptive_bounded_archive_attention_v80(q4, k1, v1)
    p_dd = DesignDRankPParamsV80(
        window_size=0, sink_tokens=0, write_rank=1,
        decay_lambda=torch.zeros(1), beta0=torch.zeros(1),
        gamma_extra=torch.zeros(1, 2), target_scale_extra=torch.ones(1, 2),
        s_y=torch.ones(1, 2), s_z=torch.ones(1, 2), b_z=torch.zeros(1, 2),
    )
    with pytest.raises(ValueError, match="mismatch"):
        design_d_rank_p_attention_v80(
            q4,
            torch.randn(1, 4, 1, 8, dtype=torch.float64),
            torch.randn(1, 4, 1, 8, dtype=torch.float64),
            p_dd,
        )
    k4 = torch.randn(1, 4, 1, 8)
    v4 = torch.randn(1, 4, 1, 8)
    with pytest.raises(ValueError, match="init_state_b"):
        design_d_rank_p_attention_v80(q4, k4, v4, p_dd, init_state_b=torch.zeros(1, 1, 2, 2))
    with pytest.raises(ValueError, match="init_state_u"):
        design_d_rank_p_attention_v80(q4, k4, v4, p_dd, init_state_u=torch.zeros(1, 1, 2))
    with pytest.raises(ValueError, match="init_state_j"):
        design_d_rank_p_attention_v80(q4, k4, v4, p_dd, init_state_j=torch.zeros(1, 1, 2))
    with pytest.raises(ValueError, match="init_state_tau"):
        design_d_rank_p_attention_v80(q4, k4, v4, p_dd, init_state_tau=torch.zeros(1, 1, 2))

    mock_dd = SimpleNamespace(_triton_design_d_recurrence_kernel=_MockDesignDKernelLauncher())
    mock_ab = SimpleNamespace(_triton_adaptive_bounded_kernel=_MockArchiveKernelLauncher())
    with pytest.raises(ValueError, match="5D"):
        triton_design_d_recurrence_v80(
            q4, k4, v4, torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.int64),
            torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(1, 1),
            torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
            window_size=0, sink_tokens=0, write_rank=1, use_cumulant=False,
            inv_sqrt_d=0.5, key_norm_eps=1e-6, triton_mod=mock_dd,
        )
    q5 = torch.randn(1, 1, 2, 4, 8)
    k4t = torch.randn(1, 1, 4, 8)
    with pytest.raises(ValueError, match="Shape or device"):
        triton_design_d_recurrence_v80(
            q5, k4t[:, :, :2], k4t, torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.int64),
            torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(1, 1),
            torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
            window_size=0, sink_tokens=0, write_rank=1, use_cumulant=False,
            inv_sqrt_d=0.5, key_norm_eps=1e-6, triton_mod=mock_dd,
        )
    with pytest.raises(ValueError, match="Candidate parameter"):
        triton_design_d_recurrence_v80(
            q5, k4t, k4t, torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.int64),
            torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(2, 1),
            torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
            window_size=0, sink_tokens=0, write_rank=1, use_cumulant=False,
            inv_sqrt_d=0.5, key_norm_eps=1e-6, triton_mod=mock_dd,
        )
    for kw in (
        {"init_state_b": torch.zeros(1, 1, 2, 2)},
        {"init_state_u": torch.zeros(1, 1, 2)},
        {"init_state_j": torch.zeros(1, 1, 2)},
        {"init_state_tau": torch.zeros(1, 1, 2)},
    ):
        with pytest.raises(ValueError, match="init_state_"):
            triton_design_d_recurrence_v80(
                q5, k4t, k4t, torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.int64),
                torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(1, 1),
                torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
                window_size=0, sink_tokens=0, write_rank=1, use_cumulant=False, inv_sqrt_d=0.5, key_norm_eps=1e-6,
                triton_mod=mock_dd, **kw,
            )
    with pytest.raises(ValueError, match="5D"):
        triton_adaptive_bounded_v80(
            q4, k4, v4, torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, 4),
            torch.zeros(1, 4, dtype=torch.int64), torch.zeros(1, 4, dtype=torch.bool),
            w_eff=2, s_eff=0, rem_cap=1, inv_sqrt_d=0.5, triton_mod=mock_ab,
        )
    with pytest.raises(ValueError, match="Shape or device"):
        triton_adaptive_bounded_v80(
            q5, k4t[:, :, :2], k4t, torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, 4),
            torch.zeros(1, 4, dtype=torch.int64), torch.zeros(1, 4, dtype=torch.bool),
            w_eff=2, s_eff=0, rem_cap=1, inv_sqrt_d=0.5, triton_mod=mock_ab,
        )

    # B06: T = cap = 3 with visible NaN key AND odd D = 7 matches T > cap bit-exact & stays finite!
    q_odd = torch.ones((1, 3, 2, 7), dtype=torch.float64)
    k_odd = torch.ones((1, 3, 1, 7), dtype=torch.float64)
    v_odd = torch.ones((1, 3, 1, 7), dtype=torch.float64)
    k_odd[0, 1, 0, 0] = float("nan")
    out_cap_eq = adaptive_bounded_archive_attention_v80(
        q_odd, k_odd, v_odd, archive_capacity=3, window_size=2, sink_tokens=1
    )
    assert bool(torch.isfinite(out_cap_eq).all().item())
    assert float((out_cap_eq - 1.0).abs().amax().item()) < 1e-12
    out_cap_lt = adaptive_bounded_archive_attention_v80(
        q_odd, k_odd, v_odd, archive_capacity=2, window_size=1, sink_tokens=1
    )
    assert float((out_cap_eq - out_cap_lt).abs().amax().item()) < 1e-12

    # B07: Small-scale (x ~ 1e-9) KKT active-set OLS recovers exact (1, 2, 0), NOT degraded (1, 4, 0)!
    wz_s = torch.ones((1, 1, 1, 32), dtype=torch.float64)
    x1_s = torch.randn((1, 1, 1, 32), dtype=torch.float64) * 1e-9
    x2_s = torch.randn((1, 1, 1, 32), dtype=torch.float64) * 1e-9
    yz_s = 1.0 * x1_s + 2.0 * x2_s
    sz_s, sz2_s, bz_s = _solve_box_constrained_partition_ols_v80(
        wz_s, x1_s, x2_s, yz_s, work_dt=torch.float64, use_cumulant=True
    )
    assert abs(float(sz_s.item()) - 1.0) < 1e-6
    assert abs(float(sz2_s.item()) - 2.0) < 1e-6 and abs(float(bz_s.item())) < 1e-12

    # B08: Extreme-scale protected_b rows (1e200 and 1e-200) preserve exact B dW = 0 without overflow/vanishing!
    x_r = torch.randn(16, 4, dtype=torch.float64)
    w_r = torch.randn(4, 4, dtype=torch.float64)
    e_r = torch.randn(16, 4, dtype=torch.float64)
    d_r = torch.zeros_like(e_r)
    b_ext = torch.tensor([[1e200, 0.0, 0.0, 0.0], [0.0, 1e-200, 0.0, 0.0]], dtype=torch.float64)
    w_new_r, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, eta_grid=(1.0,), mu_grid=(1e-2,), protected_b=b_ext, protected_leak_tol=1e-6
    )
    dw_r = w_new_r - w_r
    assert float(dw_r[0].abs().amax().item()) < 1e-12 and float(dw_r[1].abs().amax().item()) < 1e-12

    # B09: Unwrapped eager self_attn receives explicit strictly causal 4D attention_mask in _run_layer_attn_stage_v80!
    seen_masks: list[Tensor | None] = []

    class _EagerMaskLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)

            def _fwd(
                hidden_states: Tensor, position_embeddings: Any = None, attention_mask: Any = None,
                use_cache: bool = False,
            ) -> tuple[Tensor, None]:
                del position_embeddings, use_cache
                seen_masks.append(attention_mask)
                return self.self_attn.o_proj(hidden_states), None

            self.self_attn.forward = _fwd  # type: ignore[method-assign]

    _run_layer_attn_stage_v80(_EagerMaskLayer(), torch.randn(1, 6, 8), (torch.ones(1, 6, 4), torch.zeros(1, 6, 4)))
    assert len(seen_masks) == 1 and seen_masks[0] is not None and tuple(seen_masks[0].shape) == (1, 1, 6, 6)
    assert float(seen_masks[0][0, 0, 0, 0].item()) == 0.0 and float(seen_masks[0][0, 0, 0, 5].item()) < -1e30

    # B10: Batched Triton calibration with rho_weighted=False also matches eager identically!
    p_norho_ref, s_norho_ref = calibrate_design_d_rank_p_group_v80(
        q4, k4, v4, window_size=2, sink_tokens=1, write_rank=2,
        decay_grid=(0.0, 0.1), beta0_grid=(0.0, 0.2), gamma_extra_grid=(0.0,),
        rho_weighted=False, include_trace_cumulant=False,
    )
    monkeypatch.setattr(design_d_cal_mod, "can_use_triton_design_d_v80", lambda _q: True)
    monkeypatch.setattr(triton_dd_mod, "_load_triton_source_module_v80", lambda _t, _s: mock_dd)
    p_norho_tri, s_norho_tri = calibrate_design_d_rank_p_group_v80(
        q4, k4, v4, window_size=2, sink_tokens=1, write_rank=2,
        decay_grid=(0.0, 0.1), beta0_grid=(0.0, 0.2), gamma_extra_grid=(0.0,),
        rho_weighted=False, include_trace_cumulant=False,
    )
    monkeypatch.undo()
    assert float((p_norho_ref.s_y - p_norho_tri.s_y).abs().amax().item()) < 1e-5
    assert float((s_norho_ref - s_norho_tri).abs().amax().item()) < 1e-5

    # B11: calibrate_iter2_design_d_bank_v80 preserves caller's existing wrappers identically!
    from tests.test_dense_to_hybrid_iter2 import _MockQwen2ForCausalLM

    m_w = _MockQwen2ForCausalLM(vocab_size=64, d_model=16, n_layers=2, n_q=4, n_kv=2, ffn_dim=24).eval()
    sp_ex = GroupRoutingSpecV80(op_mode="exact", window_size=4, sink_tokens=2, page_size=16, rotary_dim=4)
    prior_w = patch_hf_model_dense_to_hybrid_v80(m_w, [[sp_ex, sp_ex], [sp_ex, sp_ex]], query_tile=4)
    ids_w = torch.randint(0, 64, (1, 16))
    cfg_w = DenseToHybridRecipeConfigV80(
        deployment_regime="adaptive_bounded", query_tile=4, key_tile=4, vocab_chunk_size=32
    )
    calibrate_iter2_design_d_bank_v80(
        m_w, ids_w, ids_w, cfg_w, candidate_windows=(4,), write_rank=1,
        decay_grid=(0.0,), beta0_grid=(0.0,), gamma_extra_grid=(0.0,), pair_sites=((0, 0), (1, 1)),
    )
    assert m_w.model.layers[0].self_attn is prior_w[0] and m_w.model.layers[1].self_attn is prior_w[1]
    unpatch_hf_model_dense_to_hybrid_v80(m_w)


def test_round3_astra_witnesses_b12_b04_b11_b03_b07(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit witness tests for all 5 `#1344` Round 2 Astra findings (`B12`, `B04`, `B11`, `B03`, `B07`)."""
    torch.manual_seed(505)

    # 1. B12: Unbatched 2D [32, 32] + RHS [32, 1] on accelerated Triton FP64 Cholesky path (lead == ())
    m32 = torch.randn(32, 32, dtype=torch.float64)
    a32 = m32 @ m32.t() + 2.0 * torch.eye(32, dtype=torch.float64)
    b32 = torch.randn(32, 1, dtype=torch.float64)
    monkeypatch.setattr(solvers_mod, "can_use_triton_cholesky_v80", lambda _a, _n: True)
    monkeypatch.setattr(triton_chol_mod, "_load_triton_source_module_v80", lambda _t, _s: _MockCholeskyTritonMod())
    x32, ok32 = _pure_spd_cholesky_solve_device_f64(a32, b32)
    monkeypatch.undo()
    assert x32.shape == (32, 1) and ok32.shape == () and bool(ok32.item())
    assert float((a32 @ x32 - b32).abs().amax().item()) < 1e-12

    # 2. B04: Reject mixed q/k/v dtypes & unsupported FP64 in triton_design_d and triton_archive
    mock_dd = SimpleNamespace(_triton_design_d_recurrence_kernel=_MockDesignDKernelLauncher())
    mock_ab = SimpleNamespace(_triton_adaptive_bounded_kernel=_MockArchiveKernelLauncher())
    q5_f32 = torch.randn(1, 1, 2, 4, 8, dtype=torch.float32)
    k4_f16 = torch.randn(1, 1, 4, 8, dtype=torch.float16)
    v4_f32 = torch.randn(1, 1, 4, 8, dtype=torch.float32)
    with pytest.raises(ValueError, match="share identical"):
        triton_design_d_recurrence_v80(
            q5_f32, k4_f16, v4_f32, torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.int64),
            torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(1, 1),
            torch.zeros(1, 1, 2), torch.zeros(1, 1, 2),
            window_size=0, sink_tokens=0, write_rank=1, use_cumulant=False,
            inv_sqrt_d=0.5, key_norm_eps=1e-6, triton_mod=mock_dd,
        )
    with pytest.raises(ValueError, match="share identical"):
        triton_adaptive_bounded_v80(
            q5_f32, k4_f16, v4_f32, torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, 4),
            torch.zeros(1, 4, dtype=torch.int64), torch.zeros(1, 4, dtype=torch.bool),
            w_eff=2, s_eff=0, rem_cap=1, inv_sqrt_d=0.5, triton_mod=mock_ab,
        )

    # 3. B11: Pre-existing compact-mask hook preserved after calibrate_iter2_design_d_bank_v80 on wrapped model!
    from tests.test_dense_to_hybrid_iter2 import _MockQwen2ForCausalLM

    m_w = _MockQwen2ForCausalLM(vocab_size=64, d_model=16, n_layers=2, n_q=4, n_kv=2, ffn_dim=24).eval()
    sp_ex = GroupRoutingSpecV80(op_mode="exact", window_size=4, sink_tokens=2, page_size=16, rotary_dim=4)
    prior_w = patch_hf_model_dense_to_hybrid_v80(m_w, [[sp_ex, sp_ex], [sp_ex, sp_ex]], query_tile=4)
    assert getattr(m_w.model, "_chord_d2h_v80_mask_hook", None) is not None
    ids_w = torch.randint(0, 64, (1, 16))
    cfg_w = DenseToHybridRecipeConfigV80(
        deployment_regime="adaptive_bounded", query_tile=4, key_tile=4, vocab_chunk_size=32
    )
    calibrate_iter2_design_d_bank_v80(
        m_w, ids_w, ids_w, cfg_w, candidate_windows=(4,), write_rank=1,
        decay_grid=(0.0,), beta0_grid=(0.0,), gamma_extra_grid=(0.0,), pair_sites=((0, 0), (1, 1)),
    )
    assert m_w.model.layers[0].self_attn is prior_w[0]
    assert getattr(m_w.model, "_chord_d2h_v80_mask_hook", None) is not None
    # Padded 2D attention_mask forward must still succeed without error!
    pad_m = torch.ones((1, 16), dtype=torch.int64)
    pad_m[0, -2:] = 0
    out_pad = m_w.model(input_ids=ids_w, attention_mask=pad_m, use_cache=False)
    assert out_pad.last_hidden_state.shape == (1, 16, 16)
    # Also test had_prior_wrap=True with had_prior_mask_hook=False branch
    m_w.model._chord_d2h_v80_mask_hook.remove()
    delattr(m_w.model, "_chord_d2h_v80_mask_hook")
    calibrate_iter2_design_d_bank_v80(
        m_w, ids_w, ids_w, cfg_w, candidate_windows=(4,), write_rank=1,
        decay_grid=(0.0,), beta0_grid=(0.0,), gamma_extra_grid=(0.0,), pair_sites=((0, 0), (1, 1)),
    )
    assert getattr(m_w.model, "_chord_d2h_v80_mask_hook", None) is None
    unpatch_hf_model_dense_to_hybrid_v80(m_w)

    # 4. B03: Cross-document chunk-boundary continuation [0, 0] -> [1, 1] matches full [0, 0, 1, 1] bit-exact!
    p_w0 = DesignDRankPParamsV80(
        window_size=0, sink_tokens=0, write_rank=1,
        decay_lambda=torch.zeros(1, dtype=torch.float64), beta0=torch.zeros(1, dtype=torch.float64),
        gamma_extra=torch.zeros(1, 2, dtype=torch.float64), target_scale_extra=torch.ones(1, 2, dtype=torch.float64),
        s_y=torch.zeros(1, 1, dtype=torch.float64), s_z=torch.zeros(1, 1, dtype=torch.float64),
        b_z=torch.zeros(1, 1, dtype=torch.float64),
    )
    q_d = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_d = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    v_d = torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]], dtype=torch.float64)
    docs_d = torch.tensor([[0, 0, 1, 1]], dtype=torch.int64)
    out_full_d, _ = design_d_rank_p_attention_v80(q_d, k_d, v_d, p_w0, doc_ids=docs_d)
    o_c1, st_c1 = design_d_rank_p_attention_v80(q_d[:, :2], k_d[:, :2], v_d[:, :2], p_w0, doc_ids=docs_d[:, :2])
    with pytest.raises(ValueError, match="init_doc_id"):
        design_d_rank_p_attention_v80(
            q_d[:, 2:], k_d[:, 2:], v_d[:, 2:], p_w0, doc_ids=docs_d[:, 2:],
            init_state_b=st_c1[0], init_state_u=st_c1[1], init_state_j=st_c1[2],
        )
    with pytest.raises(ValueError, match="init_doc_id shape/device"):
        design_d_rank_p_attention_v80(
            q_d[:, 2:], k_d[:, 2:], v_d[:, 2:], p_w0, doc_ids=docs_d[:, 2:],
            init_state_b=st_c1[0], init_state_u=st_c1[1], init_state_j=st_c1[2],
            init_doc_id=torch.zeros((2,), dtype=torch.int64),
        )
    o_c2, _ = design_d_rank_p_attention_v80(
        q_d[:, 2:], k_d[:, 2:], v_d[:, 2:], p_w0, doc_ids=docs_d[:, 2:],
        init_state_b=st_c1[0], init_state_u=st_c1[1], init_state_j=st_c1[2],
        init_doc_id=docs_d[:, 1],
    )
    assert float((out_full_d - torch.cat((o_c1, o_c2), dim=1)).abs().amax().item()) < 1e-13

    # 5. B07: Exact DHI06 rho^2-weighting without 1e-8 floor on Astra's witness!
    q_w = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_w = torch.tensor([[[[0.0]], [[1.0]], [[20.0]], [[60.0]]]], dtype=torch.float64)
    v_w = torch.tensor([[[[0.0]], [[1.0]], [[0.0]], [[0.0]]]], dtype=torch.float64)
    p_w, _ = calibrate_design_d_rank_p_group_v80(
        q_w, k_w, v_w, window_size=1, sink_tokens=0, write_rank=1,
        decay_grid=(0.0,), beta0_grid=(0.0,), gamma_extra_grid=(0.0,),
        rho_weighted=True, include_trace_cumulant=False,
    )
    assert abs(float(p_w.s_y.item()) - 0.92423431) < 1e-4
