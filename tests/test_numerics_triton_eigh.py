# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for Blocked Householder + Resident Triton Wilkinson QR, Lanczos, and Block-Krylov solvers."""

from __future__ import annotations

import contextlib

import pytest
import torch

from chord_v80.numerics import (
    can_use_cuda_triton,
    clear_eigh_graph_cache,
    jacobi_eigh_f64,
    jacobi_svd_f64,
    lanczos_lam_max_f64,
    replay_or_capture_cuda_graph,
    run_fakecuda_purity_audit_v80,
    top_k_eigh_f64,
    triton_householder_eigh_unit_f64,
)
from chord_v80.numerics.triton_eigh import _householder_tridiag_f64, _run_triton_tridiag_qr_f64


class _MockCudaGraph:
    """Deterministic CPU mock of ``torch.cuda.CUDAGraph`` for verifying capture/replay wiring."""

    def __init__(self) -> None:
        self.replays = 0
        self.fn = None

    def replay(self) -> None:
        self.replays += 1
        if callable(self.fn):
            self.fn()


def test_triton_householder_wilkinson_qr_interpreter_parity() -> None:
    torch.manual_seed(123)
    # 1. General random symmetric (multi-panel block_size=8), deflated 50% zero, identity, zero, repeated evals
    cases = [
        ("random_10", (lambda a: 0.5 * (a + a.T))(torch.randn(10, 10, dtype=torch.float64))),
        ("deflated_12", (lambda a: a @ a.T)(torch.randn(12, 5, dtype=torch.float64))),
        ("identity_8", torch.eye(8, dtype=torch.float64)),
        ("zero_6", torch.zeros(6, 6, dtype=torch.float64)),
        ("repeated_8", torch.diag(torch.tensor([4.0, 4.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64))),
        ("tiny_2", torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)),
        ("tiny_1", torch.tensor([[5.0]], dtype=torch.float64)),
    ]
    for name, mat in cases:
        scale = mat.abs().amax().clamp_min(1.0)
        a_u = mat / scale
        ev, vc, ok = triton_householder_eigh_unit_f64(a_u, block_size=4, use_interpreter=True)
        ref = torch.linalg.eigvalsh(a_u).flip(0)
        assert bool(ok.item()), f"{name}: solver returned ok=False"
        assert (ev - ref).abs().max().item() < 1e-12, f"{name}: eval mismatch"
        res = (a_u @ vc - vc * ev.unsqueeze(0)).norm().item() / max(1e-30, a_u.norm().item())
        orth = (vc.T @ vc - torch.eye(a_u.shape[0], dtype=torch.float64)).norm().item()
        assert res < 1e-12 and orth < 1e-12, f"{name}: res={res} orth={orth}"

    # 2. Overflow detection on tiny tape_cap & tiny max_sweeps_per_eig + n==0 Householder
    d_z, e_z, q_z = _householder_tridiag_f64(torch.empty((0, 0), dtype=torch.float64))
    assert d_z.numel() == 0 and e_z.numel() == 0 and q_z.shape == (0, 0)
    a_ov = (lambda a: 0.5 * (a + a.T))(torch.randn(12, 12, dtype=torch.float64))
    a_ov = a_ov / a_ov.abs().amax()
    d0, e0, q0 = _householder_tridiag_f64(a_ov, block_size=4)
    _, _, ok_cap = _run_triton_tridiag_qr_f64(d0, e0, q0, tape_cap=2, use_interpreter=True)
    assert not bool(ok_cap.item())
    _, _, ok_sw = _run_triton_tridiag_qr_f64(d0, e0, q0, max_sweeps_per_eig=1, use_interpreter=True)
    assert not bool(ok_sw.item())


def test_cuda_graph_capture_and_dispatch_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import chord_v80.numerics.jacobi as jac_mod
    import chord_v80.numerics.triton_eigh as te_mod

    clear_eigh_graph_cache()
    assert can_use_cuda_triton(torch.zeros((4, 4), dtype=torch.float64)) is False

    # Mock torch.cuda.CUDAGraph / graph / synchronize to test capture + replay cleanly on CPU
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _MockCudaGraph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)

    @contextlib.contextmanager
    def _mock_graph_ctx(g: _MockCudaGraph):
        yield

    monkeypatch.setattr(torch.cuda, "graph", _mock_graph_ctx)

    cache: dict[str, dict[str, object]] = {}
    calls = [0]

    def _fn(x: torch.Tensor) -> tuple[torch.Tensor]:
        calls[0] += 1
        return (x * 2.0,)

    x1 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    (y1,) = replay_or_capture_cuda_graph(cache, "k", _fn, (x1,))
    assert torch.allclose(y1, x1 * 2.0) and calls[0] == 2  # warmup + capture
    (y2,) = replay_or_capture_cuda_graph(cache, "k", _fn, (x1,))
    assert torch.allclose(y2, x1 * 2.0) and calls[0] == 2  # cached graph replay!

    # Exercise CUDA branch in triton_householder_eigh_unit_f64 (both use_cuda_graph=False and True)
    # and jacobi_eigh_f64 (n>=32), lanczos_lam_max_f64, top_k_eigh_f64!
    from types import SimpleNamespace

    from triton.runtime.interpreter import InterpretedFunction

    class _StripWarpKernel:
        def __init__(self, raw_fn: object) -> None:
            self._ifn = InterpretedFunction(raw_fn)

        def __getitem__(self, grid: tuple[int, ...]):
            def _run(*args: object, **kwargs: object) -> None:
                kwargs.pop("num_warps", None)
                self._ifn[grid](*args, **kwargs)

            return _run

    # Exercise stream-key & nested-capture guard in replay_or_capture_cuda_graph
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    fake_in = SimpleNamespace(device=SimpleNamespace(type="cuda"))
    (y_cap,) = replay_or_capture_cuda_graph(cache, "cap", lambda _x: (x1 * 3.0,), (fake_in,))  # type: ignore[arg-type]
    assert torch.allclose(y_cap, x1 * 3.0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=77))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    monkeypatch.setattr(
        te_mod, "_triton_tridiag_qr_tape_kernel", _StripWarpKernel(te_mod._triton_tridiag_qr_tape_kernel.fn)
    )
    monkeypatch.setattr(
        te_mod, "_triton_apply_givens_tape_kernel", _StripWarpKernel(te_mod._triton_apply_givens_tape_kernel.fn)
    )
    monkeypatch.setattr(te_mod, "can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(jac_mod, "can_use_cuda_triton", lambda _t: True)

    torch.manual_seed(7)
    a8 = (lambda m: 0.5 * (m + m.T))(torch.randn(8, 8, dtype=torch.float64))
    a8 = a8 / a8.abs().amax()
    ev_ng, vc_ng, ok_ng = triton_householder_eigh_unit_f64(a8, block_size=4, use_cuda_graph=False)
    assert bool(ok_ng.item()) and ev_ng.shape == (8,) and vc_ng.shape == (8, 8)
    ev_g, vc_g, ok_g = triton_householder_eigh_unit_f64(a8, block_size=4, use_cuda_graph=True)
    assert bool(ok_g.item()) and torch.allclose(ev_ng, ev_g, atol=1e-12)

    # Dispatch inside jacobi_eigh_f64 for n=32 (diagonal + rank-2 -> instant in Triton interpreter!)
    u32 = torch.randn(32, 2, dtype=torch.float64)
    a32 = u32 @ u32.T + 0.1 * torch.eye(32, dtype=torch.float64)
    ev32, vc32, ok32, res32, orth32 = jacobi_eigh_f64(a32)
    assert bool(ok32.item()) and float(res32.item()) < 1e-11 and float(orth32.item()) < 1e-11

    # Dispatch inside lanczos_lam_max_f64 & top_k_eigh_f64 with mocked CUDA graph
    lm, _, ok_l, res_l = lanczos_lam_max_f64(a32, n_steps=12, use_cuda_graph=True)
    assert bool(ok_l.item()) and abs(float(lm.item()) - float(ev32[0].item())) < 1e-8 and float(res_l.item()) < 1e-6

    a72 = (lambda m: m @ m.T)(torch.randn(72, 6, dtype=torch.float64))
    ev_tk, vc_tk, ok_tk, res_tk, orth_tk = top_k_eigh_f64(a72, 4, oversample=4, krylov_steps=2, use_cuda_graph=True)
    assert bool(ok_tk.item()) and float(res_tk.item()) < 1e-10 and float(orth_tk.item()) < 1e-10
    assert vc_tk.shape == (72, 4) and ev_tk.shape == (4,)
    clear_eigh_graph_cache()
    jac_mod._LANCZOS_GRAPH_CACHE.clear()
    jac_mod._TOPK_GRAPH_CACHE.clear()


def test_lanczos_top_k_and_svd_all_edge_cases() -> None:
    torch.manual_seed(99)
    # Validation errors & n==0 / k==0 edge cases
    with pytest.raises(ValueError):
        lanczos_lam_max_f64(torch.zeros((2, 3), dtype=torch.float64))
    with pytest.raises(ValueError):
        top_k_eigh_f64(torch.zeros((2, 3), dtype=torch.float64), 1)
    with pytest.raises(ValueError):
        top_k_eigh_f64(torch.zeros((4, 4), dtype=torch.float64), 5)

    lm0, v0, ok0, r0 = lanczos_lam_max_f64(torch.empty((0, 0), dtype=torch.float64))
    assert bool(ok0.item()) and float(lm0.item()) == 0.0 and v0.numel() == 0 and float(r0.item()) == 0.0

    ev0, vc0, okk0, rk0, ok_orth0 = top_k_eigh_f64(torch.eye(4, dtype=torch.float64), 0)
    assert (
        bool(okk0.item())
        and ev0.numel() == 0
        and vc0.shape == (4, 0)
        and float(rk0.item()) == 0.0
        and float(ok_orth0.item()) == 0.0
    )

    # Small n <= 64 delegation path in top_k_eigh_f64
    a10 = (lambda m: m @ m.T)(torch.randn(10, 6, dtype=torch.float64))
    ev10, vc10, ok10, _, _ = top_k_eigh_f64(a10, 4, use_cuda_graph=False)
    ref10 = torch.linalg.eigvalsh(a10).flip(0)[:4]
    assert bool(ok10.item()) and torch.allclose(ev10, ref10, atol=1e-10) and vc10.shape == (10, 4)

    # Large n=80 Block-Krylov path: dense decaying spectrum, rank-deficient, AND all-zero matrix!
    u_q, _ = torch.linalg.qr(torch.randn(80, 80, dtype=torch.float64))
    spec = torch.tensor([10.0 * (0.75**i) for i in range(80)], dtype=torch.float64)
    a80 = (u_q * spec.unsqueeze(0)) @ u_q.T
    ev80, vc80, ok80, res80, orth80 = top_k_eigh_f64(a80, 6, oversample=4, krylov_steps=2, use_cuda_graph=False)
    assert bool(ok80.item()) and float(res80.item()) < 1e-6 and float(orth80.item()) < 1e-10
    assert torch.allclose(ev80, spec[:6], rtol=1e-5, atol=1e-6)

    a80_zero = torch.zeros((80, 80), dtype=torch.float64)
    evz, vcz, okz, resz, orthz = top_k_eigh_f64(a80_zero, 4, oversample=4, krylov_steps=2, use_cuda_graph=False)
    assert bool(okz.item()) and float(resz.item()) == 0.0 and float(orthz.item()) < 1e-11 and vcz.shape == (80, 4)
    assert evz.abs().max().item() == 0.0

    # Lanczos early invariant-subspace breakdown (identity matrix -> beta_j == 0) + decaying spectrum
    lm_id, _, ok_id, res_id = lanczos_lam_max_f64(torch.eye(16, dtype=torch.float64), n_steps=8, use_cuda_graph=False)
    assert bool(ok_id.item()) and abs(float(lm_id.item()) - 1.0) < 1e-12 and float(res_id.item()) < 1e-12

    lm80, _, ok_l80, res_l80 = lanczos_lam_max_f64(a80, n_steps=24, use_cuda_graph=False)
    assert bool(ok_l80.item()) and abs(float(lm80.item()) - 10.0) < 1e-8 and float(res_l80.item()) < 1e-7

    # jacobi_svd_f64 thin-rank fast path (m>=n and m<n with dim>64 & k*3<dim)
    x_tall = torch.randn(72, 68, dtype=torch.float64) @ torch.diag(
        torch.tensor([5.0 * (0.65**i) for i in range(68)], dtype=torch.float64)
    )
    u_t, s_t, v_t, ok_t = jacobi_svd_f64(x_tall, rank=4)
    assert bool(ok_t.item()) and u_t.shape == (72, 4) and s_t.shape == (4,) and v_t.shape == (68, 4)
    ref_s = torch.linalg.svdvals(x_tall)[:4]
    assert torch.allclose(s_t, ref_s, rtol=1e-6, atol=1e-7)

    u_w, s_w, v_w, ok_w = jacobi_svd_f64(x_tall.T, rank=4)
    assert bool(ok_w.item()) and u_w.shape == (68, 4) and v_w.shape == (72, 4)
    assert torch.allclose(s_w, ref_s, rtol=1e-6, atol=1e-7)


def test_numerics_new_solvers_4dtype_fakecuda_purity() -> None:
    def _kernel(dev: torch.device, dt: torch.dtype) -> None:
        a = torch.randn((68, 68), device=dev, dtype=dt)
        sym = 0.5 * (a + a.transpose(0, 1))
        _ = _householder_tridiag_f64(sym[:10, :10].to(dtype=torch.float64), block_size=4)
        _ = lanczos_lam_max_f64(sym, n_steps=8)
        _ = top_k_eigh_f64(sym, 4, oversample=4, krylov_steps=2)

    rep = run_fakecuda_purity_audit_v80(_kernel)
    assert rep.passed, f"FakeCUDA purity violations: {rep.violations}"
