# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device blocked WY Householder tridiagonalization + resident Triton implicit QR eigensolver.

Provides a 1-graph-replay CUDA eigensolver (zero ``torch.linalg.eigh`` / ``torch.linalg.svd`` and
zero host syncs) with exact cubic convergence even on deflated / clustered residual Grams, plus
bit-exact CPU / ``FakeTensorMode`` compatibility.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    import triton
    import triton.language as tl


def _is_fake_tensor(t: Tensor) -> bool:
    """Detect ``FakeTensorMode`` tensors without triggering any dispatch or host sync."""
    return type(t) is not torch.Tensor and "FakeTensor" in type(t).__name__


def can_use_cuda_triton(t: Tensor) -> bool:
    """Return True iff ``t`` is a real (non-Fake) CUDA tensor with Triton available."""
    return _HAS_TRITON and t.device.type == "cuda" and not _is_fake_tensor(t) and torch.cuda.is_available()


_MAX_CUDA_GRAPH_CACHE_ENTRIES = 32


def replay_or_capture_cuda_graph(
    cache: dict[Any, dict[str, Any]],
    key: Any,
    fn: Callable[..., tuple[Tensor, ...]],
    inputs: tuple[Tensor, ...],
) -> tuple[Tensor, ...]:
    """Capture ``fn(*static_inputs)`` once in a ``torch.cuda.CUDAGraph`` and replay in 1 host launch.

    Enforces bounded LRU eviction (``<= 32`` entries per cache) and strict input ``(shape, dtype, device)``
    validation before in-place ``.copy_()`` to prevent silent scalar/shape broadcast corruption.
    """
    if inputs and inputs[0].device.type == "cuda" and torch.cuda.is_available():
        if torch.cuda.is_current_stream_capturing():
            return fn(*inputs)
        cur_s: Any = torch.cuda.current_stream(inputs[0].device)
        stream_id = int(cur_s.cuda_stream)
        cache_key: Any = (key, stream_id)
    else:
        cur_s = None
        cache_key = key

    entry = cache.get(cache_key)
    if entry is None:
        while len(cache) >= _MAX_CUDA_GRAPH_CACHE_ENTRIES:
            cache.pop(next(iter(cache)))
        static_in = tuple(torch.empty_like(x) for x in inputs)
        for dst, src in zip(static_in, inputs, strict=True):
            dst.copy_(src)
        # Warmup outside capture so Triton JIT & cuBLAS handles initialize cleanly
        _ = fn(*static_in)
        torch.cuda.synchronize(inputs[0].device)

        graph = torch.cuda.CUDAGraph()
        if cur_s is not None:
            pool: Any = torch.cuda.graph_pool_handle()
            is_default = stream_id == 0 or cur_s == torch.cuda.default_stream(inputs[0].device)
            cap_s: Any = None if is_default else cur_s
            with torch.cuda.graph(graph, pool=pool, stream=cap_s):
                static_out = fn(*static_in)
            entry = {"graph": graph, "in": static_in, "out": static_out, "pool": pool}
        else:
            with torch.cuda.graph(graph):
                static_out = fn(*static_in)
            entry = {"graph": graph, "in": static_in, "out": static_out}
        cache[cache_key] = entry
    else:
        cache[cache_key] = cache.pop(cache_key)

    if len(entry["in"]) != len(inputs):
        raise ValueError(f"CUDAGraph input count mismatch: expected {len(entry['in'])}, got {len(inputs)}")
    for idx, (dst, src) in enumerate(zip(entry["in"], inputs, strict=True)):
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError(
                f"CUDAGraph input[{idx}] mismatch: expected ({tuple(dst.shape)}, {dst.dtype}, {dst.device}), "
                f"got ({tuple(src.shape)}, {src.dtype}, {src.device})"
            )
    for dst, src in zip(entry["in"], inputs, strict=True):
        dst.copy_(src)
    entry["graph"].replay()
    return tuple(o.clone() for o in entry["out"])


if _HAS_TRITON:

    @triton.jit
    def _triton_tridiag_qr_tape_kernel(
        d_ptr,
        e_ptr,
        rot_k_ptr,
        rot_c_ptr,
        rot_s_ptr,
        rot_cnt_ptr,
        ovf_ptr,
        n: tl.constexpr,
        tape_cap: tl.constexpr,
        max_sweeps_per_eig: tl.constexpr,
    ):
        """1-CTA resident implicit symmetric tridiagonal QR with Wilkinson shift (GVL Alg. 8.3.3).

        Diagonalizes symmetric tridiagonal ``(d[0..n-1], e[0..n-2])`` in-place in FP64 and records
        all Givens rotations ``(k, c, s)`` into a static flat tape for coalesced parallel replay.
        """
        eps = 2.220446049250313e-16
        anorm = tl.full([], 0.0, tl.float64)
        i_n = 0
        while i_n < n:
            row_sum = tl.abs(tl.load(d_ptr + i_n))
            if i_n > 0:
                row_sum = row_sum + tl.abs(tl.load(e_ptr + (i_n - 1)))
            if i_n < n - 1:
                row_sum = row_sum + tl.abs(tl.load(e_ptr + i_n))
            anorm = tl.maximum(anorm, row_sum)
            i_n = i_n + 1
        defl_floor = eps * anorm + 1.0e-300

        rot_cnt = 0
        ovf = 0
        m = n - 1
        iter_cur = 0

        while m > 0 and ovf == 0:
            l_idx = m
            scanning = 1
            while l_idx > 0 and scanning == 1:
                dm1 = tl.load(d_ptr + (l_idx - 1))
                dl = tl.load(d_ptr + l_idx)
                em1 = tl.load(e_ptr + (l_idx - 1))
                tol = eps * (tl.abs(dm1) + tl.abs(dl)) + defl_floor
                if tl.abs(em1) <= tol:
                    tl.store(e_ptr + (l_idx - 1), 0.0)
                    scanning = 0
                else:
                    l_idx = l_idx - 1

            if l_idx == m:
                m = m - 1
                iter_cur = 0
            elif iter_cur >= max_sweeps_per_eig:
                ovf = 1
            else:
                iter_cur = iter_cur + 1
                d_mm1 = tl.load(d_ptr + (m - 1))
                d_m = tl.load(d_ptr + m)
                e_mm1 = tl.load(e_ptr + (m - 1))
                delta = 0.5 * (d_mm1 - d_m)
                hyp = tl.sqrt(delta * delta + e_mm1 * e_mm1)
                denom = tl.where(delta >= 0.0, delta + hyp, delta - hyp)
                mu = tl.where(denom != 0.0, d_m - (e_mm1 * e_mm1) / denom, d_m)

                dk = tl.load(d_ptr + l_idx)
                ek = tl.load(e_ptr + l_idx)
                x = dk - mu
                z = ek

                k = l_idx
                while k < m and ovf == 0:
                    r = tl.sqrt(x * x + z * z)
                    has_r = r > 0.0
                    c = tl.where(has_r, x / tl.where(has_r, r, 1.0), 1.0)
                    s = tl.where(has_r, -z / tl.where(has_r, r, 1.0), 0.0)

                    if k > l_idx:
                        tl.store(e_ptr + (k - 1), r)

                    dk1 = tl.load(d_ptr + (k + 1))

                    t1 = c * dk - s * ek
                    t2 = c * ek - s * dk1
                    t3 = s * dk + c * ek
                    t4 = s * ek + c * dk1

                    new_dk = c * t1 - s * t2
                    new_ek = s * t1 + c * t2
                    new_dk1 = s * t3 + c * t4

                    tl.store(d_ptr + k, new_dk)
                    tl.store(e_ptr + k, new_ek)

                    if k < m - 1:
                        ek1 = tl.load(e_ptr + (k + 1))
                        z = -s * ek1
                        ek = c * ek1
                        x = new_ek
                        dk = new_dk1
                    else:
                        tl.store(d_ptr + (k + 1), new_dk1)

                    if rot_cnt < tape_cap:
                        tl.store(rot_k_ptr + rot_cnt, k)
                        tl.store(rot_c_ptr + rot_cnt, c)
                        tl.store(rot_s_ptr + rot_cnt, s)
                        rot_cnt = rot_cnt + 1
                    else:
                        ovf = 1

                    k = k + 1

        tl.store(rot_cnt_ptr, rot_cnt)
        tl.store(ovf_ptr, ovf)

    @triton.jit
    def _triton_apply_givens_tape_kernel(
        qt_ptr,
        rot_k_ptr,
        rot_c_ptr,
        rot_s_ptr,
        rot_cnt_ptr,
        stride_row,
        n_cols: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Parallel resident Givens-tape applier on transposed ``Q^T [n, n]``.

        Each CTA owns ``BLOCK_C`` contiguous columns of ``Q^T`` (= ``BLOCK_C`` rows of ``Q``),
        keeping consecutive bulge-chase row ``k+1`` resident in registers (2x less HBM traffic,
        zero RAW stall between consecutive ``k, k+1`` rotations).
        """
        pid = tl.program_id(0)
        col_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = col_offs < n_cols
        rot_cnt = tl.load(rot_cnt_ptr)

        prev_k = -2
        cur_row = col_offs.to(tl.float64) * 0.0
        idx = 0
        while idx < rot_cnt:
            k = tl.load(rot_k_ptr + idx)
            c = tl.load(rot_c_ptr + idx)
            s = tl.load(rot_s_ptr + idx)

            p0 = qt_ptr + k * stride_row + col_offs
            p1 = qt_ptr + (k + 1) * stride_row + col_offs
            if k == prev_k + 1:
                q0 = cur_row
            else:
                if prev_k >= 0:
                    tl.store(qt_ptr + (prev_k + 1) * stride_row + col_offs, cur_row, mask=mask)
                q0 = tl.load(p0, mask=mask, other=0.0)
            q1 = tl.load(p1, mask=mask, other=0.0)
            tl.store(p0, c * q0 - s * q1, mask=mask)
            cur_row = s * q0 + c * q1
            prev_k = k
            idx = idx + 1

        if prev_k >= 0:
            tl.store(qt_ptr + (prev_k + 1) * stride_row + col_offs, cur_row, mask=mask)


@torch.no_grad()
def _householder_tridiag_f64(a_u: Tensor, *, block_size: int = 32) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device blocked WY Householder tridiagonalization ``Q^T A_u Q = T`` (FP64, zero ``linalg_*``).

    Returns ``(diag [n], off [n], Q [n, n])`` where ``off[n-1] == 0`` and ``Q`` is orthogonal.
    """
    n = int(a_u.shape[0])
    dev = a_u.device
    a_work = a_u.clone()
    diag = torch.zeros((n,), device=dev, dtype=torch.float64)
    off = torch.zeros((n,), device=dev, dtype=torch.float64)
    n_steps = max(0, n - 2)
    v_all = torch.zeros((n, n_steps), device=dev, dtype=torch.float64)
    tau_all = torch.zeros((n_steps,), device=dev, dtype=torch.float64)

    nb = max(1, int(block_size))
    for k0 in range(0, n_steps, nb):
        b = min(nb, n_steps - k0)
        v_panel = torch.zeros((n, b), device=dev, dtype=torch.float64)
        w_panel = torch.zeros((n, b), device=dev, dtype=torch.float64)

        for j in range(b):
            col = k0 + j
            col_vec = a_work[col:, col]
            if j > 0:
                vp = v_panel[col:, :j]
                wp = w_panel[col:, :j]
                col_vec = col_vec - vp @ w_panel[col, :j] - wp @ v_panel[col, :j]
                a_work[col:, col] = col_vec

            diag[col] = col_vec[0]
            x_sub = col_vec[1:]  # length n - col - 1
            sigma = torch.sqrt(x_sub.square().sum().clamp_min(0.0))
            x0 = x_sub[0]
            alpha = torch.where(x0 >= 0.0, -sigma, sigma)
            off[col] = alpha

            has_sig = sigma > 0.0
            u0 = x0 - alpha
            safe_u0 = torch.where(has_sig & (u0 != 0.0), u0, torch.ones_like(u0))
            v_sub = torch.where(has_sig, x_sub / safe_u0, torch.zeros_like(x_sub))
            v_sub = torch.cat(
                [
                    torch.where(
                        has_sig,
                        torch.ones((1,), device=dev, dtype=torch.float64),
                        torch.zeros((1,), device=dev, dtype=torch.float64),
                    ),
                    v_sub[1:],
                ],
                dim=0,
            )
            v_norm_sq = v_sub.square().sum()
            tau = torch.where(has_sig & (v_norm_sq > 0.0), 2.0 / v_norm_sq.clamp_min(1e-300), torch.zeros_like(sigma))

            # Trailing matrix-vector product restricted strictly to [col+1:, col+1:] (3x less HBM!)
            av = a_work[col + 1 :, col + 1 :] @ v_sub
            if j > 0:
                vp_s = v_panel[col + 1 :, :j]
                wp_s = w_panel[col + 1 :, :j]
                av = av - vp_s @ (wp_s.transpose(0, 1) @ v_sub) - wp_s @ (vp_s.transpose(0, 1) @ v_sub)
            p_sub = tau * av
            w_sub = p_sub - (0.5 * tau * torch.dot(p_sub, v_sub)) * v_sub

            v_panel[col + 1 :, j] = v_sub
            w_panel[col + 1 :, j] = w_sub
            v_all[col + 1 :, col] = v_sub
            tau_all[col] = tau

        trail_start = k0 + b
        vt = v_panel[trail_start:, :]
        wt = w_panel[trail_start:, :]
        a_work[trail_start:, trail_start:] = (
            a_work[trail_start:, trail_start:] - vt @ wt.transpose(0, 1) - wt @ vt.transpose(0, 1)
        )

    if n >= 2:
        diag[n - 2] = a_work[n - 2, n - 2]
        off[n - 2] = a_work[n - 1, n - 2]
        diag[n - 1] = a_work[n - 1, n - 1]
    elif n == 1:
        diag[0] = a_work[0, 0]

    # Accumulate orthogonal Q = H_0 ... H_{n-3} backward in Level-3 WY blocks on [k0+1:, k0+1:]!
    q_mat = torch.eye(n, device=dev, dtype=torch.float64)
    if n_steps > 0:
        last_k0 = ((n_steps - 1) // nb) * nb
        for k0 in range(last_k0, -1, -nb):
            b = min(nb, n_steps - k0)
            vp = v_all[k0 + 1 :, k0 : k0 + b]  # [n - k0 - 1, b]
            tp = tau_all[k0 : k0 + b]
            t_mat = torch.zeros((b, b), device=dev, dtype=torch.float64)
            vt_v = vp.transpose(0, 1) @ vp
            for j in range(b):
                tj = tp[j]
                if j > 0:
                    t_mat[:j, j] = -tj * (t_mat[:j, :j] @ vt_v[:j, j])
                t_mat[j, j] = tj
            q_sub = q_mat[k0 + 1 :, k0 + 1 :]
            q_mat[k0 + 1 :, k0 + 1 :] = q_sub - vp @ (t_mat @ (vp.transpose(0, 1) @ q_sub))

    return diag, off, q_mat


@torch.no_grad()
def _run_triton_tridiag_qr_f64(
    diag: Tensor,
    off: Tensor,
    q_mat: Tensor,
    *,
    tape_cap: int | None = None,
    max_sweeps_per_eig: int = 120,
    use_interpreter: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run the 2-launch resident Triton tridiagonal QR megakernel (CUDA or CPU interpreter)."""
    n = int(diag.shape[0])
    dev = diag.device
    cap = int(tape_cap) if tape_cap is not None else max(64, 6 * n * n)
    d_buf = diag.contiguous().clone()
    e_buf = off.contiguous().clone()
    qt_buf = q_mat.transpose(0, 1).contiguous()
    rot_k = torch.empty((cap,), device=dev, dtype=torch.int32)
    rot_c = torch.empty((cap,), device=dev, dtype=torch.float64)
    rot_s = torch.empty((cap,), device=dev, dtype=torch.float64)
    rot_cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    ovf = torch.zeros((1,), device=dev, dtype=torch.int32)

    block_c = (
        128
        if n >= 128
        else (64 if n >= 64 else (32 if n >= 32 else (16 if n >= 16 else max(1, 1 << (n - 1).bit_length()))))
    )
    grid_q = ((n + block_c - 1) // block_c,)

    if use_interpreter:
        from triton.runtime.interpreter import InterpretedFunction

        qr_fn: Any = InterpretedFunction(_triton_tridiag_qr_tape_kernel.fn)
        ap_fn: Any = InterpretedFunction(_triton_apply_givens_tape_kernel.fn)
        qr_warp_kw: dict[str, Any] = {}
        ap_warp_kw: dict[str, Any] = {}
    else:
        qr_fn = _triton_tridiag_qr_tape_kernel
        ap_fn = _triton_apply_givens_tape_kernel
        qr_warp_kw = {"num_warps": 1}
        ap_warp_kw = {"num_warps": 4 if block_c >= 128 else 1}

    qr_fn[(1,)](
        d_buf,
        e_buf,
        rot_k,
        rot_c,
        rot_s,
        rot_cnt,
        ovf,
        n=n,
        tape_cap=cap,
        max_sweeps_per_eig=int(max_sweeps_per_eig),
        **qr_warp_kw,
    )
    ap_fn[grid_q](
        qt_buf,
        rot_k,
        rot_c,
        rot_s,
        rot_cnt,
        stride_row=int(qt_buf.stride(0)),
        n_cols=n,
        BLOCK_C=block_c,
        **ap_warp_kw,
    )
    evecs = qt_buf.transpose(0, 1).contiguous()
    order = torch.argsort(d_buf, descending=True)
    return d_buf.index_select(0, order), evecs.index_select(1, order), (ovf[0] == 0)


_EIGH_GRAPH_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}


def clear_eigh_graph_cache() -> None:
    """Release all cached static CUDA graphs for ``triton_householder_eigh_unit_f64``."""
    _EIGH_GRAPH_CACHE.clear()


@torch.no_grad()
def triton_householder_eigh_unit_f64(
    a_u: Tensor,
    *,
    block_size: int = 32,
    use_cuda_graph: bool = True,
    use_interpreter: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Graph-captured Blocked WY Householder + Resident Triton Wilkinson QR eigensolve on unit ``[n, n]`` FP64.

    On real CUDA with ``use_cuda_graph=True``, the entire pipeline executes in **1 single
    ``torch.cuda.CUDAGraph`` replay** (1 host launch!).
    """
    if a_u.ndim != 2 or a_u.shape[0] != a_u.shape[1]:
        raise ValueError(f"a_u must be square 2D [n, n], got {tuple(a_u.shape)}")
    n = int(a_u.shape[0])
    in_fin = torch.isfinite(a_u).all()
    a_safe = torch.where(in_fin, a_u, torch.zeros_like(a_u))
    if use_interpreter or not can_use_cuda_triton(a_safe):
        diag, off, q_mat = _householder_tridiag_f64(a_safe, block_size=block_size)
        ev, vc, ok = _run_triton_tridiag_qr_f64(diag, off, q_mat, use_interpreter=use_interpreter)
        ok_fin = ok & in_fin & torch.isfinite(ev).all() & torch.isfinite(vc).all()
        return ev, vc, ok_fin

    def _body(mat_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fin_m = torch.isfinite(mat_in).all()
        m_safe = torch.where(fin_m, mat_in, torch.zeros_like(mat_in))
        d_g, e_g, q_g = _householder_tridiag_f64(m_safe, block_size=block_size)
        ev_g, vc_g, ok_g = _run_triton_tridiag_qr_f64(d_g, e_g, q_g, use_interpreter=False)
        return ev_g, vc_g, (ok_g & fin_m & torch.isfinite(ev_g).all() & torch.isfinite(vc_g).all())

    if not use_cuda_graph:
        return _body(a_u)

    ev, vc, ok = replay_or_capture_cuda_graph(_EIGH_GRAPH_CACHE, (n, int(block_size), str(a_u.device)), _body, (a_u,))
    return ev, vc, ok
