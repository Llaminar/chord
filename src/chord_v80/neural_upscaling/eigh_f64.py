# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Self-contained pure-device FP64 full-spectrum symmetric eigensolver (0 external LAPACK/cuSOLVER deps).

Avoids importing ``chord_v80.numerics`` package init (zero transitive ``cholesky_woodbury`` load).
Works identically on CPU, real CUDA, and ``FakeTensorMode(device="cuda:0")`` with zero host syncs.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = ["full_eigh_f64_v80"]


@torch.no_grad()
def _jacobi_unit_sym_f64_v80(a_u: Tensor, n_sweeps: int) -> tuple[Tensor, Tensor]:
    """Vectorized Brent–Luk cyclic Jacobi diagonalization on unit-scaled symmetric ``[n, n]`` FP64."""
    n = int(a_u.shape[0])
    dev = a_u.device
    m = n if (n % 2 == 0) else (n + 1)
    if m == n:
        mat = a_u.clone()
    else:
        mat = torch.zeros((m, m), device=dev, dtype=torch.float64)
        mat[:n, :n] = a_u
    vecs = torch.eye(m, device=dev, dtype=torch.float64)
    half = m // 2

    for _ in range(n_sweeps):
        ring = torch.arange(m, device=dev, dtype=torch.long)
        for _ in range(m - 1):
            a_r, b_r = ring[:half], torch.flip(ring[half:], dims=(0,))
            p, q = torch.minimum(a_r, b_r), torch.maximum(a_r, b_r)
            if m > 2:
                ring = torch.cat((ring[:1], ring[-1:], ring[1:-1]), dim=0)
            app = mat[p, p]
            aqq = mat[q, q]
            apq = mat[p, q]
            active = (q < n) & (apq.abs() > 1e-30)
            safe_apq = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * safe_apq)
            denom = tau.abs() + torch.hypot(torch.ones_like(tau), tau)
            t_rot = torch.where(tau >= 0.0, 1.0 / denom, -1.0 / denom)
            c = torch.where(active, torch.rsqrt(1.0 + t_rot * t_rot), torch.ones_like(t_rot))
            s = torch.where(active, t_rot * c, torch.zeros_like(t_rot))

            # Left Givens rotation on rows p, q (O(d^2) peak: avoid 3 simultaneous half-matrix temporaries!)
            rp, rq = mat.index_select(0, p), mat.index_select(0, q)
            c1, s1 = c.unsqueeze(1), s.unsqueeze(1)
            t_buf = rp * c1
            t_buf.sub_(rq * s1)
            mat.index_copy_(0, p, t_buf)
            t_buf = rp * s1
            t_buf.add_(rq * c1)
            mat.index_copy_(0, q, t_buf)
            del rp, rq, t_buf

            # Right Givens rotation on cols p, q
            cp, cq = mat.index_select(1, p), mat.index_select(1, q)
            c0, s0 = c.unsqueeze(0), s.unsqueeze(0)
            t_buf = cp * c0
            t_buf.sub_(cq * s0)
            mat.index_copy_(1, p, t_buf)
            t_buf = cp * s0
            t_buf.add_(cq * c0)
            mat.index_copy_(1, q, t_buf)
            del cp, cq, t_buf

            # Accumulate orthogonal eigenvectors
            vp, vq = vecs.index_select(1, p), vecs.index_select(1, q)
            t_buf = vp * c0
            t_buf.sub_(vq * s0)
            vecs.index_copy_(1, p, t_buf)
            t_buf = vp * s0
            t_buf.add_(vq * c0)
            vecs.index_copy_(1, q, t_buf)
            del vp, vq, t_buf

    evals = torch.diagonal(mat)[:n]
    evecs = vecs[:n, :n]
    order = torch.argsort(evals, descending=True)
    return evals.index_select(0, order), evecs.index_select(1, order)


@torch.no_grad()
def full_eigh_f64_v80(
    sym_mat: Tensor,
    *,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
    sym_tol: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Full-spectrum pure-device FP64 symmetric eigensolver returning ``(evals, evecs, ok, eig_res, orth_err)``.

    Always computes all ``n`` eigenvalues sorted descending (certified spectral ordering — never
    truncated Krylov), with zero host syncs and zero external linear-algebra or ``cholesky_woodbury`` deps.
    """
    if sym_mat.ndim != 2 or sym_mat.shape[0] != sym_mat.shape[1]:
        raise ValueError(f"sym_mat must be square 2D [n, n], got {tuple(sym_mat.shape)}")
    if residual_tol <= 0.0 or orth_tol <= 0.0 or sym_tol < 0.0:
        raise ValueError("residual_tol, orth_tol must be > 0 and sym_tol >= 0")

    a64 = sym_mat.detach().to(dtype=torch.float64)
    n = int(a64.shape[0])
    dev = a64.device
    if n == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((0, 0), device=dev, dtype=torch.float64),
            torch.isfinite(a64).all(),
            z0,
            z0,
        )

    in_fin = torch.isfinite(a64).all()
    a_clean = torch.where(in_fin, a64, torch.zeros_like(a64))
    # Scale BEFORE symmetrizing so 1e308*I never overflows (a + a.T) AND skew-symmetric [[0,1],[-1,0]] keeps scale=1!
    scale = a_clean.abs().amax()
    has_scale = scale > 0.0
    safe_scale = torch.where(has_scale, scale, torch.ones_like(scale))
    a_u_raw = torch.where(has_scale, a_clean / safe_scale, torch.zeros_like(a_clean))
    a_u_sym = 0.5 * (a_u_raw + a_u_raw.transpose(0, 1))
    scale_ok = in_fin & torch.isfinite(a_u_raw).all() & torch.isfinite(a_u_sym).all()
    a_u = torch.where(scale_ok, a_u_sym, torch.zeros_like(a_u_sym))
    sym_err_u = torch.where(
        has_scale & scale_ok,
        (a_u_raw - a_u_raw.transpose(0, 1)).abs().amax(),
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    del a_clean, a_u_raw, a_u_sym

    if n == 1:
        evals_u = a_u.reshape(1)
        evecs = torch.ones((1, 1), device=dev, dtype=torch.float64)
    elif n == 2:
        a00, a11, a01 = a_u[0, 0], a_u[1, 1], a_u[0, 1]
        has_off = a01.abs() > 0.0
        safe_off = torch.where(has_off, a01, torch.ones_like(a01))
        tau = (a11 - a00) / (2.0 * safe_off)
        denom = tau.abs() + torch.hypot(torch.ones_like(tau), tau)
        t_rot = torch.where(tau >= 0.0, 1.0 / denom, -1.0 / denom)
        c_rot = torch.where(has_off, torch.rsqrt(1.0 + t_rot * t_rot), torch.ones_like(t_rot))
        s_rot = torch.where(has_off, t_rot * c_rot, torch.zeros_like(t_rot))
        v0 = torch.stack((c_rot, -s_rot))
        v1 = torch.stack((s_rot, c_rot))
        l0 = torch.where(has_off, a00 - t_rot * a01, a00)
        l1 = torch.where(has_off, a11 + t_rot * a01, a11)
        swap = l1 > l0
        evals_u = torch.stack((torch.where(swap, l1, l0), torch.where(swap, l0, l1)))
        evecs = torch.stack((torch.where(swap, v1, v0), torch.where(swap, v0, v1)), dim=1)
    else:
        sweeps = int(n_sweeps) if n_sweeps is not None else max(8, int(math.ceil(2.5 * math.log2(n + 1))) + 4)
        if sweeps < 1:
            raise ValueError(f"n_sweeps must be >= 1, got {sweeps}")
        evals_u, evecs = _jacobi_unit_sym_f64_v80(a_u, sweeps)

    a_u_frob = torch.sqrt(a_u.square().sum().clamp_min(0.0))
    evals = torch.where(has_scale, evals_u * safe_scale, torch.zeros_like(evals_u))
    # R8-09: Verify residual on the FINAL rescaled/returned eigenpairs (catches subnormal rounding!)
    evals_back = torch.where(has_scale & scale_ok, evals / safe_scale, torch.zeros_like(evals))
    res_mat_u = a_u @ evecs - evecs * evals_back.unsqueeze(0)
    eig_res = torch.where(
        has_scale & scale_ok,
        torch.sqrt(res_mat_u.square().sum().clamp_min(0.0)) / a_u_frob.clamp_min(1e-300),
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    del res_mat_u
    gram_v = evecs.transpose(0, 1) @ evecs
    gram_v.diagonal().sub_(1.0)
    orth_err = torch.sqrt(gram_v.square().sum().clamp_min(0.0))
    del gram_v
    ok = (
        scale_ok
        & torch.isfinite(evals).all()
        & torch.isfinite(evecs).all()
        & (sym_err_u <= float(sym_tol))
        & (eig_res <= float(residual_tol))
        & (orth_err <= float(orth_tol))
    )
    return evals, evecs, ok, eig_res, orth_err
