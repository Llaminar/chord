# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 scale-normalized Brent–Luk cyclic Jacobi eigensolver and thin SVD.

Zero ``torch.linalg.eigh`` / ``torch.linalg.svd`` calls and zero host syncs; works identically
under CPU, CUDA, and ``FakeTensorMode(device="cuda:0")``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _round_robin_pairs(m: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Build all ``m - 1`` parallel round-robin pairing rounds for even ``m >= 2`` purely on-device."""
    ring = torch.arange(m, device=device, dtype=torch.long)
    half = m // 2
    p_rows: list[Tensor] = []
    q_rows: list[Tensor] = []
    for _ in range(m - 1):
        a = ring[:half]
        b = torch.flip(ring[half:], dims=(0,))
        p_rows.append(torch.minimum(a, b))
        q_rows.append(torch.maximum(a, b))
        if m > 2:
            ring = torch.cat([ring[:1], ring[-1:], ring[1:-1]], dim=0)
    return torch.stack(p_rows, dim=0), torch.stack(q_rows, dim=0)


@torch.no_grad()
def _jacobi_general_unit_f64(a_u: Tensor, n_sweeps: int) -> tuple[Tensor, Tensor]:
    """Vectorized Brent–Luk cyclic Jacobi diagonalization on a unit-scaled symmetric ``[n, n]`` matrix."""
    n = int(a_u.shape[0])
    dev = a_u.device
    m = n if (n % 2 == 0) else (n + 1)
    if m == n:
        mat = a_u.clone()
    else:
        mat = torch.zeros((m, m), device=dev, dtype=torch.float64)
        mat[:n, :n] = a_u
    vecs = torch.eye(m, device=dev, dtype=torch.float64)
    p_all, q_all = _round_robin_pairs(m, dev)

    for _ in range(n_sweeps):
        for r_idx in range(m - 1):
            p = p_all[r_idx]
            q = q_all[r_idx]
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

            # Apply Givens rotations from left: rows p, q
            rp = mat.index_select(0, p)
            rq = mat.index_select(0, q)
            new_rp = c.unsqueeze(1) * rp - s.unsqueeze(1) * rq
            new_rq = s.unsqueeze(1) * rp + c.unsqueeze(1) * rq
            mat.index_copy_(0, p, new_rp)
            mat.index_copy_(0, q, new_rq)

            # Apply Givens rotations from right: cols p, q
            cp = mat.index_select(1, p)
            cq = mat.index_select(1, q)
            new_cp = c.unsqueeze(0) * cp - s.unsqueeze(0) * cq
            new_cq = s.unsqueeze(0) * cp + c.unsqueeze(0) * cq
            mat.index_copy_(1, p, new_cp)
            mat.index_copy_(1, q, new_cq)

            # Accumulate eigenvectors
            vp = vecs.index_select(1, p)
            vq = vecs.index_select(1, q)
            vecs.index_copy_(1, p, c.unsqueeze(0) * vp - s.unsqueeze(0) * vq)
            vecs.index_copy_(1, q, s.unsqueeze(0) * vp + c.unsqueeze(0) * vq)

    evals = torch.diagonal(mat)[:n]
    evecs = vecs[:n, :n]
    order = torch.argsort(evals, descending=True)
    return evals.index_select(0, order), evecs.index_select(1, order)


@torch.no_grad()
def jacobi_eigh_f64(
    sym_mat: Tensor,
    *,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Scale-normalized pure-device FP64 symmetric eigensolver returning ``(evals, evecs, ok, eig_res, orth_err)``."""
    if sym_mat.ndim != 2 or sym_mat.shape[0] != sym_mat.shape[1]:
        raise ValueError(f"sym_mat must be square 2D [n, n], got {tuple(sym_mat.shape)}")
    a64 = sym_mat.detach().to(dtype=torch.float64)
    n = int(a64.shape[0])
    dev = a64.device
    in_fin = torch.isfinite(a64).all()
    if n == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((0, 0), device=dev, dtype=torch.float64),
            in_fin,
            z0,
            z0,
        )

    a_clean = torch.where(in_fin, a64, torch.zeros_like(a64))
    a_sym = 0.5 * (a_clean + a_clean.transpose(0, 1))
    scale = a_sym.abs().amax()
    has_scale = scale > 0.0
    safe_scale = torch.where(has_scale, scale, torch.ones_like(scale))
    a_u_raw = torch.where(has_scale, a_sym / safe_scale, torch.zeros_like(a_sym))
    scale_ok = in_fin & torch.isfinite(a_u_raw).all()
    a_u = torch.where(scale_ok, a_u_raw, torch.zeros_like(a_u_raw))
    sym_err_u = torch.where(
        has_scale & scale_ok,
        (a_clean - a_clean.transpose(0, 1)).abs().amax() / safe_scale,
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    eye_n = torch.eye(n, device=dev, dtype=torch.float64)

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
        v0 = torch.stack([c_rot, -s_rot])
        v1 = torch.stack([s_rot, c_rot])
        l0 = torch.where(has_off, a00 - t_rot * a01, a00)
        l1 = torch.where(has_off, a11 + t_rot * a01, a11)
        swap = l1 > l0
        evals_u = torch.stack([torch.where(swap, l1, l0), torch.where(swap, l0, l1)])
        evecs = torch.stack([torch.where(swap, v1, v0), torch.where(swap, v0, v1)], dim=1)
    else:
        sweeps = int(n_sweeps) if n_sweeps is not None else max(8, int(math.ceil(2.5 * math.log2(n + 1))) + 4)
        if sweeps < 1:
            raise ValueError(f"n_sweeps must be >= 1, got {sweeps}")
        evals_u, evecs = _jacobi_general_unit_f64(a_u, sweeps)

    a_u_frob = torch.sqrt(a_u.square().sum().clamp_min(0.0))
    res_mat_u = a_u @ evecs - evecs * evals_u.unsqueeze(0)
    eig_res = torch.where(
        has_scale & scale_ok,
        torch.sqrt(res_mat_u.square().sum().clamp_min(0.0)) / a_u_frob.clamp_min(1e-300),
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    orth_err = torch.sqrt((evecs.transpose(0, 1) @ evecs - eye_n).square().sum().clamp_min(0.0))
    evals = torch.where(has_scale, evals_u * safe_scale, torch.zeros_like(evals_u))
    ok = (
        scale_ok
        & torch.isfinite(evals).all()
        & torch.isfinite(evecs).all()
        & (sym_err_u <= 1e-8)
        & (eig_res <= float(residual_tol))
        & (orth_err <= float(orth_tol))
    )
    return evals, evecs, ok, eig_res, orth_err


@torch.no_grad()
def jacobi_svd_f64(
    mat: Tensor,
    *,
    rank: int | None = None,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-device thin SVD ``A ≈ U @ diag(S) @ V^T`` via Gram-matrix Jacobi eigensolve."""
    if mat.ndim != 2:
        raise ValueError(f"mat must be 2D [m, n], got {tuple(mat.shape)}")
    a64 = mat.detach().to(dtype=torch.float64)
    m, n = int(a64.shape[0]), int(a64.shape[1])
    k_max = min(m, n)
    k = k_max if rank is None else int(rank)
    if k < 0 or k > k_max:
        raise ValueError(f"rank must satisfy 0 <= rank <= min(m, n)={k_max}, got {k}")
    dev = a64.device
    if k == 0:
        return (
            torch.empty((m, 0), device=dev, dtype=torch.float64),
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((n, 0), device=dev, dtype=torch.float64),
            torch.isfinite(a64).all(),
        )

    if m >= n:
        gram = a64.transpose(0, 1) @ a64
        evals, v_all, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=n_sweeps, residual_tol=residual_tol)
        s = torch.sqrt(evals[:k].clamp_min(0.0))
        v = v_all[:, :k]
        av = a64 @ v
        pos = s > 1e-15 * s[:1].clamp_min(1e-300)
        safe_s = torch.where(pos, s, torch.ones_like(s))
        u = torch.where(pos.unsqueeze(0), av / safe_s.unsqueeze(0), torch.zeros_like(av))
    else:
        gram = a64 @ a64.transpose(0, 1)
        evals, u_all, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=n_sweeps, residual_tol=residual_tol)
        s = torch.sqrt(evals[:k].clamp_min(0.0))
        u = u_all[:, :k]
        atu = a64.transpose(0, 1) @ u
        pos = s > 1e-15 * s[:1].clamp_min(1e-300)
        safe_s = torch.where(pos, s, torch.ones_like(s))
        v = torch.where(pos.unsqueeze(0), atu / safe_s.unsqueeze(0), torch.zeros_like(atu))

    ok = ok_e & torch.isfinite(u).all() & torch.isfinite(s).all() & torch.isfinite(v).all()
    return u, s, v, ok
