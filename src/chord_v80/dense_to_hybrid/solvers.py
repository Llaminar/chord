# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU batched SPD Cholesky and Preconditioned CG solvers (ZERO ``linalg_*`` / ZERO host syncs)."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.triton_cholesky import (
    can_use_triton_cholesky_v80,
    triton_blocked_spd_cholesky_solve_f64_v80,
)
from chord_v80.dense_to_hybrid.validators import _no_autocast_ctx


def _small_cholesky_factor_f64(a_safe: Tensor, min_diag: float) -> tuple[Tensor, Tensor]:
    """Unblocked Cholesky factor ``L`` for small ``[..., b, b]`` diagonal panels (ZERO ``linalg_*``)."""
    lead = a_safe.shape[:-2]
    b = int(a_safe.size(-1))
    l_mat = torch.zeros_like(a_safe)
    ok = torch.ones(lead, device=a_safe.device, dtype=torch.bool)
    for j in range(b):
        if j == 0:
            diag_v = a_safe[..., j, j]
        else:
            prev_row = l_mat[..., j, :j]
            diag_v = a_safe[..., j, j] - (prev_row * prev_row).sum(dim=-1)
        piv_ok = torch.isfinite(diag_v) & (diag_v > min_diag)
        ok = ok & piv_ok
        l_jj = torch.sqrt(torch.where(piv_ok, diag_v, torch.ones_like(diag_v)))
        l_mat[..., j, j] = l_jj
        if j + 1 < b:
            if j == 0:
                num = a_safe[..., j + 1 :, j]
            else:
                num = a_safe[..., j + 1 :, j] - torch.einsum(
                    "...ik,...k->...i", l_mat[..., j + 1 :, :j], l_mat[..., j, :j]
                )
            l_mat[..., j + 1 :, j] = num / l_jj.unsqueeze(-1)
    return l_mat, ok


def _small_lower_solve_f64(l_blk: Tensor, rhs: Tensor) -> Tensor:
    """Solve ``L Y = RHS`` for small lower-triangular ``[..., b, b]`` panel (ZERO ``linalg_*``)."""
    b = int(l_blk.size(-1))
    y_mat = torch.zeros_like(rhs)
    for i in range(b):
        r_i = rhs[..., i, :] if i == 0 else rhs[..., i, :] - torch.einsum(
            "...k,...km->...m", l_blk[..., i, :i], y_mat[..., :i, :]
        )
        y_mat[..., i, :] = r_i / l_blk[..., i, i].unsqueeze(-1)
    return y_mat


def _small_upper_t_solve_f64(l_blk: Tensor, rhs: Tensor) -> Tensor:
    """Solve ``L^T X = RHS`` for small lower-triangular ``[..., b, b]`` panel (ZERO ``linalg_*``)."""
    b = int(l_blk.size(-1))
    x_mat = torch.zeros_like(rhs)
    for i in range(b - 1, -1, -1):
        r_i = rhs[..., i, :] if i == b - 1 else rhs[..., i, :] - torch.einsum(
            "...k,...km->...m", l_blk[..., i + 1 :, i], x_mat[..., i + 1 :, :]
        )
        x_mat[..., i, :] = r_i / l_blk[..., i, i].unsqueeze(-1)
    return x_mat


def _pure_spd_cholesky_solve_device_f64(
    a_mat: Tensor,  # [..., N, N] SPD in FP64 (or FP32)
    b_rhs: Tensor,  # [..., N, M]
    *,
    min_diag: float = 1e-12,
    block_size: int = 32,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU batched blocked SPD Cholesky solve ``A X = B`` (ZERO ``linalg_*``, ZERO host syncs, ``#1288``).

    Uses ``block_size``-tiled Level-3 BLAS GEMM Schur updates (``32x`` fewer kernel launches at ``N=512``)
    and supports arbitrary leading batch dimensions ``[...]`` so all ridge ``mu`` values solve in 1 batch!
    """
    dev = a_mat.device
    work_dt = torch.float64 if a_mat.dtype == torch.float64 else torch.float32
    a_w = a_mat.to(dtype=work_dt)
    b_w = b_rhs.to(dtype=work_dt)
    lead = a_w.shape[:-2]
    n = int(a_w.size(-1))
    m = int(b_w.size(-1))
    if int(a_w.size(-2)) != n or int(b_w.size(-2)) != n:
        raise ValueError(f"Incompatible shapes for SPD solve: A={tuple(a_w.shape)}, B={tuple(b_w.shape)}")
    if n == 0:
        return torch.zeros((*lead, 0, m), device=dev, dtype=work_dt), torch.ones(lead, device=dev, dtype=torch.bool)
    if m > 0 and can_use_triton_cholesky_v80(a_w, n):
        b_tot = 1
        for d_l in lead:
            b_tot *= int(d_l)
        x_flat, ok_flat = triton_blocked_spd_cholesky_solve_f64_v80(
            a_w.reshape(b_tot, n, n), b_w.reshape(b_tot, n, m), min_diag=min_diag, block_size=block_size
        )
        return x_flat.reshape(*lead, n, m), ok_flat.reshape(lead)

    with _no_autocast_ctx(dev):
        a_sym = 0.5 * (a_w + a_w.transpose(-1, -2))
        ok = torch.isfinite(a_sym).all(dim=-1).all(dim=-1) & torch.isfinite(b_w).all(dim=-1).all(dim=-1)
        a_work = torch.where(torch.isfinite(a_sym), a_sym, torch.zeros_like(a_sym)).clone()
        b_safe = torch.where(torch.isfinite(b_w), b_w, torch.zeros_like(b_w))

        blk = max(1, int(block_size))
        l_mat = torch.zeros((*lead, n, n), device=dev, dtype=work_dt)
        for j0 in range(0, n, blk):
            j1 = min(n, j0 + blk)
            l_jj, ok_j = _small_cholesky_factor_f64(a_work[..., j0:j1, j0:j1], min_diag)
            ok = ok & ok_j
            l_mat[..., j0:j1, j0:j1] = l_jj
            if j1 < n:
                # Solve L_jj * L_21^T = A_21^T -> L_21 = (L_jj^{-1} A_21^T)^T using small panel solve.
                l21_t = _small_lower_solve_f64(l_jj, a_work[..., j1:, j0:j1].transpose(-1, -2))
                l21 = l21_t.transpose(-1, -2)
                l_mat[..., j1:, j0:j1] = l21
                # Level-3 BLAS GEMM Schur complement update!
                a_work[..., j1:, j1:] = a_work[..., j1:, j1:] - torch.matmul(l21, l21_t)

        y_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        for i0 in range(0, n, blk):
            i1 = min(n, i0 + blk)
            rhs_i = b_safe[..., i0:i1, :] if i0 == 0 else (
                b_safe[..., i0:i1, :] - torch.matmul(l_mat[..., i0:i1, :i0], y_mat[..., :i0, :])
            )
            y_mat[..., i0:i1, :] = _small_lower_solve_f64(l_mat[..., i0:i1, i0:i1], rhs_i)

        x_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        n_blks = (n + blk - 1) // blk
        for bi in range(n_blks - 1, -1, -1):
            i0 = bi * blk
            i1 = min(n, i0 + blk)
            rhs_i = y_mat[..., i0:i1, :] if i1 == n else (
                y_mat[..., i0:i1, :] - torch.matmul(l_mat[..., i1:, i0:i1].transpose(-1, -2), x_mat[..., i1:, :])
            )
            x_mat[..., i0:i1, :] = _small_upper_t_solve_f64(l_mat[..., i0:i1, i0:i1], rhs_i)

        ok = ok & torch.isfinite(x_mat).all(dim=-1).all(dim=-1)
        x_out = torch.where(ok.unsqueeze(-1).unsqueeze(-1), x_mat, torch.zeros_like(x_mat))
        return x_out, ok


def _pure_spd_cg_solve_device_f64(
    matvec_fn: Callable[[Tensor], Tensor],
    b_rhs: Tensor,  # [..., N, M]
    *,
    diag_precond: Tensor | None = None,  # [..., N, 1] positive diagonal preconditioner
    max_iters: int = 64,
    tol: float = 1e-10,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU batched Preconditioned Conjugate Gradient for SPD systems (ZERO ``linalg_*``, ZERO host syncs).

    Fixed iteration count ``max_iters`` with device-side zero-step freeze when converged
    (``r_norm^2 <= tol^2``), guaranteeing static shapes and zero GPU->CPU synchronization.
    """
    dev = b_rhs.device
    work_dt = torch.float64 if b_rhs.dtype == torch.float64 else torch.float32
    b_w = b_rhs.to(dtype=work_dt)
    with _no_autocast_ctx(dev):
        fin_b = torch.isfinite(b_w).all(dim=-2, keepdim=True)
        b_safe = torch.where(torch.isfinite(b_w), b_w, torch.zeros_like(b_w))
        x = torch.zeros_like(b_safe)
        r = b_safe.clone()
        if diag_precond is not None:
            dp = diag_precond.to(device=dev, dtype=work_dt)
            inv_d = torch.where(torch.isfinite(dp) & (dp > 1e-12), 1.0 / dp.clamp_min(1e-12), torch.ones_like(dp))
        else:
            inv_d = torch.ones_like(b_safe[..., :1])
        z = r * inv_d
        p = z.clone()
        rz = (r * z).sum(dim=-2, keepdim=True)
        b_norm2 = (b_safe * b_safe).sum(dim=-2, keepdim=True).clamp_min(1.0)
        tol2 = (tol * tol) * b_norm2
        ok = fin_b.clone()

        for _ in range(max_iters):
            ap = matvec_fn(p).to(dtype=work_dt)
            ap_fin = torch.isfinite(ap).all(dim=-2, keepdim=True)
            ap_safe = torch.where(torch.isfinite(ap), ap, torch.zeros_like(ap))
            pap = (p * ap_safe).sum(dim=-2, keepdim=True)
            active = ok & ap_fin & (rz > tol2) & (pap > 1e-30)
            alpha = torch.where(active, rz / torch.where(active, pap, torch.ones_like(pap)), torch.zeros_like(rz))
            x = x + alpha * p
            r = r - alpha * ap_safe
            z = r * inv_d
            rz_new = (r * z).sum(dim=-2, keepdim=True)
            beta_den = torch.where(active & (rz > 1e-30), rz, torch.ones_like(rz))
            beta = torch.where(active & (rz > 1e-30), rz_new / beta_den, torch.zeros_like(rz))
            p = torch.where(active, z + beta * p, torch.zeros_like(p))
            rz = torch.where(active, rz_new, rz)
            ok = ok & ap_fin & torch.isfinite(x).all(dim=-2, keepdim=True)

        x_out = torch.where(ok, x, torch.zeros_like(x))
        return x_out, ok.squeeze(-2)
