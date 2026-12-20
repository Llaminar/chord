# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU batched SPD Cholesky and Preconditioned CG solvers (ZERO ``linalg_*`` / ZERO host syncs)."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _no_autocast_ctx


def _pure_spd_cholesky_solve_device_f64(
    a_mat: Tensor,  # [..., N, N] SPD in FP64 (or FP32)
    b_rhs: Tensor,  # [..., N, M]
    *,
    min_diag: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch batched SPD Cholesky solve ``A X = B`` with ZERO ``linalg_*`` ops and ZERO host syncs.

    Computes ``L L^T = A`` via masked column Cholesky + forward/backward substitution. Returns
    ``(X, ok_flag)`` where ``ok_flag [...]`` is ``True`` iff all pivots stayed strictly positive & finite.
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

    with _no_autocast_ctx(dev):
        a_sym = 0.5 * (a_w + a_w.transpose(-1, -2))
        ok = torch.isfinite(a_sym).all(dim=-1).all(dim=-1) & torch.isfinite(b_w).all(dim=-1).all(dim=-1)
        a_safe = torch.where(torch.isfinite(a_sym), a_sym, torch.zeros_like(a_sym))
        b_safe = torch.where(torch.isfinite(b_w), b_w, torch.zeros_like(b_w))

        l_mat = torch.zeros((*lead, n, n), device=dev, dtype=work_dt)
        for j in range(n):
            if j == 0:
                diag_v = a_safe[..., j, j]
            else:
                prev_row = l_mat[..., j, :j]
                diag_v = a_safe[..., j, j] - (prev_row * prev_row).sum(dim=-1)
            piv_ok = torch.isfinite(diag_v) & (diag_v > min_diag)
            ok = ok & piv_ok
            l_jj = torch.sqrt(torch.where(piv_ok, diag_v, torch.ones_like(diag_v)))
            l_mat[..., j, j] = l_jj
            if j + 1 < n:
                if j == 0:
                    num = a_safe[..., j + 1 :, j]
                else:
                    num = a_safe[..., j + 1 :, j] - torch.einsum(
                        "...ik,...k->...i", l_mat[..., j + 1 :, :j], l_mat[..., j, :j]
                    )
                l_mat[..., j + 1 :, j] = num / l_jj.unsqueeze(-1)

        y_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        for i in range(n):
            if i == 0:
                rhs = b_safe[..., i, :]
            else:
                rhs = b_safe[..., i, :] - torch.einsum("...k,...km->...m", l_mat[..., i, :i], y_mat[..., :i, :])
            y_mat[..., i, :] = rhs / l_mat[..., i, i].unsqueeze(-1)

        x_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        for i in range(n - 1, -1, -1):
            if i == n - 1:
                rhs = y_mat[..., i, :]
            else:
                rhs = y_mat[..., i, :] - torch.einsum(
                    "...k,...km->...m", l_mat[..., i + 1 :, i], x_mat[..., i + 1 :, :]
                )
            x_mat[..., i, :] = rhs / l_mat[..., i, i].unsqueeze(-1)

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
