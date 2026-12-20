# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 scale-equilibrated Cholesky SPD solver and tiled Dual Ridge / Woodbury OBS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

_EPS64 = float(torch.finfo(torch.float64).eps)


@torch.no_grad()
def spd_cholesky_solve_f64(
    mat: Tensor,
    rhs: Tensor,
    *,
    min_pivot: float = 1e-5,
    max_eq_cond: float = 1e12,
    rel_tol: float = 1e-7,
) -> tuple[Tensor, Tensor]:
    """Scale-normalized, diagonal-equilibrated FP64 Cholesky solve with pure-device residual check.

    Zero host syncs; returns ``(solution, ok_bool_tensor)``. On any ill-conditioned, asymmetric, or
    non-finite input, deterministically returns zeros with ``ok = False``.
    """
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"mat must be square 2D [n, n], got {tuple(mat.shape)}")
    if rhs.ndim != 2 or rhs.shape[0] != mat.shape[0]:
        raise ValueError(f"rhs must be 2D [{mat.shape[0]}, k], got {tuple(rhs.shape)}")

    m64 = mat.to(torch.float64)
    b64 = rhs.to(torch.float64)
    n = int(m64.shape[0])
    dev = m64.device
    if n == 0:
        return torch.zeros_like(b64), torch.ones((), dtype=torch.bool, device=dev)

    in_fin = torch.isfinite(m64).all() & torch.isfinite(b64).all()
    m_clean = torch.where(in_fin, m64, torch.zeros_like(m64))
    b_clean = torch.where(in_fin, b64, torch.zeros_like(b64))

    m_scale = m_clean.abs().amax()
    m_nonzero = m_scale > 0.0
    safe_m_scale = torch.where(m_nonzero, m_scale, torch.ones_like(m_scale))
    m_unit = torch.where(m_nonzero, m_clean / safe_m_scale, torch.zeros_like(m_clean))

    b_scale = b_clean.abs().amax()
    b_nonzero = b_scale > 0.0
    safe_b_scale = torch.where(b_nonzero, b_scale, torch.ones_like(b_scale))
    b_unit = torch.where(b_nonzero, b_clean / safe_b_scale, torch.zeros_like(b_clean))

    m_sym = 0.5 * (m_unit + m_unit.transpose(0, 1))
    asym_err = (m_unit - m_unit.transpose(0, 1)).abs().amax()
    sym_ok = in_fin & m_nonzero & torch.isfinite(m_unit).all() & torch.isfinite(b_unit).all() & (asym_err <= 1e-8)

    eye = torch.eye(n, dtype=torch.float64, device=dev)
    diag = torch.diagonal(m_sym)
    diag_pos = (diag > 0.0).all()
    safe_diag = torch.where(sym_ok & (diag > 0.0), diag, torch.ones_like(diag))
    inv_sd = torch.rsqrt(safe_diag)
    m_eq = m_sym * inv_sd.unsqueeze(1) * inv_sd.unsqueeze(0)
    m_eq = torch.where(sym_ok & diag_pos, 0.5 * (m_eq + m_eq.transpose(0, 1)), eye)
    m_eq_norm = torch.linalg.vector_norm(m_eq)

    l_eq, info_eq = torch.linalg.cholesky_ex(m_eq)
    l_eq_ok = (
        sym_ok
        & diag_pos
        & (info_eq == 0)
        & torch.isfinite(l_eq).all()
        & (torch.diagonal(l_eq).amin() >= float(min_pivot))
    )
    l_eq = torch.where(l_eq_ok, l_eq, eye)
    m_eq_inv = torch.cholesky_solve(eye, l_eq)
    cond_eq_est = torch.linalg.vector_norm(m_eq_inv) * m_eq_norm
    eq_ok = l_eq_ok & torch.isfinite(m_eq_inv).all() & torch.isfinite(cond_eq_est) & (cond_eq_est <= float(max_eq_cond))

    m_sym_safe = torch.where(eq_ok, m_sym, eye)
    b_u_safe = torch.where(eq_ok, b_unit, torch.zeros_like(b_unit))
    l_mat, info = torch.linalg.cholesky_ex(m_sym_safe)
    chol_ok = eq_ok & (info == 0) & torch.isfinite(l_mat).all() & (torch.diagonal(l_mat).amin() > 0.0)
    l_mat = torch.where(chol_ok, l_mat, eye)
    x_unit = torch.cholesky_solve(b_u_safe, l_mat)

    res_unit = torch.linalg.vector_norm(m_unit @ x_unit - b_u_safe)
    b_u_norm = torch.linalg.vector_norm(b_u_safe)
    rel_ok = (
        torch.isfinite(res_unit)
        & torch.isfinite(b_u_norm)
        & torch.where(b_nonzero, res_unit <= float(rel_tol) * b_u_norm, res_unit == 0.0)
    )
    x = torch.where(b_nonzero, x_unit * (safe_b_scale / safe_m_scale), torch.zeros_like(x_unit))
    ok = chol_ok & torch.isfinite(x_unit).all() & torch.isfinite(x).all() & rel_ok
    return torch.where(ok, x, torch.zeros_like(b64)), ok


@torch.no_grad()
def tiled_dual_ridge_and_woodbury_obs_v80(
    a_tiles: Sequence[Tensor],
    y_target: Tensor,
    *,
    ridge_mu: float,
    w_down_tiles: Sequence[Tensor] | None = None,
    w_down_norm_sq_tiles: Sequence[Tensor] | None = None,
    fisher_diag: Tensor | None = None,
    min_pivot: float = 1e-5,
    compute_w_ridge: bool = True,
    woodbury_cancel_tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact tiled Dual Ridge (``OOC48``) & Woodbury OBS diagonal (``OOC51``) in ``O(N_cal^2)`` VRAM."""
    if isinstance(ridge_mu, bool) or not isinstance(ridge_mu, (int, float)):
        raise ValueError(f"ridge_mu must be a positive finite float, got {ridge_mu!r}")
    mu = float(ridge_mu)
    if not math.isfinite(mu) or mu <= 0.0:
        raise ValueError(f"ridge_mu must be finite and > 0, got {ridge_mu!r}")
    if len(a_tiles) == 0:
        raise ValueError("a_tiles must be non-empty")
    if y_target.ndim != 2:
        raise ValueError(f"y_target must be 2D [N_cal, d_out], got {tuple(y_target.shape)}")
    n_cal, d_out = int(y_target.shape[0]), int(y_target.shape[1])
    dev = y_target.device
    if w_down_tiles is not None and len(w_down_tiles) != len(a_tiles):
        raise ValueError("w_down_tiles length must match a_tiles length")
    if w_down_norm_sq_tiles is not None and len(w_down_norm_sq_tiles) != len(a_tiles):
        raise ValueError("w_down_norm_sq_tiles length must match a_tiles length")

    g_dual = torch.zeros((n_cal, n_cal), dtype=torch.float64, device=dev)
    inputs_finite = torch.isfinite(y_target).all()
    for t_idx, a_t in enumerate(a_tiles):
        if a_t.ndim != 2 or a_t.shape[0] != n_cal:
            raise ValueError(f"a_tiles[{t_idx}] must have shape [{n_cal}, f_t], got {tuple(a_t.shape)}")
        a64 = a_t.to(torch.float64)
        inputs_finite = inputs_finite & torch.isfinite(a64).all()
        g_dual = g_dual + (a64 @ a64.transpose(0, 1))

    eye_n = torch.eye(n_cal, dtype=torch.float64, device=dev)
    m_dual = g_dual + mu * eye_n
    y64 = y_target.to(torch.float64)
    if compute_w_ridge:
        rhs_cat = torch.cat([y64, eye_n], dim=1)
        sol_cat, solve_ok = spd_cholesky_solve_f64(m_dual, rhs_cat, min_pivot=min_pivot)
        dual_u = sol_cat[:, :d_out].clone()
        dual_k = sol_cat[:, d_out:].clone()
    else:
        dual_k, solve_ok = spd_cholesky_solve_f64(m_dual, eye_n, min_pivot=min_pivot)
        dual_u = torch.zeros((n_cal, d_out), dtype=torch.float64, device=dev)

    ok = inputs_finite & solve_ok
    if fisher_diag is not None:
        if fisher_diag.ndim != 1 or fisher_diag.shape[0] != d_out:
            raise ValueError(f"fisher_diag must have shape [{d_out}], got {tuple(fisher_diag.shape)}")
        fw_raw = fisher_diag.to(torch.float64)
        ok = ok & torch.isfinite(fw_raw).all() & (fw_raw >= 0.0).all()
        fw = fw_raw.clamp_min(0.0)
    else:
        fw = torch.ones((d_out,), dtype=torch.float64, device=dev)

    w_ridge_tiles: list[Tensor] = []
    h_inv_diag_tiles: list[Tensor] = []
    salience_tiles: list[Tensor] = []
    inv_mu = 1.0 / mu
    ok = ok & math.isfinite(inv_mu)
    cond_k_est = torch.linalg.vector_norm(dual_k) * torch.linalg.vector_norm(m_dual)
    cancel_thresh = torch.maximum(
        torch.full((), float(woodbury_cancel_tol), dtype=torch.float64, device=dev),
        1e5 * _EPS64 * cond_k_est,
    )
    ok = ok & torch.isfinite(cond_k_est)

    for t_idx, a_t in enumerate(a_tiles):
        a64 = a_t.to(torch.float64)
        quad_t = (a64 * (dual_k @ a64)).sum(dim=0)
        one_minus_q = 1.0 - quad_t
        cancel_ok = torch.isfinite(one_minus_q).all() & (one_minus_q > cancel_thresh).all()
        h_inv_t = one_minus_q * inv_mu
        h_inv_ok = cancel_ok & torch.isfinite(h_inv_t).all() & (h_inv_t > 0.0).all()
        ok = ok & h_inv_ok
        safe_h_inv = torch.where(h_inv_t > 0.0, h_inv_t, torch.ones_like(h_inv_t))
        h_inv_diag_tiles.append(h_inv_t)

        if compute_w_ridge:
            w_t = dual_u.transpose(0, 1) @ a64
            ok = ok & torch.isfinite(w_t).all()
            w_ridge_tiles.append(w_t)

        if w_down_tiles is not None:
            wd_t = w_down_tiles[t_idx].to(torch.float64)
            if wd_t.shape != (d_out, a64.shape[1]):
                raise ValueError(f"w_down_tiles[{t_idx}] shape {tuple(wd_t.shape)} != ({d_out}, {a64.shape[1]})")
            norm_sq = (wd_t.pow(2) * fw.unsqueeze(1)).sum(dim=0)
            sal_t = norm_sq / safe_h_inv
            ok = ok & torch.isfinite(wd_t).all() & torch.isfinite(sal_t).all()
            salience_tiles.append(sal_t)
        elif w_down_norm_sq_tiles is not None:
            norm_sq = w_down_norm_sq_tiles[t_idx].to(torch.float64)
            sal_t = norm_sq / safe_h_inv
            ok = ok & torch.isfinite(norm_sq).all() & (norm_sq >= 0.0).all() & torch.isfinite(sal_t).all()
            salience_tiles.append(sal_t)

    w_ridge_out = [torch.where(ok, wt, torch.zeros_like(wt)) for wt in w_ridge_tiles] if compute_w_ridge else None
    h_inv_out = [torch.where(ok, ht, torch.full_like(ht, inv_mu)) for ht in h_inv_diag_tiles]
    sal_out = (
        [torch.where(ok, st, torch.zeros_like(st)) for st in salience_tiles]
        if (w_down_tiles is not None or w_down_norm_sq_tiles is not None)
        else None
    )
    return {
        "w_ridge_tiles": w_ridge_out,
        "h_inv_diag_tiles": h_inv_out,
        "salience_tiles": sal_out,
        "dual_u": torch.where(ok, dual_u, torch.zeros_like(dual_u)),
        "dual_k": torch.where(ok, dual_k, torch.zeros_like(dual_k)),
        "ok": ok,
    }
