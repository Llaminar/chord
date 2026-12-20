# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device Jacobi column orthonormalization and top-r principal subspace extraction."""

from __future__ import annotations

import torch

from chord_v80.numerics.jacobi import jacobi_eigh_f64


@torch.no_grad()
def _device_orthonormalize_columns_jacobi(
    mat: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormalize tall matrix ``mat [K, r]`` (``K >= r``) purely via ``r x r`` Jacobi
    (ZERO ``linalg_qr``/``linalg_svd``/``linalg_eigh``, ZERO host syncs!)."""
    m64 = mat.to(torch.float64)
    col_norms = torch.sqrt(m64.square().sum(dim=0, keepdim=True).clamp_min(0.0))
    m_sc = torch.where(col_norms > 0.0, m64 / col_norms.clamp_min(1e-300), torch.zeros_like(m64))
    gram = m_sc.transpose(0, 1) @ m_sc
    evals, evecs, e_ok, _, _ = jacobi_eigh_f64(gram, n_sweeps=sweeps, residual_tol=tol, orth_tol=tol)
    keep = (evals > 1e-12 * evals.amax().clamp_min(1e-300)) & (evals > 0.0)
    inv_sq = torch.where(keep, evals.clamp_min(1e-300).rsqrt(), torch.zeros_like(evals))
    q_mat = m_sc @ (evecs * inv_sq.unsqueeze(0))
    return q_mat, e_ok & torch.isfinite(q_mat).all()


@torch.no_grad()
def _device_top_r_right_directions(
    y_mat: torch.Tensor,
    rank: int,
    *,
    power_iters: int = 8,
    jacobi_sweeps: int = 16,
    eig_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract top-``rank`` right principal directions ``V_Y [K, r]`` of ``Y [N, K]`` purely on device
    (ZERO ``svd``/``qr``/``eigh``!, B05/R2-03/R3-02):
    - When ``min(N, K) <= 512``: solves the EXACT smaller Gram (``N x N`` dual Gram ``Y Y^T`` if
      ``N <= K``, or ``K x K`` primal Gram ``Y^T Y`` if ``K < N``) via shared ``jacobi_eigh_f64``.
    - When ``min(N, K) > 512``: runs oversampled block subspace iteration with top-energy row + col
      + irrational-phase seeding, verifies Rayleigh-Ritz residual, and gates dominance strictly on
      ``sigma_1(Y_perp)^2 <= min(||Y_perp||_F^2, ||Y_perp||_1 * ||Y_perp||_inf) <= s_min^2 * (1 + 1e-3)``."""
    y64 = y_mat.to(torch.float64)
    n_obs, k_ev = int(y64.shape[0]), int(y64.shape[1])
    dev = y64.device
    in_fin = torch.isfinite(y64).all()
    y_safe = torch.where(in_fin, y64, torch.zeros_like(y64))

    if rank > min(n_obs, k_ev):
        return (
            torch.zeros((k_ev, rank), device=dev, dtype=torch.float64),
            torch.zeros((), device=dev, dtype=torch.bool),
        )

    y_scale = y_safe.abs().amax()
    has_scale = in_fin & (y_scale > 0.0)
    y_u = torch.where(has_scale, y_safe / y_scale.clamp_min(1e-300), torch.zeros_like(y_safe))
    eye_r = torch.eye(rank, device=dev, dtype=torch.float64)

    if min(n_obs, k_ev) <= 512:
        if n_obs <= k_ev:
            gram_n = y_u @ y_u.transpose(0, 1)  # [N, N]
            evals_n, u_n, ok_e, _, _ = jacobi_eigh_f64(
                gram_n, n_sweeps=jacobi_sweeps, residual_tol=eig_tol, orth_tol=eig_tol
            )
            top_ev = evals_n[:rank]
            max_ev = evals_n[:1].clamp_min(1e-300)
            rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
            inv_sigma = torch.where(top_ev > 0.0, top_ev.clamp_min(1e-300).rsqrt(), torch.zeros_like(top_ev))
            v_y = (y_u.transpose(0, 1) @ u_n[:, :rank]) * inv_sigma.unsqueeze(0)  # [K, r]
        else:
            gram_k = y_u.transpose(0, 1) @ y_u  # [K, K]
            evals_k, v_k, ok_e, _, _ = jacobi_eigh_f64(
                gram_k, n_sweeps=jacobi_sweeps, residual_tol=eig_tol, orth_tol=eig_tol
            )
            top_ev = evals_k[:rank]
            max_ev = evals_k[:1].clamp_min(1e-300)
            rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
            v_y = v_k[:, :rank]  # [K, r]
        orth_def = (v_y.transpose(0, 1) @ v_y - eye_r).abs().amax()
        ok = has_scale & ok_e & rank_ok & torch.isfinite(v_y).all() & (orth_def <= max(1e-5, 10.0 * eig_tol))
        return torch.where(ok, v_y, torch.zeros_like(v_y)), ok

    # R2-03/R3-02: Large-(N, K) (> 512) oversampled block subspace iteration + unconditional norm bound!
    p_sub = min(k_ev, max(rank + 16, 2 * rank))
    n_row_seed = min(n_obs, max(4, min(rank + 4, p_sub // 2)))
    row_e = y_u.square().sum(dim=1)
    _, top_rows = torch.topk(row_e, k=n_row_seed, largest=True, sorted=True)
    row_seed = y_u.index_select(0, top_rows).transpose(0, 1)  # [K, n_row_seed]
    rn = torch.sqrt(row_seed.square().sum(dim=0, keepdim=True).clamp_min(1e-300))
    row_seed = row_seed / rn

    col_e = y_u.square().sum(dim=0)
    n_col_seed = min(rank, p_sub - n_row_seed)
    q_cols = torch.zeros((k_ev, p_sub), device=dev, dtype=torch.float64)
    q_cols[:, :n_row_seed] = row_seed
    if n_col_seed > 0:
        _, top_cols = torch.topk(col_e, k=n_col_seed, largest=True, sorted=True)
        q_cols[:, n_row_seed : n_row_seed + n_col_seed].scatter_(
            0, top_cols.unsqueeze(0), torch.ones((1, n_col_seed), device=dev, dtype=torch.float64)
        )
    k_ar = torch.arange(k_ev, device=dev, dtype=torch.float64).unsqueeze(1)
    p_ar = torch.arange(1, p_sub + 1, device=dev, dtype=torch.float64).unsqueeze(0)
    sketch = torch.sin((k_ar + 0.37) * (p_ar * 1.618033988749895 + 0.71)) + 0.5 * torch.cos(
        (k_ar * k_ar + 1.0) * (p_ar * 0.4142135623730951)
    )
    q_seed = q_cols + 0.1 * sketch
    q_cur, ok_q = _device_orthonormalize_columns_jacobi(q_seed, sweeps=jacobi_sweeps, tol=eig_tol)

    n_iters = max(4, power_iters)
    for _ in range(n_iters):
        z_sub = y_u.transpose(0, 1) @ (y_u @ q_cur)  # [K, p_sub]
        q_next, ok_step = _device_orthonormalize_columns_jacobi(z_sub, sweeps=jacobi_sweeps, tol=eig_tol)
        ok_q = ok_q & ok_step
        q_cur = torch.where(z_sub.abs().amax() > 0.0, q_next, q_cur)

    proj = y_u @ q_cur  # [N, p_sub]
    small_g = proj.transpose(0, 1) @ proj  # [p_sub, p_sub]
    ev_rr, e_rr, ok_rr, _, _ = jacobi_eigh_f64(
        small_g, n_sweeps=jacobi_sweeps, residual_tol=eig_tol, orth_tol=eig_tol
    )
    v_y = q_cur @ e_rr[:, :rank]  # [K, r]
    top_ev = ev_rr[:rank]
    max_ev = ev_rr[:1].clamp_min(1e-300)
    rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
    orth_def = (v_y.transpose(0, 1) @ v_y - eye_r).abs().amax()

    yt_yv = y_u.transpose(0, 1) @ (y_u @ v_y)
    ritz_res = torch.sqrt((yt_yv - v_y * top_ev.unsqueeze(0)).square().sum().clamp_min(0.0))
    ritz_ref = torch.sqrt(yt_yv.square().sum().clamp_min(0.0)).clamp_min(1e-300)
    ritz_ok = ritz_res <= 1e-3 * ritz_ref

    y_perp = y_u - (y_u @ v_y) @ v_y.transpose(0, 1)
    y_perp_abs = y_perp.abs()
    frob_sq = y_perp.square().sum()
    l1_linf = y_perp_abs.sum(dim=0).amax() * y_perp_abs.sum(dim=1).amax()
    spec_ub_sq = torch.minimum(frob_sq, l1_linf)
    s_min_sq = top_ev.amin()
    dom_ok = torch.isfinite(spec_ub_sq) & (spec_ub_sq <= s_min_sq * (1.0 + 1e-3))
    ok = (
        has_scale
        & ok_q
        & ok_rr
        & rank_ok
        & ritz_ok
        & dom_ok
        & torch.isfinite(v_y).all()
        & (orth_def <= max(1e-5, 10.0 * eig_tol))
    )
    return torch.where(ok, v_y, torch.zeros_like(v_y)), ok
