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


@torch.no_grad()
def _spd_solve_jacobi_f64(
    mat: torch.Tensor,
    rhs: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-device SPD linear solve ``mat @ X = rhs`` via ``jacobi_eigh_f64`` (ZERO ``torch.linalg.*``!)."""
    m64 = mat.to(torch.float64)
    b64 = rhs.to(torch.float64)
    in_fin = torch.isfinite(m64).all() & torch.isfinite(b64).all()
    m_sym = 0.5 * (m64 + m64.transpose(0, 1))
    eye_m = torch.eye(int(m64.shape[0]), device=m64.device, dtype=torch.float64)
    m_safe = torch.where(in_fin, m_sym, eye_m)
    b_safe = torch.where(in_fin, b64, torch.zeros_like(b64))
    evals, evecs, ok_e, _, _ = jacobi_eigh_f64(m_safe, n_sweeps=sweeps, residual_tol=tol, orth_tol=tol)
    max_ev = evals[:1].clamp_min(1e-300)
    spd_ok = in_fin & ok_e & (evals.amin() > 0.0) & (evals.amin() > 1e-12 * max_ev[0])
    inv_ev = torch.where(evals > 0.0, evals.clamp_min(1e-300).reciprocal(), torch.zeros_like(evals))
    x_sol = evecs @ (inv_ev.unsqueeze(1) * (evecs.transpose(0, 1) @ b_safe))
    res = (m_safe @ x_sol - b_safe).abs().amax()
    rhs_sc = b_safe.abs().amax().clamp_min(1e-300)
    res_ok = torch.where(b_safe.abs().amax() == 0.0, res <= 1e-12, res <= max(1e-5, 100.0 * tol) * rhs_sc)
    ok = spd_ok & torch.isfinite(x_sol).all() & res_ok
    return torch.where(ok, x_sol, torch.zeros_like(x_sol)), ok


@torch.no_grad()
def _pure_batched_spd_cholesky_solve_f64(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-Torch batched SPD Cholesky solve for ``[blk, r, r] @ [blk, r, 1]`` (ZERO ``torch.linalg.*``!)."""
    a = 0.5 * (lhs.to(torch.float64) + lhs.to(torch.float64).transpose(-1, -2))
    b = rhs.to(torch.float64)
    blk, r, _ = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    dev = a.device
    in_fin = torch.isfinite(a).all() & torch.isfinite(b).all()
    eye_b = torch.eye(r, device=dev, dtype=torch.float64).unsqueeze(0).expand(blk, r, r)
    a_c = torch.where(in_fin, a, eye_b)
    b_c = torch.where(in_fin, b, torch.zeros_like(b))

    l_mat = torch.zeros_like(a_c)
    ok = in_fin
    for j in range(r):
        if j > 0:
            prev_sq = (l_mat[:, j, :j] * l_mat[:, j, :j]).sum(dim=-1)
            diag_j = a_c[:, j, j] - prev_sq
        else:
            diag_j = a_c[:, j, j]
        ok = ok & (diag_j > 1e-18).all()
        l_jj = torch.sqrt(diag_j.clamp_min(1e-300))
        l_mat[:, j, j] = l_jj
        if j + 1 < r:
            if j > 0:
                dot = (l_mat[:, j + 1 :, :j] * l_mat[:, j : j + 1, :j]).sum(dim=-1)
                num = a_c[:, j + 1 :, j] - dot
            else:
                num = a_c[:, j + 1 :, j]
            l_mat[:, j + 1 :, j] = num / l_jj.unsqueeze(-1)

    y = torch.zeros_like(b_c)
    for i in range(r):
        s_i = (l_mat[:, i, :i].unsqueeze(-1) * y[:, :i, :]).sum(dim=1) if i > 0 else 0.0
        y[:, i, :] = (b_c[:, i, :] - s_i) / l_mat[:, i, i].unsqueeze(-1).clamp_min(1e-300)

    x = torch.zeros_like(b_c)
    for i in range(r - 1, -1, -1):
        s_i = (l_mat[:, i + 1 :, i].unsqueeze(-1) * x[:, i + 1 :, :]).sum(dim=1) if i + 1 < r else 0.0
        x[:, i, :] = (y[:, i, :] - s_i) / l_mat[:, i, i].unsqueeze(-1).clamp_min(1e-300)

    ok = ok & torch.isfinite(x).all()
    return torch.where(ok, x, torch.zeros_like(x)), ok


@torch.no_grad()
def _thin_svd_via_jacobi_f64(
    mat: torch.Tensor,
    max_rank: int,
    *,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-``r`` thin SVD ``(U, s, V, ok)`` purely via ``jacobi_eigh_f64`` (ZERO ``torch.linalg.*``!)."""
    m64 = mat.to(torch.float64)
    rows, cols = int(m64.shape[0]), int(m64.shape[1])
    r = max(1, min(int(max_rank), rows, cols))
    in_fin = torch.isfinite(m64).all()
    m_safe = torch.where(in_fin, m64, torch.zeros_like(m64))

    if rows <= cols:
        gram = m_safe @ m_safe.transpose(0, 1)
        evals, u_full, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=sweeps, residual_tol=tol, orth_tol=tol)
        u_r = u_full[:, :r]
        sig = torch.sqrt(evals[:r].clamp_min(0.0))
        inv_sig = torch.where(
            sig > 1e-12 * sig[:1].clamp_min(1e-300), sig.clamp_min(1e-300).reciprocal(), torch.zeros_like(sig)
        )
        v_r = (m_safe.transpose(0, 1) @ u_r) * inv_sig.unsqueeze(0)
    else:
        gram = m_safe.transpose(0, 1) @ m_safe
        evals, v_full, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=sweeps, residual_tol=tol, orth_tol=tol)
        v_r = v_full[:, :r]
        sig = torch.sqrt(evals[:r].clamp_min(0.0))
        inv_sig = torch.where(
            sig > 1e-12 * sig[:1].clamp_min(1e-300), sig.clamp_min(1e-300).reciprocal(), torch.zeros_like(sig)
        )
        u_r = (m_safe @ v_r) * inv_sig.unsqueeze(0)

    ok = in_fin & ok_e & torch.isfinite(u_r).all() & torch.isfinite(sig).all() & torch.isfinite(v_r).all()
    return (
        torch.where(ok, u_r, torch.zeros_like(u_r)),
        torch.where(ok, sig, torch.zeros_like(sig)),
        torch.where(ok, v_r, torch.zeros_like(v_r)),
        ok,
    )


@torch.no_grad()
def _dual_protected_ridge_f64(
    h_s: torch.Tensor,
    h_b: torch.Tensor,
    d_target: torch.Tensor,
    *,
    base_lambda: float,
    solve_reg: float,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-GPU sample-space dual ridge ``M = A^T (A A^T + rho I)^{-1} B`` (ZERO ``torch.linalg.*``!)."""
    dev = h_s.device
    hs64, hb64, dt64 = h_s.to(torch.float64), h_b.to(torch.float64), d_target.to(torch.float64)
    a_mat = torch.cat((hs64, (float(base_lambda) ** 0.5) * hb64), dim=0)
    zeros_b = torch.zeros((int(hb64.shape[0]), int(dt64.shape[1])), device=dev, dtype=torch.float64)
    b_mat = torch.cat((dt64, zeros_b), dim=0)
    n_tot = int(a_mat.shape[0])
    rho = max(float(solve_reg), 1e-12)
    gram_dual = a_mat @ a_mat.transpose(0, 1) + rho * torch.eye(n_tot, device=dev, dtype=torch.float64)
    z_dual, ok = _spd_solve_jacobi_f64(gram_dual, b_mat, sweeps=sweeps, tol=tol)
    return a_mat.transpose(0, 1) @ z_dual, ok


@torch.no_grad()
def _project_rank_and_frob_f64(
    m_mat: torch.Tensor,
    target_rank: int,
    target_frob: torch.Tensor,
    *,
    target_sigmas: torch.Tensor | None = None,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ``m_mat`` onto target rank & Frobenius norm/spectrum; fails closed on zero-design (B06)."""
    u_r, sig_r, v_r, ok_svd = _thin_svd_via_jacobi_f64(m_mat, target_rank, sweeps=sweeps, tol=tol)
    rank_ok = torch.ones((), device=m_mat.device, dtype=torch.bool)
    if target_sigmas is not None:
        r_use = min(int(sig_r.shape[0]), int(target_sigmas.shape[0]))
        s_tgt = target_sigmas[:r_use].to(device=m_mat.device, dtype=torch.float64)
        if r_use > 0:
            rank_ok = (r_use >= int(target_rank)) & (
                sig_r[:r_use].amin() > 1e-10 * sig_r[:1].clamp_min(1e-300)
            )
        out_raw = (u_r[:, :r_use] * s_tgt.unsqueeze(0)) @ v_r[:, :r_use].transpose(0, 1)
    else:
        out_raw = (u_r * sig_r.unsqueeze(0)) @ v_r.transpose(0, 1)
    cur_frob = torch.sqrt(out_raw.square().sum().clamp_min(0.0))
    need_nonzero = target_frob > 1e-15
    has_signal = cur_frob > 1e-15
    scale = torch.where(has_signal, target_frob / cur_frob.clamp_min(1e-300), torch.zeros_like(cur_frob))
    out = out_raw * scale
    signal_ok = (~need_nonzero) | (has_signal & rank_ok)
    ok = ok_svd & signal_ok & torch.isfinite(out).all()
    return torch.where(ok, out, torch.zeros_like(out)), ok


@torch.no_grad()
def _measure_matrix_rank_and_frob_f64(
    mat: torch.Tensor,
    dep_dtype: torch.dtype,
    *,
    target_sigmas: torch.Tensor | None = None,
    base_frob_t: torch.Tensor | None = None,
    sweeps: int = 16,
    tol: float = 1e-6,
    return_spectrum: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Return pure-device ``(frob_t, rank_1e7_t, rank_dtype_t[, spec_err_t, tail_ratio_t], ok_t)`` (B05/B06)."""
    m64 = mat.to(torch.float64)
    dev = m64.device
    frob = torch.sqrt(m64.square().sum().clamp_min(0.0))
    r_full = min(int(m64.shape[0]), int(m64.shape[1]))
    _, sig, _, ok_s = _thin_svd_via_jacobi_f64(m64, r_full, sweeps=sweeps, tol=tol)
    s_max = sig[:1].clamp_min(1e-300)
    r_1e7 = (sig > 1e-7 * s_max).sum(dtype=torch.int64)
    eps_dt = float(torch.finfo(dep_dtype).eps)
    base_scale = (
        (base_frob_t.to(device=dev, dtype=torch.float64) / frob.clamp_min(1e-30)).clamp_min(1.0)
        if base_frob_t is not None
        else torch.ones((), device=dev, dtype=torch.float64)
    )
    dt_tol = torch.maximum(torch.full((), 1e-7, device=dev, dtype=torch.float64), 8.0 * eps_dt * base_scale)
    r_dt = (sig > dt_tol * s_max).sum(dtype=torch.int64)
    zero_i = torch.zeros((), device=dev, dtype=torch.int64)
    is_nz = frob > 1e-15
    r7_out = torch.where(is_nz, r_1e7, zero_i)
    rdt_out = torch.where(is_nz, r_dt, zero_i)
    if not return_spectrum:
        return frob, r7_out, rdt_out, ok_s
    spec_err = torch.zeros((), device=dev, dtype=torch.float64)
    tail_ratio = torch.zeros((), device=dev, dtype=torch.float64)
    if target_sigmas is not None and int(target_sigmas.shape[0]) > 0:
        r_t = int(target_sigmas.shape[0])
        t_sig = target_sigmas.to(device=dev, dtype=torch.float64)
        s_pad = torch.zeros((r_t,), device=dev, dtype=torch.float64)
        r_c = min(r_t, int(sig.shape[0]))
        s_pad[:r_c] = sig[:r_c]
        t_norm = torch.sqrt(t_sig.square().sum().clamp_min(1e-300))
        spec_err = torch.sqrt((s_pad - t_sig).square().sum().clamp_min(0.0)) / t_norm
        tail_sq = (
            sig[r_c:].square().sum() if int(sig.shape[0]) > r_c else torch.zeros((), device=dev, dtype=torch.float64)
        )
        tail_ratio = torch.sqrt(tail_sq.clamp_min(0.0)) / frob.clamp_min(1e-300)
    return frob, r7_out, rdt_out, spec_err, tail_ratio, ok_s
