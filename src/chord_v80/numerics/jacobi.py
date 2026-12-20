# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 symmetric eigensolvers: Householder+Triton QR, cyclic Jacobi, Lanczos, and Block-Krylov.

Zero ``torch.linalg.eigh`` / ``torch.linalg.svd`` calls and zero host syncs; works identically
under CPU, CUDA (with ``torch.cuda.CUDAGraph`` 1-replay dispatch), and ``FakeTensorMode(device="cuda:0")``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.triton_eigh import (
    can_use_cuda_triton,
    replay_or_capture_cuda_graph,
    triton_householder_eigh_unit_f64,
)

_LANCZOS_GRAPH_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}
_TOPK_GRAPH_CACHE: dict[tuple[int, int, int, int, str], dict[str, Any]] = {}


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
def _scale_symmetrize_f64(
    sym_mat: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Scale-normalize symmetric ``[n, n]`` FP64 input into unit range with symmetry diagnostics."""
    a64 = sym_mat.detach().to(dtype=torch.float64)
    dev = a64.device
    in_fin = torch.isfinite(a64).all()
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
    return a_u, safe_scale, has_scale, scale_ok, sym_err_u, in_fin


@torch.no_grad()
def jacobi_eigh_f64(
    sym_mat: Tensor,
    *,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
    use_cuda_graph: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Scale-normalized pure-device FP64 symmetric eigensolver returning ``(evals, evecs, ok, eig_res, orth_err)``.

    For ``n >= 32`` on real CUDA, dispatches automatically to the 1-graph-replay Blocked WY
    Householder + Resident Triton implicit Wilkinson-shift QR megakernel (exact cubic convergence
    even on deflated / clustered residual Grams, zero ``linalg.eigh``).
    """
    if sym_mat.ndim != 2 or sym_mat.shape[0] != sym_mat.shape[1]:
        raise ValueError(f"sym_mat must be square 2D [n, n], got {tuple(sym_mat.shape)}")
    a64 = sym_mat.detach().to(dtype=torch.float64)
    n = int(a64.shape[0])
    dev = a64.device
    if n == 0:
        in_fin = torch.isfinite(a64).all()
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((0, 0), device=dev, dtype=torch.float64),
            in_fin,
            z0,
            z0,
        )

    a_u, safe_scale, has_scale, scale_ok, sym_err_u, _ = _scale_symmetrize_f64(a64)
    eye_n = torch.eye(n, device=dev, dtype=torch.float64)
    solver_ok = torch.ones((), device=dev, dtype=torch.bool)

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
    elif n >= 8 and can_use_cuda_triton(a_u):
        evals_u, evecs, solver_ok = triton_householder_eigh_unit_f64(a_u, use_cuda_graph=use_cuda_graph)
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
        & solver_ok
        & torch.isfinite(evals).all()
        & torch.isfinite(evecs).all()
        & (sym_err_u <= 1e-8)
        & (eig_res <= float(residual_tol))
        & (orth_err <= float(orth_tol))
    )
    return evals, evecs, ok, eig_res, orth_err


@torch.no_grad()
def _lanczos_lam_max_body_f64(a_u: Tensor, n_steps: int) -> tuple[Tensor, Tensor, Tensor]:
    """Full-reorthogonalized deterministic Lanczos returning ``(lam_max_u, ritz_vec, ritz_res_u)``."""
    n = int(a_u.shape[0])
    dev = a_u.device
    m = min(n, max(1, int(n_steps)))

    # Deterministic seed combining max-diagonal direction + cosine mode so no axis eigenvector is missed
    diag_a = torch.diagonal(a_u)
    idx_ar = torch.arange(n, device=dev, dtype=torch.float64)
    seed_cos = torch.cos((idx_ar + 0.5) * (math.pi / float(n))) + 0.37 * torch.sin((idx_ar + 1.0) * 1.6180339887)
    d_max = diag_a.abs().amax()
    top_dir = (diag_a.abs() >= 0.999999 * d_max).to(dtype=torch.float64)
    v0 = top_dir + 0.25 * seed_cos
    v0 = v0 / torch.sqrt(v0.square().sum().clamp_min(1e-300))

    v_basis = torch.zeros((n, m), device=dev, dtype=torch.float64)
    t_mat = torch.zeros((m, m), device=dev, dtype=torch.float64)
    v_cur = v0
    for j in range(m):
        v_basis[:, j] = v_cur
        w = a_u @ v_cur
        # Twice-applied full modified Gram-Schmidt against V[:, :j+1] for machine-precision orthogonality
        if j > 0:
            v_prev = v_basis[:, :j]
            w = w - v_prev @ (v_prev.transpose(0, 1) @ w)
        alpha_j = torch.dot(v_cur, w)
        w = w - alpha_j * v_cur
        # Second reorthogonalization pass
        v_all_j = v_basis[:, : j + 1]
        h2 = v_all_j.transpose(0, 1) @ w
        w = w - v_all_j @ h2
        alpha_j = alpha_j + h2[j]
        t_mat[j, j] = alpha_j

        if j + 1 < m:
            beta_j = torch.sqrt(w.square().sum().clamp_min(0.0))
            has_b = beta_j > 1e-14
            t_mat[j, j + 1] = torch.where(has_b, beta_j, torch.zeros_like(beta_j))
            t_mat[j + 1, j] = torch.where(has_b, beta_j, torch.zeros_like(beta_j))
            # If Krylov subspace closed early, inject deterministic orthogonal vector
            cand = torch.cos((idx_ar + 0.5) * (math.pi * float(j + 2) / float(n + 1)))
            cand = cand - v_all_j @ (v_all_j.transpose(0, 1) @ cand)
            cand_n = torch.sqrt(cand.square().sum().clamp_min(0.0))
            cand_u = torch.where(cand_n > 1e-14, cand / cand_n.clamp_min(1e-300), torch.zeros_like(cand))
            v_cur = torch.where(has_b, w / beta_j.clamp_min(1e-300), cand_u)

    evals_t, evecs_t, _, _, _ = jacobi_eigh_f64(t_mat, residual_tol=1e-6, orth_tol=1e-6, use_cuda_graph=False)
    lam_u = evals_t[0]
    u_vec = v_basis @ evecs_t[:, 0]
    u_norm = torch.sqrt(u_vec.square().sum().clamp_min(1e-300))
    u_vec = u_vec / u_norm
    res_vec = a_u @ u_vec - lam_u * u_vec
    a_frob = torch.sqrt(a_u.square().sum().clamp_min(1e-300))
    ritz_res = torch.sqrt(res_vec.square().sum().clamp_min(0.0)) / a_frob
    return lam_u, u_vec, ritz_res


@torch.no_grad()
def lanczos_lam_max_f64(
    sym_mat: Tensor,
    *,
    n_steps: int = 64,
    residual_tol: float = 1e-6,
    use_cuda_graph: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Graph-captured pure-device Lanczos solver for the largest eigenvalue ``(lam_max, vec, ok, eig_res)``."""
    if sym_mat.ndim != 2 or sym_mat.shape[0] != sym_mat.shape[1]:
        raise ValueError(f"sym_mat must be square 2D [n, n], got {tuple(sym_mat.shape)}")
    n = int(sym_mat.shape[0])
    dev = sym_mat.device
    if n == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return z0, torch.empty((0,), device=dev, dtype=torch.float64), torch.isfinite(sym_mat).all(), z0

    a_u, safe_scale, has_scale, scale_ok, sym_err_u, _ = _scale_symmetrize_f64(sym_mat)
    m = min(n, max(1, int(n_steps)))
    if use_cuda_graph and can_use_cuda_triton(a_u):
        lam_u, u_vec, ritz_res = replay_or_capture_cuda_graph(
            _LANCZOS_GRAPH_CACHE,
            (n, m, str(dev)),
            lambda mat_in: _lanczos_lam_max_body_f64(mat_in, m),
            (a_u,),
        )
    else:
        lam_u, u_vec, ritz_res = _lanczos_lam_max_body_f64(a_u, m)

    lam = torch.where(has_scale, lam_u * safe_scale, torch.zeros_like(lam_u))
    eig_res = torch.where(has_scale & scale_ok, ritz_res, torch.zeros_like(ritz_res))
    ok = (
        scale_ok
        & torch.isfinite(lam)
        & torch.isfinite(u_vec).all()
        & (sym_err_u <= 1e-8)
        & (eig_res <= float(residual_tol))
    )
    return lam, u_vec, ok, eig_res


@torch.no_grad()
def _orthonormalize_block_f64(x_mat: Tensor, *, ref_scale: Tensor | None = None) -> Tensor:
    """Pure-device branchless twice-applied MGS orthonormalizer for ``[n, q]`` FP64 blocks (0 host syncs).

    When ``ref_scale`` is supplied, columns whose norm after orthogonalization is ``<= 1e-13 * scale``
    (where ``scale = max(max|x_mat|, ref_scale)``) are cleanly zeroed instead of amplifying invariant-subspace
    roundoff into spurious unit directions!
    """
    n, q = int(x_mat.shape[0]), int(x_mat.shape[1])
    dev = x_mat.device
    raw_scale = x_mat.abs().amax()
    scale = raw_scale if ref_scale is None else torch.maximum(raw_scale, ref_scale.to(device=dev, dtype=torch.float64))
    has_s = scale > 0.0
    xs = torch.where(has_s, x_mat / torch.where(has_s, scale, torch.ones_like(scale)), torch.zeros_like(x_mat))
    q_out = torch.zeros((n, q), device=dev, dtype=torch.float64)
    for j in range(q):
        v = xs[:, j]
        if j > 0:
            qp = q_out[:, :j]
            v = v - qp @ (qp.transpose(0, 1) @ v)
            v = v - qp @ (qp.transpose(0, 1) @ v)
        nv = torch.sqrt(v.square().sum().clamp_min(0.0))
        keep = nv > 1e-13
        q_out[:, j] = torch.where(keep, v / nv.clamp_min(1e-300), torch.zeros_like(v))
    return q_out


@torch.no_grad()
def _block_krylov_top_k_body_f64(
    a_u: Tensor,
    k: int,
    block_width: int,
    krylov_steps: int,
    n_restarts: int = 4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic Thick-Restarted Block-Krylov returning ``(evals_u [k], evecs [n, k], ok_sub)``."""
    n = int(a_u.shape[0])
    dev = a_u.device
    b = min(n, max(k, int(block_width)))
    p = max(1, min(int(krylov_steps), max(1, (n // b) - 1)))

    # Deterministic cosine/sine seed basis [n, b]
    row_i = torch.arange(n, device=dev, dtype=torch.float64).unsqueeze(1)
    col_j = torch.arange(b, device=dev, dtype=torch.float64).unsqueeze(0)
    z_seed = torch.cos((row_i + 0.5) * (col_j + 1.0) * (math.pi / float(n + 1))) + 0.17 * torch.sin(
        (row_i + 1.0) * (col_j + 1.5) * 1.234567
    )
    z_cur = _orthonormalize_block_f64(z_seed)

    ev_r = torch.zeros((b,), device=dev, dtype=torch.float64)
    evecs_b = z_cur
    ok_r = torch.ones((), device=dev, dtype=torch.bool)
    for _ in range(max(1, int(n_restarts))):
        blocks: list[Tensor] = [z_cur]
        q_acc = z_cur
        for _ in range(p):
            y_raw = a_u @ z_cur
            y_ref = y_raw.abs().amax().clamp_min(1.0)
            y_blk = y_raw - q_acc @ (q_acc.transpose(0, 1) @ y_raw)
            y_blk = y_blk - q_acc @ (q_acc.transpose(0, 1) @ y_blk)
            z_cur = _orthonormalize_block_f64(y_blk, ref_scale=y_ref)
            blocks.append(z_cur)
            q_acc = torch.cat(blocks, dim=1)

        col_norm_sq = q_acc.square().sum(dim=0)
        alive_col = col_norm_sq > 0.5
        aq = a_u @ q_acc
        rayleigh = 0.5 * (q_acc.transpose(0, 1) @ aq + (q_acc.transpose(0, 1) @ aq).transpose(0, 1))
        dead_diag = torch.diag(
            torch.where(alive_col, torch.zeros_like(col_norm_sq), torch.full_like(col_norm_sq, -float(n) - 10.0))
        )
        ev_all, w_all, ok_step, _, _ = jacobi_eigh_f64(
            rayleigh + dead_diag, residual_tol=1e-6, orth_tol=1e-6, use_cuda_graph=False
        )
        ok_r = ok_r & ok_step
        ev_r = ev_all[:b]
        evecs_b = q_acc @ w_all[:, :b]
        z_cur = evecs_b

    return ev_r[:k], evecs_b[:, :k], ok_r


@torch.no_grad()
def top_k_eigh_f64(
    sym_mat: Tensor,
    k: int,
    *,
    oversample: int | None = None,
    krylov_steps: int = 3,
    n_restarts: int = 4,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
    use_cuda_graph: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Graph-captured pure-device Block-Krylov top-``k`` symmetric eigensolver (zero ``linalg.eigh/svd``).

    Returns ``(evals [k], evecs [n, k], ok, eig_res, orth_err)`` sorted descending. Cleanly shared
    across ``minimax_vocab`` (residual SVDs), ``ooc_streaming`` (tail SVDs at ``d=5120``), and ``calibration``.
    """
    if sym_mat.ndim != 2 or sym_mat.shape[0] != sym_mat.shape[1]:
        raise ValueError(f"sym_mat must be square 2D [n, n], got {tuple(sym_mat.shape)}")
    n = int(sym_mat.shape[0])
    k_eff = int(k)
    if k_eff < 0 or k_eff > n:
        raise ValueError(f"k must satisfy 0 <= k <= n={n}, got {k_eff}")
    dev = sym_mat.device
    if k_eff == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((n, 0), device=dev, dtype=torch.float64),
            torch.isfinite(sym_mat).all(),
            z0,
            z0,
        )

    ov = max(8, min(16, max(8, k_eff))) if oversample is None else max(4, int(oversample))
    b_width = min(n, k_eff + ov)
    if n <= 64 or b_width * 2 >= n:
        ev_f, vc_f, ok_f, res_f, orth_f = jacobi_eigh_f64(sym_mat, residual_tol=residual_tol, orth_tol=orth_tol)
        return ev_f[:k_eff], vc_f[:, :k_eff], ok_f, res_f, orth_f

    a_u, safe_scale, has_scale, scale_ok, sym_err_u, _ = _scale_symmetrize_f64(sym_mat)
    p_steps = max(1, int(krylov_steps))
    n_rst = max(1, int(n_restarts))
    if use_cuda_graph and can_use_cuda_triton(a_u):
        ev_u, vc_k, ok_sub = replay_or_capture_cuda_graph(
            _TOPK_GRAPH_CACHE,
            (n, k_eff, b_width, p_steps, n_rst, str(dev)),
            lambda mat_in: _block_krylov_top_k_body_f64(mat_in, k_eff, b_width, p_steps, n_restarts=n_rst),
            (a_u,),
        )
    else:
        ev_u, vc_k, ok_sub = _block_krylov_top_k_body_f64(a_u, k_eff, b_width, p_steps, n_restarts=n_rst)

    eye_k = torch.eye(k_eff, device=dev, dtype=torch.float64)
    a_frob = torch.sqrt(a_u.square().sum().clamp_min(1e-300))
    res_mat = a_u @ vc_k - vc_k * ev_u.unsqueeze(0)
    eig_res = torch.where(
        has_scale & scale_ok,
        torch.sqrt(res_mat.square().sum().clamp_min(0.0)) / a_frob,
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    orth_err = torch.sqrt((vc_k.transpose(0, 1) @ vc_k - eye_k).square().sum().clamp_min(0.0))
    evals = torch.where(has_scale, ev_u * safe_scale, torch.zeros_like(ev_u))
    ok = (
        scale_ok
        & ok_sub
        & torch.isfinite(evals).all()
        & torch.isfinite(vc_k).all()
        & (sym_err_u <= 1e-8)
        & (eig_res <= float(residual_tol))
        & (orth_err <= float(orth_tol))
    )
    return evals, vc_k, ok, eig_res, orth_err


@torch.no_grad()
def jacobi_svd_f64(
    mat: Tensor,
    *,
    rank: int | None = None,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-device thin SVD ``A ≈ U @ diag(S) @ V^T`` via Gram-matrix eigensolve."""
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
        if n > 64 and k * 3 < n and n_sweeps is None:
            evals, v, ok_e, _, _ = top_k_eigh_f64(gram, k, residual_tol=residual_tol)
            s = torch.sqrt(evals.clamp_min(0.0))
        else:
            evals, v_all, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=n_sweeps, residual_tol=residual_tol)
            s = torch.sqrt(evals[:k].clamp_min(0.0))
            v = v_all[:, :k]
        av = a64 @ v
        pos = s > 1e-15 * s[:1].clamp_min(1e-300)
        safe_s = torch.where(pos, s, torch.ones_like(s))
        u = torch.where(pos.unsqueeze(0), av / safe_s.unsqueeze(0), torch.zeros_like(av))
    else:
        gram = a64 @ a64.transpose(0, 1)
        if m > 64 and k * 3 < m and n_sweeps is None:
            evals, u, ok_e, _, _ = top_k_eigh_f64(gram, k, residual_tol=residual_tol)
            s = torch.sqrt(evals.clamp_min(0.0))
        else:
            evals, u_all, ok_e, _, _ = jacobi_eigh_f64(gram, n_sweeps=n_sweeps, residual_tol=residual_tol)
            s = torch.sqrt(evals[:k].clamp_min(0.0))
            u = u_all[:, :k]
        atu = a64.transpose(0, 1) @ u
        pos = s > 1e-15 * s[:1].clamp_min(1e-300)
        safe_s = torch.where(pos, s, torch.ones_like(s))
        v = torch.where(pos.unsqueeze(0), atu / safe_s.unsqueeze(0), torch.zeros_like(atu))

    ok = ok_e & torch.isfinite(u).all() & torch.isfinite(s).all() & torch.isfinite(v).all()
    return u, s, v, ok
