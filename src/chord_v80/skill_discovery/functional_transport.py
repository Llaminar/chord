# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage B: Lossless byte alignment, exact Procrustes, G-metric rank-r projection & isotropic nulls."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.cholesky_woodbury import spd_cholesky_solve_f64
from chord_v80.numerics.jacobi import jacobi_eigh_f64, jacobi_svd_f64, top_k_eigh_f64
from chord_v80.skill_discovery.byte_align import (
    align_byte_boundary_rows_v80,
    extract_token_raw_bytes_v80,
)

__all__ = [
    "align_byte_boundary_rows_v80",
    "extract_token_raw_bytes_v80",
]


@torch.no_grad()
def _complete_orthonormal_columns_f64(u_mat: Tensor, active_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Rank-revealing pure-device orthonormal completion via twice-projected MGS2 (zero degenerate eigh)."""
    m_rows, k_cols = int(u_mat.shape[0]), int(u_mat.shape[1])
    dev = u_mat.device
    act_f = active_mask.to(torch.float64)
    u_raw = u_mat * act_f.unsqueeze(0)
    # Re-orthonormalize active columns + 1 polar Newton-Schulz refinement (eliminates degenerate I_k drift)
    g_act = u_raw.transpose(0, 1) @ u_raw + torch.diag(1.0 - act_f)
    ev_a, vec_a, ok_a, _, _ = jacobi_eigh_f64(g_act)
    inv_sqrt_a = (vec_a * torch.rsqrt(ev_a.clamp_min(1e-12)).unsqueeze(0)) @ vec_a.transpose(0, 1)
    u_act = (u_raw @ inv_sqrt_a) * act_f.unsqueeze(0)
    eye_k = torch.eye(k_cols, dtype=torch.float64, device=dev)
    g_pol = u_act.transpose(0, 1) @ u_act + torch.diag(1.0 - act_f)
    u_act = (u_act @ (1.5 * eye_k - 0.5 * g_pol)) * act_f.unsqueeze(0)

    # R = I_{m, k} (R^T R = I_k) guarantees >= k - r unit singular values of P_perp R.
    r_seed = torch.eye(m_rows, k_cols, dtype=torch.float64, device=dev)
    w = r_seed - u_act @ (u_act.transpose(0, 1) @ r_seed)
    w = w - u_act @ (u_act.transpose(0, 1) @ w)
    w = w.index_select(1, torch.argsort((w * w).sum(dim=0), descending=True))
    q_w, act_w, _ = _mgs2_col_basis_f64(w, tol_rel=1e-7)
    q_w = q_w - u_act @ (u_act.transpose(0, 1) @ q_w)
    q_w = q_w - u_act @ (u_act.transpose(0, 1) @ q_w)
    q_n = torch.sqrt((q_w * q_w).sum(dim=0).clamp_min(0.0)).clamp_min(1e-300)
    q_w = torch.where(act_w.unsqueeze(0), q_w / q_n.unsqueeze(0), torch.zeros_like(q_w))
    p_ord = torch.argsort(act_w.to(torch.int64), descending=True, stable=True)
    q_pk, act_pk = q_w.index_select(1, p_ord), act_w.index_select(0, p_ord)
    inact = ~active_mask
    fill_slot = (torch.cumsum(inact.to(torch.int64), dim=0) - 1).clamp(0, k_cols - 1)
    u_full = torch.where(active_mask.unsqueeze(0), u_act, q_pk.index_select(1, fill_slot))
    ok_p = torch.where(inact, act_pk.index_select(0, fill_slot), torch.ones_like(inact)).all()

    orth_err = torch.sqrt(((u_full.transpose(0, 1) @ u_full - eye_k) ** 2).sum().clamp_min(0.0))
    return u_full, ok_a & ok_p & torch.isfinite(u_full).all() & (orth_err <= 1e-8)


@torch.no_grad()
def _exact_or_topk_svd_f64(
    mat: Tensor, *, rank: int, exact_gram_dim_limit: int = 2048
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Thin rank-``r`` FP64 SVD using exact ``jacobi_eigh_f64`` when ``min(m, n) <= exact_gram_dim_limit``."""
    if min(int(mat.shape[0]), int(mat.shape[1])) <= int(exact_gram_dim_limit):
        u_all, s_all, v_all, ok = jacobi_svd_f64(mat, rank=None)
        return u_all[:, :rank], s_all[:rank], v_all[:, :rank], ok
    return jacobi_svd_f64(mat, rank=rank)


@torch.no_grad()
def _principal_angles_from_matrices_f64(a_mat: Tensor, b_mat: Tensor, *, max_k: int) -> tuple[Tensor, Tensor, Tensor]:
    """Compute canonical cosines & principal angles between column spaces of ``a_mat`` and ``b_mat``."""
    k_eff = max(1, min(int(max_k), int(a_mat.shape[0]), int(a_mat.shape[1]), int(b_mat.shape[1])))
    ua, sa, _, ok_a = _exact_or_topk_svd_f64(a_mat, rank=k_eff)
    ub, sb, _, ok_b = _exact_or_topk_svd_f64(b_mat, rank=k_eff)
    ma = (sa > 1e-10 * sa[0].clamp_min(1e-30)).to(torch.float64)
    mb = (sb > 1e-10 * sb[0].clamp_min(1e-30)).to(torch.float64)
    cross = (ua * ma.unsqueeze(0)).transpose(0, 1) @ (ub * mb.unsqueeze(0))
    _, s_c, _, ok_c = jacobi_svd_f64(cross, rank=k_eff)
    cos_vals = s_c.clamp(0.0, 1.0)
    return cos_vals, torch.acos(cos_vals), ok_a & ok_b & ok_c


@torch.no_grad()
def fit_uncontaminated_alignment_v80(
    h_base: Tensor,
    h_recip: Tensor,
    *,
    method: str = "procrustes",
    ridge_reg: float = 1e-3,
    cca_rank: int | None = None,
    center: bool = True,
) -> dict[str, Any]:
    """Fit B->R coordinate map strictly on Base & pristine Recipient activations.

    For ``"procrustes"``, maximizes cross-correlation ``tr(Q_orth^T H_B^T H_R)`` over semi-orthogonal
    ``Q_orth`` (rank-revealing orthonormal completion) and exports ``q_orth`` and scalar RMS gain
    ``scale_ratio`` separately alongside ``q_mat = q_orth * scale_ratio``.
    """
    if h_base.ndim != 2 or h_recip.ndim != 2 or h_base.shape[0] != h_recip.shape[0]:
        raise ValueError(f"Expected matching row counts, got {tuple(h_base.shape)} vs {tuple(h_recip.shape)}")
    if h_base.device != h_recip.device:
        raise ValueError(f"Device mismatch: {h_base.device} vs {h_recip.device}")
    if method not in ("procrustes", "ridge", "cca_svd"):
        raise ValueError(f"Unsupported alignment method: {method!r}")

    hb = h_base.to(torch.float64)
    hr = h_recip.to(torch.float64)
    dev = hb.device
    d_b, d_r = int(hb.shape[1]), int(hr.shape[1])

    mu_b = hb.mean(dim=0, keepdim=True) if center else torch.zeros((1, d_b), dtype=torch.float64, device=dev)
    mu_r = hr.mean(dim=0, keepdim=True) if center else torch.zeros((1, d_r), dtype=torch.float64, device=dev)
    hb_c = hb - mu_b
    hr_c = hr - mu_r

    hb_rms = torch.sqrt((hb_c * hb_c).mean().clamp_min(1e-30))
    hr_rms = torch.sqrt((hr_c * hr_c).mean().clamp_min(1e-30))
    scale_ratio = hr_rms / hb_rms

    if method == "procrustes":
        cross = (hb_c * scale_ratio).transpose(0, 1) @ hr_c
        r_min = min(d_b, d_r)
        u_m, s_m, v_m, ok = jacobi_svd_f64(cross, rank=r_min)
        pos = s_m > 1e-6 * s_m[:1].clamp_min(1e-30)
        if d_b >= d_r:
            u_m, ok_c = _complete_orthonormal_columns_f64(u_m, pos)
        else:
            v_m, ok_c = _complete_orthonormal_columns_f64(v_m, pos)
        q_orth = u_m @ v_m.transpose(0, 1)
        q_mat = q_orth * scale_ratio
        eye_min = torch.eye(r_min, dtype=torch.float64, device=dev)
        gram_q = q_orth.transpose(0, 1) @ q_orth if d_b >= d_r else q_orth @ q_orth.transpose(0, 1)
        orth_err = torch.sqrt(((gram_q - eye_min) ** 2).sum().clamp_min(0.0))
        canon_corrs, p_angles, ok_ang = _principal_angles_from_matrices_f64(hb_c @ q_mat, hr_c, max_k=min(16, r_min))
        ok = ok & ok_c & ok_ang & (orth_err <= 1e-8) & torch.isfinite(q_mat).all()
    elif method == "ridge":
        gram_b = hb_c.transpose(0, 1) @ hb_c + float(ridge_reg) * torch.eye(d_b, dtype=torch.float64, device=dev)
        rhs = hb_c.transpose(0, 1) @ hr_c
        q_mat, ok = spd_cholesky_solve_f64(gram_b, rhs)
        q_orth = q_mat
        orth_err = torch.zeros((), dtype=torch.float64, device=dev)
        canon_corrs, p_angles, ok_ang = _principal_angles_from_matrices_f64(
            hb_c @ q_mat, hr_c, max_k=min(16, d_b, d_r)
        )
        ok = ok & ok_ang & torch.isfinite(q_mat).all()
    else:
        r_cca = min(d_b, d_r) if cca_rank is None else max(1, min(int(cca_rank), d_b, d_r))
        gb = hb_c.transpose(0, 1) @ hb_c + float(ridge_reg) * torch.eye(d_b, dtype=torch.float64, device=dev)
        gr = hr_c.transpose(0, 1) @ hr_c + float(ridge_reg) * torch.eye(d_r, dtype=torch.float64, device=dev)
        eb, vb, ok_b, _, _ = jacobi_eigh_f64(gb)
        er, vr, ok_r, _, _ = jacobi_eigh_f64(gr)
        inv_sb = torch.rsqrt(eb.clamp_min(float(ridge_reg)))
        inv_sr = torch.rsqrt(er.clamp_min(float(ridge_reg)))
        sqrt_sr = torch.sqrt(er.clamp_min(float(ridge_reg)))
        wh_b = (vb * inv_sb.unsqueeze(0)) @ vb.transpose(0, 1)
        wh_r = (vr * inv_sr.unsqueeze(0)) @ vr.transpose(0, 1)
        dewh_r = (vr * sqrt_sr.unsqueeze(0)) @ vr.transpose(0, 1)
        m_cca = wh_b @ (hb_c.transpose(0, 1) @ hr_c) @ wh_r
        u_c, s_c, v_c, ok_s = _exact_or_topk_svd_f64(m_cca, rank=r_cca)
        q_mat = (wh_b @ u_c) @ (s_c.unsqueeze(1) * v_c.transpose(0, 1)) @ dewh_r
        q_orth = q_mat
        canon_corrs = s_c.clamp(0.0, 1.0)
        p_angles = torch.acos(canon_corrs)
        orth_err = torch.zeros((), dtype=torch.float64, device=dev)
        ok = ok_b & ok_r & ok_s & torch.isfinite(q_mat).all()

    pred = hb_c @ q_mat
    err_sq = ((pred - hr_c) ** 2).sum()
    tgt_sq = (hr_c * hr_c).sum()
    safe_tgt = torch.where(tgt_sq > 0.0, tgt_sq, torch.ones_like(tgt_sq))
    recon_rel_err = torch.where(tgt_sq > 0.0, torch.sqrt((err_sq / safe_tgt).clamp_min(0.0)), torch.zeros_like(err_sq))

    return {
        "method": method,
        "q_mat": q_mat,
        "q_orth": q_orth,
        "mu_base": mu_b,
        "mu_recip": mu_r,
        "scale_ratio": scale_ratio,
        "orth_err": orth_err,
        "recon_rel_err": recon_rel_err,
        "canonical_corrs": canon_corrs,
        "principal_angles_rad": p_angles,
        "ok": ok,
    }


@torch.no_grad()
def evaluate_alignment_heldout_v80(
    alignment: dict[str, Any],
    h_base_val: Tensor,
    h_recip_val: Tensor,
) -> dict[str, Tensor]:
    """Evaluate a frozen ``B->R`` alignment map on unseen ``internal_val_diag`` activations."""
    hb = h_base_val.to(torch.float64) - alignment["mu_base"].to(device=h_base_val.device, dtype=torch.float64)
    hr = h_recip_val.to(torch.float64) - alignment["mu_recip"].to(device=h_recip_val.device, dtype=torch.float64)
    q_mat = alignment["q_mat"].to(device=h_base_val.device, dtype=torch.float64)
    pred = hb @ q_mat
    err_sq = ((pred - hr) ** 2).sum()
    tgt_sq = (hr * hr).sum()
    safe_tgt = torch.where(tgt_sq > 0.0, tgt_sq, torch.ones_like(tgt_sq))
    rel_err = torch.where(tgt_sq > 0.0, torch.sqrt((err_sq / safe_tgt).clamp_min(0.0)), torch.zeros_like(err_sq))
    cos_vals, p_angles, ok = _principal_angles_from_matrices_f64(pred, hr, max_k=min(16, int(hr.shape[1])))
    return {
        "heldout_recon_rel_err": rel_err,
        "heldout_canonical_corrs": cos_vals,
        "heldout_principal_angles_rad": p_angles,
        "ok": ok & torch.isfinite(rel_err),
    }


@torch.no_grad()
def _mgs2_col_basis_f64(x64: Tensor, *, tol_rel: float = 1e-12) -> tuple[Tensor, Tensor, Tensor]:
    """Two-pass Modified Gram-Schmidt column basis without squaring ``cond(X)`` (B08, FakeCUDA-pure)."""
    m_rows, d_cols = int(x64.shape[0]), int(x64.shape[1])
    dev = x64.device
    col_norms = torch.sqrt((x64 * x64).sum(dim=0).clamp_min(0.0))
    scale_ref = col_norms.amax().clamp_min(1e-30)
    thresh = float(tol_rel) * scale_ref

    q_mat = torch.zeros((m_rows, d_cols), dtype=torch.float64, device=dev)
    act_list: list[Tensor] = []
    nz_res_list: list[Tensor] = []
    for j in range(d_cols):
        v = x64[:, j]
        if j > 0:
            q_prev = q_mat[:, :j]
            v = v - q_prev @ (q_prev.transpose(0, 1) @ v)
            v = v - q_prev @ (q_prev.transpose(0, 1) @ v)
        max_abs_v = v.abs().amax()
        nrm = torch.sqrt((v * v).sum().clamp_min(0.0))
        keep = nrm > thresh
        q_mat[:, j] = torch.where(keep, v / nrm.clamp_min(1e-300), torch.zeros_like(v))
        act_list.append(keep)
        nz_res_list.append(max_abs_v > 0.0)
    act_mask = torch.stack(act_list, dim=0)
    nz_res_mask = torch.stack(nz_res_list, dim=0)
    # B08: Detect discarded nonzero residuals via |v|_inf > 0.0 (immune to FP64 squaring underflow!)
    rank_truncated = ((~act_mask) & nz_res_mask).any()
    return q_mat, act_mask, rank_truncated


@torch.no_grad()
def decompose_fixed_feature_obstruction_v80(
    x_feat: Tensor,
    y_target: Tensor,
    *,
    ranks: Sequence[int] = (4, 8, 16, 32, 64),
    row_weights: Tensor | None = None,
    w_fitted: Tensor | None = None,
    tol_rel: float = 1e-12,
    pyth_tol: float = 1e-6,
) -> dict[str, Any]:
    """Exact certified decomposition of rank-``r`` fixed-feature approximation error (B08).

    Uses two-pass Modified Gram-Schmidt directly on ``X`` (never squaring ``cond(X)`` via
    ``X^T X``), distinguishes numerical-rank-truncated vs unrestricted lower bounds, and
    fails closed (``ok=False``) if any supplied feasible fit violates ``e_fit >= e_access - 1e-6``.
    """
    if x_feat.ndim != 2 or y_target.ndim != 2 or x_feat.shape[0] != y_target.shape[0]:
        raise ValueError(f"Expected 2D X, Y with matching rows, got {tuple(x_feat.shape)} vs {tuple(y_target.shape)}")
    if x_feat.device != y_target.device:
        raise ValueError(f"Device mismatch: {x_feat.device} vs {y_target.device}")

    x64 = x_feat.to(torch.float64)
    y64 = y_target.to(torch.float64)
    dev = x64.device
    if row_weights is not None:
        if row_weights.ndim != 1 or row_weights.shape[0] != x64.shape[0]:
            raise ValueError(f"row_weights must be 1D [{x64.shape[0]}], got {tuple(row_weights.shape)}")
        sw = torch.sqrt(row_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)).unsqueeze(1)
        x64 = x64 * sw
        y64 = y64 * sw

    y_sq = (y64 * y64).sum()
    safe_y = torch.where(y_sq > 0.0, y_sq, torch.ones_like(y_sq))

    u_orth, act_mask, rank_truncated = _mgs2_col_basis_f64(x64, tol_rel=tol_rel)
    g_check = u_orth.transpose(0, 1) @ u_orth - torch.diag(act_mask.to(torch.float64))
    orth_err = torch.sqrt((g_check * g_check).sum().clamp_min(0.0))

    y_proj = u_orth @ (u_orth.transpose(0, 1) @ y64)
    y_perp = y64 - y_proj

    access_sq = (y_perp * y_perp).sum()
    e_access = torch.where(y_sq > 0.0, access_sq / safe_y, torch.zeros_like(y_sq))

    _, s_py, _, ok_py = jacobi_svd_f64(y_proj)
    s_py_sq = (s_py.clamp_min(0.0)) ** 2
    n_s = int(s_py_sq.numel())
    e_rank: dict[int, Tensor] = {}
    for r_val in ranks:
        r_i = int(r_val)
        tail_sq = s_py_sq[r_i:].sum() if r_i < n_s else torch.zeros_like(y_sq)
        e_rank[r_i] = torch.where(y_sq > 0.0, tail_sq / safe_y, torch.zeros_like(y_sq))

    pyth_err = (y_sq - (access_sq + s_py_sq.sum())).abs() / safe_y
    ok = ok_py & torch.isfinite(pyth_err) & (pyth_err <= float(pyth_tol)) & (orth_err <= 1e-8)

    out: dict[str, Any] = {
        "e_access": e_access,
        "e_rank": e_rank,
        "y_norm_sq": y_sq,
        "pythagorean_rel_err": pyth_err,
        "basis_orth_err": orth_err,
        "numerical_rank_truncated": rank_truncated,
        "is_unrestricted_lower_bound": ~rank_truncated,
        "singular_values_proj": s_py,
        "ok": ok,
    }
    if w_fitted is not None:
        if w_fitted.shape != (int(x64.shape[1]), int(y64.shape[1])):
            raise ValueError(f"w_fitted shape {tuple(w_fitted.shape)} != ({x64.shape[1]}, {y64.shape[1]})")
        res = x64 @ w_fitted.to(device=dev, dtype=torch.float64) - y64
        fit_sq = (res * res).sum()
        e_fit = torch.where(y_sq > 0.0, fit_sq / safe_y, torch.zeros_like(y_sq))
        fit_excess = e_fit - e_access
        # Reject materially negative fit_excess (false lower bound!)
        out["e_fit"] = e_fit
        out["e_fit_excess"] = fit_excess
        out["e_fit_excess_by_rank"] = {r_i: e_fit - (e_access + er_t) for r_i, er_t in e_rank.items()}
        out["ok"] = out["ok"] & torch.isfinite(e_fit) & (fit_excess >= -float(pyth_tol))
    return out


@torch.no_grad()
def compute_history_twin_obstruction_v80(
    x_a: Tensor,
    x_b: Tensor,
    y_a: Tensor,
    y_b: Tensor,
    *,
    lip_bound_l: float,
    w_fitted: Tensor | None = None,
) -> dict[str, Tensor]:
    """Evaluate exact history-twin readout lower bound ``0.5 * [||y_a-y_b|| - L||x_a-x_b||]_+^2``."""
    if x_a.shape != x_b.shape or y_a.shape != y_b.shape or x_a.shape[0] != y_a.shape[0]:
        raise ValueError("x_a/x_b and y_a/y_b must be 2D tensors with matching batch and feature dims")
    if lip_bound_l < 0.0:
        raise ValueError(f"lip_bound_l must be >= 0, got {lip_bound_l}")

    xa64, xb64 = x_a.to(torch.float64), x_b.to(torch.float64)
    ya64, yb64 = y_a.to(torch.float64), y_b.to(torch.float64)
    dx = torch.sqrt(((xa64 - xb64) ** 2).sum(dim=-1).clamp_min(0.0))
    dy = torch.sqrt(((ya64 - yb64) ** 2).sum(dim=-1).clamp_min(0.0))
    gap = (dy - float(lip_bound_l) * dx).clamp_min(0.0)
    lb = 0.5 * gap * gap
    out: dict[str, Tensor] = {
        "dx_norm": dx,
        "dy_norm": dy,
        "lower_bound_per_pair": lb,
        "mean_lower_bound": lb.mean(),
        "obstructed_pair_frac": (gap > 0.0).to(torch.float64).mean(),
    }
    if w_fitted is not None:
        w64 = w_fitted.to(device=xa64.device, dtype=torch.float64)
        sum_sq = ((xa64 @ w64 - ya64) ** 2).sum(dim=-1) + ((xb64 @ w64 - yb64) ** 2).sum(dim=-1)
        out["actual_pair_err_sq"] = sum_sq
        out["bound_certified_all"] = (sum_sq + 1e-10 >= lb).all()
    return out


@torch.no_grad()
def fit_rank_r_protected_projection_v80(
    x_code: Tensor,
    y_code: Tensor,
    x_prose: Tensor,
    *,
    rank: int = 16,
    input_subspace_dim: int = 128,
    lambda_prose: float = 1.0,
    rho: float = 1e-2,
    row_weights: Tensor | None = None,
    prose_row_weights: Tensor | None = None,
    obstruction_ranks: Sequence[int] = (4, 8, 16, 32, 64),
    exact_gram_dim_limit: int = 2048,
) -> dict[str, Any]:
    """Exact ``G``-metric rank-``r`` protected projection ``M_r* = G^{-1/2} [G^{-1/2} C]_r`` (B07)."""
    if x_code.ndim != 2 or y_code.ndim != 2 or x_prose.ndim != 2:
        raise ValueError("x_code, y_code, and x_prose must all be 2D tensors")
    if x_code.shape[0] != y_code.shape[0] or x_code.shape[1] != x_prose.shape[1]:
        raise ValueError("Mismatched rows or feature dimensions across x_code, y_code, x_prose")
    if float(rho) <= 0.0:
        raise ValueError(f"rho must be > 0, got {rho}")

    xc, yc, xp = x_code.to(torch.float64), y_code.to(torch.float64), x_prose.to(torch.float64)
    dev = xc.device
    d_in, d_out = int(xc.shape[1]), int(yc.shape[1])

    if row_weights is not None:
        sw = torch.sqrt(row_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)).unsqueeze(1)
        xc, yc = xc * sw, yc * sw
    if prose_row_weights is not None:
        swp = torch.sqrt(prose_row_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)).unsqueeze(1)
        xp = xp * swp

    k_sub = max(1, min(int(input_subspace_dim), d_in))
    n_tot = int(xc.shape[0]) + int(xp.shape[0])
    if d_in <= int(exact_gram_dim_limit):
        gram_total = xc.transpose(0, 1) @ xc + float(lambda_prose) * (xp.transpose(0, 1) @ xp)
        _evals, u_all, ok_sub, _, _ = jacobi_eigh_f64(gram_total)
        u_sub = u_all[:, :k_sub]
    elif 0 < n_tot <= int(exact_gram_dim_limit):
        x_stack = torch.cat([xc, math.sqrt(float(lambda_prose)) * xp], dim=0)
        _ev_d, u_d, ok_d, _, _ = jacobi_eigh_f64(x_stack @ x_stack.transpose(0, 1))
        k_take = min(k_sub, n_tot)
        v_raw = x_stack.transpose(0, 1) @ u_d[:, :k_take]
        q_v, act_v, _ = _mgs2_col_basis_f64(v_raw, tol_rel=1e-12)
        v_init = torch.zeros((d_in, k_sub), dtype=torch.float64, device=dev)
        act_init = torch.zeros((k_sub,), dtype=torch.bool, device=dev)
        v_init[:, :k_take], act_init[:k_take] = q_v, act_v
        u_sub, ok_comp = _complete_orthonormal_columns_f64(v_init, act_init)
        ok_sub = ok_d & ok_comp
    else:
        gram_total = xc.transpose(0, 1) @ xc + float(lambda_prose) * (xp.transpose(0, 1) @ xp)
        _evals, u_sub, ok_sub, _, _ = top_k_eigh_f64(gram_total, k_sub)

    zc, zp = xc @ u_sub, xp @ u_sub
    g_mat = (
        zc.transpose(0, 1) @ zc
        + float(lambda_prose) * (zp.transpose(0, 1) @ zp)
        + float(rho) * torch.eye(k_sub, dtype=torch.float64, device=dev)
    )
    c_mat = zc.transpose(0, 1) @ yc

    # Exact G-metric reduced-rank regression: M_r* = G^{-1/2} [G^{-1/2} C]_r
    ev_g, vec_g, ok_g, _, _ = jacobi_eigh_f64(g_mat)
    spd_ok = ok_g & (ev_g.amin() > 0.0) & torch.isfinite(ev_g).all()
    g_inv_half = (vec_g * torch.rsqrt(ev_g.clamp_min(1e-30)).unsqueeze(0)) @ vec_g.transpose(0, 1)
    t_mat = g_inv_half @ c_mat

    r_eff = max(1, min(int(rank), k_sub, d_out))
    u_t, s_t, v_t, ok_svd = _exact_or_topk_svd_f64(t_mat, rank=r_eff, exact_gram_dim_limit=exact_gram_dim_limit)
    m_rank_r = g_inv_half @ ((u_t * s_t.unsqueeze(0)) @ v_t.transpose(0, 1))

    # Rebalance into exact Frobenius-equal factors: ||factor_a||_F == ||factor_b||_F
    u_b, s_b, v_b, ok_bal = _exact_or_topk_svd_f64(m_rank_r, rank=r_eff, exact_gram_dim_limit=exact_gram_dim_limit)
    sqrt_s = torch.sqrt(s_b.clamp_min(0.0))
    factor_a = u_b * sqrt_s.unsqueeze(0)
    factor_b = v_b * sqrt_s.unsqueeze(0)
    m_rebal = factor_a @ factor_b.transpose(0, 1)
    w_full = u_sub @ m_rebal

    obs_ranks = tuple(sorted({int(r) for r in obstruction_ranks} | {r_eff}))
    obs_proj = decompose_fixed_feature_obstruction_v80(zc, yc, ranks=obs_ranks, w_fitted=m_rebal)
    prose_leak_sq = ((zp @ m_rebal) ** 2).sum()
    obj_val = ((zc @ m_rebal - yc) ** 2).sum() + float(lambda_prose) * prose_leak_sq + float(rho) * (m_rebal**2).sum()

    return {
        "u_sub": u_sub,
        "factor_a": factor_a,
        "factor_b": factor_b,
        "m_rank_r": m_rebal,
        "w_full": w_full,
        "singular_values": s_b,
        "fitted_rank": r_eff,
        "weighted_objective": obj_val,
        "obstruction_projected": obs_proj,
        "prose_leak_sq": prose_leak_sq,
        "ok": ok_sub & spd_ok & ok_svd & ok_bal & obs_proj["ok"] & torch.isfinite(m_rebal).all(),
    }


@torch.no_grad()
def build_donor_independent_zero_init_v80(
    k_sub: int, d_out: int, rank: int, *, seed: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Donor-independent seeded LoRA init for Arms G & C (zero donor leakage into Step-1 B grad)."""
    from torch._subclasses.fake_tensor import FakeTensor

    gen: torch.Generator | None = None
    if device.type != "meta":
        probe = torch.empty((), device=device)
        if not isinstance(probe, FakeTensor):
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))
    scale = (1.0 / max(1, int(k_sub))) ** 0.5
    factor_a = torch.randn((int(k_sub), int(rank)), generator=gen, device=device, dtype=torch.float64) * scale
    factor_b = torch.zeros((int(d_out), int(rank)), device=device, dtype=torch.float64)
    return factor_a, factor_b


@torch.no_grad()
def build_matched_orthogonal_null_v80(
    factor_a: Tensor,
    factor_b: Tensor,
    *,
    u_sub: Tensor,
    x_cal: Tensor,
    seed: int,
    rms_tol: float = 0.05,
) -> dict[str, Any]:
    """Genuinely isotropic Haar-uniform Gram-preserving matched orthogonal null (B09)."""
    from torch._subclasses.fake_tensor import FakeTensor

    a64, b64 = factor_a.to(torch.float64), factor_b.to(torch.float64)
    u64, xc64 = u_sub.to(torch.float64), x_cal.to(torch.float64)
    dev = b64.device
    d_out, r_eff = int(b64.shape[0]), int(b64.shape[1])

    _u_b, s_b, v_b, ok_b = jacobi_svd_f64(b64, rank=r_eff)

    gen: torch.Generator | None = None
    if not isinstance(b64, FakeTensor):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
    g_rand = torch.randn((d_out, r_eff), generator=gen, device=dev, dtype=torch.float64)
    ev_n, vec_n, ok_n, _, _ = jacobi_eigh_f64(g_rand.transpose(0, 1) @ g_rand)
    u_null = g_rand @ ((vec_n * torch.rsqrt(ev_n.clamp_min(1e-30)).unsqueeze(0)) @ vec_n.transpose(0, 1))
    b_null = (u_null * s_b.clamp_min(0.0).unsqueeze(0)) @ v_b.transpose(0, 1)

    gram_err = torch.sqrt(((b_null.transpose(0, 1) @ b_null - b64.transpose(0, 1) @ b64) ** 2).sum().clamp_min(0.0))
    b_frob_sq = (b64 * b64).sum()
    overlap_cos = torch.where(
        b_frob_sq > 0.0,
        (b_null * b64).sum().abs() / b_frob_sq.clamp_min(1e-30),
        torch.zeros_like(b_frob_sq),
    )

    z_cal = xc64 @ u64
    out_orig = (z_cal @ a64) @ b64.transpose(0, 1)
    out_null = (z_cal @ a64) @ b_null.transpose(0, 1)
    rms_orig = torch.sqrt((out_orig * out_orig).mean().clamp_min(0.0))
    rms_null = torch.sqrt((out_null * out_null).mean().clamp_min(0.0))
    safe_rms = torch.where(rms_orig > 0.0, rms_orig, torch.ones_like(rms_orig))
    rel_rms_diff = torch.where(rms_orig > 0.0, (rms_null - rms_orig).abs() / safe_rms, torch.zeros_like(rms_orig))

    m_orig, m_null = a64 @ b64.transpose(0, 1), a64 @ b_null.transpose(0, 1)
    frob_orig = torch.sqrt((m_orig * m_orig).sum().clamp_min(0.0))
    frob_null = torch.sqrt((m_null * m_null).sum().clamp_min(0.0))
    safe_f = torch.where(frob_orig > 0.0, frob_orig, torch.ones_like(frob_orig))
    rel_frob_diff = torch.where(frob_orig > 0.0, (frob_null - frob_orig).abs() / safe_f, torch.zeros_like(frob_orig))

    # Validate preservation after BF16 deployment cast as well
    out_orig_bf = ((z_cal.to(torch.bfloat16) @ a64.to(torch.bfloat16)) @ b64.to(torch.bfloat16).transpose(0, 1)).to(
        torch.float64
    )
    out_null_bf = ((z_cal.to(torch.bfloat16) @ a64.to(torch.bfloat16)) @ b_null.to(torch.bfloat16).transpose(0, 1)).to(
        torch.float64
    )
    rms_obf = torch.sqrt((out_orig_bf * out_orig_bf).mean().clamp_min(0.0))
    rms_nbf = torch.sqrt((out_null_bf * out_null_bf).mean().clamp_min(0.0))
    bf16_rel_rms = torch.where(
        rms_obf > 0.0, (rms_nbf - rms_obf).abs() / torch.where(rms_obf > 0.0, rms_obf, torch.ones_like(rms_obf)),
        torch.zeros_like(rms_obf),
    )

    ok_all = ok_b & ok_n & (gram_err <= 1e-8) & torch.isfinite(b_null).all()
    rms_matched = (rel_rms_diff <= float(rms_tol)) & (bf16_rel_rms <= float(rms_tol)) & ok_all
    return {
        "factor_a": a64,
        "factor_b": b_null,
        "u_null": u_null,
        "gram_err": gram_err,
        "directional_overlap_cos": overlap_cos,
        "rms_orig": rms_orig,
        "rms_null": rms_null,
        "rel_rms_diff": rel_rms_diff,
        "bf16_rel_rms_diff": bf16_rel_rms,
        "rel_frob_diff": rel_frob_diff,
        "rms_matched": rms_matched,
        "ok": ok_all,
    }


@torch.no_grad()
def cross_lora_subspace_baseline_v80(
    w_base_src: Tensor,
    w_delta_src: Tensor,
    w_base_tgt: Tensor,
    *,
    rank: int = 16,
) -> dict[str, Tensor]:
    """Data-free SVD subspace-projection baseline (note: singular-vector sign gauge is unfixed)."""
    if w_base_src.ndim != 2 or w_delta_src.ndim != 2 or w_base_tgt.ndim != 2:
        raise ValueError("All Cross-LoRA matrices must be 2D")
    if w_base_src.shape != w_delta_src.shape:
        raise ValueError(f"Source base/delta mismatch: {tuple(w_base_src.shape)} vs {tuple(w_delta_src.shape)}")

    ws, ds, wt = w_base_src.to(torch.float64), w_delta_src.to(torch.float64), w_base_tgt.to(torch.float64)
    r_align = max(1, min(int(rank), int(ws.shape[0]), int(ws.shape[1]), int(wt.shape[0]), int(wt.shape[1])))
    u_s, _, v_s, ok_s = _exact_or_topk_svd_f64(ws, rank=r_align)
    u_t, _, v_t, ok_t = _exact_or_topk_svd_f64(wt, rank=r_align)
    core = u_s.transpose(0, 1) @ ds @ v_s
    return {"delta_tgt": u_t @ core @ v_t.transpose(0, 1), "core_subspace": core, "ok": ok_s & ok_t}
