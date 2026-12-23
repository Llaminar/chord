# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Self-contained pure-device FP64 linear algebra, coarsened KL/TV & safe scalar helpers."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

__all__ = [
    "binary_entropy_bits_v80",
    "coarsened_topk_kl_tv_f64_v80",
    "extract_bool_v80",
    "extract_float_v80",
    "has_duplicate_ids_2d_v80",
    "safe_norm_f64_v80",
    "solve_spd_f64_v80",
    "symmetric_eigh_f64_v80",
]


def extract_bool_v80(flag: Tensor, *, fake_default: bool = True) -> bool:
    """FakeCUDA-safe boolean extraction (never syncs fake tensors)."""
    if is_fake(flag):
        return bool(fake_default)
    return bool(flag.detach().to("cpu").item())


def extract_float_v80(val: Tensor, *, fake_default: float = 0.0) -> float:
    """FakeCUDA-safe float extraction (never syncs fake tensors)."""
    if is_fake(val):
        return float(fake_default)
    return float(val.detach().to("cpu").item())


def binary_entropy_bits_v80(p: float) -> float:
    """Exact binary entropy ``h2(p)`` in bits on ``[0, 1]`` (fail-closed outside ``[0, 1]``)."""
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)):
        raise ValueError(f"p must be a finite float in [0, 1], got {p!r}")
    pf = float(p)
    if pf < 0.0 or pf > 1.0:
        raise ValueError(f"p must lie in [0, 1], got {pf}")
    if pf == 0.0 or pf == 1.0:
        return 0.0
    return -(pf * math.log2(pf) + (1.0 - pf) * math.log2(1.0 - pf))


@torch.no_grad()
def has_duplicate_ids_2d_v80(ids_2d: Tensor) -> Tensor:
    """Pure-device check returning a scalar bool tensor True iff any row of ``[M, K]`` has duplicate IDs."""
    if ids_2d.ndim != 2:
        raise ValueError(f"ids_2d must be 2D [M, K], got {tuple(ids_2d.shape)}")
    if int(ids_2d.shape[0]) == 0 or int(ids_2d.shape[1]) <= 1:
        return torch.zeros((), device=ids_2d.device, dtype=torch.bool)
    sorted_ids, _ = torch.sort(ids_2d.to(torch.int64), dim=-1)
    return (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()


@torch.no_grad()
def safe_norm_f64_v80(x: Tensor) -> Tensor:
    """Overflow/underflow-safe FP64 Frobenius / L2 norm preserving NaN and +inf semantics."""
    dev = x.device
    x64 = x.to(torch.float64)
    if x64.numel() == 0:
        return torch.zeros((), device=dev, dtype=torch.float64)
    has_nan = torch.isnan(x64).any()
    has_inf = torch.isinf(x64).any()
    clean = torch.where(torch.isfinite(x64), x64, torch.zeros_like(x64))
    m = clean.abs().amax()
    pos = m > 0.0
    safe_m = torch.where(pos, m, torch.ones_like(m))
    scaled = clean / safe_m
    fin_norm = torch.where(pos, torch.sqrt(scaled.square().sum().clamp_min(0.0)) * m, torch.zeros_like(m))
    pos_inf = torch.full((), float("inf"), device=dev, dtype=torch.float64)
    nan_t = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    out = torch.where(has_inf, pos_inf, fin_norm)
    return torch.where(has_nan, nan_t, out)


@torch.no_grad()
def symmetric_eigh_f64_v80(
    mat: Tensor,
    *,
    max_sweeps: int = 16,
    conv_tol: float = 1.0e-11,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device FP64 cyclic Jacobi eigendecomposition with explicit convergence certification.

    Returns ``(evals_desc, evecs_cols, certified_ok)`` where ``certified_ok`` requires finite
    inputs/outputs AND small off-diagonal / spectral-reconstruction residuals.
    """
    if mat.ndim != 2 or int(mat.shape[0]) != int(mat.shape[1]):
        raise ValueError(f"mat must be square 2D [N, N], got {tuple(mat.shape)}")
    if isinstance(max_sweeps, bool) or not isinstance(max_sweeps, int) or max_sweeps < 1:
        raise ValueError(f"max_sweeps must be a positive int, got {max_sweeps!r}")
    if isinstance(conv_tol, bool) or not math.isfinite(float(conv_tol)) or float(conv_tol) <= 0.0:
        raise ValueError(f"conv_tol must be finite > 0, got {conv_tol!r}")
    n = int(mat.shape[0])
    dev = mat.device
    a_raw = mat.to(torch.float64)
    fin_ok = torch.isfinite(a_raw).all()
    if n == 0:
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((0, 0), device=dev, dtype=torch.float64),
            fin_ok,
        )
    if n == 1:
        return (
            a_raw.reshape(1).clone(),
            torch.ones((1, 1), device=dev, dtype=torch.float64),
            fin_ok,
        )

    clean = torch.where(fin_ok, a_raw, torch.zeros_like(a_raw))
    scale = clean.abs().amax()
    has_nz = scale > 0.0
    safe_sc = torch.where(has_nz, scale, torch.ones_like(scale))
    a_s = clean / safe_sc
    a_sym = 0.5 * (a_s + a_s.transpose(0, 1))
    a_work = a_sym.clone()
    v = torch.eye(n, device=dev, dtype=torch.float64)
    zero_t = torch.zeros((), device=dev, dtype=torch.float64)
    one_t = torch.ones((), device=dev, dtype=torch.float64)

    for _ in range(max_sweeps):
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a_work[p, q].clone()
                app = a_work[p, p].clone()
                aqq = a_work[q, q].clone()
                active = (apq != 0.0) & (apq.abs() > 1.0e-16 * torch.sqrt((app.abs() * aqq.abs()).clamp_min(1.0e-300)))
                tau = torch.where(active, (aqq - app) / torch.where(active, 2.0 * apq, one_t), zero_t)
                sign_tau = torch.where(tau >= 0.0, one_t, -one_t)
                t_val = torch.where(active, sign_tau / (tau.abs() + torch.sqrt(one_t + tau * tau)), zero_t)
                c = torch.where(active, one_t / torch.sqrt(one_t + t_val * t_val), one_t)
                s = torch.where(active, t_val * c, zero_t)

                row_p = a_work[p, :].clone()
                row_q = a_work[q, :].clone()
                new_p = c * row_p - s * row_q
                new_q = s * row_p + c * row_q
                a_work[p, :] = new_p
                a_work[q, :] = new_q
                a_work[:, p] = new_p
                a_work[:, q] = new_q
                a_work[p, p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                a_work[q, q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                a_work[p, q] = zero_t
                a_work[q, p] = zero_t

                vp = v[:, p].clone()
                vq = v[:, q].clone()
                v[:, p] = c * vp - s * vq
                v[:, q] = s * vp + c * vq

    evals_scaled = torch.diagonal(a_work, 0)
    eye_n = torch.eye(n, device=dev, dtype=torch.float64)
    off_mat = a_work - torch.diag(evals_scaled)
    a_sym_norm = safe_norm_f64_v80(a_sym).clamp_min(1.0e-300)
    off_ratio = safe_norm_f64_v80(off_mat) / a_sym_norm
    recon = (v * evals_scaled.unsqueeze(0)) @ v.transpose(0, 1)
    recon_ratio = safe_norm_f64_v80(recon - a_sym) / a_sym_norm
    ortho_err = safe_norm_f64_v80(v.transpose(0, 1) @ v - eye_n)

    order = torch.argsort(evals_scaled, descending=True)
    evals_ord = evals_scaled.index_select(0, order)
    evals = torch.where(has_nz & fin_ok, evals_ord * safe_sc, torch.zeros_like(evals_ord))
    evecs = v.index_select(1, order)
    # Validate reconstruction residual on FINAL rescaled eigenvalues in exact power-of-2 normal coordinates!
    a0_sym = 0.5 * (clean + clean.transpose(0, 1))
    a0_mx = a0_sym.abs().amax()
    a0_nz = a0_mx > 0.0
    p2_exp = torch.where(a0_nz, -torch.floor(torch.log2(torch.where(a0_nz, a0_mx, one_t))), zero_t)
    p2_h1 = torch.floor(p2_exp * 0.5)
    p2_s1, p2_s2 = torch.exp2(p2_h1), torch.exp2(p2_exp - p2_h1)
    a0_scaled = (a0_sym * p2_s1) * p2_s2
    ev_scaled_ret = (evals * p2_s1) * p2_s2
    a0_norm = safe_norm_f64_v80(a0_scaled)
    recon_final = (evecs * ev_scaled_ret.unsqueeze(0)) @ evecs.transpose(0, 1)
    final_res = safe_norm_f64_v80(recon_final - a0_scaled)
    a0_safe = torch.where(a0_norm > 0.0, a0_norm, one_t)
    final_ratio = torch.where(a0_norm > 0.0, final_res / a0_safe, final_res)
    conv_ok = (
        (off_ratio <= float(conv_tol))
        & (recon_ratio <= 10.0 * float(conv_tol))
        & (final_ratio <= 10.0 * float(conv_tol))
        & (ortho_err <= 1.0e-9)
    )
    cert_ok = fin_ok & conv_ok & torch.isfinite(evals).all() & torch.isfinite(evecs).all()
    return evals, evecs, cert_ok


@torch.no_grad()
def solve_spd_f64_v80(
    gram_a: Tensor,
    rhs_b: Tensor,
    *,
    rel_spd_tol: float = 1.0e-12,
    max_rel_residual: float = 1.0e-6,
    max_sweeps: int = 16,
) -> dict[str, Any]:
    """Scale-invariant certified pure-device FP64 SPD solve ``A X = B`` via Jacobi eigensolver.

    Normalizes both ``A`` and ``B`` by their max-abs entries BEFORE forming symmetry defects,
    eigenvalues, projections, or residuals — eliminating ``1e308`` norm/product overflow.
    """
    if gram_a.ndim != 2 or int(gram_a.shape[0]) != int(gram_a.shape[1]):
        raise ValueError(f"gram_a must be square 2D [N, N], got {tuple(gram_a.shape)}")
    if rhs_b.ndim != 2 or int(rhs_b.shape[0]) != int(gram_a.shape[0]):
        raise ValueError(f"rhs_b must be 2D [N={int(gram_a.shape[0])}, K], got {tuple(rhs_b.shape)}")
    if isinstance(rel_spd_tol, bool) or not math.isfinite(float(rel_spd_tol)) or float(rel_spd_tol) <= 0.0:
        raise ValueError(f"rel_spd_tol must be finite > 0, got {rel_spd_tol!r}")
    if (
        isinstance(max_rel_residual, bool)
        or not math.isfinite(float(max_rel_residual))
        or float(max_rel_residual) <= 0.0
    ):
        raise ValueError(f"max_rel_residual must be finite > 0, got {max_rel_residual!r}")

    n = int(gram_a.shape[0])
    k_cols = int(rhs_b.shape[1])
    dev = gram_a.device
    a64 = gram_a.to(torch.float64)
    b64 = rhs_b.to(device=dev, dtype=torch.float64)
    if n == 0:
        return {
            "ok": False,
            "solution": torch.zeros((0, k_cols), device=dev, dtype=torch.float64),
            "min_eig": 0.0,
            "max_eig": 0.0,
            "rel_residual": float("inf"),
            "sym_defect": 0.0,
        }

    in_fin = torch.isfinite(a64).all() & torch.isfinite(b64).all()
    a_clean = torch.where(in_fin, a64, torch.zeros_like(a64))
    b_clean = torch.where(in_fin, b64, torch.zeros_like(b64))
    a_scale = a_clean.abs().amax()
    a_pos = a_scale > 0.0
    a_exp = torch.where(a_pos, torch.floor(torch.log2(torch.where(a_pos, a_scale, torch.ones_like(a_scale)))), 0.0)
    a_e1, safe_as = torch.floor(a_exp * 0.5), torch.exp2(a_exp)
    a_s = (a_clean * torch.exp2(-a_e1)) * torch.exp2(-(a_exp - a_e1))
    a_sl = ((a_clean != 0.0) & (a_s.abs() < 2.0**-1021)).any()

    a_s_norm = safe_norm_f64_v80(a_s)
    sym_defect_t = safe_norm_f64_v80(a_s - a_s.transpose(0, 1)) / a_s_norm.clamp_min(1.0e-300)
    sym_ok = torch.isfinite(sym_defect_t) & (sym_defect_t <= 1.0e-8)

    # Demmel-Veselic diagonal equilibration M = D^-1 A_s D^-1 preserves small off-diagonal couplings!
    eps_s = float(torch.finfo(torch.float64).eps)
    m_tol = max(float(rel_spd_tol), 64.0 * float(n) * eps_s)
    diag_a = torch.diagonal(a_s, 0)
    diag_pos = (diag_a > 0.0).all()
    d_inv = 1.0 / torch.sqrt(diag_a.clamp_min(2.0**-1074))
    m_s = (d_inv.unsqueeze(1) * a_s) * d_inv.unsqueeze(0)
    m_fin = torch.isfinite(m_s).all() & (~a_sl) & (~((a_clean != 0.0) & (m_s.abs() < 2.0**-1021)).any())
    eye_n = torch.eye(n, device=dev, dtype=torch.float64)
    evals_m, evecs_m, eig_ok = symmetric_eigh_f64_v80(torch.where(diag_pos & m_fin, m_s, eye_n), max_sweeps=max_sweeps)
    max_em, min_em = evals_m[0], evals_m[-1]
    d_min, d_max = diag_a.amin(), diag_a.amax()
    m_pos = (min_em > m_tol * max_em) & (max_em > 0.0) & (d_min > 0.0) & (d_max > 0.0)
    log2_ratio = (
        torch.log2(min_em.clamp_min(2.0**-1074))
        + torch.log2(d_min.clamp_min(2.0**-1074))
        - torch.log2(max_em.clamp_min(2.0**-1074))
        - torch.log2(d_max.clamp_min(2.0**-1074))
    )
    spd_ok = in_fin & a_pos & diag_pos & m_fin & eig_ok & sym_ok & m_pos & (log2_ratio > math.log2(float(rel_spd_tol)))
    min_eig_s, max_eig_s = min_em * d_min, max_em * d_max

    safe_em = torch.where(spd_ok, evals_m, torch.ones_like(evals_m))
    inv_em = 1.0 / safe_em
    if k_cols == 0:
        sol = torch.zeros((n, 0), device=dev, dtype=torch.float64)
        rel_res_t = torch.zeros((), device=dev, dtype=torch.float64)
        sol_fin = torch.ones((), device=dev, dtype=torch.bool)
    else:
        # Equilibrate RHS in log2-space BEFORE scaling so small components are never erased before D^-1!
        d_e = torch.where(
            diag_a > 0.0, torch.floor(0.5 * torch.log2(diag_a.clamp_min(2.0**-1074))), torch.zeros_like(diag_a)
        )
        d_m = 1.0 / torch.sqrt((diag_a * torch.exp2(-2.0 * d_e)).clamp_min(0.25))
        b_nz, b_abs = b_clean != 0.0, b_clean.abs()
        b_pos, b_cpos = b_nz.any(), b_nz.any(dim=0)
        b_exp = torch.where(b_nz, torch.floor(torch.log2(torch.where(b_nz, b_abs, 1.0))), -float("inf"))
        bm_mx_e = torch.where(b_cpos, (b_exp - d_e.unsqueeze(-1)).amax(dim=0), 0.0)
        e_row = -d_e.unsqueeze(-1) - bm_mx_e.unsqueeze(0)
        e_r1 = torch.floor(e_row * 0.5)
        b_m_u = ((b_clean * torch.exp2(e_r1)) * torch.exp2(e_row - e_r1)) * d_m.unsqueeze(-1)
        rhs_sl = (b_nz & (b_m_u.abs() < 2.0**-1021)).any()
        # Pure-PyTorch Cholesky L L^T = M_sym with explicit unresolved/nonpositive pivot rejection!
        m_sym = torch.where(spd_ok, 0.5 * (m_s + m_s.transpose(0, 1)), eye_n)
        l_mat, chol_ok = torch.zeros_like(m_sym), torch.ones((), device=dev, dtype=torch.bool)
        for j in range(n):
            prev = (l_mat[j, :j] * l_mat[j, :j]).sum() if j > 0 else torch.zeros((), device=dev, dtype=torch.float64)
            piv = m_sym[j, j] - prev
            chol_ok = chol_ok & (piv > m_tol)
            ljj = torch.sqrt(torch.where(piv > 0.0, piv, torch.ones_like(piv)))
            l_mat[j, j] = ljj
            if j + 1 < n:
                dot = l_mat[j + 1 :, :j] @ l_mat[j, :j] if j > 0 else 0.0
                l_mat[j + 1 :, j] = (m_sym[j + 1 :, j] - dot) / ljj
        y_m = b_m_u.clone()
        for j in range(n):
            y_m[j] = (y_m[j] - (l_mat[j, :j] @ y_m[:j] if j > 0 else 0.0)) / l_mat[j, j]
        sol_m = y_m.clone()
        for j in range(n - 1, -1, -1):
            sol_m[j] = (sol_m[j] - (l_mat[j + 1 :, j] @ sol_m[j + 1 :] if j + 1 < n else 0.0)) / l_mat[j, j]
        tot_e = bm_mx_e.unsqueeze(0) - a_exp - d_e.unsqueeze(-1)
        te1 = torch.floor(tot_e * 0.5)
        sol_sc = ((d_m.unsqueeze(-1) * sol_m) * torch.exp2(te1)) * torch.exp2(tot_e - te1)
        sol = torch.where(b_cpos.unsqueeze(0), sol_sc, 0.0)
        tri_ov = ((m_s != 0.0).to(torch.float64) @ (sol_m != 0.0).to(torch.float64)) > 0.0
        sol_sl = ((sol_m != 0.0) & (sol.abs() < 2.0**-1021)).any() | (
            tri_ov & ((m_s.abs() @ sol_m.abs()) < 2.0**-1021)
        ).any()
        sol_all_fin, sn = torch.isfinite(sol).all() & (~rhs_sl) & (~sol_sl) & chol_ok, safe_norm_f64_v80
        m_diff = m_s @ sol_m - b_m_u
        m_res = sn(m_diff) / (sn(m_s) * sn(sol_m) + sn(b_m_u)).clamp_min(1.0e-300)
        comp_den = m_s.abs() @ sol_m.abs() + b_m_u.abs()
        comp_res = torch.where(comp_den > 0.0, m_diff.abs() / comp_den.clamp_min(1.0e-300), 0.0)
        b_mxe = torch.where(b_cpos, b_exp.amax(dim=0), 0.0)
        e_ax, nb1 = (a_exp - b_mxe).unsqueeze(0), torch.floor(-b_mxe * 0.5).unsqueeze(0)
        ea1 = torch.floor(e_ax * 0.5)
        sol_u = (sol * torch.exp2(ea1)) * torch.exp2(e_ax - ea1)
        b_u = (b_clean * torch.exp2(nb1)) * torch.exp2(-b_mxe.unsqueeze(0) - nb1)
        a_diff, act_cd = a_s @ sol_u - b_u, a_s.abs() @ sol_u.abs() + b_u.abs()
        act_c = torch.where(act_cd > 0.0, a_diff.abs() / act_cd.clamp_min(1.0e-300), 0.0)
        act_res = torch.maximum(sn(a_diff) / (sn(a_s) * sn(sol_u) + sn(b_u)).clamp_min(1.0e-300), act_c.amax())
        fail_res = torch.where(sol_sl & (~rhs_sl) & chol_ok & torch.isfinite(sol).all(), act_res, float("inf"))
        ok_res = torch.maximum(torch.maximum(m_res, comp_res.amax()), act_res)
        rel_res_t = torch.where(sol_all_fin, torch.where(b_pos, ok_res, 0.0), fail_res)
        sol_fin = sol_all_fin & torch.isfinite(rel_res_t)

    ok_t = spd_ok & sol_fin & (rel_res_t <= float(max_rel_residual))
    sol_out = torch.where(ok_t, sol, torch.zeros_like(sol))
    m_inv_abs = ((evecs_m * inv_em.unsqueeze(0)) @ evecs_m.transpose(0, 1)).abs()
    inv_abs_s = (d_inv.unsqueeze(1) * m_inv_abs) * d_inv.unsqueeze(0)
    return {
        "ok": extract_bool_v80(ok_t, fake_default=True),
        "solution": sol_out,
        "min_eig": extract_float_v80(min_eig_s * safe_as, fake_default=1.0),
        "max_eig": extract_float_v80(max_eig_s * safe_as, fake_default=1.0),
        "rel_residual": extract_float_v80(rel_res_t, fake_default=0.0),
        "sym_defect": extract_float_v80(sym_defect_t, fake_default=0.0),
        "inv_abs_scaled": inv_abs_s,
        "a_scale": safe_as,
    }


def _dd_add_f64_v80(a_hi: Tensor, a_lo: Tensor, b_hi: Tensor, b_lo: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth TwoSum 106-bit Double-Double addition preserving -inf/overflow without NaN."""
    s = a_hi + b_hi
    s_fin = torch.isfinite(a_hi) & torch.isfinite(b_hi) & torch.isfinite(s)
    bb = torch.where(s_fin, s - a_hi, torch.zeros_like(s))
    e = torch.where(s_fin, (a_hi - (s - bb)) + (b_hi - bb) + a_lo + b_lo, torch.zeros_like(s))
    hi = s + e
    lo = torch.where(s_fin & torch.isfinite(hi), e - (hi - s), torch.zeros_like(s))
    return hi, lo


def _two_diff_f64_v80(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact Knuth TwoDiff ``(a - b, err)`` preserving subtraction residuals before accumulation."""
    return _dd_add_f64_v80(a, torch.zeros_like(a), -b, torch.zeros_like(b))


def _kl_subnormal_uf_f64_v80(lp_v: Tensor, lq_v: Tensor) -> Tensor:
    """Detect representable KL terms distorted/lost when ``exp(finite lp_v)`` enters subnormal/zero."""
    both_f = torch.isfinite(lp_v) & torch.isfinite(lq_v)
    diff_abs = torch.where(both_f, (lp_v - lq_v).abs(), torch.zeros_like(lp_v))
    log_d = torch.log(diff_abs.clamp_min(1.0))
    return both_f & (lp_v < -708.0) & (diff_abs > 0.0) & ((lp_v + log_d) > -745.0)


def _abs_prob_diff_f64_v80(p_v: Tensor, lp_v: Tensor, q_v: Tensor, lq_v: Tensor) -> Tensor:
    """Exact cancellation-free log-domain ``|p - q| = exp(max(lp, lq)) * (-expm1(-|lp - lq|))``."""
    both_f = torch.isfinite(lp_v) & torch.isfinite(lq_v)
    hi = torch.maximum(lp_v, lq_v).clamp_max(0.0)
    gap = torch.where(both_f, (lp_v - lq_v).abs(), torch.zeros_like(lp_v))
    return torch.where(both_f, torch.exp(hi) * (-torch.expm1(-gap)), (p_v - q_v).abs())


def _refine_dom_step_logp_f64_v80(tile_lps: list[Tensor], tail_lp: Tensor) -> tuple[list[Tensor], Tensor]:
    """Refine dominant 1D marginalized log-prob via ``log1p(-sum_{j!=dom} p_j)`` to prevent cancellation."""
    dom_ti, dom_loc, dom_val = -1, 0, tail_lp
    t_max_p: list[Tensor] = []
    t_non_max: list[Tensor] = []
    for ti, lp_t in enumerate(tile_lps):
        cm, ci = lp_t.max(dim=0)
        p_t = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp_max(0.0)), 0.0)
        c_loc = int(ci.item())
        t_max_p.append(p_t[c_loc])
        idx_t = torch.arange(int(lp_t.shape[0]), device=lp_t.device, dtype=torch.int64)
        t_non_max.append(torch.where(idx_t == ci, torch.zeros_like(p_t), p_t).sum())
        if bool((cm > dom_val).item()):
            dom_ti, dom_loc, dom_val = ti, c_loc, cm
    p_tl = torch.where(torch.isfinite(tail_lp), torch.exp(tail_lp.clamp_max(0.0)), 0.0)
    s_non_dom = torch.zeros_like(tail_lp) if dom_ti == -1 else p_tl
    for ti in range(len(tile_lps)):
        s_non_dom = s_non_dom + (t_non_max[ti] if ti == dom_ti else (t_non_max[ti] + t_max_p[ti]))
    if bool((s_non_dom < 0.5).item()) and bool(torch.isfinite(dom_val).item()):
        ref_lp = torch.log1p((-s_non_dom).clamp_min(-0.999999999999))
        if dom_ti == -1:
            return tile_lps, ref_lp
        out_t = list(tile_lps)
        upd = out_t[dom_ti].clone()
        upd[dom_loc] = ref_lp
        out_t[dom_ti] = upd
        return out_t, tail_lp
    return tile_lps, tail_lp


@torch.no_grad()
def _bregman_kl_term_f64_v80(
    p: Tensor,
    log_p: Tensor,
    q: Tensor,
    log_q: Tensor,
) -> Tensor:
    """Cancellation-free non-negative Bregman KL term ``p*(log_p - log_q) + q - p`` with exact log-space support."""
    pos_inf = torch.full_like(p, float("inf"))
    p_fin = torch.isfinite(log_p)
    q_fin = torch.isfinite(log_q)
    p_has_support = (p > 0.0) | p_fin
    support_fail = p_has_support & (~q_fin)
    both_fin = p_fin & q_fin

    safe_lp = torch.where(both_fin, log_p, torch.zeros_like(log_p))
    safe_lq = torch.where(both_fin, log_q, torch.zeros_like(log_q))
    delta = safe_lp - safe_lq
    tiny = delta.abs() < 1.0e-5
    taylor = 0.5 * delta * delta - (delta * delta * delta) / 6.0 + (delta * delta * delta * delta) / 24.0
    # For delta >= -50: -delta <= 50 so expm1(-delta) is overflow-free & cancellation-free (handles delta = +800!).
    mid_expm1 = torch.expm1((-delta).clamp(min=-700.0, max=50.0))
    term_mid = (p * torch.where(tiny, taylor, delta + mid_expm1)).clamp_min(0.0)
    # For delta < -50: q / p > exp(50) > 5e21, so p*delta + (q - p) is exact & avoids exp clipping at gap >= 720!
    term_neg_large = (p * delta + (q - p)).clamp_min(0.0)
    term_fin = torch.where(delta < -50.0, term_neg_large, term_mid)

    term = torch.where(both_fin, term_fin, q)
    return torch.where(support_fail, pos_inf, term)


@torch.no_grad()
def coarsened_topk_kl_tv_f64_v80(
    teacher_topk_logp: Tensor,
    teacher_tail_mass: Tensor,
    student_topk_logits: Tensor,
    student_logz: Tensor,
    *,
    student_topk_logp: Tensor | None = None,
    student_tail_logp: Tensor | None = None,
    topk_ids: Tensor | None = None,
) -> dict[str, Tensor]:
    """Exact cancellation-free coarsened ``(top-K + OTHER)`` forward KL, reverse KL & TV in FP64.

    Requires exact log-space ``student_tail_logp`` (or falls back to ``log1p(-sum q_top)`` when
    not supplied, failing closed if cancellation makes ``1 - sum q_top`` unreliable). Strictly
    rejects negative/>1 tail masses, duplicate ``topk_ids``, and zero-support fake flooring.
    """
    if teacher_topk_logp.ndim != 2 or student_topk_logits.ndim != 2:
        raise ValueError("teacher_topk_logp and student_topk_logits must be 2D [M, K]")
    if tuple(teacher_topk_logp.shape) != tuple(student_topk_logits.shape):
        raise ValueError(
            f"Shape mismatch: teacher {tuple(teacher_topk_logp.shape)} vs student {tuple(student_topk_logits.shape)}"
        )
    m_rows, k_top = int(teacher_topk_logp.shape[0]), int(teacher_topk_logp.shape[1])
    if m_rows == 0 or k_top == 0:
        raise ValueError(f"Empty top-K batch/cardinality not allowed: {(m_rows, k_top)}")
    if teacher_tail_mass.shape != (m_rows,) or student_logz.shape != (m_rows,):
        raise ValueError("teacher_tail_mass and student_logz must have shape [M]")
    if student_tail_logp is not None and student_tail_logp.shape != (m_rows,):
        raise ValueError(f"student_tail_logp must have shape ({m_rows},), got {tuple(student_tail_logp.shape)}")
    if topk_ids is not None:
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"topk_ids must have int32/int64 dtype, got {topk_ids.dtype}")
        if topk_ids.shape != (m_rows, k_top):
            raise ValueError(f"topk_ids must have shape ({m_rows}, {k_top}), got {tuple(topk_ids.shape)}")
        if extract_bool_v80(has_duplicate_ids_2d_v80(topk_ids), fake_default=False):
            raise ValueError("topk_ids contains duplicate event IDs within a row")

    dev = student_topk_logits.device
    eps_f64 = float(torch.finfo(torch.float64).eps)
    src_eps = (
        (float(torch.finfo(student_topk_logp.dtype).eps) if student_topk_logp.is_floating_point() else eps_f64)
        if student_topk_logp is not None
        else max(
            float(torch.finfo(student_topk_logits.dtype).eps) if student_topk_logits.is_floating_point() else eps_f64,
            float(torch.finfo(student_logz.dtype).eps) if student_logz.is_floating_point() else eps_f64,
        )
    )
    lp_t = teacher_topk_logp.to(device=dev, dtype=torch.float64)
    tail_t = teacher_tail_mass.to(device=dev, dtype=torch.float64)
    lz_s = student_logz.to(device=dev, dtype=torch.float64)
    logits_s = student_topk_logits.to(device=dev, dtype=torch.float64)
    if student_topk_logp is not None:
        if tuple(student_topk_logp.shape) != (m_rows, k_top):
            raise ValueError(
                f"student_topk_logp must have shape ({m_rows}, {k_top}), got {tuple(student_topk_logp.shape)}"
            )
        log_s = student_topk_logp.to(device=dev, dtype=torch.float64)
        shift_safe = torch.ones((m_rows,), device=dev, dtype=torch.bool)
    else:
        # Uncentered log_z loses precision on huge shifts (e.g. +1e16 where 1e16 + log(2) == 1e16); fail closed!
        row_max = logits_s.amax(dim=-1, keepdim=True)
        log_s = (logits_s - row_max) - (lz_s.unsqueeze(-1) - row_max)
        shift_safe = (lz_s.abs() <= 1.0e10) & (logits_s.abs().amax(dim=-1) <= 1.0e10)

    p_top = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp_max(0.0)), torch.zeros_like(lp_t))
    q_top = torch.where(torch.isfinite(log_s), torch.exp(log_s.clamp_max(0.0)), torch.zeros_like(log_s))
    p_sum = p_top.sum(dim=-1)
    q_sum = q_top.sum(dim=-1)

    if student_tail_logp is not None:
        log_q_tail = student_tail_logp.to(device=dev, dtype=torch.float64)
        q_tail = torch.where(
            torch.isfinite(log_q_tail), torch.exp(log_q_tail.clamp_max(0.0)), torch.zeros_like(log_q_tail)
        )
        q_tail_ok = (~torch.isnan(log_q_tail)) & (log_q_tail <= 1.0e-7) & ((q_sum + q_tail - 1.0).abs() <= 1.0e-4)
    else:
        # Cancellation-free tail complement via -expm1(max_log_s) (preserves 4.25e-18 at [0, -40]!).
        max_idx = log_s.argmax(dim=-1, keepdim=True)
        max_ls = log_s.gather(1, max_idx).squeeze(-1)
        is_max = torch.zeros_like(log_s, dtype=torch.bool).scatter_(1, max_idx, True)
        other_top_sum = torch.where(is_max, torch.zeros_like(q_top), q_top).sum(dim=-1)
        max_comp = torch.where(torch.isfinite(max_ls), -torch.expm1(max_ls.clamp_max(0.0)), torch.ones_like(max_ls))
        rem = max_comp - other_top_sum
        q_tail = rem.clamp_min(0.0)
        log_q_tail = torch.where(rem > 0.0, torch.log(torch.where(rem > 0.0, rem, 1.0)), -float("inf"))
        if student_topk_logp is None:
            lse_scale = torch.maximum(lz_s.abs(), logits_s.abs().amax(dim=-1))
            lse_unc = 64.0 * src_eps * (lse_scale.clamp_min(1.0) if src_eps > eps_f64 else lse_scale)
        else:
            lse_unc = torch.full_like(rem, 64.0 * src_eps * float(max(k_top, 1)) if src_eps > eps_f64 else 0.0)
        q_tail_ok = rem > torch.maximum(torch.full_like(rem, 0.0 if k_top == 1 else 1.0e-13), lse_unc)

    fin_ok = (
        (~torch.isnan(lp_t)).all(-1)
        & (~torch.isposinf(lp_t)).all(-1)
        & (~torch.isnan(log_s)).all(-1)
        & (~torch.isposinf(log_s)).all(-1)
        & torch.isfinite(tail_t)
        & torch.isfinite(logits_s).all(-1)
        & torch.isfinite(lz_s)
        & shift_safe
    )
    prob_ok = (
        (lp_t <= 1.0e-12).all(-1)
        & (log_s <= 1.0e-7).all(-1)
        & (tail_t >= 0.0)
        & (tail_t <= 1.0)
        & ((p_sum + tail_t - 1.0).abs() <= 1.0e-4)
        & (q_sum <= 1.0 + 1.0e-5)
        & q_tail_ok
    )
    log_p_tail = torch.where(tail_t > 0.0, torch.log(torch.where(tail_t > 0.0, tail_t, 1.0)), -float("inf"))
    kl_fwd = _bregman_kl_term_f64_v80(p_top, lp_t, q_top, log_s).sum(-1) + _bregman_kl_term_f64_v80(
        tail_t, log_p_tail, q_tail, log_q_tail
    )
    kl_rev = _bregman_kl_term_f64_v80(q_top, log_s, p_top, lp_t).sum(-1) + _bregman_kl_term_f64_v80(
        q_tail, log_q_tail, tail_t, log_p_tail
    )

    # Detect representable KL terms distorted/lost when exp(finite log_p) enters subnormal/zero (< -708)!
    def _kl_term_uf(p_v: Tensor, lp_v: Tensor, lq_v: Tensor, *, exp_derived: bool) -> Tensor:
        if exp_derived:
            return _kl_subnormal_uf_f64_v80(lp_v, lq_v)
        both_f = torch.isfinite(lp_v) & torch.isfinite(lq_v)
        diff_abs = torch.where(both_f, (lp_v - lq_v).abs(), torch.zeros_like(lp_v))
        return both_f & (p_v == 0.0) & (diff_abs > 0.0) & ((lp_v + torch.log(diff_abs.clamp_min(1.0))) > -745.0)

    kl_uf = (
        _kl_term_uf(p_top, lp_t, log_s, exp_derived=True).any(dim=-1)
        | _kl_term_uf(q_top, log_s, lp_t, exp_derived=True).any(dim=-1)
        | _kl_term_uf(tail_t, log_p_tail, log_q_tail, exp_derived=False)
        | _kl_term_uf(q_tail, log_q_tail, log_p_tail, exp_derived=(student_tail_logp is not None))
    )

    tv_raw = 0.5 * (
        _abs_prob_diff_f64_v80(p_top, lp_t, q_top, log_s).sum(dim=-1)
        + _abs_prob_diff_f64_v80(tail_t, log_p_tail, q_tail, log_q_tail)
    )
    valid = fin_ok & prob_ok & (~kl_uf) & (tv_raw >= 0.0) & (tv_raw <= 1.0 + 1.0e-9)
    return {
        "kl_forward": kl_fwd,
        "kl_reverse": kl_rev,
        "tv": tv_raw.clamp(0.0, 1.0),
        "valid": valid,
        "finite_kl": torch.isfinite(kl_fwd) & torch.isfinite(kl_rev),
        "p_tail": tail_t,
        "q_tail": q_tail,
    }
