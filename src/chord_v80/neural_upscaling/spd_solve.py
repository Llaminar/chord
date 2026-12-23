# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Full-spectrum FP64 SPD solver & scale-safe Frobenius/prescaling primitives (0 external LAPACK deps, R10-05!)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from chord_v80.neural_upscaling.eigh_f64 import full_eigh_f64_v80
from chord_v80.neural_upscaling.kl_primitives import _twosum_f64

__all__ = [
    "DEFAULT_LAMBDA_GRID_V80",
    "_c1_rank_ev_ok_f64",
    "_c2_err_bounds_f64",
    "_c2_eval_innovation_f64",
    "_c2_quad_gain_f64",
    "_mat_prod_uf_f64",
    "_max_active_exp_f64",
    "_pow2_prescale_f64",
    "_pow2_unit_f64",
    "_req_nonneg_finite",
    "_req_pos_finite",
    "_ridge_prescaled_gram_f64",
    "_safe_frob_f64",
    "_scale_exp2_3way_f64",
    "solve_spd_eigh_f64_v80",
]

DEFAULT_LAMBDA_GRID_V80: tuple[float, ...] = (1e-5, 1e-3, 1e-1)


def _req_pos_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be a finite strictly positive real, got {val!r}")
    return float(val)


def _req_nonneg_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real, got {val!r}")
    return float(val)


def _pow2_prescale_f64(max_abs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact split-exponent power-of-2 prescaling factors (zero mantissa rounding, R7-08/R8-07)."""
    has_val = torch.isfinite(max_abs) & (max_abs > 0.0)
    safe_m = torch.where(has_val, max_abs, torch.ones_like(max_abs))
    e_y = torch.where(has_val, torch.floor(torch.log2(safe_m)), torch.zeros_like(safe_m))
    e_hi = torch.trunc(0.5 * e_y)
    e_lo = e_y - e_hi
    return has_val, torch.exp2(-e_hi), torch.exp2(-e_lo), torch.exp2(e_hi), torch.exp2(e_lo)


def _scale_exp2_3way_f64(t: Tensor, exp_t: Tensor) -> Tensor:
    """Multiply ``t * 2^exp_t`` via 3-way exponent split so intermediate ``exp2`` never overflows/underflows."""
    ec = exp_t.clamp(-2200.0, 2200.0)
    e1 = torch.trunc(ec / 3.0)
    e2 = torch.trunc((ec - e1) * 0.5)
    e3 = ec - e1 - e2
    return ((t * torch.exp2(e1)) * torch.exp2(e2)) * torch.exp2(e3)


def _pow2_unit_f64(t: Tensor, mag: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Scale ``t`` by exact ``2^{-e}`` where ``e = floor(log2(mag))``; returns ``(has, t_unit, exp)``."""
    has, inv1, inv2, _, _ = _pow2_prescale_f64(mag)
    safe_m = torch.where(has, mag, torch.ones_like(mag))
    exp = torch.where(has, torch.floor(torch.log2(safe_m)), torch.zeros_like(mag))
    return has, (t * inv1) * inv2, exp


def _max_active_exp_f64(items: Sequence[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    """Maximum exponent among active ``(has, exp)`` pairs (0-sync, FakeCUDA-safe)."""
    any_act = torch.zeros_like(items[0][0])
    e_max = torch.full_like(items[0][1], -1e9)
    for has, exp in items:
        any_act = any_act | has
        e_max = torch.where(has, torch.maximum(e_max, exp), e_max)
    return any_act, torch.where(any_act, e_max, torch.zeros_like(e_max))


def _mat_prod_uf_f64(a: Tensor, b: Tensor) -> Tensor:
    """Detect overlapping nonzero products in ``a.T @ b`` that underflow below ``1e-290`` (R11-03/R11-04!)."""
    aa, ba = a.abs(), b.abs()
    ov = ((aa > 0.0).to(dtype=torch.float64).transpose(0, 1) @ (ba > 0.0).to(dtype=torch.float64)) > 0.0
    return (ov & ((aa.transpose(0, 1) @ ba) < 1e-290)).any()


def _c2_quad_gain_f64(
    x64: Tensor, xty_u: Tensor, w0_u: Tensor, raw_r: Tensor, e_ref: Tensor, e_y: Tensor
) -> tuple[Tensor, Tensor]:
    """Compute unit-exponent ``(cur_gain, joint_gain)`` free of subnormal collapse on mixed-scale Y (R11-03!)."""
    has_x, x_n, e_x = _pow2_unit_f64(x64, _safe_frob_f64(x64))
    has_xy, xy_n, e_xy = _pow2_unit_f64(xty_u, _safe_frob_f64(xty_u))
    has_w0, w0_n, e_w0 = _pow2_unit_f64(w0_u, _safe_frob_f64(w0_u))
    ok_lin, lin_m, e_lin = has_xy & has_w0, 2.0 * (xy_n * w0_n).sum(), e_xy + e_w0
    ok_sq, sq_m, e_sq = has_x & has_w0, -(x_n @ w0_n).square().sum(), 2.0 * (e_x + e_w0)
    _, e_c = _max_active_exp_f64([(ok_lin, e_lin), (ok_sq, e_sq)])
    z_s = torch.zeros_like(e_c)
    cur_m = torch.where(ok_lin, _scale_exp2_3way_f64(lin_m, e_lin - e_c), z_s) + torch.where(
        ok_sq, _scale_exp2_3way_f64(sq_m, e_sq - e_c), z_s
    )
    cur_gain = _scale_exp2_3way_f64(cur_m, 2.0 * e_y + e_c)
    ok_c, ok_r = cur_m != 0.0, raw_r != 0.0
    _, e_j = _max_active_exp_f64([(ok_c, e_c), (ok_r, e_ref)])
    joint_m = torch.where(ok_c, _scale_exp2_3way_f64(cur_m, e_c - e_j), z_s) + torch.where(
        ok_r, _scale_exp2_3way_f64(raw_r, e_ref - e_j), z_s
    )
    joint_gain = _scale_exp2_3way_f64(joint_m, 2.0 * e_y + e_j)
    return cur_gain, joint_gain


def _c2_err_bounds_f64(
    x64: Tensor,
    z64: Tensor,
    y_u: Tensor,
    b_cross: Tensor,
    xty_u: Tensor,
    err_xty_u: Tensor,
    m_proj: Tensor,
    w_x_only_u: Tensor,
    z_perp: Tensor,
    zp_mat_n: Tensor,
    r0_u: Tensor,
    e_zp: Tensor,
    lam_zp: Tensor,
    sol_k_b: dict[str, Tensor],
    sol_k_y: dict[str, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact unprojected column masks, ``err_s_norm`` and full ``err_b_mat`` for C2 (R14-03!)."""
    eps = 2.220446049250313e-16
    n_rows, p_x, p_z = int(x64.shape[0]), int(x64.shape[1]), int(z64.shape[1])
    gamma_n = float(n_rows + p_x + p_z) * eps
    err_b_cross = (float(n_rows) * eps) * (x64.abs().transpose(0, 1) @ z64.abs())
    z_col_unproj = ((b_cross == 0.0) & ((err_b_cross == 0.0) | _exact_zero_xty_ok_f64(x64, z64))).all(dim=0)
    y_col_unproj = ((xty_u == 0.0) & ((err_xty_u == 0.0) | _exact_zero_xty_ok_f64(x64, y_u))).all(dim=0)
    xtx_abs = x64.abs().transpose(0, 1) @ x64.abs()
    err_m_proj = torch.where(
        z_col_unproj.unsqueeze(0),
        torch.zeros_like(m_proj),
        (err_b_cross + gamma_n * (xtx_abs @ m_proj.abs())) / sol_k_b["min_eig"].clamp_min(1e-300)
        + 4.0 * sol_k_b["solve_rel_res"] * m_proj.abs(),
    )
    err_zp = torch.where(
        z_col_unproj.unsqueeze(0),
        torch.zeros_like(z64),
        8.0 * eps * (z64.abs() + x64.abs() @ m_proj.abs()) + x64.abs() @ err_m_proj,
    )
    err_s_norm = _safe_frob_f64(z_perp.abs().transpose(0, 1) @ err_zp + err_zp.transpose(0, 1) @ z_perp.abs())
    err_wx0 = torch.where(
        y_col_unproj.unsqueeze(0),
        torch.zeros_like(w_x_only_u),
        (gamma_n * (x64.abs().transpose(0, 1) @ y_u.abs() + xtx_abs @ w_x_only_u.abs()))
        / sol_k_y["min_eig"].clamp_min(1e-300)
        + 4.0 * sol_k_y["solve_rel_res"] * w_x_only_u.abs(),
    )
    err_r0 = torch.where(
        y_col_unproj.unsqueeze(0),
        torch.zeros_like(y_u),
        8.0 * eps * (y_u.abs() + x64.abs() @ w_x_only_u.abs()) + x64.abs() @ err_wx0,
    )
    b_abs_zp = zp_mat_n.abs().transpose(0, 1) @ r0_u.abs()
    b_abs_mp = m_proj.abs().transpose(0, 1) @ w_x_only_u.abs()
    err_b_cancel = (
        gamma_n * (b_abs_zp + lam_zp * b_abs_mp)
        + zp_mat_n.abs().transpose(0, 1) @ err_r0
        + lam_zp * (m_proj.abs().transpose(0, 1) @ err_wx0)
    )
    err_zp_s, z_abs_s = _scale_exp2_3way_f64(err_zp, -e_zp), _scale_exp2_3way_f64(z64.abs(), -e_zp)
    err_b_mat = err_b_cancel + z_abs_s.transpose(0, 1) @ err_r0 + err_zp_s.transpose(0, 1) @ r0_u.abs()
    return z_col_unproj, y_col_unproj, err_s_norm, err_b_mat, _safe_frob_f64(err_b_mat), err_b_cross


def _c2_eval_innovation_f64(
    lam_t: Tensor,
    w_x_only_u: Tensor,
    b_schur_s: Tensor,
    w_z_s: Tensor,
    m_proj: Tensor,
    zp_mat_n: Tensor,
    has_zp: Tensor,
    e_zp: Tensor,
    n_zp: Tensor,
    n_w0: Tensor,
    n_m: Tensor,
    n_b: Tensor,
    n_wz: Tensor,
    err_b_norm: Tensor,
    err_wz_s: Tensor,
    solve_rel_sum: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Per-vector unit-exponent C2 innovation & perturbation error evaluator (R10-03/R11-03!)."""
    has_lam, lam_n, e_lam = _pow2_unit_f64(lam_t, lam_t)
    has_w0, w0_n, e_w0 = _pow2_unit_f64(w_x_only_u, n_w0)
    has_b, b_n, e_b_s = _pow2_unit_f64(b_schur_s, n_b)
    has_wz, wz_n, e_wz_s = _pow2_unit_f64(w_z_s, n_wz)
    has_m, m_mat_n, e_m = _pow2_unit_f64(m_proj, n_m)
    has_eb, eb_n, e_eb_s = _pow2_unit_f64(err_b_norm, err_b_norm)
    has_ewz, ewz_n, e_ewz_s = _pow2_unit_f64(err_wz_s, err_wz_s)
    e_b, e_wz, e_eb, e_ewz = e_b_s + e_zp, e_wz_s + e_zp, e_eb_s + e_zp, e_ewz_s + e_zp
    dwx_n, e_dwx, has_dwx = -(m_mat_n @ wz_n), e_m + e_wz, has_m & has_wz
    dp_n, e_dp, has_dp = zp_mat_n @ wz_n, e_zp + e_wz, has_zp & has_wz
    nw0_n, nb_n = _scale_exp2_3way_f64(n_w0, -e_w0), _scale_exp2_3way_f64(n_b, -e_b_s)
    nwz_n, ndp_n = _scale_exp2_3way_f64(n_wz, -e_wz_s), _safe_frob_f64(dp_n)
    m_n, zp_n = _scale_exp2_3way_f64(n_m, -e_m), _scale_exp2_3way_f64(n_zp, -e_zp)
    ok1, t1_m, e1 = has_lam & has_w0 & has_dwx, 2.0 * lam_n * (w0_n * dwx_n).sum(), e_lam + e_w0 + e_dwx
    ok2, pen_m, e2 = has_b & has_wz, (b_n * wz_n).sum(), e_b + e_wz
    ok3, t3_m, e3 = has_dp, -dp_n.square().sum(), 2.0 * e_dp
    op1, p1_m, ep1 = has_lam & has_w0 & has_m & has_ewz, 2.0 * lam_n * nw0_n * m_n * ewz_n, e_lam + e_w0 + e_m + e_ewz
    op2, p2_m, ep2 = has_b & has_ewz, 2.0 * nb_n * ewz_n, e_b + e_ewz
    op3, p3_m, ep3 = has_zp & has_dp & has_ewz, 2.0 * zp_n * ndp_n * ewz_n, e_zp + e_dp + e_ewz
    op4, p4_m, ep4 = has_eb & has_wz, 2.0 * eb_n * nwz_n, e_eb + e_wz
    op5, p5_m, ep5 = has_eb & has_ewz, 2.0 * eb_n * ewz_n, e_eb + e_ewz
    _, e_ref = _max_active_exp_f64(
        [(ok1, e1), (ok2, e2), (ok3, e3), (op1, ep1), (op2, ep2), (op3, ep3), (op4, ep4), (op5, ep5)]
    )
    z_s = torch.zeros_like(e_ref)
    t1_r = torch.where(ok1, _scale_exp2_3way_f64(t1_m, e1 - e_ref), z_s)
    t2_r = torch.where(ok2, _scale_exp2_3way_f64(2.0 * pen_m, e2 - e_ref), z_s)
    t3_r = torch.where(ok3, _scale_exp2_3way_f64(t3_m, e3 - e_ref), z_s)
    raw_r = t1_r + t2_r + t3_r
    err_pert_r = (
        torch.where(op1, _scale_exp2_3way_f64(p1_m, ep1 - e_ref), z_s)
        + torch.where(op2, _scale_exp2_3way_f64(p2_m, ep2 - e_ref), z_s)
        + torch.where(op3, _scale_exp2_3way_f64(p3_m, ep3 - e_ref), z_s)
        + torch.where(op4, _scale_exp2_3way_f64(p4_m, ep4 - e_ref), z_s)
        + torch.where(op5, _scale_exp2_3way_f64(p5_m, ep5 - e_ref), z_s)
    )
    term_mag_r = t1_r.abs() + t2_r.abs() + t3_r.abs()
    err_raw_r = err_pert_r + (8.0 * solve_rel_sum + 64.0 * 2.220446049250313e-16) * term_mag_r
    return raw_r, err_raw_r, e_ref, ok2, pen_m, e2, dwx_n, e_dwx


def _ridge_prescaled_gram_f64(
    act_rows: Tensor, sqrt_w: Tensor, lam_s: float, f_step: int
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
]:
    """Build split-exponent prescaled sample-space Gram (0 pre-prescaling underflow, R11-06/R13-06!)."""
    n_rows, f_kept, dev = int(act_rows.shape[0]), int(act_rows.shape[1]), act_rows.device
    sw_max = sqrt_w.abs().amax()
    has_sw, sw_i1, sw_i2, _, _ = _pow2_prescale_f64(sw_max)
    e_sw = torch.where(
        has_sw, torch.floor(torch.log2(torch.where(has_sw, sw_max, torch.ones_like(sw_max)))), torch.zeros_like(sw_max)
    )
    sw_u = (sqrt_w * sw_i1) * sw_i2
    sw_pos = sqrt_w > 0.0
    x_max = torch.zeros((), device=dev, dtype=torch.float64)
    for f0 in range(0, f_kept, f_step):
        f1 = min(f_kept, f0 + f_step)
        x_blk = act_rows[:, f0:f1].detach().to(device=dev, dtype=torch.float64)
        x_max = torch.maximum(x_max, torch.where(sw_pos, x_blk.abs(), torch.zeros_like(x_blk)).amax())
    has_x, x_i1, x_i2, _, _ = _pow2_prescale_f64(x_max)
    e_x = torch.where(
        has_x, torch.floor(torch.log2(torch.where(has_x, x_max, torch.ones_like(x_max)))), torch.zeros_like(x_max)
    )
    a_u_max = torch.zeros((), device=dev, dtype=torch.float64)
    for f0 in range(0, f_kept, f_step):
        f1 = min(f_kept, f0 + f_step)
        x_blk = act_rows[:, f0:f1].detach().to(device=dev, dtype=torch.float64)
        a_u_max = torch.maximum(a_u_max, (((x_blk * x_i1) * x_i2) * sw_u).abs().amax())
    has_a, a_inv1, a_inv2, _, _ = _pow2_prescale_f64(a_u_max)
    e_ae = torch.where(
        has_a,
        torch.floor(torch.log2(torch.where(has_a, a_u_max, torch.ones_like(a_u_max)))),
        torch.zeros_like(a_u_max),
    )
    e_a = torch.where(has_a, e_x + e_sw + e_ae, torch.zeros_like(e_ae))
    k0_u = torch.zeros((n_rows, n_rows), device=dev, dtype=torch.float64)
    a_u_uf = torch.zeros((), device=dev, dtype=torch.bool)
    for f0 in range(0, f_kept, f_step):
        f1 = min(f_kept, f0 + f_step)
        x_blk = act_rows[:, f0:f1].detach().to(device=dev, dtype=torch.float64)
        a_u = ((((x_blk * x_i1) * x_i2) * sw_u) * a_inv1) * a_inv2
        a_u_uf = a_u_uf | ((x_blk != 0.0) & sw_pos & (a_u.abs() < 1e-145)).any()
        k0_u = k0_u + (a_u @ a_u.transpose(0, 1))
    tr_u = torch.diagonal(k0_u).sum() / float(n_rows)
    tr_le_floor = (~has_a) | (tr_u <= 0.0) | (2.0 * e_a + torch.log2(tr_u.clamp_min(1e-300)) < math.log2(1e-12))
    # R14-05: Keep regularizer in exact mantissa-exponent (lam_m, e_lam) so positive lam NEVER underflows pre-norm!
    m_l, e_l = math.frexp(lam_s)
    m_fl, e_fl = math.frexp(1e-12)
    _, tr_n, e_tr = _pow2_unit_f64(tr_u, tr_u)
    lam_raw_m = torch.where(tr_le_floor, torch.full_like(tr_u, m_fl * m_l), tr_n * m_l)
    lam_raw_e = torch.where(tr_le_floor, torch.full_like(tr_u, float(e_fl + e_l)), 2.0 * e_a + e_tr + float(e_l))
    has_lam, lam_m, e_lm = _pow2_unit_f64(lam_raw_m, lam_raw_m)
    e_lam = lam_raw_e + e_lm
    lam_t = torch.where(has_lam, _scale_exp2_3way_f64(lam_m, e_lam), torch.zeros_like(tr_u))
    has_k0 = has_a & (k0_u.abs().amax() > 0.0)
    _, e_k = _max_active_exp_f64([(has_k0, 2.0 * e_a), (has_lam, e_lam)])
    e_p = 2.0 * e_a - e_k
    k0_s = torch.where(has_k0, _scale_exp2_3way_f64(k0_u, e_p), torch.zeros_like(k0_u))
    lam_s_k = torch.where(has_lam, _scale_exp2_3way_f64(lam_m, e_lam - e_k), torch.zeros_like(lam_m))
    k_reg_s = k0_s + lam_s_k * torch.eye(n_rows, device=dev, dtype=torch.float64)
    return k0_u, k_reg_s, lam_t, lam_s_k, x_i1, x_i2, sw_u, e_sw, a_inv1, a_inv2, e_a, e_k, e_p, a_u_uf


def _two_prod_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Veltkamp-Dekker exact FP64 TwoProd ``a * b == p + e`` for bounded mantissas (R14-04!)."""
    p = a * b
    c = 134217729.0
    ca, cb = c * a, c * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, torch.where(torch.isfinite(p) & torch.isfinite(e), e, torch.zeros_like(p))


def _dd_matmul_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Veltkamp 26-bit split 106-bit matmul ``a.T @ b`` in O(p*d) memory (0 3D alloc, R14-04!)."""
    c = 134217729.0
    ca, cb = c * a, c * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    s1, e1 = _twosum_f64(ah.transpose(0, 1) @ bh, ah.transpose(0, 1) @ bl)
    s2, e2 = _twosum_f64(s1, al.transpose(0, 1) @ bh)
    return _twosum_f64(s2, e1 + e2 + al.transpose(0, 1) @ bl)


def _dd_mgs_has_rank_f64(a_hi: Tensor, a_lo: Tensor, rank: int) -> Tensor:
    """Column-pow2-scaled 106-bit Double-Double pivoted MGS detecting true rank >= rank down to 2^-80 (R14-04!)."""
    m_tot, dev = int(a_hi.shape[0]), a_hi.device
    if m_tot < rank:
        return torch.zeros((), device=dev, dtype=torch.bool)
    c_max = a_hi.abs().amax(dim=0, keepdim=True)
    has_c = torch.isfinite(c_max) & (c_max > 0.0)
    safe_cm = torch.where(has_c, c_max, torch.ones_like(c_max))
    e_c = torch.where(has_c, torch.floor(torch.log2(safe_cm)), torch.zeros_like(c_max))
    e_c1 = torch.trunc(0.5 * e_c)
    s1, s2 = torch.exp2(-e_c1), torch.exp2(e_c1 - e_c)
    ah = torch.where(has_c, (a_hi * s1) * s2, torch.zeros_like(a_hi))
    al = torch.where(has_c, (a_lo * s1) * s2, torch.zeros_like(a_lo))
    s0 = torch.zeros((), device=dev, dtype=torch.float64)
    s_last = torch.zeros((), device=dev, dtype=torch.float64)
    row_idx = torch.arange(m_tot, device=dev, dtype=torch.long)
    for step in range(rank):
        r_sq = (ah * ah + 2.0 * ah * al + al * al).sum(dim=-1).clamp_min(0.0)
        piv_i = torch.argmax(r_sq)
        p_sq = r_sq.index_select(0, piv_i).squeeze(0)
        p_norm = torch.sqrt(p_sq)
        if step == 0:
            s0 = p_norm
        s_last = p_norm
        if step + 1 < rank:
            has_p = torch.isfinite(p_sq) & (p_sq > 1e-200)
            vh_raw, vl_raw = ah.index_select(0, piv_i), al.index_select(0, piv_i)
            _, vp1, vp2, _, _ = _pow2_prescale_f64(torch.where(has_p, p_norm, torch.ones_like(p_norm)))
            vh, vl = (vh_raw * vp1) * vp2, (vl_raw * vp1) * vp2
            v_sq = (vh * vh + 2.0 * vh * vl).sum().clamp_min(0.0)
            inv_sq = torch.where(has_p & (v_sq > 0.0), 1.0 / torch.where(v_sq > 0.0, v_sq, torch.ones_like(v_sq)), 0.0)
            for _ in range(2):
                coeff = (ah * vh + ah * vl + al * vh).sum(dim=-1, keepdim=True) * inv_sq
                ph, pl = _two_prod_f64(coeff, vh)
                sh, se = _twosum_f64(ah, -ph)
                ah, al = _twosum_f64(sh, se + al - (pl + coeff * vl))
            piv_m = (row_idx == piv_i).unsqueeze(1)
            ah = torch.where(piv_m, torch.zeros_like(ah), ah)
            al = torch.where(piv_m, torch.zeros_like(al), al)
    return (s0 > 0.0) & (s_last > (2.0**-80) * s0)


def _c1_rank_ev_ok_f64(
    x_list: Sequence[Tensor],
    y_list: Sequence[Tensor],
    vec_all: Tensor,
    ev_all_u: Tensor,
    ev_noise: Tensor,
    rank: int,
) -> Tensor:
    """Certify C1 rank-k eigenvalue is above noise in bounded streaming O(chunk*d) memory (R13-05/R14-04/R17-01!)."""
    dev = ev_all_u.device
    if rank <= 1:
        return torch.ones((), device=dev, dtype=torch.bool)
    ev_rk = ev_all_u[rank - 1]
    pos_mask_f = (ev_all_u > ev_noise).to(dtype=torch.float64).unsqueeze(0)
    vec_t = vec_all.transpose(0, 1)
    d_out = int(vec_all.shape[0])
    has_perp = torch.zeros((), device=dev, dtype=torch.bool)
    tol_rel = 64.0 * float(d_out + 1) * 2.220446049250313e-16
    m_tot = sum(int(x_raw.shape[1]) for x_raw in x_list)
    use_dd_mgs = (m_tot * d_out) <= min(65_536, max(256, (d_out * d_out) // 4))
    xty_hi_rows: list[Tensor] = []
    xty_lo_rows: list[Tensor] = []
    p_chunk = 32
    for x_raw, y_raw in zip(x_list, y_list, strict=True):
        x_l = x_raw.detach().to(device=dev, dtype=torch.float64)
        y_l = y_raw.detach().to(device=dev, dtype=torch.float64)
        p_l = int(x_l.shape[1])
        _, xi1, xi2, _, _ = _pow2_prescale_f64(x_l.abs().amax())
        _, yi1, yi2, _, _ = _pow2_prescale_f64(y_l.abs().amax())
        x_u, y_u = (x_l * xi1) * xi2, (y_l * yi1) * yi2
        xy_uf = ((x_l != 0.0) & (x_u.abs() < 1e-290)).any() | ((y_l != 0.0) & (y_u.abs() < 1e-290)).any()
        del x_l, y_l
        c_max = torch.zeros((1, d_out), device=dev, dtype=torch.float64)
        for j0 in range(0, p_l, p_chunk):
            j1 = min(p_l, j0 + p_chunk)
            xty_c, xty_lo_c = _dd_matmul_f64(x_u[:, j0:j1], y_u)
            if use_dd_mgs:
                xty_hi_rows.append(xty_c)
                xty_lo_rows.append(xty_lo_c)
            c_max = torch.maximum(c_max, xty_c.abs().amax(dim=0, keepdim=True))
            r_max = xty_c.abs().amax(dim=-1, keepdim=True)
            has_r = torch.isfinite(r_max) & (r_max > 0.0)
            safe_rm = torch.where(has_r, r_max, torch.ones_like(r_max))
            xty_n = torch.where(has_r, xty_c / safe_rm, torch.zeros_like(xty_c))
            res_n = xty_n - ((xty_n @ vec_all) * pos_mask_f) @ vec_t
            row_n = torch.sqrt(xty_n.square().sum(dim=-1).clamp_min(0.0))
            res_norm = torch.sqrt(res_n.square().sum(dim=-1).clamp_min(0.0))
            has_perp = (
                has_perp
                | xy_uf
                | ((~torch.isfinite(xty_c).all(dim=-1)) | (has_r.squeeze(-1) & (res_norm > tol_rel * row_n))).any()
            )
            del xty_c, xty_lo_c, xty_n, res_n
        has_c = torch.isfinite(c_max) & (c_max > 0.0)
        safe_cm = torch.where(has_c, c_max, torch.ones_like(c_max))
        col_n_sq = torch.zeros((d_out,), device=dev, dtype=torch.float64)
        res_cn_sq = torch.zeros((d_out,), device=dev, dtype=torch.float64)
        for j0 in range(0, p_l, p_chunk):
            j1 = min(p_l, j0 + p_chunk)
            xty_c, _ = _dd_matmul_f64(x_u[:, j0:j1], y_u)
            res_raw = xty_c - ((xty_c @ vec_all) * pos_mask_f) @ vec_t
            col_n_sq = col_n_sq + (xty_c / safe_cm).square().sum(dim=0)
            res_cn_sq = res_cn_sq + (res_raw / safe_cm).square().sum(dim=0)
            del xty_c, res_raw
        col_n, res_cn = torch.sqrt(col_n_sq.clamp_min(0.0)), torch.sqrt(res_cn_sq.clamp_min(0.0))
        has_perp = has_perp | (has_c.squeeze(0) & (res_cn > tol_rel * col_n)).any()
        del x_u, y_u
    if use_dd_mgs and xty_hi_rows:
        has_perp = has_perp | _dd_mgs_has_rank_f64(torch.cat(xty_hi_rows, dim=0), torch.cat(xty_lo_rows, dim=0), rank)
    return (ev_rk > ev_noise) | (~has_perp)


def _exact_zero_xty_ok_f64(x64: Tensor, y_u: Tensor) -> Tensor:
    """Per-(feature, target) formal FP64 exact-zero proof via 12-bit Veltkamp split (R13-03/R13-04!)."""
    n_rows, p_x, d_y = int(x64.shape[0]), int(x64.shape[1]), int(y_u.shape[1])
    if n_rows > 1024:
        return torch.zeros((p_x, d_y), device=x64.device, dtype=torch.bool)

    def _col_12bit_clean(m: Tensor) -> Tensor:
        cm = m.abs().amax(dim=0, keepdim=True)
        has_c = torch.isfinite(cm) & (cm > 0.0)
        safe_c = torch.where(has_c, cm, torch.ones_like(cm))
        e_c = torch.where(has_c, torch.floor(torch.log2(safe_c)), torch.zeros_like(cm))
        e1 = torch.trunc(0.5 * e_c)
        ms = torch.where(has_c, (m * torch.exp2(-e1)) * torch.exp2(e1 - e_c), torch.zeros_like(m))
        in_rng = (m == 0.0) | (ms.abs() >= 2.0**-10)
        c_v = float((1 << 41) + 1) * ms
        m_hi = c_v - (c_v - ms)
        return (in_rng & (ms == m_hi)).all(dim=0)

    x_clean = _col_12bit_clean(x64)
    x_act = x64.abs().amax(dim=-1, keepdim=True) > 0.0
    y_clean = _col_12bit_clean(torch.where(x_act, y_u, torch.zeros_like(y_u)))
    return x_clean.unsqueeze(1) & y_clean.unsqueeze(0)


def _safe_frob_f64(t: Tensor) -> Tensor:
    """Overflow- and underflow-free FP64 Frobenius norm (preserves Inf/NaN, never collapses to 0.0, R10-05!)."""
    tm = t.abs().amax()
    is_fin = torch.isfinite(tm)
    has_v = is_fin & (tm > 0.0)
    safe_tm = torch.where(has_v, tm, torch.ones_like(tm))
    norm_v = torch.where(has_v, tm * torch.sqrt((t / safe_tm).square().sum().clamp_min(0.0)), torch.zeros_like(tm))
    return torch.where(is_fin, norm_v, tm)


@torch.no_grad()
def solve_spd_eigh_f64_v80(
    gram_spd: Tensor,
    rhs: Tensor,
    *,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
    solve_tol: float = 1e-7,
    rel_min_eig_tol: float = 1e-12,
    min_eig_floor: float = 0.0,
    use_cuda_graph: bool = True,
) -> dict[str, Tensor]:
    """Solve ``gram_spd @ X = rhs`` via full-spectrum ``full_eigh_f64_v80`` (transitively 0 external LAPACK deps).

    Enforces scale-relative SPD certification ``min_eig > max(min_eig_floor, rel_min_eig_tol * max_eig)``
    with ``max_eig > 0``, ALWAYS runs the eigensolver even on empty-column ``rhs``, and evaluates the
    final returned solution's Frobenius relative residual via overflow-free 3-way power-of-2 scaling (R10-05!).
    """
    _ = use_cuda_graph
    if gram_spd.ndim != 2 or gram_spd.shape[0] != gram_spd.shape[1]:
        raise ValueError(f"gram_spd must be square 2D [n, n], got {tuple(gram_spd.shape)}")
    if rhs.ndim not in (1, 2) or rhs.shape[0] != gram_spd.shape[0]:
        raise ValueError(f"rhs shape {tuple(rhs.shape)} incompatible with gram_spd {tuple(gram_spd.shape)}")
    res_tol = _req_pos_finite(residual_tol, "residual_tol")
    o_tol = _req_pos_finite(orth_tol, "orth_tol")
    s_tol = _req_pos_finite(solve_tol, "solve_tol")
    rel_tol = _req_nonneg_finite(rel_min_eig_tol, "rel_min_eig_tol")
    abs_floor = _req_nonneg_finite(min_eig_floor, "min_eig_floor")

    g64 = gram_spd.detach().to(dtype=torch.float64)
    b64 = rhs.detach().to(device=g64.device, dtype=torch.float64)
    was_1d = b64.ndim == 1
    b2 = b64.unsqueeze(1) if was_1d else b64
    n = int(g64.shape[0])
    dev = g64.device

    if n == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        sol_empty = b2.clone()
        return {
            "solution": sol_empty.squeeze(1) if was_1d else sol_empty,
            "ok": torch.isfinite(g64).all() & torch.isfinite(b2).all(),
            "evals": torch.empty((0,), device=dev, dtype=torch.float64),
            "evecs": torch.empty((0, 0), device=dev, dtype=torch.float64),
            "eig_res": z0,
            "orth_err": z0,
            "solve_rel_res": z0,
            "min_eig": z0,
        }

    evals, evecs, eig_ok, eig_res, orth_err = full_eigh_f64_v80(g64, residual_tol=res_tol, orth_tol=o_tol)
    max_eig = evals.amax()
    min_eig = evals.amin()
    eff_floor = torch.maximum(torch.full_like(max_eig, abs_floor), max_eig * rel_tol)
    spd_ok = (max_eig > 0.0) & (min_eig > eff_floor) & (min_eig > 0.0)

    if int(b2.numel()) == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        ok_empty = eig_ok & spd_ok & torch.isfinite(g64).all() & torch.isfinite(b2).all()
        sol_e = b2.clone()
        return {
            "solution": sol_e.squeeze(1) if was_1d else sol_e,
            "ok": ok_empty,
            "evals": evals,
            "evecs": evecs,
            "eig_res": eig_res,
            "orth_err": orth_err,
            "solve_rel_res": z0,
            "min_eig": min_eig,
        }

    # R10-05: Split-exponent power-of-2 prescaling eliminates safe_g_scale / safe_b_scale overflow!
    g_abs_max = g64.abs().amax()
    has_g, g_inv1, g_inv2, _, _ = _pow2_prescale_f64(g_abs_max)
    e_g = torch.where(
        has_g,
        torch.floor(torch.log2(torch.where(has_g, g_abs_max, torch.ones_like(g_abs_max)))),
        torch.zeros_like(g_abs_max),
    )
    g_u = (g64 * g_inv1) * g_inv2

    b_abs_max = b2.abs().amax()
    zero_rhs = torch.isfinite(b_abs_max) & (b_abs_max <= 0.0)
    _, b_u, e_b = _pow2_unit_f64(b2, b_abs_max)

    evals_u = (evals * g_inv1) * g_inv2
    eff_floor_u = (eff_floor * g_inv1) * g_inv2
    safe_evals_u = torch.where(evals_u > eff_floor_u, evals_u, torch.ones_like(evals_u))
    sol_clean = torch.where(
        zero_rhs,
        torch.zeros_like(b_u),
        _scale_exp2_3way_f64(evecs @ ((evecs.transpose(0, 1) @ b_u) / safe_evals_u.unsqueeze(1)), e_b - e_g),
    )

    # Evaluate residual of the ACTUAL returned sol_clean via overflow-free 3-way rescaling!
    b_norm_sc = _safe_frob_f64(b_u).clamp_min(1e-300)
    sol_sc = _scale_exp2_3way_f64(sol_clean, e_g - e_b)
    res_norm_sc = _safe_frob_f64(g_u @ sol_sc - b_u)
    eval_err_sc = 2.220446049250313e-16 * _safe_frob_f64(g_u.abs() @ sol_sc.abs() + b_u.abs())
    del sol_sc, b_u, g_u
    solve_rel_res = torch.where(zero_rhs, torch.zeros_like(b_norm_sc), (res_norm_sc + eval_err_sc) / b_norm_sc)

    ok = (
        eig_ok
        & spd_ok
        & torch.isfinite(g64).all()
        & torch.isfinite(b2).all()
        & torch.isfinite(sol_clean).all()
        & torch.isfinite(solve_rel_res)
        & (solve_rel_res <= s_tol)
    )
    return {
        "solution": sol_clean.squeeze(1) if was_1d else sol_clean,
        "ok": ok,
        "evals": evals,
        "evecs": evecs,
        "eig_res": eig_res,
        "orth_err": orth_err,
        "solve_rel_res": solve_rel_res,
        "min_eig": min_eig,
    }
