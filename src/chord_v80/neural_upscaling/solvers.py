# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-backprop closed-form GPU solvers using full-spectrum ``full_eigh_f64_v80`` (0 external LAPACK deps).

Strictly follows Section 7 of the Astra 6.3 (`xhigh`) Neural Upscaling Audit:
- Transitively zero external linear-algebra and zero ``chord_v80.numerics`` / ``cholesky_woodbury`` imports.
- Push-through ridge with prescaled diagnostics & Higham feature-contraction certification (R9-06/R10-06).
- Full-spectrum C1 certification with contraction error & underflow guards (R9-05/R10-04).
- Scale-safe C2 Schur-complement innovation with second-stage quadratic prescaling (R9-04/R10-03).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.neural_upscaling.eigh_f64 import full_eigh_f64_v80
from chord_v80.neural_upscaling.spd_solve import (
    DEFAULT_LAMBDA_GRID_V80,
    _c1_rank_ev_ok_f64,
    _c2_err_bounds_f64,
    _c2_eval_innovation_f64,
    _c2_quad_gain_f64,
    _exact_zero_xty_ok_f64,
    _mat_prod_uf_f64,
    _pow2_prescale_f64,
    _pow2_unit_f64,
    _req_nonneg_finite,
    _req_pos_finite,
    _ridge_prescaled_gram_f64,
    _safe_frob_f64,
    _scale_exp2_3way_f64,
    solve_spd_eigh_f64_v80,
)

__all__ = [
    "DEFAULT_LAMBDA_GRID_V80",
    "_pow2_prescale_f64",
    "_req_nonneg_finite",
    "_req_pos_finite",
    "_safe_frob_f64",
    "fit_push_through_down_ridge_v80",
    "fit_shared_dictionary_c1_v80",
    "fit_temporal_lag_c2_v80",
    "solve_spd_eigh_f64_v80",
]

_EPS64: float = 2.220446049250313e-16


@torch.no_grad()
def fit_push_through_down_ridge_v80(
    act_rows: Tensor,
    residual_rows: Tensor,
    *,
    row_weights: Tensor | None = None,
    lambda_scale: float = 1e-3,
    feature_tile: int = 2048,
    use_cuda_graph: bool = True,
) -> dict[str, Tensor]:
    """Sample-space ``[N, N]`` push-through ridge solve for ``Delta_D [d, f_kept]`` (R9-06/R10-06!)."""
    if act_rows.ndim != 2 or residual_rows.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got act={tuple(act_rows.shape)}, res={tuple(residual_rows.shape)}")
    n_rows, f_kept = int(act_rows.shape[0]), int(act_rows.shape[1])
    if int(residual_rows.shape[0]) != n_rows or n_rows == 0 or f_kept == 0 or int(residual_rows.shape[1]) == 0:
        raise ValueError(f"Row mismatch or empty input: act={tuple(act_rows.shape)}, res={tuple(residual_rows.shape)}")
    lam_s = _req_pos_finite(lambda_scale, "lambda_scale")
    if isinstance(feature_tile, bool) or not isinstance(feature_tile, int) or feature_tile <= 0:
        raise ValueError(f"feature_tile must be a positive int, got {feature_tile!r}")

    dev = act_rows.device
    r_f64 = residual_rows.detach().to(device=dev, dtype=torch.float64)
    if row_weights is None:
        sqrt_w = torch.ones((n_rows, 1), device=dev, dtype=torch.float64)
        w_ok = torch.ones((), device=dev, dtype=torch.bool)
    else:
        w_flat = row_weights.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        if int(w_flat.numel()) != n_rows:
            raise ValueError(f"row_weights length {int(w_flat.numel())} != n_rows {n_rows}")
        w_sum = w_flat.sum()
        w_clean = torch.where(torch.isfinite(w_flat), w_flat.clamp_min(0.0), torch.zeros_like(w_flat)).reshape(
            n_rows, 1
        )
        safe_ws = torch.where(torch.isfinite(w_sum) & (w_sum > 0.0), w_sum, torch.ones_like(w_sum))
        w_norm = w_clean / safe_ws
        sqrt_w = torch.sqrt(w_clean)
        no_w_drop = (~((w_clean > 0.0) & ((w_norm < 1e-300) | (sqrt_w < 1e-150)))).all()
        w_ok = torch.isfinite(w_flat).all() & (w_flat >= 0.0).all() & torch.isfinite(w_sum) & (w_sum > 0.0) & no_w_drop

    f_step = int(feature_tile)
    k0_u, k_reg_s, lam_t, lam_s_k, x_i1, x_i2, sw_u, e_sw, a_inv1, a_inv2, e_a, e_k, e_p, a_u_uf = (
        _ridge_prescaled_gram_f64(act_rows, sqrt_w, lam_s, f_step)
    )

    sw_pos = sqrt_w > 0.0
    r_raw_max = torch.where(sw_pos, r_f64.abs(), torch.zeros_like(r_f64)).amax()
    has_rr, rr_i1, rr_i2, _, _ = _pow2_prescale_f64(r_raw_max)
    e_rr = torch.where(
        has_rr,
        torch.floor(torch.log2(torch.where(has_rr, r_raw_max, torch.ones_like(r_raw_max)))),
        torch.zeros_like(r_raw_max),
    )
    r_w_raw = ((r_f64 * rr_i1) * rr_i2) * sw_u
    r_max = r_w_raw.abs().amax()
    has_r, s_inv1, s_inv2, _, _ = _pow2_prescale_f64(r_max)
    e_re = torch.where(
        has_r, torch.floor(torch.log2(torch.where(has_r, r_max, torch.ones_like(r_max)))), torch.zeros_like(r_max)
    )
    e_y = torch.where(has_r, e_rr + e_sw + e_re, torch.zeros_like(e_re))
    r_w_u = (r_w_raw * s_inv1) * s_inv2
    solved = solve_spd_eigh_f64_v80(k_reg_s, r_w_u, use_cuda_graph=use_cuda_graph)
    z_sol_s = solved["solution"]
    z_sol = _scale_exp2_3way_f64(z_sol_s, e_y - e_k)

    # R10-06 / R11-06 / R13-06: Scale-safe Delta_D & unified Higham contraction + quadratic gain certification!
    d_model = int(r_f64.shape[1])
    delta_d = torch.empty((d_model, f_kept), device=dev, dtype=torch.float64)
    z_abs_t = z_sol_s.abs().transpose(0, 1)
    gamma_r = float(n_rows + f_kept) * _EPS64
    err_fac = gamma_r + 4.0 * solved["solve_rel_res"]
    n_dd_s = torch.zeros((), device=dev, dtype=torch.float64)
    n_err_dd_s = torch.zeros((), device=dev, dtype=torch.float64)
    has_dd_contrib = torch.zeros((), device=dev, dtype=torch.bool)
    for f0 in range(0, f_kept, f_step):
        f1 = min(f_kept, f0 + f_step)
        x_blk = act_rows[:, f0:f1].detach().to(device=dev, dtype=torch.float64)
        a_u = ((((x_blk * x_i1) * x_i2) * sw_u) * a_inv1) * a_inv2
        dd_blk_s = z_sol_s.transpose(0, 1) @ a_u
        delta_d[:, f0:f1] = _scale_exp2_3way_f64(dd_blk_s, e_y + e_a - e_k)
        abs_blk = z_abs_t @ a_u.abs()
        has_dd_contrib = has_dd_contrib | (abs_blk > 0.0).any()
        n_dd_s = torch.hypot(n_dd_s, _safe_frob_f64(dd_blk_s))
        n_err_dd_s = torch.hypot(n_err_dd_s, _safe_frob_f64(err_fac * abs_blk))

    pred_s = k0_u @ z_sol_s
    pred_u = _scale_exp2_3way_f64(pred_s, e_p)
    base_e_u = r_w_u.square().sum()
    resid_e_u = (r_w_u - pred_u).square().sum()
    pred_sq_p = _scale_exp2_3way_f64(pred_s.square().sum(), e_p)
    pen_s = (r_w_u * pred_s).sum()
    quad_s = 2.0 * pen_s - pred_sq_p
    safe_base_u = torch.where(base_e_u > 0.0, base_e_u, torch.ones_like(base_e_u))
    rho_f = torch.where(
        has_r & (base_e_u > 0.0), _scale_exp2_3way_f64(quad_s / safe_base_u, e_p), torch.zeros_like(base_e_u)
    )
    base_energy = _scale_exp2_3way_f64(base_e_u, 2.0 * e_y)
    resid_energy = _scale_exp2_3way_f64(resid_e_u, 2.0 * e_y)
    quadratic_gain = _scale_exp2_3way_f64(quad_s, 2.0 * e_y + e_p)
    penalized_gain = _scale_exp2_3way_f64(pen_s, 2.0 * e_y + e_p)

    err_pred_s = _safe_frob_f64(err_fac * (k0_u.abs() @ z_sol_s.abs()))
    n_rw_u, n_pred_s = _safe_frob_f64(r_w_u), _safe_frob_f64(pred_s)
    err_quad_s = (
        (2.0 * n_rw_u + _scale_exp2_3way_f64(2.0 * n_pred_s + err_pred_s, e_p)) * err_pred_s
        + 64.0 * _EPS64 * (2.0 * (r_w_u.abs() * pred_s.abs()).sum() + pred_sq_p)
        + 2.0 * lam_s_k * (2.0 * n_dd_s + n_err_dd_s) * n_err_dd_s
    )
    out_scale_ok = (
        (lam_t >= 1e-307)
        & ((n_dd_s == 0.0) | (delta_d.abs().amax() >= 1e-300))
        & ((quad_s == 0.0) | (quadratic_gain >= 1e-300) | ((base_energy < 1e-300) & (rho_f >= 1e-300)))
    )
    quad_resolved = (
        (~a_u_uf)
        & out_scale_ok
        & (quad_s >= 0.0)
        & (((~has_dd_contrib) & (err_quad_s == 0.0)) | (quad_s > 64.0 * err_quad_s))
    )
    all_ok = (
        solved["ok"]
        & w_ok
        & quad_resolved
        & torch.isfinite(r_f64).all()
        & torch.isfinite(k0_u).all()
        & torch.isfinite(z_sol).all()
        & torch.isfinite(delta_d).all()
        & torch.isfinite(torch.stack((lam_t, base_energy, resid_energy, quadratic_gain, penalized_gain, rho_f))).all()
    )

    return {
        "delta_down": delta_d,
        "ok": all_ok,
        "lam": lam_t,
        "base_energy": base_energy,
        "resid_energy": resid_energy,
        "quadratic_gain": quadratic_gain,
        "penalized_gain": penalized_gain,
        "rho_f": rho_f,
        "solve_rel_res": solved["solve_rel_res"],
        "eig_res": solved["eig_res"],
        "orth_err": solved["orth_err"],
    }


@torch.no_grad()
def fit_shared_dictionary_c1_v80(
    layer_features: Sequence[Tensor],
    layer_residuals: Sequence[Tensor],
    *,
    rank: int,
    private_ranks: Sequence[int] | None = None,
    lambda_scale: float = 1e-4,
    objective: str = "raw",
    use_cuda_graph: bool = True,
) -> dict[str, Any]:
    """Fit C1 globally optimal cross-layer shared dictionary ``U_global [d, r]`` via full-spectrum eigh (R10-04!)."""
    n_layers = len(layer_features)
    if n_layers == 0 or len(layer_residuals) != n_layers:
        raise ValueError("layer_features and layer_residuals must be non-empty sequences of equal length")
    if objective not in ("raw", "penalized"):
        raise ValueError(f"Unsupported objective={objective!r}; expected 'raw' or 'penalized'")
    d_model = int(layer_residuals[0].shape[1])
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0 or rank > d_model:
        raise ValueError(f"rank ({rank!r}) must be an int in [1, d_model={d_model}]")
    lam_s = _req_pos_finite(lambda_scale, "lambda_scale")
    if private_ranks is not None:
        if len(private_ranks) != n_layers:
            raise ValueError(f"private_ranks length {len(private_ranks)} != n_layers {n_layers}")
        if any(isinstance(r, bool) or not isinstance(r, int) or r < 0 or r > d_model for r in private_ranks):
            raise ValueError(f"private_ranks entries must be ints in [0, d_model={d_model}]")

    dev = layer_residuals[0].device
    z0_f = torch.zeros((), device=dev, dtype=torch.float64)
    y_act_max, y_abs_max, base_energy_total = z0_f, z0_f, z0_f
    all_ok = torch.ones((), device=dev, dtype=torch.bool)
    for idx in range(n_layers):
        x_l = layer_features[idx].detach().to(device=dev, dtype=torch.float64)
        y_l = layer_residuals[idx].detach().to(device=dev, dtype=torch.float64)
        if (
            x_l.ndim != 2
            or y_l.ndim != 2
            or x_l.shape[0] != y_l.shape[0]
            or y_l.shape[1] != d_model
            or int(x_l.shape[0]) == 0
            or int(x_l.shape[1]) == 0
        ):
            raise ValueError(f"Layer {idx} shape mismatch or empty: X={tuple(x_l.shape)}, Y={tuple(y_l.shape)}")
        all_ok = all_ok & torch.isfinite(x_l).all() & torch.isfinite(y_l).all()
        base_energy_total = base_energy_total + y_l.square().sum()
        y_abs_max = torch.maximum(y_abs_max, y_l.abs().amax())
        act_l = x_l.abs().amax(dim=-1, keepdim=True) > 0.0
        y_act_max = torch.maximum(y_act_max, torch.where(act_l, y_l, torch.zeros_like(y_l)).abs().amax())
        del x_l, y_l, act_l

    _, s_inv1, s_inv2, s_fwd1, s_fwd2 = _pow2_prescale_f64(y_act_max)
    c_opt_sum_u = torch.zeros((d_model, d_model), device=dev, dtype=torch.float64)
    private_energy_u = torch.zeros((), device=dev, dtype=torch.float64)
    err_c_total = torch.zeros((), device=dev, dtype=torch.float64)
    c1_y_uf = torch.zeros((), device=dev, dtype=torch.bool)
    c1_uf = torch.zeros((), device=dev, dtype=torch.bool)
    any_xy = torch.zeros((), device=dev, dtype=torch.bool)
    for idx in range(n_layers):
        x_l = layer_features[idx].detach().to(device=dev, dtype=torch.float64)
        y_l = layer_residuals[idx].detach().to(device=dev, dtype=torch.float64)
        n_l, p_l = int(x_l.shape[0]), int(x_l.shape[1])
        act_l = x_l.abs().amax(dim=-1, keepdim=True) > 0.0
        y_act_l = torch.where(act_l, y_l, torch.zeros_like(y_l))
        y_u = (y_act_l * s_inv1) * s_inv2
        c1_y_uf = c1_y_uf | ((y_act_l != 0.0) & (y_u.abs() < 1e-300)).any()
        xtx = x_l.transpose(0, 1) @ x_l
        tr_m = (torch.diagonal(xtx).sum() / float(p_l)).clamp_min(1e-12)
        k_reg = xtx + (tr_m * lam_s) * torch.eye(p_l, device=dev, dtype=torch.float64)
        xty_u = x_l.transpose(0, 1) @ y_u
        sol = solve_spd_eigh_f64_v80(k_reg, xty_u, use_cuda_graph=use_cuda_graph)
        all_ok = all_ok & sol["ok"]
        k_inv_xty_u = sol["solution"]

        pred_u = x_l @ k_inv_xty_u
        c_pen_l = xty_u.transpose(0, 1) @ k_inv_xty_u
        diag_pen_l = torch.diagonal(c_pen_l).clone()
        diag_raw_l = 2.0 * diag_pen_l - pred_u.square().sum(dim=0)
        c_opt_l = 0.5 * (c_pen_l + c_pen_l.transpose(0, 1))
        del c_pen_l
        if objective == "raw":
            c_opt_l.mul_(2.0).sub_(pred_u.transpose(0, 1) @ pred_u)
            c_opt_l = 0.5 * (c_opt_l + c_opt_l.transpose(0, 1))
        c_opt_sum_u.add_(c_opt_l)

        # R9-05 / R10-04: Contraction error propagation + explicit nonzero X^T X / objective / error underflow guard!
        gamma_l = float(n_l + p_l + d_model) * _EPS64
        x_abs, y_u_abs = x_l.abs(), y_u.abs()
        x_nz, y_nz = (x_abs > 0.0).to(dtype=torch.float64), (y_u_abs > 0.0).to(dtype=torch.float64)
        has_xy_l = ((x_nz.transpose(0, 1) @ y_nz) > 0.0).any()
        any_xy = any_xy | has_xy_l
        xtx_uf_l = (((x_nz.transpose(0, 1) @ x_nz) > 0.0) & ((x_abs.transpose(0, 1) @ x_abs) < 1e-300)).any()
        n_err_xty = _safe_frob_f64(gamma_l * (x_abs.transpose(0, 1) @ y_u_abs))
        n_err_k = _safe_frob_f64(gamma_l * (x_abs.transpose(0, 1) @ x_abs))
        n_xty, n_sol = _safe_frob_f64(xty_u), _safe_frob_f64(k_inv_xty_u)
        n_x, n_pred = _safe_frob_f64(x_l), _safe_frob_f64(pred_u)
        k_min = sol["min_eig"].clamp_min(1e-300)
        err_sol_l = (n_err_xty + n_err_k * n_sol) / k_min + 4.0 * sol["solve_rel_res"] * n_sol
        d_pen_l = n_err_xty * (n_sol + err_sol_l) + n_xty * err_sol_l + 8.0 * gamma_l * (n_xty * n_sol)
        err_pred_l = n_x * err_sol_l + gamma_l * _safe_frob_f64(x_abs @ k_inv_xty_u.abs())
        d_raw_l = 2.0 * d_pen_l + (2.0 * n_pred + err_pred_l) * err_pred_l
        d_c_l = d_raw_l if objective == "raw" else d_pen_l
        col_xty_nz, col_pred_nz = (xty_u.abs() > 0.0).any(dim=0), (pred_u.abs() > 0.0).any(dim=0)
        col_uf_l = (
            (col_xty_nz & (diag_pen_l < 1e-290)).any()
            | (col_pred_nz & (diag_raw_l < 1e-290)).any()
            | _mat_prod_uf_f64(x_l, y_u)
        )
        c1_uf = (
            c1_uf
            | xtx_uf_l
            | col_uf_l
            | (
                has_xy_l
                & (
                    (n_err_xty < 1e-300)
                    | (d_c_l < 1e-300)
                    | ((n_xty > 0.0) & (n_xty < 1e-140))
                    | ((n_sol > 0.0) & (n_sol < 1e-140))
                )
            )
        )
        err_c_total = err_c_total + d_c_l
        del x_l, y_l, act_l, y_act_l, y_u, xtx, k_reg, xty_u, sol, k_inv_xty_u, pred_u, x_abs, y_u_abs, x_nz, y_nz

        if private_ranks is not None:
            r_priv = int(private_ranks[idx])
            if r_priv > 0:
                ev_p_all, _, ok_p, _, _ = full_eigh_f64_v80(c_opt_l)
                all_ok = all_ok & ok_p
                private_energy_u = private_energy_u + ev_p_all[:r_priv].clamp_min(0.0).sum()
        del c_opt_l

    ev_all_u, vec_all, ok_u, eig_res_u, orth_err_u = full_eigh_f64_v80(c_opt_sum_u)
    del c_opt_sum_u
    all_ok = all_ok & ok_u
    u_global = vec_all[:, :rank]
    ev_u = (((ev_all_u[:rank] * s_fwd1) * s_fwd2) * s_fwd1) * s_fwd2

    layer_maps: list[Tensor] = []
    z0_c1 = torch.zeros((), device=dev, dtype=torch.float64)
    shared_resid_total, base_sc_sq, resid_sc_sq, raw_gain_u, pen_gain_u = z0_c1, z0_c1, z0_c1, z0_c1, z0_c1
    has_y_scale = torch.isfinite(y_abs_max) & (y_abs_max > 0.0)
    safe_ys = torch.where(has_y_scale, y_abs_max, torch.ones_like(y_abs_max))
    for idx in range(n_layers):
        x_l = layer_features[idx].detach().to(device=dev, dtype=torch.float64)
        y_l = layer_residuals[idx].detach().to(device=dev, dtype=torch.float64)
        p_l = int(x_l.shape[1])
        act_l = x_l.abs().amax(dim=-1, keepdim=True) > 0.0
        y_u = (torch.where(act_l, y_l, torch.zeros_like(y_l)) * s_inv1) * s_inv2
        xtx = x_l.transpose(0, 1) @ x_l
        tr_m = (torch.diagonal(xtx).sum() / float(p_l)).clamp_min(1e-12)
        k_reg = xtx + (tr_m * lam_s) * torch.eye(p_l, device=dev, dtype=torch.float64)
        xty_u_g = x_l.transpose(0, 1) @ (y_u @ u_global)
        sol_u = solve_spd_eigh_f64_v80(k_reg, xty_u_g, use_cuda_graph=use_cuda_graph)
        all_ok, k_u = all_ok & sol_u["ok"], sol_u["solution"]
        pen_l_u = (xty_u_g * k_u).sum()
        pen_gain_u = pen_gain_u + pen_l_u
        raw_gain_u = raw_gain_u + 2.0 * pen_l_u - (x_l @ k_u).square().sum()
        b_l = (k_u.transpose(0, 1) * s_fwd1) * s_fwd2
        layer_maps.append(b_l)
        y_hat = (x_l @ b_l.transpose(0, 1)) @ u_global.transpose(0, 1)
        shared_resid_total = shared_resid_total + (y_l - y_hat).square().sum()
        base_sc_sq = base_sc_sq + (y_l / safe_ys).square().sum()
        resid_sc_sq = resid_sc_sq + ((y_l - y_hat) / safe_ys).square().sum()
        del x_l, y_l, act_l, y_u, xtx, k_reg, xty_u_g, sol_u, k_u, y_hat
    base_norm = torch.where(has_y_scale, safe_ys * torch.sqrt(base_sc_sq.clamp_min(0.0)), torch.zeros_like(safe_ys))
    resid_norm = torch.where(has_y_scale, safe_ys * torch.sqrt(resid_sc_sq.clamp_min(0.0)), torch.zeros_like(safe_ys))

    active_gain_u = raw_gain_u if objective == "raw" else pen_gain_u
    ev_noise = 64.0 * (err_c_total + eig_res_u * ev_all_u[0].clamp_min(0.0))
    rank_ev_ok = _c1_rank_ev_ok_f64(layer_features, layer_residuals, vec_all, ev_all_u, ev_noise, rank)
    c1_form_ok = (
        (~c1_y_uf)
        & (~c1_uf)
        & rank_ev_ok
        & torch.isfinite(err_c_total)
        & (
            ((~any_xy) & (err_c_total == 0.0))
            | ((err_c_total > 0.0) & (ev_all_u[0] > 64.0 * err_c_total) & (active_gain_u > 64.0 * err_c_total))
        )
    )
    raw_gain = (((raw_gain_u * s_fwd1) * s_fwd2) * s_fwd1) * s_fwd2
    pen_gain = (((pen_gain_u * s_fwd1) * s_fwd2) * s_fwd1) * s_fwd2
    private_energy_sum = (((private_energy_u * s_fwd1) * s_fwd2) * s_fwd1) * s_fwd2
    active_gain = raw_gain if objective == "raw" else pen_gain
    spectral_advantage = active_gain - private_energy_sum
    base_energy_fin = torch.isfinite(base_energy_total) & torch.isfinite(shared_resid_total)
    safe_resid_e = torch.where(base_energy_fin, shared_resid_total, base_energy_total)
    all_ok = (
        all_ok
        & c1_form_ok
        & torch.isfinite(u_global).all()
        & torch.isfinite(torch.stack((raw_gain, pen_gain, spectral_advantage, base_norm, resid_norm))).all()
    )
    return {
        "u_global": u_global,
        "layer_maps": layer_maps,
        "ok": all_ok,
        "objective": objective,
        "spectral_certified": all_ok,
        "base_energy": base_energy_total,
        "shared_resid_energy": safe_resid_e,
        "base_norm": base_norm,
        "shared_resid_norm": resid_norm,
        "base_energy_finite": base_energy_fin,
        "shared_gain": active_gain,
        "raw_gain": raw_gain,
        "penalized_gain": pen_gain,
        "private_gain_bound": private_energy_sum,
        "spectral_advantage": spectral_advantage,
        "top_evals": ev_u,
        "eig_res": eig_res_u,
        "orth_err": orth_err_u,
    }


@torch.no_grad()
def fit_temporal_lag_c2_v80(
    current_x: Tensor,
    lag_z: Tensor,
    target_y: Tensor,
    *,
    lambda_scale: float = 1e-4,
    use_cuda_graph: bool = True,
) -> dict[str, Tensor]:
    """Fit C2 causal lag ridge & exact Schur-complement innovation ``tr(b^T S^{-1} b)`` (§6 C2, R10-03!)."""
    if current_x.ndim != 2 or lag_z.ndim != 2 or target_y.ndim != 2:
        raise ValueError("current_x, lag_z, and target_y must be 2D tensors")
    n_rows = int(current_x.shape[0])
    if int(lag_z.shape[0]) != n_rows or int(target_y.shape[0]) != n_rows or n_rows == 0:
        raise ValueError("Row count mismatch or empty batch in fit_temporal_lag_c2_v80")
    lam_s = _req_pos_finite(lambda_scale, "lambda_scale")
    dev = current_x.device
    x64 = current_x.detach().to(dtype=torch.float64)
    z64 = lag_z.detach().to(device=dev, dtype=torch.float64)
    y64 = target_y.detach().to(device=dev, dtype=torch.float64)
    p_x, p_z = int(x64.shape[1]), int(z64.shape[1])
    if p_x == 0 or p_z == 0 or int(y64.shape[1]) == 0:
        raise ValueError("Feature and target dimensions must be positive")

    xtx = x64.transpose(0, 1) @ x64
    ztz = z64.transpose(0, 1) @ z64
    tr_scale = ((torch.diagonal(xtx).sum() + torch.diagonal(ztz).sum()) / float(p_x + p_z)).clamp_min(1e-12)
    lam_t = tr_scale * lam_s

    k_mat = xtx + lam_t * torch.eye(p_x, device=dev, dtype=torch.float64)
    b_cross = x64.transpose(0, 1) @ z64
    active_rows = (x64.abs().amax(dim=-1) > 0.0) | (z64.abs().amax(dim=-1) > 0.0)
    y_act = torch.where(active_rows.unsqueeze(1), y64, torch.zeros_like(y64))
    y_act_max = y_act.abs().amax()
    has_act_y, s_inv1, s_inv2, s_fwd1, s_fwd2 = _pow2_prescale_f64(y_act_max)
    e_y = torch.where(
        has_act_y,
        torch.floor(torch.log2(torch.where(has_act_y, y_act_max, torch.ones_like(y_act_max)))),
        torch.zeros_like(y_act_max),
    )
    y_u = (y_act * s_inv1) * s_inv2

    xty_u = x64.transpose(0, 1) @ y_u
    err_xty_u = (float(n_rows) * _EPS64) * (x64.abs().transpose(0, 1) @ y_u.abs())

    sol_k_b = solve_spd_eigh_f64_v80(k_mat, b_cross, use_cuda_graph=use_cuda_graph)
    sol_k_y = solve_spd_eigh_f64_v80(k_mat, xty_u, use_cuda_graph=use_cuda_graph)
    m_proj = sol_k_b["solution"]
    w_x_only_u = sol_k_y["solution"]
    z_perp = z64 - x64 @ m_proj
    eye_pz = torch.eye(p_z, device=dev, dtype=torch.float64)
    s_raw = z_perp.transpose(0, 1) @ z_perp + lam_t * (m_proj.transpose(0, 1) @ m_proj + eye_pz)
    s_sym = 0.5 * (s_raw + s_raw.transpose(0, 1))
    r0_u = y_u - x64 @ w_x_only_u

    # R11-03: Prescale z_perp by power-of-2 BEFORE forming Schur RHS b_schur so Z~1e-140 * r0~1e-190 never underflows!
    n_zp = _safe_frob_f64(z_perp)
    has_zp, zp_mat_n, e_zp = _pow2_unit_f64(z_perp, n_zp)
    lam_zp = _scale_exp2_3way_f64(lam_t, -e_zp)
    b_schur_s = zp_mat_n.transpose(0, 1) @ r0_u + lam_zp * (m_proj.transpose(0, 1) @ w_x_only_u)
    sol_s = solve_spd_eigh_f64_v80(s_sym, b_schur_s, use_cuda_graph=use_cuda_graph)
    w_z_s = sol_s["solution"]

    s_min_eig = sol_s["min_eig"].clamp_min(1e-300)
    z_col_unproj, y_col_unproj, err_s_norm, err_b_mat, err_b_norm, _ = _c2_err_bounds_f64(
        x64,
        z64,
        y_u,
        b_cross,
        xty_u,
        err_xty_u,
        m_proj,
        w_x_only_u,
        z_perp,
        zp_mat_n,
        r0_u,
        e_zp,
        lam_zp,
        sol_k_b,
        sol_k_y,
    )
    n_w0, n_m = _safe_frob_f64(w_x_only_u), _safe_frob_f64(m_proj)
    n_b, n_wz = _safe_frob_f64(b_schur_s), _safe_frob_f64(w_z_s)
    err_wz_s = (err_b_norm + err_s_norm * n_wz) / s_min_eig

    # R10-03 / R11-03: Per-vector unit-exponent scaling keeps t1/t2/t3/pen & perturbation bounds O(1) across ALL scales!
    raw_r, err_raw_r, e_ref, ok2, pen_m, e2, dwx_n, e_dwx = _c2_eval_innovation_f64(
        lam_t,
        w_x_only_u,
        b_schur_s,
        w_z_s,
        m_proj,
        zp_mat_n,
        has_zp,
        e_zp,
        n_zp,
        n_w0,
        n_m,
        n_b,
        n_wz,
        err_b_norm,
        err_wz_s,
        sol_k_b["solve_rel_res"] + sol_k_y["solve_rel_res"] + sol_s["solve_rel_res"],
    )
    z_s = torch.zeros_like(e_ref)

    w_x_only = (w_x_only_u * s_fwd1) * s_fwd2
    w_z = _scale_exp2_3way_f64(w_z_s, e_y + e_zp)
    w_x = w_x_only + _scale_exp2_3way_f64(dwx_n, e_y + e_dwx)
    raw_innovation = _scale_exp2_3way_f64(raw_r, 2.0 * e_y + e_ref)
    penalized_innovation = torch.where(ok2, _scale_exp2_3way_f64(pen_m, 2.0 * e_y + e2), z_s)
    cur_gain, joint_gain = _c2_quad_gain_f64(x64, xty_u, w_x_only_u, raw_r, e_ref, e_y)

    entry_zero = (xty_u == 0.0) & (err_xty_u == 0.0)
    entry_res = xty_u.abs() > 64.0 * err_xty_u
    xty_resolved = (entry_zero | entry_res | ((xty_u == 0.0) & _exact_zero_xty_ok_f64(x64, y_u))).all()
    cur_scale_ok = xty_resolved & ((xty_u == 0.0).all() | (torch.isfinite(cur_gain) & (cur_gain >= 1e-300)))
    raw_scale_ok = (raw_r == 0.0) | (torch.isfinite(raw_innovation) & (raw_innovation.abs() >= 1e-300))
    pen_scale_ok = ((b_schur_s == 0.0).all() & ((~ok2) | (pen_m == 0.0))) | (
        torch.isfinite(penalized_innovation) & (penalized_innovation >= 1e-300)
    )
    in_scale_ok = (~has_act_y) | (y_act_max >= 1e-300)
    y_u_uf = ((y_act != 0.0) & (y_u.abs() < 1e-300)).any()
    c2_uf = (
        _mat_prod_uf_f64(x64, x64)
        | _mat_prod_uf_f64(z64, z64)
        | _mat_prod_uf_f64(x64, y_u)
        | _mat_prod_uf_f64(zp_mat_n, r0_u)
        | _mat_prod_uf_f64(m_proj, w_x_only_u)
    )
    b_entry_zero = (b_schur_s == 0.0) & (err_b_mat == 0.0)
    b_entry_res = b_schur_s.abs() > 64.0 * err_b_mat
    b_exact_z = (
        (b_schur_s == 0.0) & z_col_unproj.unsqueeze(1) & y_col_unproj.unsqueeze(0) & _exact_zero_xty_ok_f64(z64, y_u)
    )
    b_resolved = (~y_u_uf) & (~c2_uf) & (b_entry_zero | b_entry_res | b_exact_z).all()
    schur_cond_ok = (
        (err_s_norm <= 1e-3 * s_min_eig)
        & torch.isfinite(err_raw_r)
        & (err_raw_r <= 1e-4 * raw_r.abs())
        & (b_resolved & cur_scale_ok & raw_scale_ok & pen_scale_ok & in_scale_ok)
    )

    y_max = y64.abs().amax()
    has_y = torch.isfinite(y_max) & (y_max > 0.0)
    safe_ym = torch.where(has_y, y_max, torch.ones_like(y_max))
    e_ym = torch.where(has_y, torch.floor(torch.log2(safe_ym)), torch.zeros_like(safe_ym))
    _, ym_inv1, ym_inv2, _, _ = _pow2_prescale_f64(y_max)
    base_sc_sq = ((y64 * ym_inv1) * ym_inv2).square().sum()
    base_norm = torch.where(
        has_y, _scale_exp2_3way_f64(torch.sqrt(base_sc_sq.clamp_min(0.0)), e_ym), torch.zeros_like(y_max)
    )
    base_energy = y64.square().sum()
    safe_bsc = torch.where(base_sc_sq > 0.0, base_sc_sq, torch.ones_like(base_sc_sq))
    innovation_frac = torch.where(
        has_y & (base_sc_sq > 0.0),
        _scale_exp2_3way_f64(raw_r / safe_bsc, 2.0 * (e_y - e_ym) + e_ref),
        torch.zeros_like(y_max),
    )
    all_ok = (
        (sol_k_b["ok"] & sol_k_y["ok"] & sol_s["ok"] & schur_cond_ok)
        & (torch.isfinite(y64).all() & torch.isfinite(w_x).all() & torch.isfinite(w_z).all())
        & torch.isfinite(
            torch.stack((lam_t, cur_gain, joint_gain, raw_innovation, penalized_innovation, innovation_frac, base_norm))
        ).all()
    )

    return {
        "w_x": w_x,
        "w_z": w_z,
        "w_x_only": w_x_only,
        "ok": all_ok,
        "lam": lam_t,
        "base_energy": base_energy,
        "base_norm": base_norm,
        "current_gain": cur_gain,
        "joint_gain": joint_gain,
        "raw_innovation": raw_innovation,
        "penalized_innovation": penalized_innovation,
        "innovation_frac": innovation_frac,
    }
