# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-site alignment, exact smaller-Gram/Cholesky transport, source refit & BF16-verified nulls."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.functional_transport import (
    _mgs2_col_basis_f64,
    build_matched_orthogonal_null_v80,
    evaluate_alignment_heldout_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.stage1b.config import MAX_SAFE_GRAM_DIM_LIMIT_V80
from chord_v80.skill_discovery.stage1b.local_linalg import (
    _CHOL_PANEL_GRAPH_CACHE,
    _chol_block_cached_f64,
    _chol_cond_lower_bound_f64,
    _deflated_svd_small_f64,
    _eigh_f64,
    _top_k_right_subspace_f64,
    _unsquared_deflated_svd_f64,
    cholesky_factor_inplace_f64,
    cholesky_solve_factored_f64,
    clear_chol_panel_graph_cache_v80,
    decompose_obstruction_scalable_f64,
)
from chord_v80.skill_discovery.stage1b.tangent_observatory import calibrate_relative_branch_rms_dose_v80

__all__ = [
    "_CHOL_PANEL_GRAPH_CACHE",
    "_chol_block_cached_f64",
    "_top_k_right_subspace_f64",
    "build_dose_matched_transport_and_nulls_v80",
    "cholesky_factor_inplace_f64",
    "cholesky_solve_factored_f64",
    "clear_chol_panel_graph_cache_v80",
    "decompose_obstruction_scalable_f64",
    "fit_per_site_alignments_v80",
    "fit_sample_normalized_transport_v80",
    "verify_source_identity_and_refit_v80",
]

_OBS_EXPORT_KEYS = (
    "e_access", "e_rank", "e_fit", "e_fit_excess",
    "pythagorean_rel_err", "numerical_rank_truncated", "is_unrestricted_lower_bound",
)


@torch.no_grad()
def _solve_exact_g_metric_rank_r_f64(
    xc: Tensor,
    yc: Tensor,
    xp: Tensor,
    *,
    rank: int,
    lambda_prose: float,
    rho: float,
    eigh_dim_limit: int = MAX_SAFE_GRAM_DIM_LIMIT_V80,
    block_size: int = 128,
) -> dict[str, Tensor]:
    """Exact ``G``-metric rank-``r`` solver: unsquared deflated SVD (<=4096) or CUDAGraph Cholesky (>4096)."""
    dev = xc.device
    n_c, d_in = int(xc.shape[0]), int(xc.shape[1])
    d_out = int(yc.shape[1])
    if d_out > MAX_SAFE_GRAM_DIM_LIMIT_V80:
        raise ValueError(
            f"_solve_exact_g_metric_rank_r_f64 requires d_out <= {MAX_SAFE_GRAM_DIM_LIMIT_V80}, got {d_out}"
        )
    in_fin = torch.isfinite(xc).all() & torch.isfinite(yc).all() & torch.isfinite(xp).all()
    use_prose = float(lambda_prose) > 0.0 and int(xp.shape[0]) > 0
    n_eff = n_c + (int(xp.shape[0]) if use_prose else 0)
    c_mat = xc.transpose(0, 1) @ yc
    dim_lim = min(MAX_SAFE_GRAM_DIM_LIMIT_V80, max(1, int(eigh_dim_limit)))

    if min(n_eff, d_in) <= dim_lim:
        a_mat = torch.cat([xc, math.sqrt(float(lambda_prose)) * xp], dim=0) if use_prose else xc
        # Unsquared 3-stage deflated SVD + posterior triplet stability gate (R1-04)
        if n_eff < d_in:
            v_svd, s_svd, u_svd, act_s, _, ok_c = _unsquared_deflated_svd_f64(
                a_mat.transpose(0, 1), tol_rel=1e-15
            )
        else:
            u_svd, s_svd, v_svd, act_s, _, ok_c = _unsquared_deflated_svd_f64(a_mat, tol_rel=1e-15)
        filt = torch.where(act_s, s_svd / (s_svd * s_svd + float(rho)), torch.zeros_like(s_svd))
        uy_c = u_svd[:n_c].transpose(0, 1) @ yc
        s_mat = (v_svd * filt.unsqueeze(0)) @ uy_c
        av_res = a_mat @ v_svd - u_svd * s_svd.unsqueeze(0)
        r_av = torch.sqrt((av_res * av_res).sum(dim=0).clamp_min(0.0))
        del av_res
        atu_res = a_mat.transpose(0, 1) @ u_svd - v_svd * s_svd.unsqueeze(0)
        r_atu = torch.sqrt((atu_res * atu_res).sum(dim=0).clamp_min(0.0))
        del atu_res
        rel_tri = torch.where(act_s, torch.maximum(r_av, r_atu) / s_svd.clamp_min(1e-300), torch.zeros_like(s_svd))
        uy_row = torch.sqrt((uy_c * uy_c).sum(dim=1).clamp_min(0.0))
        s_nrm = torch.sqrt((s_mat * s_mat).sum().clamp_min(0.0))
        w_cert = torch.where(
            s_nrm > 0.0, (rel_tri * (filt * uy_row)).sum() / s_nrm.clamp_min(1e-300), torch.zeros_like(s_nrm)
        )
        ok_c = ok_c & torch.isfinite(w_cert) & (w_cert <= 1e-6)
        del a_mat, u_svd, v_svd, s_svd
    elif n_eff < d_in:
        if use_prose:
            a_mat = torch.cat([xc, math.sqrt(float(lambda_prose)) * xp], dim=0)
            b_y = torch.cat([yc, torch.zeros((int(xp.shape[0]), d_out), dtype=torch.float64, device=dev)], dim=0)
        else:
            a_mat, b_y = xc, yc
        m_mat = a_mat @ a_mat.transpose(0, 1)
        m_mat.diagonal().add_(float(rho))
        ones_u = torch.full((n_eff, 1), 1.0 / math.sqrt(float(n_eff)), dtype=torch.float64, device=dev)
        lam_max_lb = torch.maximum(
            torch.sqrt((m_mat * m_mat).sum(dim=1).clamp_min(0.0)).amax(),
            torch.sqrt(((m_mat @ ones_u) ** 2).sum().clamp_min(0.0)),
        )
        invs, ok_c = cholesky_factor_inplace_f64(m_mat, block_size=block_size)
        z_sol = cholesky_solve_factored_f64(m_mat, invs, b_y, block_size=block_size)
        for _ in range(2):
            r_z = b_y - (a_mat @ (a_mat.transpose(0, 1) @ z_sol) + float(rho) * z_sol)
            z_sol = z_sol + cholesky_solve_factored_f64(m_mat, invs, r_z, block_size=block_size)
        cond_lb = _chol_cond_lower_bound_f64(m_mat, invs, z_sol, lam_max_lb, block_size=block_size)
        ok_c = ok_c & torch.isfinite(cond_lb) & (cond_lb <= 1e7)
        del m_mat
        s_mat = a_mat.transpose(0, 1) @ z_sol
    else:
        g_mat = xc.transpose(0, 1) @ xc
        if use_prose:
            g_mat.addmm_(xp.transpose(0, 1), xp, beta=1.0, alpha=float(lambda_prose))
        g_mat.diagonal().add_(float(rho))
        ones_u = torch.full((d_in, 1), 1.0 / math.sqrt(float(d_in)), dtype=torch.float64, device=dev)
        lam_max_lb = torch.maximum(
            torch.sqrt((g_mat * g_mat).sum(dim=1).clamp_min(0.0)).amax(),
            torch.sqrt(((g_mat @ ones_u) ** 2).sum().clamp_min(0.0)),
        )
        invs, ok_c = cholesky_factor_inplace_f64(g_mat, block_size=block_size)
        s_mat = cholesky_solve_factored_f64(g_mat, invs, c_mat, block_size=block_size)
        for _ in range(2):
            gs_r = xc.transpose(0, 1) @ (xc @ s_mat) + float(rho) * s_mat
            if use_prose:
                gs_r = gs_r + float(lambda_prose) * (xp.transpose(0, 1) @ (xp @ s_mat))
            s_mat = s_mat + cholesky_solve_factored_f64(g_mat, invs, c_mat - gs_r, block_size=block_size)
        cond_lb = _chol_cond_lower_bound_f64(g_mat, invs, s_mat, lam_max_lb, block_size=block_size)
        ok_c = ok_c & torch.isfinite(cond_lb) & (cond_lb <= 1e7)
        del g_mat

    # Verify exact primal normal-equation residual ||G S - C||_F / max(||C||_F, ||G S||_F, 1e-10*||X||_F||Y||_F)
    gs_chk = xc.transpose(0, 1) @ (xc @ s_mat) + float(rho) * s_mat
    if use_prose:
        gs_chk = gs_chk + float(lambda_prose) * (xp.transpose(0, 1) @ (xp @ s_mat))
    c_nrm = torch.sqrt((c_mat * c_mat).sum().clamp_min(0.0))
    gs_nrm = torch.sqrt((gs_chk * gs_chk).sum().clamp_min(0.0))
    xy_sc = torch.sqrt((xc * xc).sum().clamp_min(0.0) * (yc * yc).sum().clamp_min(0.0))
    res_den = torch.maximum(torch.maximum(c_nrm, gs_nrm), 1e-10 * xy_sc)
    res_rel = torch.where(
        res_den > 0.0,
        torch.sqrt(((gs_chk - c_mat) ** 2).sum().clamp_min(0.0)) / res_den.clamp_min(1e-300),
        torch.zeros_like(c_nrm),
    )

    # Exact rank-r truncation via d_out x d_out H = Y_c^T (X_c S) + unsquared MGS2 & deflated r x r SVD
    h_raw = yc.transpose(0, 1) @ (xc @ s_mat)
    h_mat = 0.5 * (h_raw + h_raw.transpose(0, 1))
    _, vec_h, ok_h, _, _ = _eigh_f64(h_mat)
    r_eff = max(1, min(int(rank), d_in, d_out))
    v_r = vec_h[:, :r_eff]
    p_mat = s_mat @ v_r

    q_p, _, _ = _mgs2_col_basis_f64(p_mat, tol_rel=1e-15)
    r_p = q_p.transpose(0, 1) @ p_mat
    u_r, s_r, v_r2, ok_p = _deflated_svd_small_f64(r_p)
    rt_s = torch.sqrt(s_r.clamp_min(0.0))
    factor_a = (q_p @ u_r) * rt_s.unsqueeze(0)
    factor_b = (v_r @ v_r2) * rt_s.unsqueeze(0)
    w_full = factor_a @ factor_b.transpose(0, 1)

    w_ref_p = p_mat @ v_r.transpose(0, 1)
    w_nrm = torch.sqrt((w_ref_p * w_ref_p).sum().clamp_min(0.0))
    recon_err = torch.where(
        w_nrm > 0.0,
        torch.sqrt(((w_full - w_ref_p) ** 2).sum().clamp_min(0.0)) / w_nrm.clamp_min(1e-300),
        torch.zeros_like(w_nrm),
    )
    fa_n = torch.sqrt((factor_a * factor_a).sum().clamp_min(0.0))
    fb_n = torch.sqrt((factor_b * factor_b).sum().clamp_min(0.0))
    bal_err = torch.where(
        (fa_n + fb_n) > 0.0, (fa_n - fb_n).abs() / (fa_n + fb_n).clamp_min(1e-300), torch.zeros_like(fa_n)
    )
    ok_all = (
        in_fin & ok_c & ok_h & ok_p & torch.isfinite(w_full).all()
        & torch.isfinite(res_rel) & (res_rel <= 1e-5)
        & torch.isfinite(recon_err) & (recon_err <= 1e-8)
        & torch.isfinite(bal_err) & (bal_err <= 1e-8)
    )
    return {
        "factor_a": factor_a, "factor_b": factor_b, "w_full": w_full,
        "solve_rel_residual": res_rel, "factor_recon_err": recon_err, "factor_balance_err": bal_err, "ok": ok_all,
    }


@torch.no_grad()
def fit_per_site_alignments_v80(
    h_base_cal: Mapping[int, Tensor],
    h_recip_cal: Mapping[int, Tensor],
    h_base_diag: Mapping[int, Tensor],
    h_recip_diag: Mapping[int, Tensor],
    layer_pairs: Sequence[tuple[int, int]],
    *,
    ridge_reg: float = 1e-3,
    cca_rank: int = 16,
    include_exploratory: bool = True,
    return_tensors: bool = False,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Fit separate per-site coordinate map ``Q_l`` and evaluate ALL fitted maps on held-out diag rows."""
    raw_entries: dict[tuple[int, int], dict[str, Any]] = {}
    for src_l, rec_l in layer_pairs:
        hb_c, hr_c = h_base_cal[int(src_l)], h_recip_cal[int(rec_l)]
        hb_d, hr_d = h_base_diag[int(src_l)], h_recip_diag[int(rec_l)]
        al_proc = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="procrustes")
        ho_proc = evaluate_alignment_heldout_v80(al_proc, hb_d, hr_d)
        ok_t = al_proc["ok"] & ho_proc["ok"]
        entry: dict[str, Any] = {
            "src_layer": int(src_l), "recip_layer": int(rec_l),
            "q_mat": al_proc["q_mat"], "q_orth": al_proc["q_orth"], "scale_ratio": al_proc["scale_ratio"],
            "procrustes_orth_err": al_proc["orth_err"], "procrustes_train_err": al_proc["recon_rel_err"],
            "procrustes_heldout_err": ho_proc["heldout_recon_rel_err"], "ok": ok_t,
        }
        if include_exploratory:
            al_ridge = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="ridge", ridge_reg=ridge_reg)
            ho_ridge = evaluate_alignment_heldout_v80(al_ridge, hb_d, hr_d)
            r_cca = min(int(cca_rank), int(hb_c.shape[1]), int(hr_c.shape[1]))
            al_cca = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="cca_svd", ridge_reg=ridge_reg, cca_rank=r_cca)
            ho_cca = evaluate_alignment_heldout_v80(al_cca, hb_d, hr_d)
            entry["ridge_train_err"], entry["ridge_heldout_err"] = (
                al_ridge["recon_rel_err"], ho_ridge["heldout_recon_rel_err"]
            )
            entry["cca_train_err"], entry["cca_heldout_err"] = (
                al_cca["recon_rel_err"], ho_cca["heldout_recon_rel_err"]
            )
            entry["ok"] = ok_t & al_ridge["ok"] & ho_ridge["ok"] & al_cca["ok"] & ho_cca["ok"]
        raw_entries[(int(src_l), int(rec_l))] = entry

    if return_tensors:
        return raw_entries
    results: dict[tuple[int, int], dict[str, Any]] = {}
    for k, e in raw_entries.items():
        results[k] = {
            fk: (
                fv
                if (fk in ("q_mat", "q_orth") or not isinstance(fv, Tensor))
                else (bool(fv.item()) if fv.dtype == torch.bool else float(fv.item()))
            )
            for fk, fv in e.items()
        }
    return results


@torch.no_grad()
def fit_sample_normalized_transport_v80(
    x_code_cal: Tensor,
    y_code_cal: Tensor,
    x_prose_cal: Tensor,
    *,
    x_code_diag: Tensor | None = None,
    y_code_diag: Tensor | None = None,
    rank: int = 8,
    lambda_prose: float = 1.0,
    rho: float = 1e-2,
    prose_row_weights: Tensor | None = None,
    exact_gram_dim_limit: int = MAX_SAFE_GRAM_DIM_LIMIT_V80,
    proj_dim_diagnostic: int = 128,
) -> dict[str, Any]:
    """Sample-normalized exact full-input reduced-rank transport (capped ``<= 4096`` Gram, zero OOM)."""
    if x_code_cal.ndim != 2 or y_code_cal.ndim != 2 or x_prose_cal.ndim != 2:
        raise ValueError("x_code_cal, y_code_cal, and x_prose_cal must be 2D tensors")
    if int(x_code_cal.shape[0]) < 1:
        raise ValueError("x_code_cal must have at least 1 row")
    if int(x_code_cal.shape[0]) != int(y_code_cal.shape[0]) or int(x_code_cal.shape[1]) != int(x_prose_cal.shape[1]):
        raise ValueError("Mismatched rows or feature dimensions across x_code_cal, y_code_cal, x_prose_cal")
    if x_code_cal.device != y_code_cal.device or x_code_cal.device != x_prose_cal.device:
        raise ValueError("x_code_cal, y_code_cal, and x_prose_cal must reside on the same device")
    if float(rho) <= 0.0 or float(lambda_prose) < 0.0:
        raise ValueError(f"Expected rho > 0 and lambda_prose >= 0, got rho={rho}, lambda_prose={lambda_prose}")

    inv_sc = 1.0 / math.sqrt(float(int(x_code_cal.shape[0])))
    xc_n, yc_n = x_code_cal.to(torch.float64) * inv_sc, y_code_cal.to(torch.float64) * inv_sc
    if prose_row_weights is not None:
        if prose_row_weights.ndim != 1 or int(prose_row_weights.shape[0]) != int(x_prose_cal.shape[0]):
            raise ValueError("prose_row_weights must be 1D matching x_prose_cal rows")
        w_p = prose_row_weights.to(device=x_prose_cal.device, dtype=torch.float64).clamp_min(0.0)
        xp_n = x_prose_cal.to(torch.float64) * torch.sqrt(w_p / w_p.sum().clamp_min(1.0)).unsqueeze(1)
    else:
        n_p_t = torch.full(
            (), float(max(1, int(x_prose_cal.shape[0]))), dtype=torch.float64, device=x_prose_cal.device
        )
        xp_n = x_prose_cal.to(torch.float64) / torch.sqrt(n_p_t)

    d_in = int(xc_n.shape[1])
    gram_lim = min(MAX_SAFE_GRAM_DIM_LIMIT_V80, max(4, int(exact_gram_dim_limit)))
    r_eff = max(1, min(int(rank), d_in, int(yc_n.shape[1])))

    fit_full = _solve_exact_g_metric_rank_r_f64(
        xc_n, yc_n, xp_n, rank=r_eff, lambda_prose=float(lambda_prose), rho=float(rho)
    )
    a_full, b_full, w_full = fit_full["factor_a"], fit_full["factor_b"], fit_full["w_full"]
    obs_cal_full = decompose_obstruction_scalable_f64(xc_n, yc_n, rank=r_eff, w_fitted=w_full)

    k_128 = min(int(proj_dim_diagnostic), d_in)
    u_128, ok_u128 = _top_k_right_subspace_f64(
        xc_n, xp_n, k_sub=k_128, lambda_prose=float(lambda_prose), exact_gram_dim_limit=gram_lim
    )
    zc_128, zp_128 = xc_n @ u_128, xp_n @ u_128
    fit_128 = _solve_exact_g_metric_rank_r_f64(
        zc_128, yc_n, zp_128, rank=r_eff, lambda_prose=float(lambda_prose), rho=float(rho)
    )
    obs_cal_128 = decompose_obstruction_scalable_f64(zc_128, yc_n, rank=r_eff, w_fitted=fit_128["w_full"])

    obs: dict[str, Any] = {
        "cal_full": {k: obs_cal_full[k] for k in _OBS_EXPORT_KEYS},
        "cal_128d": {k: obs_cal_128[k] for k in _OBS_EXPORT_KEYS},
    }
    ok_ho = torch.ones((), dtype=torch.bool, device=xc_n.device)
    if x_code_diag is not None and y_code_diag is not None:
        xd64 = x_code_diag.to(device=xc_n.device, dtype=torch.float64)
        yd64 = y_code_diag.to(device=xc_n.device, dtype=torch.float64)
        obs_ho_full = decompose_obstruction_scalable_f64(xd64, yd64, rank=r_eff, w_fitted=w_full)
        obs_ho_128 = decompose_obstruction_scalable_f64(xd64 @ u_128, yd64, rank=r_eff, w_fitted=fit_128["w_full"])
        ok_ho = obs_ho_full["ok"] & obs_ho_128["ok"]
        obs["heldout_full"] = {k: obs_ho_full[k] for k in _OBS_EXPORT_KEYS}
        obs["heldout_128d"] = {k: obs_ho_128[k] for k in _OBS_EXPORT_KEYS}

    return {
        "factor_a": a_full, "factor_b": b_full, "w_full": w_full, "fitted_rank": r_eff,
        "u_sub_full": None, "factor_a_sub": a_full, "obstructions": obs,
        "ok": fit_full["ok"] & obs_cal_full["ok"] & ok_u128 & fit_128["ok"] & obs_cal_128["ok"] & ok_ho,
    }


@torch.no_grad()
def verify_source_identity_and_refit_v80(
    x_src_cal: Tensor,
    x_src_prose: Tensor,
    a_src: Tensor,
    b_src: Tensor,
    *,
    x_src_diag: Tensor | None = None,
    rank: int = 8,
    exact_gram_dim_limit: int = MAX_SAFE_GRAM_DIM_LIMIT_V80,
    proj_dim_diagnostic: int = 128,
) -> dict[str, Tensor]:
    """Astra §5.5 source-to-source identity transport & refitted adapter diagnostic checks."""
    xc = x_src_cal.to(torch.float64)
    a64, b64 = a_src.to(device=xc.device, dtype=torch.float64), b_src.to(device=xc.device, dtype=torch.float64)
    d_true = (xc @ a64) @ b64.transpose(0, 1)
    ident_err = (xc @ (a64 @ b64.transpose(0, 1)) - d_true).abs().amax()

    xd = x_src_diag.to(device=xc.device, dtype=torch.float64) if x_src_diag is not None else xc
    yd = (xd @ a64) @ b64.transpose(0, 1)
    refit = fit_sample_normalized_transport_v80(
        xc, d_true, x_src_prose, x_code_diag=xd, y_code_diag=yd,
        rank=rank, lambda_prose=0.0, rho=1e-10,
        exact_gram_dim_limit=exact_gram_dim_limit, proj_dim_diagnostic=proj_dim_diagnostic,
    )
    d_refit = xd @ refit["w_full"]
    non_degen = (d_true * d_true).sum() > 1e-24
    y_norm = torch.sqrt((yd * yd).sum().clamp_min(1e-30))
    refit_rel_err = torch.sqrt(((d_refit - yd) ** 2).sum().clamp_min(0.0)) / y_norm
    return {
        "identity_max_err": ident_err, "identity_ok": non_degen & (ident_err <= 1e-11),
        "refit_rel_err": refit_rel_err, "refit_e_rank": refit["obstructions"]["cal_full"]["e_rank"],
        "refit_ok": non_degen & refit["ok"] & (refit["obstructions"]["cal_full"]["e_rank"] <= 1e-6),
    }


@torch.no_grad()
def build_dose_matched_transport_and_nulls_v80(
    site_fits: Mapping[tuple[int, str], Mapping[str, Any]],
    site_base_y: Mapping[tuple[int, str], Tensor],
    site_x_cal: Mapping[tuple[int, str], Tensor],
    *,
    target_dose: float,
    null_seeds: Sequence[int] = (101, 202, 303),
    seed: int = 20260902,
    rms_tol: float = 0.05,
    return_tensors: bool = False,
) -> dict[str, Any]:
    """Scale T & 3 Haar nulls to exact relative RMS ``target_dose``; propagate ``fit['ok']`` & BF16 gate."""
    if not site_fits:
        raise ValueError("site_fits must be non-empty")
    t_factors: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}
    null_factors: dict[int, dict[tuple[int, str], tuple[Tensor, Tensor]]] = {int(s): {} for s in null_seeds}
    site_tel_t: dict[str, dict[str, Tensor]] = {}
    first_dev = next(iter(site_fits.values()))["factor_a"].device
    all_ok_t = torch.ones((), dtype=torch.bool, device=first_dev)
    t_dose_f = float(target_dose)
    dose_tol = max(1e-6, float(rms_tol) * t_dose_f)

    for s_i, (site_key, fit) in enumerate(sorted(site_fits.items())):
        a_raw, b_raw = fit["factor_a"].to(torch.float64), fit["factor_b"].to(torch.float64)
        dev = a_raw.device
        fit_ok_raw = fit.get("ok")
        if fit_ok_raw is None:
            fit_ok_t = torch.ones((), dtype=torch.bool, device=dev)
        elif isinstance(fit_ok_raw, Tensor):
            fit_ok_t = fit_ok_raw.to(device=dev, dtype=torch.bool).all()
        else:
            fit_ok_t = torch.full((), bool(fit_ok_raw), dtype=torch.bool, device=dev)

        x_cal = site_x_cal[site_key].to(device=dev, dtype=torch.float64)
        y_base = site_base_y[site_key].to(device=dev, dtype=torch.float64)
        cal = calibrate_relative_branch_rms_dose_v80(
            y_base, (x_cal @ a_raw) @ b_raw.transpose(0, 1), target_dose=t_dose_f
        )
        scale_t, raw_dose_t = cal["scale_to_target"], cal["current_dose"]
        rt_scale = torch.sqrt(scale_t.clamp_min(0.0))
        a_scaled, b_scaled = a_raw * rt_scale, b_raw * rt_scale
        t_factors[site_key] = (a_scaled, b_scaled)

        ach_dose_t = calibrate_relative_branch_rms_dose_v80(
            y_base, (x_cal @ a_scaled) @ b_scaled.transpose(0, 1), target_dose=t_dose_f
        )["current_dose"]
        # Exact FullInputLoRAAdapterV80 deployment path: FP64 -> FP32 master -> BF16 matmul (R1-05)
        a_bf = a_scaled.to(torch.float32).to(torch.bfloat16)
        b_bf = b_scaled.to(torch.float32).to(torch.bfloat16)
        xa_bf = x_cal.to(torch.bfloat16) @ a_bf
        out_obf = (xa_bf @ b_bf.transpose(0, 1)).to(torch.float64)
        rms_obf = torch.sqrt((out_obf * out_obf).mean().clamp_min(0.0))
        yb_bf = y_base.to(torch.bfloat16).to(torch.float64)
        yb_rms = torch.sqrt((yb_bf * yb_bf).mean().clamp_min(0.0))
        bf16_dose = torch.where(yb_rms > 0.0, rms_obf / yb_rms.clamp_min(1e-300), torch.zeros_like(rms_obf))
        bf16_base_ok = (
            torch.isfinite(rms_obf) & (rms_obf > 0.0)
            & torch.isfinite(bf16_dose) & ((bf16_dose - t_dose_f).abs() <= dose_tol)
        )
        site_ok_t = (
            fit_ok_t & bf16_base_ok & torch.isfinite(scale_t) & (scale_t > 0.0)
            & (raw_dose_t > 1e-12) & ((ach_dose_t - t_dose_f).abs() <= dose_tol)
        )

        eye_r = torch.eye(int(a_scaled.shape[1]), dtype=torch.float64, device=dev)
        safe_obf = torch.where(rms_obf > 0.0, rms_obf, torch.ones_like(rms_obf))
        ov_sum = torch.zeros((), dtype=torch.float64, device=dev)
        max_rel_rms = torch.zeros((), dtype=torch.float64, device=dev)
        for s_off in null_seeds:
            nl = build_matched_orthogonal_null_v80(
                eye_r, b_scaled, u_sub=a_scaled, x_cal=x_cal,
                seed=int(seed) + int(s_off) + s_i * 31, rms_tol=float(rms_tol),
            )
            b_null = nl["factor_b"]
            b_null_bf = b_null.to(torch.float32).to(torch.bfloat16)
            out_nbf = (xa_bf @ b_null_bf.transpose(0, 1)).to(torch.float64)
            rms_nbf = torch.sqrt((out_nbf * out_nbf).mean().clamp_min(0.0))
            bf16_dep = torch.where(rms_obf > 0.0, (rms_nbf - rms_obf).abs() / safe_obf, torch.ones_like(rms_obf))
            rel_bf = torch.maximum(nl["bf16_rel_rms_diff"].to(torch.float64), bf16_dep)
            null_bf_ok = torch.isfinite(rms_nbf) & (rms_nbf > 0.0) & (bf16_dep <= float(rms_tol))
            site_ok_t = site_ok_t & nl["ok"] & nl["rms_matched"] & null_bf_ok
            ov_sum = ov_sum + nl["directional_overlap_cos"].to(torch.float64)
            max_rel_rms = torch.maximum(max_rel_rms, rel_bf)
            null_factors[int(s_off)][site_key] = (a_scaled, b_null)

        all_ok_t = all_ok_t & site_ok_t
        site_tel_t[f"{site_key[0]}:{site_key[1]}"] = {
            "raw_dose": raw_dose_t, "achieved_dose": ach_dose_t, "bf16_deployed_dose": bf16_dose,
            "target_dose": torch.full((), t_dose_f, dtype=torch.float64, device=dev),
            "scale_applied": scale_t, "null_mean_overlap_cos": ov_sum / float(max(1, len(null_seeds))),
            "null_max_bf16_rel_rms_diff": max_rel_rms, "site_ok": site_ok_t,
        }

    if return_tensors:
        return {
            "target_dose": t_dose_f, "t_factors": t_factors, "null_factors_by_seed": null_factors,
            "site_telemetry": site_tel_t, "ok": all_ok_t,
        }
    site_telemetry = {
        sk: {k: (bool(v.item()) if v.dtype == torch.bool else float(v.item())) for k, v in rec.items()}
        for sk, rec in site_tel_t.items()
    }
    return {
        "target_dose": t_dose_f, "t_factors": t_factors, "null_factors_by_seed": null_factors,
        "site_telemetry": site_telemetry, "ok": bool(all_ok_t.item()),
    }
