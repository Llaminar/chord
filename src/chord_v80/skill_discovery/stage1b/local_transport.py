# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-site coordinate alignment (all 3 held-out), sample-normalized transport & dose-matched nulls."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.functional_transport import (
    build_matched_orthogonal_null_v80,
    decompose_fixed_feature_obstruction_v80,
    evaluate_alignment_heldout_v80,
    fit_rank_r_protected_projection_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.stage1b.tangent_observatory import calibrate_relative_branch_rms_dose_v80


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
        hb_c = h_base_cal[int(src_l)]
        hr_c = h_recip_cal[int(rec_l)]
        hb_d = h_base_diag[int(src_l)]
        hr_d = h_recip_diag[int(rec_l)]
        al_proc = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="procrustes")
        ho_proc = evaluate_alignment_heldout_v80(al_proc, hb_d, hr_d)
        ok_t = al_proc["ok"] & ho_proc["ok"]
        entry: dict[str, Any] = {
            "src_layer": int(src_l),
            "recip_layer": int(rec_l),
            "q_mat": al_proc["q_mat"],
            "q_orth": al_proc["q_orth"],
            "scale_ratio": al_proc["scale_ratio"],
            "procrustes_orth_err": al_proc["orth_err"],
            "procrustes_train_err": al_proc["recon_rel_err"],
            "procrustes_heldout_err": ho_proc["heldout_recon_rel_err"],
            "ok": ok_t,
        }
        if include_exploratory:
            al_ridge = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="ridge", ridge_reg=ridge_reg)
            ho_ridge = evaluate_alignment_heldout_v80(al_ridge, hb_d, hr_d)
            r_cca = min(int(cca_rank), int(hb_c.shape[1]), int(hr_c.shape[1]))
            al_cca = fit_uncontaminated_alignment_v80(hb_c, hr_c, method="cca_svd", ridge_reg=ridge_reg, cca_rank=r_cca)
            ho_cca = evaluate_alignment_heldout_v80(al_cca, hb_d, hr_d)
            entry["ridge_train_err"] = al_ridge["recon_rel_err"]
            entry["ridge_heldout_err"] = ho_ridge["heldout_recon_rel_err"]
            entry["cca_train_err"] = al_cca["recon_rel_err"]
            entry["cca_heldout_err"] = ho_cca["heldout_recon_rel_err"]
            entry["ok"] = ok_t & al_ridge["ok"] & ho_ridge["ok"] & al_cca["ok"] & ho_cca["ok"]
        raw_entries[(int(src_l), int(rec_l))] = entry

    if return_tensors:
        return raw_entries
    results: dict[tuple[int, int], dict[str, Any]] = {}
    for k, e in raw_entries.items():
        conv: dict[str, Any] = {}
        for fk, fv in e.items():
            if fk in ("q_mat", "q_orth") or not isinstance(fv, Tensor):
                conv[fk] = fv
            elif fv.dtype == torch.bool:
                conv[fk] = bool(fv.item())
            else:
                conv[fk] = float(fv.item())
        results[k] = conv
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
    exact_gram_dim_limit: int = 3072,
    proj_dim_diagnostic: int = 128,
) -> dict[str, Any]:
    """Sample-normalized full-input reduced-rank transport with cal+heldout & full-vs-128d obstruction ledger."""
    if x_code_cal.ndim != 2 or y_code_cal.ndim != 2 or x_prose_cal.ndim != 2:
        raise ValueError("x_code_cal, y_code_cal, and x_prose_cal must be 2D tensors")
    n_c = max(1, int(x_code_cal.shape[0]))
    if prose_row_weights is not None:
        w_p = prose_row_weights.to(device=x_prose_cal.device, dtype=torch.float64).clamp_min(0.0)
        n_p_t = w_p.sum().clamp_min(1.0)
        norm_p_weights: Tensor | None = w_p / n_p_t
    else:
        norm_p_weights = None
        n_p_t = torch.full((), float(max(1, int(x_prose_cal.shape[0]))), dtype=torch.float64, device=x_prose_cal.device)

    inv_sc = 1.0 / math.sqrt(float(n_c))
    xc_n = x_code_cal.to(torch.float64) * inv_sc
    yc_n = y_code_cal.to(torch.float64) * inv_sc
    xp_n = x_prose_cal.to(torch.float64) if norm_p_weights is not None else (
        x_prose_cal.to(torch.float64) / torch.sqrt(n_p_t)
    )
    d_in = int(xc_n.shape[1])
    gram_lim = max(3072, int(exact_gram_dim_limit))
    r_eff = max(1, min(int(rank), d_in, int(yc_n.shape[1])))

    # Full-input fit (input_subspace_dim = d_in) using #1563 dual-Gram limit >= 3072
    fit_full = fit_rank_r_protected_projection_v80(
        xc_n, yc_n, xp_n, rank=r_eff, input_subspace_dim=d_in,
        lambda_prose=float(lambda_prose), rho=float(rho),
        prose_row_weights=norm_p_weights, obstruction_ranks=(r_eff,),
        exact_gram_dim_limit=gram_lim,
    )
    a_full = fit_full["u_sub"] @ fit_full["factor_a"]
    b_full = fit_full["factor_b"]
    w_full = fit_full["w_full"]

    # 128-dim projected diagnostic comparison (Astra §10)
    k_128 = min(int(proj_dim_diagnostic), d_in)
    fit_128 = fit_rank_r_protected_projection_v80(
        xc_n, yc_n, xp_n, rank=r_eff, input_subspace_dim=k_128,
        lambda_prose=float(lambda_prose), rho=float(rho),
        prose_row_weights=norm_p_weights, obstruction_ranks=(r_eff,),
        exact_gram_dim_limit=gram_lim,
    )
    obs_cal_full = fit_full["obstruction_projected"]
    obs_cal_128 = fit_128["obstruction_projected"]
    obs: dict[str, Any] = {
        "cal_full": {
            "e_access": obs_cal_full["e_access"],
            "e_rank": obs_cal_full["e_rank"][r_eff],
            "e_fit": obs_cal_full["e_fit"],
            "e_fit_excess": obs_cal_full["e_fit_excess"],
        },
        "cal_128d": {
            "e_access": obs_cal_128["e_access"],
            "e_rank": obs_cal_128["e_rank"][r_eff],
            "e_fit": obs_cal_128["e_fit"],
            "e_fit_excess": obs_cal_128["e_fit_excess"],
        },
    }
    ok_ho = torch.ones((), dtype=torch.bool, device=xc_n.device)
    if x_code_diag is not None and y_code_diag is not None:
        xd64 = x_code_diag.to(device=xc_n.device, dtype=torch.float64)
        yd64 = y_code_diag.to(device=xc_n.device, dtype=torch.float64)
        obs_ho_full = decompose_fixed_feature_obstruction_v80(xd64, yd64, ranks=(r_eff,), w_fitted=w_full)
        obs_ho_128 = decompose_fixed_feature_obstruction_v80(
            xd64 @ fit_128["u_sub"], yd64, ranks=(r_eff,), w_fitted=fit_128["m_rank_r"]
        )
        ok_ho = obs_ho_full["ok"] & obs_ho_128["ok"]
        obs["heldout_full"] = {
            "e_access": obs_ho_full["e_access"],
            "e_rank": obs_ho_full["e_rank"][r_eff],
            "e_fit": obs_ho_full["e_fit"],
            "e_fit_excess": obs_ho_full["e_fit_excess"],
        }
        obs["heldout_128d"] = {
            "e_access": obs_ho_128["e_access"],
            "e_rank": obs_ho_128["e_rank"][r_eff],
            "e_fit": obs_ho_128["e_fit"],
            "e_fit_excess": obs_ho_128["e_fit_excess"],
        }

    return {
        "factor_a": a_full,
        "factor_b": b_full,
        "w_full": w_full,
        "fitted_rank": r_eff,
        "u_sub_full": fit_full["u_sub"],
        "factor_a_sub": fit_full["factor_a"],
        "obstructions": obs,
        "ok": fit_full["ok"] & fit_128["ok"] & ok_ho,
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
    exact_gram_dim_limit: int = 3072,
) -> dict[str, Tensor]:
    """Astra §5.5 source-to-source identity transport & refitted adapter diagnostic checks."""
    xc = x_src_cal.to(torch.float64)
    a64 = a_src.to(device=xc.device, dtype=torch.float64)
    b64 = b_src.to(device=xc.device, dtype=torch.float64)
    d_true = (xc @ a64) @ b64.transpose(0, 1)
    # Identity transport reproduces d_true identically (Q = I, M = A B^T)
    d_ident = xc @ (a64 @ b64.transpose(0, 1))
    ident_err = (d_ident - d_true).abs().amax()

    # Refitted adapter with lambda_prose=0, tiny rho verifies rank-r tail vanishes (< 1e-6!)
    xd = x_src_diag.to(device=xc.device, dtype=torch.float64) if x_src_diag is not None else xc
    yd = (xd @ a64) @ b64.transpose(0, 1)
    refit = fit_sample_normalized_transport_v80(
        xc, d_true, x_src_prose, x_code_diag=xd, y_code_diag=yd,
        rank=rank, lambda_prose=0.0, rho=1e-10, exact_gram_dim_limit=exact_gram_dim_limit,
    )
    d_refit = xd @ refit["w_full"]
    d_true_sq = (d_true * d_true).sum()
    non_degen = d_true_sq > 1e-24
    y_norm = torch.sqrt((yd * yd).sum().clamp_min(1e-30))
    refit_rel_err = torch.sqrt(((d_refit - yd) ** 2).sum().clamp_min(0.0)) / y_norm
    return {
        "identity_max_err": ident_err,
        "identity_ok": non_degen & (ident_err <= 1e-11),
        "refit_rel_err": refit_rel_err,
        "refit_e_rank": refit["obstructions"]["cal_full"]["e_rank"],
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
    """Scale T & 3 Haar nulls to exact relative RMS ``target_dose``; reject zero/degenerate adapters (B05/B10)."""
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
        a_raw = fit["factor_a"].to(torch.float64)
        b_raw = fit["factor_b"].to(torch.float64)
        dev = a_raw.device
        x_cal = site_x_cal[site_key].to(device=dev, dtype=torch.float64)
        y_base = site_base_y[site_key].to(device=dev, dtype=torch.float64)
        delta_raw = (x_cal @ a_raw) @ b_raw.transpose(0, 1)
        cal = calibrate_relative_branch_rms_dose_v80(y_base, delta_raw, target_dose=t_dose_f)
        scale_t = cal["scale_to_target"]
        raw_dose_t = cal["current_dose"]
        # Pure tensor scaling preserving Frobenius balance ||A||_F == ||B||_F (ZERO .item()!)
        rt_scale = torch.sqrt(scale_t.clamp_min(0.0))
        a_scaled = a_raw * rt_scale
        b_scaled = b_raw * rt_scale
        t_factors[site_key] = (a_scaled, b_scaled)

        # Fail-closed check: reject zero/degenerate adapters whose achieved dose misses target_dose (B05)
        delta_sc = (x_cal @ a_scaled) @ b_scaled.transpose(0, 1)
        ach_dose_t = calibrate_relative_branch_rms_dose_v80(y_base, delta_sc, target_dose=t_dose_f)["current_dose"]
        site_ok_t = (
            torch.isfinite(scale_t)
            & (scale_t > 0.0)
            & (raw_dose_t > 1e-12)
            & ((ach_dose_t - t_dose_f).abs() <= dose_tol)
        )

        # Build 3 dose-matched Haar orthogonal output-orientation nulls preserving Gram, rank & BF16 RMS
        u_id = torch.eye(int(a_scaled.shape[0]), dtype=torch.float64, device=dev)
        ov_sum = torch.zeros((), dtype=torch.float64, device=dev)
        max_rel_rms = torch.zeros((), dtype=torch.float64, device=dev)
        for s_off in null_seeds:
            nl = build_matched_orthogonal_null_v80(
                a_scaled, b_scaled, u_sub=u_id, x_cal=x_cal,
                seed=int(seed) + int(s_off) + s_i * 31, rms_tol=float(rms_tol),
            )
            site_ok_t = site_ok_t & nl["ok"] & nl["rms_matched"]
            ov_sum = ov_sum + nl["directional_overlap_cos"].to(torch.float64)
            max_rel_rms = torch.maximum(max_rel_rms, nl["bf16_rel_rms_diff"].to(torch.float64))
            null_factors[int(s_off)][site_key] = (nl["factor_a"], nl["factor_b"])

        all_ok_t = all_ok_t & site_ok_t
        site_tel_t[f"{site_key[0]}:{site_key[1]}"] = {
            "raw_dose": raw_dose_t,
            "achieved_dose": ach_dose_t,
            "target_dose": torch.full((), t_dose_f, dtype=torch.float64, device=dev),
            "scale_applied": scale_t,
            "null_mean_overlap_cos": ov_sum / float(max(1, len(null_seeds))),
            "null_max_bf16_rel_rms_diff": max_rel_rms,
            "site_ok": site_ok_t,
        }

    if return_tensors:
        return {
            "target_dose": t_dose_f,
            "t_factors": t_factors,
            "null_factors_by_seed": null_factors,
            "site_telemetry": site_tel_t,
            "ok": all_ok_t,
        }
    site_telemetry = {
        sk: {
            k: (bool(v.item()) if v.dtype == torch.bool else float(v.item()))
            for k, v in rec.items()
        }
        for sk, rec in site_tel_t.items()
    }
    return {
        "target_dose": t_dose_f,
        "t_factors": t_factors,
        "null_factors_by_seed": null_factors,
        "site_telemetry": site_telemetry,
        "ok": bool(all_ok_t.item()),
    }
