# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact shift-invariant behavioral Fisher pullback (fisherPull), frozen95 detector & protected ridge."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.ledgers import _dd_dot_f64_v80, _two_prod_f64_v80
from chord_v80.blackbox_recreation.numerics import (
    _dd_add_f64_v80,
    extract_bool_v80,
    extract_float_v80,
    safe_norm_f64_v80,
    solve_spd_f64_v80,
    symmetric_eigh_f64_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import tiled_topk_and_tail_logp_v80

__all__ = [
    "compute_behavioral_fisher_pullback_v80",
    "detect_frozen95_feasibility_v80",
    "fit_protected_blackbox_ridge_v80",
]


@torch.no_grad()
def compute_behavioral_fisher_pullback_v80(
    student_hidden: Tensor,
    student_lm_weight: Tensor,
    topk_common_ids: Tensor,
    *,
    student_lm_bias: Tensor | None = None,
    tile_v: int = 32,
) -> dict[str, Any]:
    """Exact shift-invariant coarsened ``(top-K + OTHER)`` categorical Fisher pullback onto student Hub space.

    Includes the exact ``OTHER`` derivative ``w_O = (sum_{j not in K} q_j w_j) / q_O`` computed
    from tiled full-vocabulary expectation ``mu_full = sum_j q_j w_j`` (zero ``[M, V]`` allocation!):
      ``G_pull = (1/M) sum_m [ sum_{j in K} q_{m,j} (w_{m,j} - mu_m)(w_{m,j} - mu_m)^T
                               + q_{O,m} (w_{O,m} - mu_m)(w_{O,m} - mu_m)^T ]``.
    Rejects duplicate top-K event IDs fail-closed and computes scale-invariant ``d_eff_fisher``.
    """
    if student_hidden.ndim != 2 or student_lm_weight.ndim != 2 or topk_common_ids.ndim != 2:
        raise ValueError("Expected student_hidden [M, d], student_lm_weight [V, d], topk_common_ids [M, K]")
    m_rows, d_model = int(student_hidden.shape[0]), int(student_hidden.shape[1])
    d_w = int(student_lm_weight.shape[1])
    if d_w != d_model or int(topk_common_ids.shape[0]) != m_rows:
        raise ValueError("Shape mismatch among student_hidden, student_lm_weight, and topk_common_ids")
    if m_rows == 0 or int(topk_common_ids.shape[1]) == 0:
        raise ValueError("student_hidden and topk_common_ids must be non-empty")
    if topk_common_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_common_ids must be int32/int64, got {topk_common_ids.dtype}")

    dev = student_hidden.device
    ids = topk_common_ids.to(device=dev, dtype=torch.int64)
    k_top = int(ids.shape[1])
    tiled = tiled_topk_and_tail_logp_v80(
        student_hidden,
        student_lm_weight,
        ids,
        lm_bias=student_lm_bias,
        tile_v=tile_v,
        compute_expected_w=True,
    )
    w64 = student_lm_weight.to(device=dev, dtype=torch.float64)
    w_k = w64.index_select(0, ids.reshape(-1)).reshape(m_rows, k_top, d_model)
    log_q_k = tiled["topk_logp"]
    log_q_o = tiled["tail_logp"]
    q_k = torch.exp(log_q_k.clamp_max(0.0))
    q_o = torch.where(torch.isfinite(log_q_o), torch.exp(log_q_o.clamp_max(0.0)), torch.zeros_like(log_q_o))

    # Anchor-shifted direct accumulation eliminates catastrophic cancellation when w ~ 1e9 and q_O ~ 1e-18!
    w_anchor = tiled["w_anchor"]  # [M, d]
    other_dw = tiled["other_dw"]  # [M, d] = w_O - w_anchor
    dw_k_a = w_k - w_anchor.unsqueeze(1)  # [M, K, d] = w_j - w_anchor
    d_mu = torch.einsum("mk,mkd->md", q_k, dw_k_a) + q_o.unsqueeze(-1) * other_dw  # = mu_full - w_anchor
    dw_k_c = dw_k_a - d_mu.unsqueeze(1)  # = w_j - mu_full
    dw_o_c = other_dw - d_mu  # = w_O - mu_full
    g_k = torch.einsum("mk,mkd,mke->de", q_k, dw_k_c, dw_k_c)
    g_o = torch.einsum("m,md,me->de", q_o, dw_o_c, dw_o_c)
    g_pull = 0.5 * ((g_k + g_o) + (g_k + g_o).transpose(0, 1)) / float(m_rows)

    evals, _, eig_ok = symmetric_eigh_f64_v80(g_pull)
    max_eig = evals[0]
    min_eig = evals[-1]
    pos_e = evals.clamp_min(0.0)
    # Scale-invariant effective dimension: normalize eigenvalues by max_eig BEFORE squaring!
    has_pos = max_eig > 0.0
    safe_me = torch.where(has_pos, max_eig, torch.ones_like(max_eig))
    e_norm = pos_e / safe_me
    tr_n = e_norm.sum()
    tr_n2 = e_norm.square().sum()
    d_eff_t = torch.where(has_pos & (tr_n2 > 0.0), (tr_n * tr_n) / tr_n2.clamp_min(1.0e-300), torch.zeros_like(tr_n))
    tr_g = pos_e.sum()
    eps_f = float(torch.finfo(torch.float64).eps)
    gamma_v = float(int(w64.shape[0]) + 1) * eps_f
    err_z = tiled["max_logit_cancellation_err"]
    err_scale = gamma_v + 2.0 * err_z.unsqueeze(-1)
    sqrt_qo = q_o.clamp_min(0.0).sqrt().unsqueeze(-1)
    sqrt_qk = q_k.clamp_min(0.0).sqrt().unsqueeze(-1)
    s_err_oth = sqrt_qo * (err_scale * tiled["other_dw_abs_mean"])
    s_dw_o = sqrt_qo * dw_o_c.abs()
    err_g_oth = (s_err_oth.square().sum(dim=-1) + 2.0 * (s_err_oth * s_dw_o).sum(dim=-1)).mean()
    err_mu = err_scale * (torch.einsum("mk,mkd->md", q_k, dw_k_a.abs()) + q_o.unsqueeze(-1) * other_dw.abs())
    err_g_mu = (err_mu.square().sum(dim=-1)).mean()
    err_g_prob = (2.0 * err_z * ((sqrt_qk * dw_k_c).square().sum(dim=(-1, -2)) + s_dw_o.square().sum(dim=-1))).mean()
    sub_rows = tiled["max_subnormal_fisher_log_energy"]
    sub_mx = sub_rows.amax(dim=0)
    has_sub_d = torch.isfinite(sub_mx)
    sub_safe = torch.where(has_sub_d, sub_mx, torch.zeros_like(sub_mx))
    sub_sum = torch.where(torch.isfinite(sub_rows), torch.exp(sub_rows - sub_safe.unsqueeze(0)), 0.0).sum(dim=0)
    sub_log_diag = torch.where(
        has_sub_d, sub_safe + torch.log(sub_sum.clamp_min(1.0)) - math.log(float(m_rows)), sub_mx
    )
    sq_uf_k = (q_k.unsqueeze(-1) > 0.0) & (dw_k_c != 0.0) & ((sqrt_qk * dw_k_c).square() < 2.0**-1000)
    sq_uf_o = (q_o.unsqueeze(-1) > 0.0) & (dw_o_c != 0.0) & (s_dw_o.square() < 2.0**-1000)
    diag_g = torch.diagonal(g_pull, 0)
    d_pos = diag_g > 0.0
    log_diag = torch.log(torch.where(d_pos, diag_g, torch.ones_like(diag_g)))
    sub_sq_uf = ((sq_uf_k.any(dim=(0, 1)) | sq_uf_o.any(dim=0)) & (diag_g < 1.0e-290)).any()
    sub_e_bad = has_sub_d & (((~d_pos) & (sub_log_diag > -745.0)) | (d_pos & (sub_log_diag > log_diag - 14.0)))
    fisher_sub_uf = sub_sq_uf | sub_e_bad.any()
    fisher_num_ok = (~fisher_sub_uf) & ((err_g_oth + err_g_mu + err_g_prob) <= 1.0e-6 * tr_g)
    dist_ok = tiled["distribution_valid"].all()
    psd_ok = (
        dist_ok
        & fisher_num_ok
        & eig_ok
        & torch.isfinite(d_eff_t)
        & (min_eig >= -1.0e-10 * max_eig.abs().clamp_min(1.0e-300))
    )

    return {
        "fisher_pullback": g_pull,
        "eigenvalues": evals,
        "trace": extract_float_v80(tr_g, fake_default=1.0),
        "d_eff_fisher": extract_float_v80(d_eff_t, fake_default=1.0),
        "min_eig": extract_float_v80(min_eig, fake_default=0.0),
        "max_eig": extract_float_v80(max_eig, fake_default=1.0),
        "psd_valid": extract_bool_v80(psd_ok, fake_default=True),
        "student_topk_logp": log_q_k,
        "student_tail_logp": log_q_o,
        "student_logz": tiled["logz"],
    }


@torch.no_grad()
def detect_frozen95_feasibility_v80(
    frozen_features: Tensor,
    target_residual: Tensor,
    *,
    rel_sv_tol: float = 1.0e-7,
    threshold_orth_frac: float = 0.05,
) -> dict[str, Any]:
    """Orthogonal-energy detector for Astra Theorem 11 & Lean ``frozen95``.

    Thresholds singular values at ``sigma_i > rel_sv_tol * sigma_max`` (i.e. Gram eigenvalues
    ``> rel_sv_tol^2 * eval_max``). Explicitly flags ``cert_scope="numerical_truncated_span"``
    and sets ``cert_valid=False`` if truncated positive Gram eigenvalues exceed numerical noise
    (preventing false infeasibility certificates on ill-conditioned in-span targets!).
    """
    if frozen_features.ndim != 2 or target_residual.ndim != 2:
        raise ValueError("frozen_features [M, d] and target_residual [M, C] must be 2D")
    m_rows, d_feat = int(frozen_features.shape[0]), int(frozen_features.shape[1])
    if int(target_residual.shape[0]) != m_rows or m_rows == 0 or d_feat == 0 or int(target_residual.shape[1]) == 0:
        raise ValueError(
            f"Incompatible or empty shapes: features={tuple(frozen_features.shape)}, "
            f"target={tuple(target_residual.shape)}"
        )
    if isinstance(rel_sv_tol, bool) or not math.isfinite(float(rel_sv_tol)) or float(rel_sv_tol) <= 0.0:
        raise ValueError(f"rel_sv_tol must be finite > 0, got {rel_sv_tol!r}")
    if (
        isinstance(threshold_orth_frac, bool)
        or not math.isfinite(float(threshold_orth_frac))
        or not (0.0 <= float(threshold_orth_frac) <= 1.0)
    ):
        raise ValueError(f"threshold_orth_frac must lie in [0, 1], got {threshold_orth_frac!r}")

    h64 = frozen_features.to(torch.float64)
    y64 = target_residual.to(device=h64.device, dtype=torch.float64)
    in_fin = torch.isfinite(h64).all() & torch.isfinite(y64).all()
    if not extract_bool_v80(in_fin, fake_default=True):
        raise ValueError("frozen_features and target_residual must be finite")

    # Exact power-of-2 exponent scaling preserves every normal mantissa bit (zero rounding collapse on [[5, 2.75], ...])
    # AND detects any nonzero entry that underflows to 0.0 during scaling (e.g., diag(1e100, 1e-300))!
    h_sc = h64.abs().amax()
    y_sc = y64.abs().amax()
    h_nz = h_sc > 0.0
    y_nz = y_sc > 0.0
    h_exp = torch.floor(torch.log2(torch.where(h_nz, h_sc, torch.ones_like(h_sc)))).clamp(-1000.0, 1000.0)
    y_exp = torch.floor(torch.log2(torch.where(y_nz, y_sc, torch.ones_like(y_sc)))).clamp(-1000.0, 1000.0)
    h_n = h64 * torch.exp2(-h_exp)
    y_n = y64 * torch.exp2(-y_exp)
    norm_underflow = ((h64 != 0.0) & (h_n == 0.0)).any() | ((y64 != 0.0) & (y_n == 0.0)).any()
    y_energy = y_n.square().sum()

    eval_rel_tol = float(rel_sv_tol) * float(rel_sv_tol)
    if d_feat <= m_rows:
        gram = h_n.transpose(0, 1) @ h_n
        evals, evecs, eig_ok = symmetric_eigh_f64_v80(gram)
        top_ev = evals[0].clamp_min(0.0)
        keep = evals > (eval_rel_tol * top_ev)
        inv_sqrt = torch.where(keep, torch.rsqrt(evals.clamp_min(1.0e-300)), torch.zeros_like(evals))
        ht_y = h_n.transpose(0, 1) @ y_n
        coeff = inv_sqrt.unsqueeze(-1) * (evecs.transpose(0, 1) @ ht_y)
        proj_energy = coeff.square().sum()
        y_proj = h_n @ (evecs @ (inv_sqrt.unsqueeze(-1) * coeff))
        v_kept = evecs * keep.to(torch.float64).unsqueeze(0)
        h_rem = h_n - (h_n @ v_kept) @ v_kept.transpose(0, 1)
        rank_t = keep.to(torch.int64).sum()
        gram_trunc = ((~keep) & (evals > 1.0e-15 * top_ev)).any()
    else:
        gram = h_n @ h_n.transpose(0, 1)
        evals, evecs, eig_ok = symmetric_eigh_f64_v80(gram)
        top_ev = evals[0].clamp_min(0.0)
        keep = evals > (eval_rel_tol * top_ev)
        coeff = keep.to(torch.float64).unsqueeze(-1) * (evecs.transpose(0, 1) @ y_n)
        proj_energy = coeff.square().sum()
        y_proj = evecs @ coeff
        u_kept = evecs * keep.to(torch.float64).unsqueeze(0)
        h_rem = h_n - u_kept @ (u_kept.transpose(0, 1) @ h_n)
        rank_t = keep.to(torch.int64).sum()
        gram_trunc = ((~keep) & (evals > 1.0e-15 * top_ev)).any()

    # Unconditional numerical Gram eigenvalue resolution floor (independent of caller rel_sv_tol!) plus
    # structural-zero drop guard and consistent uncertainty gating at every threshold_orth_frac in [0, 1].
    eps_f64 = float(torch.finfo(torch.float64).eps)
    gram_noise_floor = 64.0 * float(max(m_rows, d_feat)) * eps_f64 * top_ev
    unresolved_kept = h_nz & (keep & (evals <= gram_noise_floor)).any()
    any_dropped = (~keep).any()
    min_nz_h = torch.where(h_n != 0.0, h_n.abs(), torch.full_like(h_n, float("inf"))).amin()
    gram_sq_underflow = h_nz & (min_nz_h < 1.0e-150)
    nnz_rows = (h_n != 0.0).any(dim=1).to(torch.int64).sum()
    nnz_cols = (h_n != 0.0).any(dim=0).to(torch.int64).sum()
    struct_rank_cap = torch.minimum(nnz_rows, nnz_cols)
    non_structural_drop = any_dropped & (rank_t < struct_rank_cap)
    y_orth_vec = y_n - y_proj
    yorth_norm = safe_norm_f64_v80(y_orth_vec)
    has_nonzero_rem = any_dropped & h_nz & (h_rem != 0.0).any()
    unproj_in_range = (
        any_dropped & y_nz & h_nz & (yorth_norm > 1.0e-12) & ((h_n.transpose(0, 1) @ y_orth_vec) != 0.0).any()
    )
    truncated_modes = (
        gram_trunc
        | unresolved_kept
        | has_nonzero_rem
        | unproj_in_range
        | norm_underflow
        | gram_sq_underflow
        | non_structural_drop
    )

    full_row_span = h_nz & (~truncated_modes) & (rank_t == m_rows)
    rho_nonzero = torch.where(
        full_row_span,
        torch.ones_like(y_energy),
        torch.where(h_nz, (proj_energy / y_energy.clamp_min(1.0e-300)).clamp(0.0, 1.0), torch.zeros_like(y_energy)),
    )
    rho_t = torch.where(y_nz, rho_nonzero, torch.ones_like(y_energy))
    orth_t = (1.0 - rho_t).clamp(0.0, 1.0)

    min_kept_ev = torch.where(keep, evals, top_ev.expand_as(evals)).amin().clamp_min(1.0e-300)
    kappa_g = torch.where(keep.any() & h_nz, top_ev / min_kept_ev, torch.ones_like(top_ev))
    cond_unc = (64.0 * float(max(m_rows, d_feat)) * eps_f64 * kappa_g).clamp_max(1.0)
    y_proj_e = y_proj.square().sum()
    y_orth_e = y_orth_vec.square().sum()
    pyth_err = (y_proj_e + y_orth_e - y_energy).abs() / y_energy.clamp_min(1.0e-300)
    proj_e_err = (y_proj_e - proj_energy).abs() / y_energy.clamp_min(1.0e-300)
    exact_structural_orth = (~h_nz) | full_row_span
    raw_orth_unc = (cond_unc + pyth_err + proj_e_err).clamp_max(1.0)
    total_orth_unc = torch.where(y_nz & (~exact_structural_orth), raw_orth_unc, torch.zeros_like(cond_unc))
    margin = (orth_t - float(threshold_orth_frac)).abs()
    threshold_uncertain = y_nz & (~exact_structural_orth) & (total_orth_unc >= margin)

    exact_span_ok = eig_ok & (~truncated_modes) & (~threshold_uncertain) & (total_orth_unc < 1.0)
    feas_t = eig_ok & (orth_t <= float(threshold_orth_frac))

    return {
        "rho_zb": extract_float_v80(rho_t, fake_default=0.96),
        "orth_energy_frac": extract_float_v80(orth_t, fake_default=0.04),
        "orth_energy_uncertainty": extract_float_v80(total_orth_unc, fake_default=0.0),
        "normalization_underflow": extract_bool_v80(norm_underflow, fake_default=False),
        "frozen95_feasible": extract_bool_v80(feas_t, fake_default=True),
        "span_rank": int(extract_float_v80(rank_t.to(torch.float64), fake_default=float(min(m_rows, d_feat)))),
        "threshold_orth_frac": float(threshold_orth_frac),
        "truncated_positive_modes": extract_bool_v80(truncated_modes, fake_default=False),
        "cert_scope": "exact_span"
        if extract_bool_v80(exact_span_ok, fake_default=True)
        else "numerical_truncated_span",
        "cert_valid": extract_bool_v80(exact_span_ok, fake_default=True),
    }


@torch.no_grad()
def fit_protected_blackbox_ridge_v80(
    h_acq: Tensor,
    delta_y: Tensor,
    *,
    h_prot: Tensor | None = None,
    lambda_prot: float = 1.0,
    lambda_ridge: float = 1.0e-2,
    rel_spd_tol: float = 1.0e-12,
    normalize_by_samples: bool = True,
) -> dict[str, Any]:
    """Closed-form protected ridge solving sample-mean (or unnormalized) normal equations.

    When ``normalize_by_samples=True`` (default):
      ``((1/M_a) H_a^T H_a + lam_p (1/M_p) H_p^T H_p + lam_r I) dW = (1/M_a) H_a^T dY``.
    When ``normalize_by_samples=False``:
      ``(H_a^T H_a + lam_p H_p^T H_p + lam_r I) dW = H_a^T dY``.
    """
    if h_acq.ndim != 2 or delta_y.ndim != 2 or int(h_acq.shape[0]) != int(delta_y.shape[0]):
        raise ValueError("h_acq [M, d] and delta_y [M, C] must be 2D with matching M")
    m_rows, d_feat = int(h_acq.shape[0]), int(h_acq.shape[1])
    if m_rows == 0 or d_feat == 0 or int(delta_y.shape[1]) == 0:
        raise ValueError("h_acq and delta_y must be non-empty")
    if isinstance(lambda_prot, bool) or not math.isfinite(float(lambda_prot)) or float(lambda_prot) < 0.0:
        raise ValueError(f"lambda_prot must be finite >= 0, got {lambda_prot!r}")
    if isinstance(lambda_ridge, bool) or not math.isfinite(float(lambda_ridge)) or float(lambda_ridge) <= 0.0:
        raise ValueError(f"lambda_ridge must be finite > 0, got {lambda_ridge!r}")
    if not isinstance(normalize_by_samples, bool):
        raise ValueError("normalize_by_samples must be a strict bool")

    dev = h_acq.device
    ha = h_acq.to(torch.float64)
    dy = delta_y.to(device=dev, dtype=torch.float64)
    a_div = float(m_rows) if normalize_by_samples else 1.0

    # Exact power-of-2 prescaling of (H_a, sqrt(lam_p)*H_p, Y, lambda_ridge) in log2-space (overflow/underflow-free)!
    ha_mx = ha.abs().amax()
    ha_nz = ha_mx > 0.0
    h_exp = torch.where(
        ha_nz,
        torch.floor(torch.log2(torch.where(ha_nz, ha_mx, torch.ones_like(ha_mx)))),
        torch.full_like(ha_mx, -float("inf")),
    )
    hp: Tensor | None = None
    lp_f = float(lambda_prot)
    lp_e2, lp_m2 = 0, 1.0
    if h_prot is not None:
        if h_prot.ndim != 2 or int(h_prot.shape[1]) != d_feat or int(h_prot.shape[0]) == 0:
            raise ValueError(f"h_prot must be non-empty [M_p, d={d_feat}], got {tuple(h_prot.shape)}")
        hp = h_prot.to(device=dev, dtype=torch.float64)
        if lp_f > 0.0:
            lp_e2 = math.floor(0.5 * math.log2(lp_f))
            lp_m2 = math.ldexp(lp_f, -2 * lp_e2)
            hp_mx = hp.abs().amax()
            hp_nz0 = hp_mx > 0.0
            hp_eff_exp = torch.where(
                hp_nz0,
                torch.floor(
                    torch.log2(torch.where(hp_nz0, hp_mx, torch.ones_like(hp_mx)))
                    + float(lp_e2)
                    + 0.5 * math.log2(lp_m2)
                ),
                torch.full_like(hp_mx, -float("inf")),
            )
            h_exp = torch.maximum(h_exp, hp_eff_exp)
    h_exp = torch.where(torch.isfinite(h_exp), h_exp, torch.zeros_like(h_exp))
    h_e1 = torch.floor((-h_exp) * 0.5)
    h_s1, h_s2 = torch.exp2(h_e1), torch.exp2((-h_exp) - h_e1)
    ha_s = (ha * h_s1) * h_s2
    y_max_t = dy.abs().amax()
    y_nz = y_max_t > 0.0
    y_exp = torch.where(
        y_nz,
        torch.floor(torch.log2(torch.where(y_nz, y_max_t, torch.ones_like(y_max_t)))),
        torch.zeros_like(y_max_t),
    )
    y_e1 = torch.floor((-y_exp) * 0.5)
    dy_s = (dy * torch.exp2(y_e1)) * torch.exp2((-y_exp) - y_e1)

    ha_t = ha_s.transpose(0, 1)
    ga_h, ga_l, ga_abs_raw, _, ga_dd = _dd_dot_f64_v80(ha_t, ha_t, dd_tol=0.0)
    gram_a, g_abs = ga_h / a_div, ga_abs_raw / a_div
    ga_p, ga_pe = _two_prod_f64_v80(gram_a, torch.full_like(gram_a, a_div))
    ga_res = ((ga_h - ga_p) - ga_pe + ga_l).abs() / a_div
    gram, g_sum_l = gram_a, torch.zeros_like(gram_a)
    rh_h, rh_l, rhs_abs_raw, _, rh_dd = _dd_dot_f64_v80(ha_t, dy_s.transpose(0, 1), dd_tol=0.0)
    rhs, rhs_abs = rh_h / a_div, rhs_abs_raw / a_div
    rhs_p, rhs_pe = _two_prod_f64_v80(rhs, torch.full_like(rhs, a_div))
    rhs_rem = ((rh_h - rhs_p) - rhs_pe + rh_l) / a_div
    hp_eff: Tensor | None = None
    gram_p: Tensor | None = None
    gp_res: Tensor | None = None
    gp_abs: Tensor | None = None
    gp_dd: Tensor | None = None
    p_div = 1.0
    if hp is not None and lp_f > 0.0:
        p_div = float(int(hp.shape[0])) if normalize_by_samples else 1.0
        hp_e = float(lp_e2) - h_exp
        hp_e1 = torch.floor(hp_e * 0.5)
        hp_eff = (hp * torch.exp2(hp_e1)) * torch.exp2(hp_e - hp_e1)
        hpe_t = hp_eff.transpose(0, 1)
        gp_h, gp_l, gp_abs_raw, _, gp_dd = _dd_dot_f64_v80(hpe_t, hpe_t, dd_tol=0.0)
        gpm_h, gpm_l = _two_prod_f64_v80(gp_h, torch.full_like(gp_h, lp_m2))
        gram_p, gp_abs = gpm_h / p_div, (gp_abs_raw * lp_m2) / p_div
        gp_p, gp_pe = _two_prod_f64_v80(gram_p, torch.full_like(gram_p, p_div))
        gp_res = ((gpm_h - gp_p) - gp_pe + gpm_l + gp_l * lp_m2).abs() / p_div
        gram, g_sum_l = _dd_add_f64_v80(gram_a, torch.zeros_like(gram_a), gram_p, torch.zeros_like(gram_p))

    # Split 2^(-2 * h_exp) across 4 exact power-of-2 factors to stay overflow/underflow-free over [-1074, 1023]!
    lam_scaled = (((float(lambda_ridge) * h_s1) * h_s2) * h_s1) * h_s2
    eye_d = torch.eye(d_feat, device=dev, dtype=torch.float64)
    gram_sym = 0.5 * (gram + gram.transpose(0, 1))
    gram_reg, g_reg_l = _dd_add_f64_v80(
        gram_sym, torch.zeros_like(gram_sym), lam_scaled * eye_d, torch.zeros_like(eye_d)
    )
    solve_out = solve_spd_f64_v80(gram_reg, rhs, rel_spd_tol=rel_spd_tol)
    dw_s = solve_out["solution"]
    if solve_out["ok"] and not is_fake(gram_reg):
        gd_h, gd_l, _, _, _ = _dd_dot_f64_v80(gram_reg, dw_s.transpose(0, 1), dd_tol=0.0)
        rh_r, rl_r = _dd_add_f64_v80(rhs, rhs_rem, -gd_h, -gd_l)
        r_it = rh_r + rl_r
        if bool((r_it != 0.0).any().item()):
            ref_out = solve_spd_f64_v80(gram_reg, r_it, rel_spd_tol=rel_spd_tol)
            if ref_out["ok"]:
                dw_s = dw_s + ref_out["solution"]
    scale_exp = y_exp - h_exp
    half_e = torch.floor(scale_exp * 0.5)
    dw = (dw_s * torch.exp2(half_e)) * torch.exp2(scale_exp - half_e)
    dw_back = (dw * torch.exp2(-half_e)) * torch.exp2(-(scale_exp - half_e))
    # Certify H^T Y contraction precision, DD Gram representation, solve residual & rescaled backward residual!
    eps_r = float(torch.finfo(torch.float64).eps)
    ha_abs, dy_abs = ha_s.abs(), dy_s.abs()
    ov_rhs = (ha_abs > 0.0).to(torch.float64).transpose(0, 1) @ (dy_abs > 0.0).to(torch.float64)
    rhs_uf = ((ov_rhs > 0.0) & (rhs_abs < 2.0**-1000)).any()
    ov_g = (ha_abs > 0.0).to(torch.float64).transpose(0, 1) @ (ha_abs > 0.0).to(torch.float64)
    gram_uf = ((ov_g > 0.0) & (g_abs < 2.0**-1000) & (gram_reg.abs() < 2.0**-900)).any()
    ga_dd_err = torch.where(ga_dd, float(m_rows + 1) * (eps_r * eps_r) * g_abs, float(m_rows + 1) * eps_r * g_abs)
    g_c_err = ga_res + g_sum_l.abs() + g_reg_l.abs() + torch.where(ov_g > 1.0, ga_dd_err, 0.0)
    if hp_eff is not None and gram_p is not None and gp_res is not None and gp_abs is not None and gp_dd is not None:
        hpe_abs = hp_eff.abs()
        ov_gp = (hpe_abs > 0.0).to(torch.float64).transpose(0, 1) @ (hpe_abs > 0.0).to(torch.float64)
        gram_uf = gram_uf | ((ov_gp > 0.0) & (gp_abs < 2.0**-1000) & (gram_reg.abs() < 2.0**-900)).any()
        m_p = int(hp_eff.shape[0])
        gp_dd_err = torch.where(gp_dd, float(m_p + 1) * (eps_r * eps_r) * gp_abs, float(m_p + 1) * eps_r * gp_abs)
        g_c_err = g_c_err + gp_res + torch.where(ov_gp > 1.0, gp_dd_err, 0.0)
    gb_h, gb_l, gb_abs, _, gb_dd = _dd_dot_f64_v80(gram_reg, dw_back.transpose(0, 1), dd_tol=0.0)
    ov_gb = (gram_reg != 0.0).to(torch.float64) @ (dw_back != 0.0).to(torch.float64)
    fr_h, fr_l = _dd_add_f64_v80(gb_h, gb_l, -rhs, -rhs_rem)
    gb_err = torch.where(
        ov_gb > 1.0,
        torch.where(gb_dd, float(d_feat + 1) * (eps_r * eps_r) * gb_abs, float(d_feat + 1) * eps_r * gb_abs),
        0.0,
    )
    r_fin_abs = (fr_h + fr_l).abs() + gb_err
    rhs_err = float(m_rows + 1) * eps_r * rhs_abs
    rh_dd_err = torch.where(ov_rhs > 1.0, torch.where(rh_dd, eps_r * rhs_err, rhs_err), 0.0)
    rhs_c_err = (
        float(m_rows + 1) * eps_r * (rhs_abs - rhs.abs()).clamp_min(0.0) + rh_dd_err + g_c_err @ dw_s.abs() + r_fin_abs
    )
    rhs_n = safe_norm_f64_v80(rhs)
    dw_err_s = solve_out["inv_abs_scaled"] @ rhs_err
    dw_c_err = solve_out["inv_abs_scaled"] @ rhs_c_err
    a_sc_s = solve_out["a_scale"].clamp_min(2.0**-1074)
    dw_n_s = safe_norm_f64_v80(dw_s * solve_out["a_scale"])
    dw_err_nz = dw_c_err > 0.0
    dw_err_l2 = torch.log2(torch.where(dw_err_nz, dw_c_err / a_sc_s, torch.ones_like(dw_c_err))) + scale_exp
    dw_tol = torch.maximum(1.0e-6 * dw.abs(), torch.full_like(dw, 1.0e-12))
    coord_cancel = (dw_err_nz & (dw_err_l2 > torch.log2(dw_tol.clamp_min(2.0**-1074)))).any()
    rhs_cancel = (
        (safe_norm_f64_v80(rhs_err) > 1.0e-6 * rhs_n)
        | (safe_norm_f64_v80(dw_err_s) > 1.0e-6 * dw_n_s)
        | coord_cancel
        | rhs_uf
        | gram_uf
    )
    back_res = safe_norm_f64_v80(fr_h + fr_l)
    gdw_n = safe_norm_f64_v80(gram_reg) * safe_norm_f64_v80(dw_back)
    back_den = (rhs_n + gdw_n).clamp_min(1.0e-300)
    final_back_rel = torch.where((rhs_n + gdw_n) > 0.0, back_res / back_den, back_res)

    # Overflow-free power-of-2 scaled fit & independently normalized protected-drift diagnostics!
    fit_res = safe_norm_f64_v80(ha_s @ dw_back - dy_s)
    dy_norm = safe_norm_f64_v80(dy_s)
    dy_safe = torch.where(dy_norm > 0.0, dy_norm, torch.ones_like(dy_norm))
    rel_fit = torch.where(dy_norm > 0.0, fit_res / dy_safe, fit_res)

    hp_fin = torch.isfinite(hp).all() if hp is not None else torch.ones((), device=dev, dtype=torch.bool)
    hp_uf_t = torch.zeros((), device=dev, dtype=torch.bool)
    if hp is not None:
        hp_c = torch.where(hp_fin, hp, torch.zeros_like(hp))
        hp_mx_d = hp_c.abs().amax()
        hp_nz_d = hp_mx_d > 0.0
        hp_exp_d = torch.where(
            hp_nz_d,
            torch.floor(torch.log2(torch.where(hp_nz_d, hp_mx_d, torch.ones_like(hp_mx_d)))),
            torch.zeros_like(hp_mx_d),
        )
        hp_d1 = torch.floor((-hp_exp_d) * 0.5)
        hp_u = (hp_c * torch.exp2(hp_d1)) * torch.exp2((-hp_exp_d) - hp_d1)
        hp_u_norm = safe_norm_f64_v80(hp_u)
        hp_u_safe = torch.where(hp_u_norm > 0.0, hp_u_norm, torch.ones_like(hp_u_norm))
        dw_c = torch.where(torch.isfinite(dw).all(), dw, torch.zeros_like(dw))
        dw_mx = dw_c.abs().amax()
        dw_nz = dw_mx > 0.0
        dw_exp = torch.where(
            dw_nz, torch.floor(torch.log2(torch.where(dw_nz, dw_mx, torch.ones_like(dw_mx)))), torch.zeros_like(dw_mx)
        )
        dw_d1 = torch.floor((-dw_exp) * 0.5)
        dw_u = (dw_c * torch.exp2(dw_d1)) * torch.exp2((-dw_exp) - dw_d1)
        prot_prod = hp_u @ dw_u
        prot_abs = hp_u.abs() @ dw_u.abs()
        ov_hp = ((hp_u != 0.0).to(torch.float64) @ (dw_u != 0.0).to(torch.float64)) > 0.0
        hp_uf = (ov_hp & (prot_abs < 2.0**-1000)).any()
        prot_err = float(d_feat + 1) * eps_r * prot_abs
        exact_prot_ratio: Tensor | None = None
        if not is_fake(hp_u) and bool(
            (hp_uf | (safe_norm_f64_v80(prot_err) > 1.0e-6 * safe_norm_f64_v80(prot_prod))).item()
        ):
            # Compensated Veltkamp-Dekker TwoProd + Knuth TwoSum prevents cancellation in H_p @ dw!
            acc_hi, acc_lo = torch.zeros_like(prot_prod), torch.zeros_like(prot_prod)
            for k_i in range(d_feat):
                p_k, e_p = _two_prod_f64_v80(hp_u[:, k_i : k_i + 1], dw_u[k_i : k_i + 1, :])
                acc_hi, acc_lo = _dd_add_f64_v80(acc_hi, acc_lo, p_k, e_p)
            prot_prod = acc_hi + acc_lo
            dd_err = float(d_feat + 1) * (eps_r * eps_r) * safe_norm_f64_v80(prot_abs)
            if bool((hp_uf | (dd_err > 1.0e-6 * safe_norm_f64_v80(prot_prod))).item()):
                # Exact rational dot product in full exponent resolves >106-bit cancellation & underflow!
                h_l, d_l = hp_u.detach().to("cpu").tolist(), dw_u.detach().to("cpu").tolist()
                de_i = int(dw_exp.item())
                sc_f = Fraction(1 << de_i, 1) if de_i >= 0 else Fraction(1, 1 << (-de_i))
                ex_sq = Fraction(0)
                for h_r in h_l:
                    for c_i in range(len(d_l[0])):
                        v_fc = (
                            sum((Fraction(h_r[k]) * Fraction(d_l[k][c_i]) for k in range(d_feat)), Fraction(0)) * sc_f
                        )
                        ex_sq += v_fc * v_fc
                if ex_sq == 0:
                    exact_prot_ratio = torch.zeros((), device=dev, dtype=torch.float64)
                else:
                    sh_b = ((ex_sq.numerator.bit_length() - ex_sq.denominator.bit_length()) // 2) * 2
                    sc_sq = ex_sq * (Fraction(1, 1 << sh_b) if sh_b >= 0 else Fraction(1 << (-sh_b), 1))
                    rt_f = math.sqrt(float(sc_sq))
                    val_r = (
                        float("inf") if (sh_b // 2) > 1020 else math.ldexp(rt_f, sh_b // 2) / float(hp_u_safe.item())
                    )
                    exact_prot_ratio = torch.tensor(val_r, device=dev, dtype=torch.float64)
        hp_uf_t = hp_uf if exact_prot_ratio is None else torch.zeros_like(hp_uf)
        if exact_prot_ratio is not None:
            prot_ratio = exact_prot_ratio
        else:
            prot_r_s = torch.where(
                hp_u_norm > 0.0, safe_norm_f64_v80(prot_prod) / hp_u_safe, torch.zeros_like(hp_u_norm)
            )
            dw_e1 = torch.floor(dw_exp * 0.5)
            prot_ratio = (prot_r_s * torch.exp2(dw_e1)) * torch.exp2(dw_exp - dw_e1)
        prot_ratio = torch.where(hp_fin, prot_ratio, torch.full_like(prot_ratio, float("nan")))
        prot_rhs_s = safe_norm_f64_v80(hp_u.abs() @ dw_c_err) / (hp_u_safe * a_sc_s)
        prot_rhs_nz = prot_rhs_s > 0.0
        prot_rhs_l2 = torch.log2(torch.where(prot_rhs_nz, prot_rhs_s, torch.ones_like(prot_rhs_s))) + scale_exp
        prot_tol = torch.maximum(1.0e-6 * prot_ratio.abs(), torch.full_like(prot_ratio, 1.0e-12))
        rhs_cancel = rhs_cancel | (prot_rhs_nz & (prot_rhs_l2 > torch.log2(prot_tol.clamp_min(2.0**-1074))))
    else:
        prot_ratio = torch.zeros((), device=dev, dtype=torch.float64)

    scale_loss = (
        ((ha != 0.0) & (ha_s == 0.0)).any()
        | ((dy != 0.0) & (dy_s == 0.0)).any()
        | ((dw_s != 0.0) & (dw == 0.0)).any()
        | (~torch.isfinite(dw).all())
        | (~torch.isfinite(lam_scaled))
        | (~hp_fin)
        | hp_uf_t
        | rhs_cancel
        | (final_back_rel > 1.0e-6)
        | (~torch.isfinite(final_back_rel))
        | (~torch.isfinite(rel_fit))
        | (~torch.isfinite(prot_ratio))
    )

    rel_fit_f = extract_float_v80(rel_fit, fake_default=0.05)
    solver_rel_f = max(float(solve_out["rel_residual"]), extract_float_v80(final_back_rel, fake_default=0.0))
    return {
        "ok": bool(solve_out["ok"]) and (not extract_bool_v80(scale_loss, fake_default=False)),
        "delta_w": dw,
        "rel_fit_error": rel_fit_f,
        "rel_fit_energy_error": rel_fit_f * rel_fit_f,
        "protected_drift_ratio": extract_float_v80(prot_ratio, fake_default=0.01),
        "solver_rel_residual": solver_rel_f,
        "min_eig": float(solve_out["min_eig"]),
        "max_eig": float(solve_out["max_eig"]),
    }
