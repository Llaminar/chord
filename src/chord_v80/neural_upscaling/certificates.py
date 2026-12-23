# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact finite KL certificates (``rho_cert``), convex dual upper bounds & shift-invariant signed A7.

Pure on-device FP64 implementation (0 NumPy/SciPy, 0 external LAPACK/cuSOLVER deps, 0 ``[M, V]`` alloc):
3-tier TwoSum log-softmax & V-scaled bounds (R10-01), outward-rounded ``B^-/B^+`` & ``rho_cert`` (R9-01),
and unified mixed-scale mantissa-exponent convex dual + signed A7 certificates (R9-03/R10-02).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.neural_upscaling.kl_primitives import (
    _EPS_F64,
    _MAX_LOG_F64,
    _SUB_FLOOR_F64,
    _SUBNORM_F64,
    _all_finite,
    _bregman_kl_term_f64,
    _bregman_psi_term_f64,
    _centered_prob_diff_f64,
    _exp_mant_exp_f64,
    _kl_pen_bounds_v80,
    _mul_me_f64,
    _normalize_weights_f64,
    _reduce_me_vec_f64,
    _same_lse_pairs_f64,
    _shift_log_prob_f64,
    _sum_3tier_f64,
    _two_diff_f64,
    _twosum_f64,
    _twosum_pair_kl_f64,
    _twosum_shifted_diff_f64,
    phi_stable_f64_v80,
)
from chord_v80.neural_upscaling.kl_primitives import _norm_me_f64 as _norm_f64
from chord_v80.neural_upscaling.stats_and_gates import (
    evaluate_upscaling_gates_v80,
    gpu_stratified_cluster_bootstrap_v80,
    stratified_cluster_means_device_v80,
)

__all__ = [
    "_EPS_F64",
    "_MAX_LOG_F64",
    "_SUBNORM_F64",
    "_SUB_FLOOR_F64",
    "_bregman_kl_term_f64",
    "_bregman_psi_term_f64",
    "_centered_prob_diff_f64",
    "_kl_pen_bounds_v80",
    "_normalize_weights_f64",
    "_two_diff_f64",
    "_twosum_f64",
    "_twosum_shifted_diff_f64",
    "compute_convex_dual_upper_bound_v80",
    "compute_signed_a7_interaction_v80",
    "evaluate_upscaling_gates_v80",
    "exact_kl_gain_and_certs_v80",
    "gpu_stratified_cluster_bootstrap_v80",
    "phi_stable_f64_v80",
    "stratified_cluster_means_device_v80",
]


def _finalize_kl_certs_v80(
    w: Tensor,
    w_ok: Tensor,
    in_fin: Tensor,
    kl_q_rows: Tensor,
    kl_c_rows: Tensor,
    lin_rows: Tensor,
    d_q_c_rows: Tensor,
    var_d_q: Tensor,
    osc_rows: Tensor,
    tail_underflow: Tensor,
    lin_abs_rows: Tensor,
    kl_d_rows: Tensor | None,
    direct_fin: Tensor,
    extra_err_gain_rows: Tensor | None = None,
    extra_err_lq_rows: Tensor | None = None,
    var_d_q_hi: Tensor | None = None,
    proj_ok: Tensor | None = None,
    v_sz: int = 1,
    err_lin_rows: Tensor | None = None,
    any_lin_nz: Tensor | None = None,
) -> dict[str, Tensor]:
    b_minus_rows, b_plus_rows = _kl_pen_bounds_v80(var_d_q, osc_rows, var_q_hi=var_d_q_hi, v_sz=v_sz)
    l_q, l_c = (w * kl_q_rows).sum(), (w * kl_c_rows).sum()
    d_q_c_mean, b_minus_mean, b_plus_mean = (w * d_q_c_rows).sum(), (w * b_minus_rows).sum(), (w * b_plus_rows).sum()
    lin_mean = (w * lin_rows).sum()
    gain_mean = (w * (lin_rows - d_q_c_rows)).sum()
    extra_g = (w * extra_err_gain_rows).sum() if extra_err_gain_rows is not None else torch.zeros_like(l_q)
    extra_q = (w * extra_err_lq_rows).sum() if extra_err_lq_rows is not None else torch.zeros_like(l_q)
    # R10-01: V-scaled reduction error allowance guarantees soundness across long vocabularies (V=65536+)!
    pad = max(1024.0, 4.0 * float(v_sz)) * _EPS_F64
    err_gain = pad * ((w * lin_abs_rows).sum() + b_plus_mean.abs()) + extra_g
    err_lq = pad * l_q.abs() + extra_q
    err_lin = ((w * err_lin_rows).sum() if err_lin_rows is not None else torch.zeros_like(l_q)) + pad * (
        w * lin_abs_rows
    ).sum()
    lin_sym_ok = (err_lin <= 1e-10 * d_q_c_mean.abs()) & (err_lin <= 1e-12 * (1.0 + l_q.abs()))
    lin_ok = (
        torch.isfinite(err_lin) & ((~any_lin_nz) | (err_lin <= 1e-4 * lin_mean.abs()) | lin_sym_ok)
        if any_lin_nz is not None
        else torch.ones((), device=l_q.device, dtype=torch.bool)
    )
    cert_gain_lower = (w * (lin_rows - b_plus_rows)).sum() - err_gain
    cert_gain_upper = (w * (lin_rows - b_minus_rows)).sum() + err_gain

    has_lq = torch.isfinite(l_q) & (l_q > 0.0)
    denom_resolved = has_lq & (l_q >= 1e-290) & torch.isfinite(err_lq) & (l_q > err_lq)
    safe_lq = torch.where(has_lq, l_q, torch.ones_like(l_q))
    r_kl = torch.where(has_lq, gain_mean / safe_lq, torch.full_like(l_q, float("nan")))
    denom_cons = torch.where(cert_gain_lower >= 0.0, l_q + err_lq, (l_q - err_lq).clamp_min(1e-300))
    safe_dc = torch.where(denom_resolved & (denom_cons > 0.0), denom_cons, torch.ones_like(l_q))
    # R9-01: Outward-round rho_cert strictly toward -inf & reject subnormal/zero-collapsed nonzero quotients!
    rho_raw = cert_gain_lower / safe_dc
    rho_dn = torch.where(
        cert_gain_lower != 0.0, torch.nextafter(rho_raw, torch.full_like(rho_raw, -float("inf"))), rho_raw
    )
    rho_sub_bad = (cert_gain_lower != 0.0) & (
        (rho_raw.abs() < 1e-290)
        | ((cert_gain_lower < 0.0) & (rho_raw >= 0.0))
        | ((cert_gain_lower > 0.0) & (rho_raw <= 0.0))
    )
    rho_cert = torch.where(
        denom_resolved & (denom_cons > 0.0) & (~rho_sub_bad), rho_dn, torch.full_like(l_q, float("nan"))
    )

    w_pos = w > 0.0
    w_sub_bad = (
        (w_pos & (kl_q_rows > 0.0) & ((w * kl_q_rows) < 1e-290) & (extra_q < _SUB_FLOOR_F64)).any()
        | (w_pos & (kl_c_rows > 0.0) & ((w * kl_c_rows) < 1e-290) & (extra_g < _SUB_FLOOR_F64)).any()
        | (w_pos & (d_q_c_rows > 0.0) & ((w * d_q_c_rows) < 1e-290) & (b_plus_mean < _SUB_FLOOR_F64)).any()
        | (w_pos & (b_minus_rows > 0.0) & ((w * b_minus_rows) < 1e-290)).any()
        | (w_pos & (b_plus_rows > 0.0) & ((w * b_plus_rows) < 1e-290) & (b_plus_mean < _SUB_FLOOR_F64)).any()
        | (w_pos & (lin_abs_rows > 0.0) & ((w * lin_abs_rows) < 1e-290) & (err_gain < _SUB_FLOOR_F64)).any()
    )
    direct_derived_ok = (
        torch.isfinite(kl_d_rows).all() & (kl_d_rows >= 0.0).all() & torch.isfinite((w * kl_d_rows).sum())
        if kl_d_rows is not None
        else torch.ones((), device=l_q.device, dtype=torch.bool)
    )
    all_f = _all_finite(
        kl_q_rows,
        kl_c_rows,
        lin_rows,
        d_q_c_rows,
        b_minus_rows,
        b_plus_rows,
        l_q,
        l_c,
        gain_mean,
        cert_gain_lower,
        cert_gain_upper,
        d_q_c_mean,
        b_minus_mean,
        b_plus_mean,
        err_gain,
        err_lq,
    )
    nonneg = (kl_q_rows >= 0.0).all() & (kl_c_rows >= 0.0).all() & (d_q_c_rows >= 0.0).all()
    fin_ok = w_ok & (~w_sub_bad) & in_fin & direct_fin & direct_derived_ok & all_f & nonneg
    order_ok = (b_minus_rows <= b_plus_rows).all() & (b_minus_mean <= d_q_c_mean) & (d_q_c_mean <= b_plus_mean)
    sandwich_ok = (~tail_underflow).all() & (d_q_c_rows >= b_minus_rows).all() & (d_q_c_rows <= b_plus_rows).all()
    p_ok = proj_ok if proj_ok is not None else torch.ones((), device=l_q.device, dtype=torch.bool)
    bounds_valid = fin_ok & p_ok & order_ok & sandwich_ok & lin_ok

    gain_cons_tol = 1e-9 * torch.maximum(l_q.abs() + l_c.abs(), gain_mean.abs()) + 2.0 * err_gain
    gain_consistent = ((l_q - l_c) - gain_mean).abs() <= gain_cons_tol
    cgl_ok = (cert_gain_lower <= gain_mean + 1e-12 * gain_mean.abs()) & (
        cert_gain_lower <= (l_q - l_c) + 1e-12 * (l_q.abs() + l_c.abs())
    )
    rho_ok = _all_finite(r_kl, rho_cert) & (~rho_sub_bad) & (rho_cert <= r_kl + 1e-12) & (rho_cert <= 1.0 + 1e-12)
    rho_cert_valid = bounds_valid & denom_resolved & gain_consistent & cgl_ok & rho_ok

    out: dict[str, Tensor] = {
        "kl_base": l_q,
        "kl_cand": l_c,
        "kl_base_rows": kl_q_rows,
        "kl_cand_rows": kl_c_rows,
        "exact_gain": gain_mean,
        "signed_a7_cross": torch.where(bounds_valid, -lin_mean, torch.full_like(lin_mean, float("nan"))),
        "cert_gain_lower": cert_gain_lower,
        "cert_gain_upper": cert_gain_upper,
        "r_kl": r_kl,
        "rho_cert": rho_cert,
        "d_q_c_mean": d_q_c_mean,
        "b_minus_mean": b_minus_mean,
        "b_plus_mean": b_plus_mean,
        "bounds_valid": bounds_valid,
        "rho_cert_valid": rho_cert_valid,
    }
    if kl_d_rows is not None:
        l_d = (w * kl_d_rows).sum()
        has_ld = direct_fin & direct_derived_ok & torch.isfinite(l_d) & (l_d > 0.0)
        safe_ld = torch.where(has_ld, l_d, torch.ones_like(l_d))
        out["kl_direct"] = l_d
        out["kl_direct_rows"] = kl_d_rows
        out["cand_vs_direct_gain"] = l_d - l_c
        out["cand_vs_direct_rel_cut"] = torch.where(has_ld, (l_d - l_c) / safe_ld, torch.full_like(l_d, float("nan")))
    return out


@torch.no_grad()
def exact_kl_gain_and_certs_v80(
    z_teacher: Tensor,
    z_base: Tensor,
    z_cand: Tensor,
    *,
    weights: Tensor | None = None,
    z_direct: Tensor | None = None,
) -> dict[str, Tensor]:
    """Always-TwoDiff 106-bit shift-invariant exact finite KL gain, ``B^-/B^+`` & ``rho_cert`` (§5, R10-01!)."""
    if z_teacher.ndim != 2 or z_base.shape != z_teacher.shape or z_cand.shape != z_teacher.shape:
        raise ValueError("z_teacher, z_base, and z_cand must have identical 2D [M, V] shape")
    m_rows, v_sz = int(z_teacher.shape[0]), int(z_teacher.shape[1])
    if v_sz <= 0:
        raise ValueError("Vocabulary dimension V must be positive")
    dev = z_teacher.device
    w, w_ok = _normalize_weights_f64(weights, m_rows, dev)

    zt, zt_s, et, log_p, p = _shift_log_prob_f64(z_teacher, dev)
    zb, zb_s, eb, log_q, q = _shift_log_prob_f64(z_base, dev)
    zc, zc_s, ec, log_c, c_prob = _shift_log_prob_f64(z_cand, dev)
    kl_q_rows, dz_qp, _, err_qp = _twosum_pair_kl_f64(p, log_p, log_q, zt_s, et, zb_s, eb)
    kl_c_rows, dz_cp, _, _ = _twosum_pair_kl_f64(p, log_p, log_c, zt_s, et, zc_s, ec)
    d_q_c_rows, dz_cq, dc_centered, err_cq = _twosum_pair_kl_f64(q, log_q, log_c, zb_s, eb, zc_s, ec)
    dz_cq_idx = dz_cq.abs().argmin(dim=-1, keepdim=True)
    p_minus_q, _, err_pq, err_dp = _centered_prob_diff_f64(zt_s, et, zb_s, eb, log_p, log_q, p, q, anchor_idx=dz_cq_idx)
    _, exact_zero_pq = _same_lse_pairs_f64(zt_s, et, zb_s, eb)
    p_minus_q = torch.where(exact_zero_pq, torch.zeros_like(p_minus_q), p_minus_q)
    err_dp_eff = torch.where(exact_zero_pq, torch.zeros_like(err_dp), err_dp)

    act_pq = p_minus_q != 0.0
    dz_cq_a = dz_cq.gather(1, dz_cq_idx)
    dc_lin = dz_cq - dz_cq_a
    err_dc_lin = err_cq + 8.0 * _EPS_F64 * (dz_cq.abs() + dz_cq_a.abs())
    lin_rows = _sum_3tier_f64(torch.where(act_pq, p_minus_q * dc_lin, torch.zeros_like(dc_lin)))
    lin_abs_rows = _sum_3tier_f64(torch.where(act_pq, (p_minus_q * dc_lin).abs(), torch.zeros_like(dc_lin)))
    err_center_qp = (
        8.0 * _EPS_F64 * _sum_3tier_f64(torch.where(p > 0.0, p * dz_qp.abs(), torch.zeros_like(dz_qp)), keepdim=True)
    )
    err_center_cq = (
        8.0 * _EPS_F64 * _sum_3tier_f64(torch.where(q > 0.0, q * dz_cq.abs(), torch.zeros_like(dz_cq)), keepdim=True)
    )
    tot_err_cq, tot_err_qp = err_cq + err_center_cq, err_qp + err_center_qp
    active_pq = (p > 0.0) | (q > 0.0)
    osc_bt = (dz_qp.amax(dim=-1) - dz_qp.amin(dim=-1)).clamp_min(0.0)
    osc_ct = (dz_cp.amax(dim=-1) - dz_cp.amin(dim=-1)).clamp_min(0.0)
    osc_rows = (dz_cq.amax(dim=-1) - dz_cq.amin(dim=-1)).clamp_min(0.0)
    sub_bt, sub_ct, sub_cb = (
        (osc_bt > 0.0) & (kl_q_rows < _SUB_FLOOR_F64),
        (osc_ct > 0.0) & (kl_c_rows < _SUB_FLOOR_F64),
        (osc_rows > 0.0) & (d_q_c_rows < _SUB_FLOOR_F64),
    )
    sub_f_row, z_row = torch.full_like(kl_q_rows, _SUB_FLOOR_F64), torch.zeros_like(kl_q_rows)
    extra_err_gain = _sum_3tier_f64(
        torch.where(
            active_pq,
            p_minus_q.abs() * tot_err_cq
            + q * (err_pq + err_center_qp) * dc_centered.abs()
            + q * tot_err_cq * (dc_centered.abs() + tot_err_cq),
            torch.zeros_like(dc_centered),
        )
    ) + torch.where(sub_bt | sub_ct | sub_cb, sub_f_row, z_row)
    extra_err_lq = _sum_3tier_f64(
        torch.where(active_pq, p_minus_q.abs() * tot_err_qp, torch.zeros_like(tot_err_qp))
    ) + torch.where(sub_bt, sub_f_row, z_row)
    var_d_q = _sum_3tier_f64(torch.where(q > 0.0, q * dc_centered.square(), torch.zeros_like(dc_centered)))
    sub_q_boost = ((log_q < -700.0) & (log_c > log_q + 0.5) & (log_c > -710.0)).any(dim=-1)
    sub_var_boost = (var_d_q > 0.0) & (var_d_q < _SUB_FLOOR_F64) & (osc_rows > 1.0)
    tail_underflow = ((q == 0.0) & (c_prob > 0.0)).any(dim=-1) | sub_q_boost | sub_var_boost

    in_fin = _all_finite(zt, zb, zc, zt_s, zb_s, zc_s, dz_qp, dz_cp, dz_cq)
    kl_d_rows: Tensor | None = None
    direct_fin = torch.ones((), device=dev, dtype=torch.bool)
    if z_direct is not None:
        if z_direct.shape != z_teacher.shape:
            raise ValueError(f"z_direct shape {tuple(z_direct.shape)} != z_teacher shape {tuple(z_teacher.shape)}")
        zd, zd_s, ed, log_d, _ = _shift_log_prob_f64(z_direct, dev)
        kl_d_rows, dz_dp, _, _ = _twosum_pair_kl_f64(p, log_p, log_d, zt_s, et, zd_s, ed)
        direct_fin = _all_finite(zd, zd_s, dz_dp)

    err_lin_rows = _sum_3tier_f64(
        torch.where(active_pq, err_dp_eff * dc_lin.abs() + p_minus_q.abs() * err_dc_lin, torch.zeros_like(dc_lin))
    )
    any_lin_nz = (
        (w.unsqueeze(1) > 0.0)
        & (osc_bt.unsqueeze(1) > 0.0)
        & ((p_minus_q != 0.0) | (err_dp_eff > 0.0))
        & (dc_lin != 0.0)
    ).any()
    return _finalize_kl_certs_v80(
        w,
        w_ok,
        in_fin,
        kl_q_rows,
        kl_c_rows,
        lin_rows,
        d_q_c_rows,
        var_d_q,
        osc_rows,
        tail_underflow,
        lin_abs_rows,
        kl_d_rows,
        direct_fin,
        extra_err_gain_rows=extra_err_gain,
        extra_err_lq_rows=extra_err_lq,
        v_sz=v_sz,
        err_lin_rows=err_lin_rows,
        any_lin_nz=any_lin_nz,
    )


def _prob_diff_mant_exp_f64(
    zt_s: Tensor,
    et: Tensor,
    zr_s: Tensor,
    er: Tensor,
    log_p: Tensor,
    log_r: Tensor,
    p: Tensor,
    r: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Represent ``p - r`` & error in mantissa-exponent ``(dm, de, em, ee, osc_pr)`` (mixed-scale safe, R11-02!)."""
    v_sz = int(zt_s.shape[-1])
    kl_pr, dz_rp, tilde_rp, err_pr = _twosum_pair_kl_f64(p, log_p, log_r, zt_s, et, zr_s, er)
    lse_p, lse_r = -log_p.amax(dim=-1, keepdim=True), -log_r.amax(dim=-1, keepdim=True)
    osc_pr = (dz_rp.amax(dim=-1, keepdim=True) - dz_rp.amin(dim=-1, keepdim=True)).clamp_min(0.0)
    m_p, k_p = _exp_mant_exp_f64(log_p, z_s=zt_s, e_z=et, lse=lse_p)
    m_r, k_r = _exp_mant_exp_f64(log_r, z_s=zr_s, e_z=er, lse=lse_r)

    # R10-02 / R11-02: 106-bit TwoDiff Cody-Waite exp((zr_s + er) - lse_p) + full |log_p| & s_terms error propagation!
    dz_le1 = dz_rp <= 1.0
    em1_le = torch.expm1(torch.where(dz_le1, dz_rp, torch.zeros_like(dz_rp)))
    m_em1, e_em1 = _norm_f64(em1_le, dz_le1 & (em1_le != 0.0))
    lpr_hi = (zr_s + er) - lse_p
    hi_pos = (~dz_le1) & (lpr_hi > 0.0)
    in_hi = (~dz_le1) & (~hi_pos)
    m_hi_raw, k_hi_raw = _exp_mant_exp_f64(
        torch.where(in_hi, lpr_hi, torch.zeros_like(lpr_hi)),
        z_s=torch.where(in_hi, zr_s, torch.zeros_like(zr_s)),
        e_z=torch.where(in_hi, er, torch.zeros_like(er)),
        lse=torch.where(in_hi, lse_p, torch.zeros_like(lse_p)),
    )
    m_hi = torch.where(hi_pos, torch.ones_like(m_hi_raw), m_hi_raw)
    k_hi = torch.where(hi_pos, torch.ones_like(k_hi_raw), k_hi_raw)
    em1_hi = -torch.expm1(torch.where(~dz_le1, -dz_rp, torch.zeros_like(dz_rp)))
    t_nz = torch.where(dz_le1, (m_p > 0.0) & (em1_le != 0.0), (m_hi > 0.0) & (em1_hi != 0.0))
    tm = torch.where(dz_le1, m_p * m_em1, m_hi * em1_hi)
    te = torch.where(dz_le1, k_p + e_em1, k_hi)
    e_s = torch.where(t_nz, te, torch.full_like(te, -1e9)).amax(dim=-1, keepdim=True)
    has_s = t_nz.any(dim=-1, keepdim=True)
    s_terms = torch.where(t_nz, tm * torch.exp2((te - e_s).clamp_min(-1000.0)), torch.zeros_like(tm))
    s_u, s_abs_u = _sum_3tier_f64(s_terms, keepdim=True), _sum_3tier_f64(s_terms.abs(), keepdim=True)
    err_p_rel = 64.0 * _EPS_F64 * (log_p.abs() + float(v_sz) + 1.0) + 2.0 * et.abs()
    err_r_rel = 64.0 * _EPS_F64 * (log_r.abs() + float(v_sz) + 1.0) + 2.0 * er.abs()
    s_err_u = _sum_3tier_f64(s_terms.abs() * torch.where(dz_le1, err_p_rel, err_r_rel), keepdim=True)

    # Exact tiny-coord + tiny-partition-shift regime with full log_p, s_terms & quadratic remainder error bounds!
    use_s = has_s & (e_s < -60.0) & (dz_rp.abs() < 2.0**-60) & (m_p > 0.0)
    dz_nz = use_s & (dz_rp != 0.0)
    m_dz, e_dz = _norm_f64(dz_rp, dz_nz)
    e_comb = torch.where(dz_nz, torch.maximum(e_dz, e_s), e_s)
    dz_sc = torch.where(dz_nz, m_dz * torch.exp2((e_dz - e_comb).clamp_min(-1000.0)), torch.zeros_like(m_dz))
    s_sc = s_u * torch.exp2((e_s - e_comb).clamp_min(-1000.0))
    s_abs_sc = s_abs_u * torch.exp2((e_s - e_comb).clamp_min(-1000.0))
    s_err_sc = s_err_u * torch.exp2((e_s - e_comb).clamp_min(-1000.0))
    lr_u = dz_sc - s_sc
    dm_s, de_s = -m_p * lr_u, k_p + e_comb
    err_quad_u = 2.0 * (lr_u.abs() + s_abs_sc).square() * torch.exp2(e_comb.clamp(-1000.0, 0.0))
    em_s = m_p * (
        64.0 * _EPS_F64 * (lr_u.abs() + dz_sc.abs() + s_abs_sc) + s_err_sc + err_p_rel * lr_u.abs() + err_quad_u
    )
    ee_s = k_p + e_comb

    # Regime 2 (p-dominant / small ratio, log_ratio_rp <= 1) & Regime 3 (r-dominant, log_ratio_rp > 1 or m_p == 0)
    small_kl = (kl_pr <= 0.1).unsqueeze(1)
    log_ratio_rp = torch.where(small_kl, tilde_rp - kl_pr.unsqueeze(1), dz_rp - (lse_r - lse_p))
    abs_mean = _sum_3tier_f64(torch.where(p > 0.0, p * dz_rp.abs(), torch.zeros_like(dz_rp)), keepdim=True)
    err_lr = err_pr + torch.where(
        small_kl,
        8.0 * _EPS_F64 * abs_mean + 16.0 * _EPS_F64 * kl_pr.unsqueeze(1),
        16.0 * _EPS_F64 * (lse_p + lse_r),
    )
    use_r2 = (~use_s) & (m_p > 0.0) & (log_ratio_rp <= 1.0)
    f_ex = -torch.expm1(torch.where(use_r2, log_ratio_rp, torch.zeros_like(log_ratio_rp)))
    mf, ef = _norm_f64(f_ex, use_r2 & (f_ex != 0.0))
    dm_2, de_2 = m_p * mf, k_p + ef
    err_f2 = err_p_rel * f_ex.abs() + (1.0 + f_ex.abs()) * err_lr
    mef, eef = _norm_f64(err_f2, use_r2 & (err_f2 > 0.0))
    em_2, ee_2 = m_p * mef, k_p + eef

    use_r3 = (~use_s) & (~use_r2) & (m_r > 0.0)
    g_ex = torch.expm1(torch.where(use_r3, (log_p - log_r).clamp_max(0.0), torch.zeros_like(log_p)))
    mg, eg = _norm_f64(g_ex, use_r3 & (g_ex != 0.0))
    dm_3, de_3 = m_r * mg, k_r + eg
    err_g3 = err_r_rel * g_ex.abs() + (1.0 + g_ex.abs()) * err_lr
    meg, eeg = _norm_f64(err_g3, use_r3 & (err_g3 > 0.0))
    em_3, ee_3 = m_r * meg, k_r + eeg

    has_diff = osc_pr > 0.0
    dm = torch.where(has_diff, torch.where(use_s, dm_s, torch.where(use_r2, dm_2, dm_3)), torch.zeros_like(m_p))
    de = torch.where(use_s, de_s, torch.where(use_r2, de_2, de_3))
    em = torch.where(has_diff, torch.where(use_s, em_s, torch.where(use_r2, em_2, em_3)), torch.zeros_like(m_p))
    ee = torch.where(use_s, ee_s, torch.where(use_r2, ee_2, ee_3))
    return dm, de, em, ee, osc_pr


def _safe_l2_norm_f64(v: Tensor) -> Tensor:
    vm = v.abs().amax()
    is_fin = torch.isfinite(v).all()
    has_v = is_fin & (vm > 0.0)
    safe_vm = torch.where(has_v, vm, torch.ones_like(vm))
    norm_v = torch.where(has_v, vm * torch.sqrt((v / safe_vm).square().sum().clamp_min(0.0)), torch.zeros_like(vm))
    return torch.where(is_fin, norm_v, torch.full_like(vm, float("nan")))


@torch.no_grad()
def compute_convex_dual_upper_bound_v80(
    z_teacher: Tensor,
    z_base: Tensor,
    design_a: Tensor,
    radius: float,
    *,
    z_dual: Tensor | None = None,
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Shift-invariant, mantissa-exponent upper certificate ``sup_{||theta||<=R} G(A theta)`` (R4-02/R10-02!)."""
    if z_teacher.ndim != 2 or z_base.shape != z_teacher.shape:
        raise ValueError("z_teacher and z_base must be 2D [M, V]")
    m_rows, v_sz = int(z_teacher.shape[0]), int(z_teacher.shape[1])
    if v_sz <= 0:
        raise ValueError("Vocabulary dimension V must be positive")
    if design_a.ndim != 3 or tuple(design_a.shape[:2]) != (m_rows, v_sz) or int(design_a.shape[2]) <= 0:
        raise ValueError(f"design_a must have shape [M={m_rows}, V={v_sz}, p>0], got {tuple(design_a.shape)}")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not math.isfinite(float(radius))
        or float(radius) < 0.0
    ):
        raise ValueError(f"radius must be a finite nonnegative real, got {radius!r}")
    if z_dual is not None and z_dual.shape != z_teacher.shape:
        raise ValueError(f"z_dual shape {tuple(z_dual.shape)} != z_teacher shape {tuple(z_teacher.shape)}")

    dev = z_teacher.device
    w, w_ok = _normalize_weights_f64(weights, m_rows, dev)
    zt, zt_s, et, log_p, p = _shift_log_prob_f64(z_teacher, dev)
    zb, zb_s, eb, log_q, q = _shift_log_prob_f64(z_base, dev)
    zr, zr_s, er, log_r, r = _shift_log_prob_f64(z_base if z_dual is None else z_dual, dev)
    a64 = design_a.detach().to(device=dev, dtype=torch.float64)
    inputs_fin = w_ok & _all_finite(zt, zb, zr, zt_s, zb_s, zr_s, a64)
    kl_rq_rows, dz_qr, _, err_qr = _twosum_pair_kl_f64(r, log_r, log_q, zr_s, er, zb_s, eb)
    osc_rq = (dz_qr.amax(dim=-1) - dz_qr.amin(dim=-1)).clamp_min(0.0)
    err_c_qr = (
        8.0 * _EPS_F64 * _sum_3tier_f64(torch.where(r > 0.0, r * dz_qr.abs(), torch.zeros_like(dz_qr)), keepdim=True)
    )
    tot_qr = err_qr + err_c_qr
    r_minus_q, _, _, _ = _centered_prob_diff_f64(zr_s, er, zb_s, eb, log_r, log_q, r, q)
    err_kl_rq_rows = _sum_3tier_f64(
        torch.where((r > 0.0) | (q > 0.0), r_minus_q.abs() * tot_qr + r * tot_qr.square(), torch.zeros_like(tot_qr))
    ) + torch.where(
        (osc_rq > 0.0) & (kl_rq_rows < _SUB_FLOOR_F64),
        torch.full_like(kl_rq_rows, _SUB_FLOOR_F64),
        torch.zeros_like(kl_rq_rows),
    )
    kl_r_q = (w * kl_rq_rows).sum()
    err_kl_rq = (w * err_kl_rq_rows).sum()

    # Exact identity sum_v (p_v - r_v) a_v == sum_{v != v*} (p_v - r_v)(a_v - a_{v*}) (shift-invariant, 0 argmax loss!)
    p_dim = int(a64.shape[2])
    v_star = torch.argmax(torch.maximum(log_p, log_r), dim=-1, keepdim=True)
    a_star = a64.gather(1, v_star.unsqueeze(-1).expand(m_rows, 1, p_dim))
    a_big = (a64.abs() > 1e300) | (a_star.abs() > 1e300)
    a_diff_s = torch.where(a_big, 0.5 * a64 - 0.5 * a_star, a64 - a_star)
    a_exp_s = torch.where(a_big, torch.ones_like(a_diff_s), torch.zeros_like(a_diff_s))
    centered_fin = torch.isfinite(a_diff_s).all()

    dm_2d, de_2d, em_2d, ee_2d, osc_pr = _prob_diff_mant_exp_f64(zt_s, et, zr_s, er, log_p, log_r, p, r)
    r_f, w_mv = float(radius), w.view(m_rows, 1, 1)
    dm, de, em, ee = dm_2d.unsqueeze(-1), de_2d.unsqueeze(-1), em_2d.unsqueeze(-1), ee_2d.unsqueeze(-1)
    r_t, one_t = torch.full((), r_f, device=dev, dtype=torch.float64), torch.ones((), device=dev, dtype=torch.float64)
    grad_vec, _ = _reduce_me_vec_f64(w_mv, dm, de, a_diff_s, a_exp_s, one_t)
    sup_vec, red_err_vec = _reduce_me_vec_f64(
        w_mv, dm, de, a_diff_s, a_exp_s, r_t, abs_scale=8.0 * _EPS_F64 * float(m_rows * v_sz)
    )
    em_err_vec, _ = _reduce_me_vec_f64(w_mv, em, ee, a_diff_s.abs(), a_exp_s, r_t)
    err_vec = em_err_vec + red_err_vec
    grad_norm = _safe_l2_norm_f64(grad_vec)
    raw_support = _safe_l2_norm_f64(sup_vec) + _safe_l2_norm_f64(err_vec)
    any_pos_sup = ((w_mv > 0.0) & (osc_pr.unsqueeze(-1) > 0.0) & (a_diff_s != 0.0)).any() & (r_f > 0.0)
    sub_scale = 64.0 * float(m_rows * v_sz * p_dim) * _SUBNORM_F64
    sub_pad = torch.where(any_pos_sup, torch.full_like(raw_support, sub_scale), torch.zeros_like(raw_support))
    kl_pad = torch.where(
        ((w > 0.0) & ((kl_rq_rows > 0.0) | (err_kl_rq_rows > 0.0))).any(),
        torch.full_like(kl_r_q, 64.0 * float(m_rows) * _SUBNORM_F64),
        torch.zeros_like(kl_r_q),
    )
    pad = max(1024.0, 4.0 * float(v_sz)) * _EPS_F64
    support_val = raw_support * (1.0 + pad) + sub_pad
    upper_bound = (kl_r_q + err_kl_rq) * (1.0 + pad) + kl_pad + support_val
    derived_fin = _all_finite(dz_qr, osc_pr, dm_2d, em_2d, grad_vec, sup_vec, err_vec)
    valid = inputs_fin & centered_fin & derived_fin & _all_finite(kl_r_q, grad_norm, support_val, upper_bound)
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "upper_bound_gain": torch.where(valid, upper_bound, nan_s),
        "dual_kl_r_q": torch.where(valid, kl_r_q, nan_s),
        "support_slack": torch.where(valid, support_val, nan_s),
        "dual_grad_norm": torch.where(valid, grad_norm, nan_s),
        "weights_valid": valid,
    }


@torch.no_grad()
def compute_signed_a7_interaction_v80(
    z_teacher: Tensor,
    z_attn_a7: Tensor,
    z_joint: Tensor,
    *,
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Shift-invariant 106-bit TwoDiff signed A7 identity ``L(C) = L(A) + <D(A||C)> + <(A - P)^T (log C - log A)>``."""
    if z_teacher.ndim != 2 or z_attn_a7.shape != z_teacher.shape or z_joint.shape != z_teacher.shape:
        raise ValueError("z_teacher, z_attn_a7, and z_joint must share 2D [M, V] shape")
    if int(z_teacher.shape[1]) <= 0:
        raise ValueError("Vocabulary dimension V must be positive")
    dev = z_teacher.device
    w, w_ok = _normalize_weights_f64(weights, int(z_teacher.shape[0]), dev)
    zt, zt_s, et, log_p, p = _shift_log_prob_f64(z_teacher, dev)
    za, za_s, ea, log_a, a = _shift_log_prob_f64(z_attn_a7, dev)
    zc, zc_s, ec, log_c, _ = _shift_log_prob_f64(z_joint, dev)
    la_rows, _, _, _ = _twosum_pair_kl_f64(p, log_p, log_a, zt_s, et, za_s, ea)
    lc_rows, _, _, _ = _twosum_pair_kl_f64(p, log_p, log_c, zt_s, et, zc_s, ec)
    dac_rows, dz_ca, _, err_ca = _twosum_pair_kl_f64(a, log_a, log_c, za_s, ea, zc_s, ec)
    l_a, l_c, d_a_c = (w * la_rows).sum(), (w * lc_rows).sum(), (w * dac_rows).sum()
    # R11-01 / R12-03: Use raw shift-invariant dz_ca (never mean_ca-corrupted tilde_ca!) anchored at v_star!
    m_rows, v_sz = int(z_teacher.shape[0]), int(z_teacher.shape[1])
    dm_pa, de_pa, em_pa, ee_pa, osc_pa = _prob_diff_mant_exp_f64(zt_s, et, za_s, ea, log_p, log_a, p, a)
    _, exact_zero_pa = _same_lse_pairs_f64(zt_s, et, za_s, ea)
    dm_pa = torch.where(exact_zero_pa, torch.zeros_like(dm_pa), dm_pa)
    em_pa_eff = torch.where(exact_zero_pa, torch.zeros_like(em_pa), em_pa)
    act_dm = dm_pa != 0.0
    dz_key = torch.where(act_dm, dz_ca.abs(), torch.full_like(dz_ca, float("inf")))
    dz_star = torch.where(
        act_dm.any(dim=-1, keepdim=True),
        dz_ca.gather(1, dz_key.argmin(dim=-1, keepdim=True)),
        torch.zeros_like(dz_ca[:, :1]),
    )
    dz_big = (dz_ca.abs() > 1e300) | (dz_star.abs() > 1e300)
    tca_s = torch.where(dz_big, 0.5 * dz_ca - 0.5 * dz_star, dz_ca - dz_star)
    tca_e = torch.where(dz_big, torch.ones_like(tca_s), torch.zeros_like(tca_s))
    w_col, one_t = w.unsqueeze(1), torch.ones((), device=dev, dtype=torch.float64)
    c_terms = _mul_me_f64(w_col, -dm_pa, de_pa, tca_s, tca_e, one_t)
    cross_term = _sum_3tier_f64(c_terms).sum()
    err_tca = err_ca + 8.0 * _EPS_F64 * (dz_ca.abs() + dz_star.abs())
    err_c_terms = (
        _mul_me_f64(w_col, em_pa_eff, ee_pa, tca_s.abs(), tca_e, one_t)
        + _mul_me_f64(w_col, dm_pa.abs(), de_pa, err_tca, torch.zeros_like(tca_e), one_t)
        + 8.0 * _EPS_F64 * float(m_rows * v_sz) * c_terms.abs()
    )
    err_cross = _sum_3tier_f64(err_c_terms).sum()
    any_c_nz = ((w_col > 0.0) & (osc_pa > 0.0) & ((dm_pa != 0.0) | (em_pa_eff > 0.0)) & (tca_s != 0.0)).any()
    cross_uf = ((w_col > 0.0) & (dm_pa != 0.0) & (tca_s != 0.0) & (c_terms.abs() < 1e-300)).any()
    tca_cancel = (
        (w_col > 0.0) & (dm_pa != 0.0) & (err_tca > 1e-4 * (tca_s * torch.exp2(tca_e)).abs()) & (dz_ca != dz_star)
    ).any()
    sym_zero_ok = (
        (cross_term == 0.0)
        & (~tca_cancel)
        & (err_cross <= 1e-10 * d_a_c.abs())
        & (err_cross <= 1e-12 * (1.0 + l_a.abs()))
    )
    cross_ok = (~cross_uf) & (~tca_cancel) & ((~any_c_nz) | (err_cross <= 1e-4 * cross_term.abs()) | sym_zero_ok)
    raw_residual = (l_c - (l_a + d_a_c + cross_term)).abs()
    valid = (
        w_ok & cross_ok & _all_finite(zt, za, zc, zt_s, za_s, zc_s, dz_ca, l_a, l_c, d_a_c, cross_term, raw_residual)
    )
    return {
        "kl_attn_a7": l_a,
        "kl_joint": l_c,
        "kl_a7_to_joint": d_a_c,
        "signed_cross_term": cross_term,
        "raw_identity_residual": raw_residual,
        "weights_valid": valid,
    }
