# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""4-pass shift-invariant FP64 vocab-tiled KLD and exact signed OOC29 perturbation sandwich."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from chord_v80.numerics.knuth_bregman import expm1_minus_x_f64, paired_du_f64

_EPS64 = float(torch.finfo(torch.float64).eps)


def _validate_int(value: int, name: str, *, min_val: int, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_val or (max_val is not None and value > max_val):
        bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"{name} must satisfy {bound}, got {value}")
    return value


def phi_ooc29_f64(r: Tensor) -> Tensor:
    """Exact overflow/cancellation-free ``phi(r) = (e^r - 1 - r) / r^2`` in FP64."""
    abs_r = r.abs()
    small = abs_r <= 1e-3
    taylor = 0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))
    r_clamped = torch.where(small, torch.ones_like(r), r.clamp(min=-500.0, max=500.0))
    exact = (torch.expm1(r_clamped) - r_clamped) / (r_clamped * r_clamped)
    neg_large = r < -500.0
    neg_val = (-r - 1.0) / (r * r).clamp_min(1.0)
    out = torch.where(small, taylor, exact)
    out = torch.where(neg_large, neg_val, out)
    return torch.where(r > 500.0, torch.full_like(out, float("inf")), out)


def h_cap_ooc29_f64(r: Tensor) -> Tensor:
    """Exact UR09 / OOC29 sharp oscillation CGF upper bound ``h(R) <= R^2 / 8`` in FP64."""
    r_pos = r.clamp_min(0.0)
    small = r_pos <= 0.1
    r2 = r_pos * r_pos
    r4 = r2 * r2
    r6 = r4 * r2
    mac = r2 * (1.0 / 8.0) - r4 * (1.0 / 576.0) + r6 * (1.0 / 25920.0)

    mid_r = torch.where(small | (r_pos > 500.0), torch.ones_like(r_pos), r_pos)
    er = torch.expm1(mid_r)
    p = (1.0 / mid_r) - (1.0 / er)
    mid_val = torch.log1p(p * er) - p * mid_r

    large = r_pos > 500.0
    large_r = torch.where(large, r_pos, torch.full_like(r_pos, 501.0))
    large_val = large_r - 1.0 - torch.log(large_r) + 1e-12

    out = torch.where(small, mac, mid_val)
    out = torch.where(large, large_val, out)
    return out.clamp_min(0.0)


@torch.no_grad()
def exact_vocab_tiled_kl_and_ooc29_cert_v80(
    logit_tile_fn: Callable[[int, int], tuple[Tensor, Tensor, Tensor | None]],
    *,
    num_tokens: int,
    vocab_size: int,
    chunk_v: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """4-pass shift-invariant FP64 vocab-tiled KLD and exact signed OOC29 perturbation sandwich.

    Strictly enforces ``1 <= chunk_v < vocab_size`` (zero ``[M, V]`` allocations) and zero host
    syncs inside the computation.
    """
    m_tok = _validate_int(num_tokens, "num_tokens", min_val=1)
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=v_tot - 1)

    inf_t = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    max_z = inf_t.clone()
    max_s = inf_t.clone()
    max_st = inf_t.clone()
    has_stream = False
    all_finite = torch.ones((), dtype=torch.bool, device=device)

    # Pass 1: exact per-row maxima & finiteness
    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        all_finite = all_finite & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        max_z = torch.maximum(max_z, zt.amax(dim=-1))
        max_s = torch.maximum(max_s, zs.amax(dim=-1))
        if zst_r is not None:
            has_stream = True
            zst = zst_r.to(torch.float64)
            all_finite = all_finite & torch.isfinite(zst).all()
            max_st = torch.maximum(max_st, zst.amax(dim=-1))

    # Pass 2: shifted normalizers, first moments & paired oscillation bounds
    sum_ez = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_es = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_est = torch.zeros((m_tok,), dtype=torch.float64, device=device)

    sum_ez_du = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    du_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    du_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)

    sum_es_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_ez_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_ez_dust = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    u_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    u_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        ez = torch.exp(zt - max_z.unsqueeze(-1))
        es = torch.exp(zs - max_s.unsqueeze(-1))
        sum_ez = sum_ez + ez.sum(dim=-1)
        sum_es = sum_es + es.sum(dim=-1)

        du = paired_du_f64(zt, zs, max_z, max_s)
        all_finite = all_finite & torch.isfinite(du).all()
        sum_ez_du = sum_ez_du + (ez * du).sum(dim=-1)
        du_min = torch.minimum(du_min, du.amin(dim=-1))
        du_max = torch.maximum(du_max, du.amax(dim=-1))

        if has_stream and zst_r is not None:
            zst = zst_r.to(torch.float64)
            est = torch.exp(zst - max_st.unsqueeze(-1))
            sum_est = sum_est + est.sum(dim=-1)
            u = paired_du_f64(zs, zst, max_s, max_st)
            dust = paired_du_f64(zt, zst, max_z, max_st)
            all_finite = all_finite & torch.isfinite(u).all() & torch.isfinite(dust).all()
            sum_es_u = sum_es_u + (es * u).sum(dim=-1)
            sum_ez_u = sum_ez_u + (ez * u).sum(dim=-1)
            sum_ez_dust = sum_ez_dust + (ez * dust).sum(dim=-1)
            u_min = torch.minimum(u_min, u.amin(dim=-1))
            u_max = torch.maximum(u_max, u.amax(dim=-1))

    mean_du_pz = sum_ez_du / sum_ez.clamp_min(1e-300)
    osc_du = (du_max - du_min).clamp_min(0.0)
    mean_u_ps = sum_es_u / sum_es.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    mean_du_st_pz = sum_ez_dust / sum_ez.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    osc_u = (u_max - u_min).clamp_min(0.0) if has_stream else torch.zeros_like(osc_du)

    # Pass 3: centered variance + non-negative Bregman residuals
    var_du_pz = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_du_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    var_u_ps = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_u_ps_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_du_st_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        pz = torch.exp(zt - max_z.unsqueeze(-1)) / sum_ez.unsqueeze(-1).clamp_min(1e-300)
        du = paired_du_f64(zt, zs, max_z, max_s)
        dc = du - mean_du_pz.unsqueeze(-1)
        var_du_pz = var_du_pz + torch.where(pz > 0.0, pz * (dc * dc), torch.zeros_like(pz)).sum(dim=-1)
        expm1_du_acc = expm1_du_acc + torch.where(
            pz > 0.0, pz * expm1_minus_x_f64(dc), torch.zeros_like(pz)
        ).sum(dim=-1)

        if has_stream and zst_r is not None:
            zst = zst_r.to(torch.float64)
            ps = torch.exp(zs - max_s.unsqueeze(-1)) / sum_es.unsqueeze(-1).clamp_min(1e-300)
            u = paired_du_f64(zs, zst, max_s, max_st)
            uc = u - mean_u_ps.unsqueeze(-1)
            var_u_ps = var_u_ps + torch.where(ps > 0.0, ps * (uc * uc), torch.zeros_like(ps)).sum(dim=-1)
            expm1_u_ps_acc = expm1_u_ps_acc + torch.where(
                ps > 0.0, ps * expm1_minus_x_f64(uc), torch.zeros_like(ps)
            ).sum(dim=-1)

            dust = paired_du_f64(zt, zst, max_z, max_st)
            dc_st = dust - mean_du_st_pz.unsqueeze(-1)
            expm1_du_st_acc = expm1_du_st_acc + torch.where(
                pz > 0.0, pz * expm1_minus_x_f64(dc_st), torch.zeros_like(pz)
            ).sum(dim=-1)

    # Pass 4 (streamed): zero-cancellation signed tilt + explicit FP64 rounding envelope
    tilt_small_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    tilt_direct_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    err_lin_small = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    err_lin_large = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    if has_stream:
        denom_az = (1.0 + expm1_du_acc).unsqueeze(-1).clamp_min(1.0)
        az_col = expm1_du_acc.unsqueeze(-1)
        for v0 in range(0, v_tot, c_v):
            v1 = min(v_tot, v0 + c_v)
            zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
            if zst_r is None:
                raise ValueError("logit_tile_fn returned None for streamed logits after returning a tensor")
            zt = zt_r.to(torch.float64)
            zs = zs_r.to(torch.float64)
            zst = zst_r.to(torch.float64)
            pz = torch.exp(zt - max_z.unsqueeze(-1)) / sum_ez.unsqueeze(-1).clamp_min(1e-300)
            ps = torch.exp(zs - max_s.unsqueeze(-1)) / sum_es.unsqueeze(-1).clamp_min(1e-300)
            du = paired_du_f64(zt, zs, max_z, max_s)
            dc = du - mean_du_pz.unsqueeze(-1)
            u = paired_du_f64(zs, zst, max_s, max_st)
            uc = u - mean_u_ps.unsqueeze(-1)
            dp_exact = -pz * (torch.expm1(dc.clamp(max=500.0)) - az_col) / denom_az
            tilt_small_acc = tilt_small_acc + torch.where(
                pz > 0.0, dp_exact * uc, torch.zeros_like(pz)
            ).sum(dim=-1)
            err_lin_small = err_lin_small + torch.where(
                pz > 0.0, dp_exact.abs() * uc.abs(), torch.zeros_like(pz)
            ).sum(dim=-1)

            dp_dir = pz - ps
            tilt_direct_acc = tilt_direct_acc + torch.where(
                (pz > 0.0) | (ps > 0.0), dp_dir * uc, torch.zeros_like(pz)
            ).sum(dim=-1)
            err_lin_large = err_lin_large + (torch.maximum(pz, ps) * uc.abs()).sum(dim=-1)

    kl_ts_direct = (torch.log(sum_es) - torch.log(sum_ez) - mean_du_pz).clamp_min(0.0)
    kl_ts_small = torch.log1p(expm1_du_acc.clamp_min(0.0)).clamp_min(0.0)
    kl_ts_row = torch.where(osc_du <= 1.0, kl_ts_small, kl_ts_direct)

    rad_tol = 64.0 * _EPS64
    phi_lo_du = phi_ooc29_f64(-osc_du)
    phi_hi_du = phi_ooc29_f64(osc_du)
    h_hi_du = h_cap_ooc29_f64(osc_du)
    in_phi_du = (osc_du <= 500.0) & torch.isfinite(phi_hi_du) & torch.isfinite(var_du_pz)
    fisher_hi_du = torch.where(in_phi_du, phi_hi_du * var_du_pz, h_hi_du)
    ts_lb_row = (phi_lo_du * var_du_pz * (1.0 - rad_tol)).clamp_min(0.0)
    ts_ub_row = torch.minimum(fisher_hi_du, h_hi_du) * (1.0 + rad_tol)
    ts_sandwich_ok = all_finite & (ts_lb_row <= kl_ts_row).all() & (kl_ts_row <= ts_ub_row).all()

    if has_stream:
        kl_tst_direct = (torch.log(sum_est) - torch.log(sum_ez) - mean_du_st_pz).clamp_min(0.0)
        kl_tst_small = torch.log1p(expm1_du_st_acc.clamp_min(0.0)).clamp_min(0.0)
        kl_tst_row = torch.where((osc_du + osc_u) <= 1.0, kl_tst_small, kl_tst_direct)

        use_small_tilt = osc_du <= 1.0
        tilt_row = torch.where(use_small_tilt, tilt_small_acc, tilt_direct_acc)
        err_lin_row = torch.where(use_small_tilt, rad_tol * err_lin_small, 32.0 * _EPS64 * err_lin_large)
        cgf_u_direct = (torch.log(sum_est) - torch.log(sum_es) - mean_u_ps).clamp_min(0.0)
        cgf_u_small = torch.log1p(expm1_u_ps_acc.clamp_min(0.0)).clamp_min(0.0)
        cgf_u_row = torch.where(osc_u <= 1.0, cgf_u_small, cgf_u_direct)
        delta_kl_row = cgf_u_row - tilt_row

        phi_lo_u = phi_ooc29_f64(-osc_u)
        phi_hi_u = phi_ooc29_f64(osc_u)
        h_hi_u = h_cap_ooc29_f64(osc_u)
        in_phi_u = (osc_u <= 500.0) & torch.isfinite(phi_hi_u) & torch.isfinite(var_u_ps)
        fisher_hi_u = torch.where(in_phi_u, phi_hi_u * var_u_ps, h_hi_u)

        cgf_lb_row = (phi_lo_u * var_u_ps * (1.0 - rad_tol)).clamp_min(0.0)
        cgf_ub_row = torch.minimum(fisher_hi_u, h_hi_u) * (1.0 + rad_tol)
        tilt_eps = (tilt_row.abs() + cgf_u_row.abs()) * rad_tol + err_lin_row
        ooc29_lb_row = cgf_lb_row - tilt_row - tilt_eps
        ooc29_ub_row = cgf_ub_row - tilt_row + tilt_eps

        kl_diff_direct = kl_tst_row - kl_ts_row
        diff_tol = 1e-12 * (kl_tst_row.abs() + kl_ts_row.abs() + delta_kl_row.abs()) + err_lin_row + 1e-45
        consistent_ok = (kl_diff_direct - delta_kl_row).abs() <= diff_tol
        ooc29_ok = (
            all_finite
            & consistent_ok.all()
            & (ooc29_lb_row <= delta_kl_row).all()
            & (delta_kl_row <= ooc29_ub_row).all()
            & (ooc29_lb_row <= kl_diff_direct + diff_tol).all()
            & (kl_diff_direct <= ooc29_ub_row + diff_tol).all()
        )
    else:
        kl_tst_row = kl_ts_row
        delta_kl_row = torch.zeros_like(kl_ts_row)
        ooc29_lb_row = torch.zeros_like(kl_ts_row)
        ooc29_ub_row = torch.zeros_like(kl_ts_row)
        ooc29_ok = all_finite

    return {
        "kl_ts": kl_ts_row.mean(),
        "kl_ts_lb": ts_lb_row.mean(),
        "kl_ts_ub": ts_ub_row.mean(),
        "kl_t_stream": kl_tst_row.mean(),
        "delta_kl": delta_kl_row.mean(),
        "ooc29_lb": ooc29_lb_row.mean(),
        "ooc29_ub": ooc29_ub_row.mean(),
        "ooc29_sandwich_ok": ooc29_ok,
        "ts_sandwich_ok": ts_sandwich_ok,
        "all_finite": all_finite,
    }
