# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""2-pass (3-pass streamed) shift-invariant FP64 vocab-tiled KLD and exact OOC29 sandwich."""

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
    pass1_tile_fn: Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]
    | None = None,
    pass2_tile_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]] | None = None,
) -> dict[str, Tensor]:
    """2-pass (3-pass streamed) shift-invariant FP64 vocab-tiled KLD and exact OOC29 sandwich.

    Strictly enforces ``1 <= chunk_v < vocab_size`` (zero ``[M, V]`` allocations) and zero host
    syncs inside the computation. Supports optional single-launch Triton megakernel hooks for
    Pass 1 and Pass 2 tile reductions on CUDA.
    """
    m_tok = _validate_int(num_tokens, "num_tokens", min_val=1)
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=v_tot - 1)

    zeros_m = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    max_z = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    max_s = max_z.clone()
    max_st = max_z.clone()
    sum_ez = zeros_m.clone()
    sum_es = zeros_m.clone()
    sum_est = zeros_m.clone()
    sum_ez_du = zeros_m.clone()
    du_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    du_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    sum_es_u = zeros_m.clone()
    sum_ez_u = zeros_m.clone()
    sum_ez_dust = zeros_m.clone()
    u_min = du_min.clone()
    u_max = du_max.clone()

    has_stream = False
    all_finite = torch.ones((), dtype=torch.bool, device=device)

    # Pass 1 (fused online-max): exact maxima, normalizers, first moments & oscillation bounds
    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        tile_fin = torch.isfinite(zt).all() & torch.isfinite(zs).all()
        all_finite = all_finite & tile_fin

        if pass1_tile_fn is not None and zst_r is None:
            mz_b, ms_b, sez_b, ses_b, sez_du_b, dmin_b, dmax_b = pass1_tile_fn(zt, zs)
            all_finite = (
                all_finite
                & torch.isfinite(mz_b).all()
                & torch.isfinite(ms_b).all()
                & torch.isfinite(sez_b).all()
                & torch.isfinite(ses_b).all()
                & torch.isfinite(sez_du_b).all()
                & torch.isfinite(dmin_b).all()
                & torch.isfinite(dmax_b).all()
            )
        else:
            mz_b = zt.amax(dim=-1)
            ms_b = zs.amax(dim=-1)
            ez_b = torch.exp(zt - mz_b.unsqueeze(-1))
            es_b = torch.exp(zs - ms_b.unsqueeze(-1))
            sez_b = ez_b.sum(dim=-1)
            ses_b = es_b.sum(dim=-1)
            du_b = paired_du_f64(zt, zs, mz_b, ms_b)
            all_finite = all_finite & torch.isfinite(du_b).all()
            sez_du_b = (ez_b * du_b).sum(dim=-1)
            dmin_b = du_b.amin(dim=-1)
            dmax_b = du_b.amax(dim=-1)

        prev_max_z, prev_max_s = max_z, max_s
        prev_sum_es = sum_es
        if v0 == 0:
            max_z, max_s = mz_b, ms_b
            sum_ez, sum_es = sez_b, ses_b
            sum_ez_du = sez_du_b
            du_min, du_max = dmin_b, dmax_b
        else:
            mz_new = torch.maximum(prev_max_z, mz_b)
            ms_new = torch.maximum(prev_max_s, ms_b)
            sc_z_old = torch.exp(prev_max_z - mz_new)
            sc_z_new = torch.exp(mz_b - mz_new)
            sc_s_old = torch.exp(prev_max_s - ms_new)
            sc_s_new = torch.exp(ms_b - ms_new)
            sh_du_old = paired_du_f64(prev_max_z.unsqueeze(-1), prev_max_s.unsqueeze(-1), mz_new, ms_new).squeeze(-1)
            sh_du_new = paired_du_f64(mz_b.unsqueeze(-1), ms_b.unsqueeze(-1), mz_new, ms_new).squeeze(-1)
            sez_old_s = sum_ez * sc_z_old
            sez_new_s = sez_b * sc_z_new
            sum_ez_du = torch.where(
                sc_z_old > 0.0, sum_ez_du * sc_z_old + sez_old_s * sh_du_old, zeros_m
            ) + torch.where(sc_z_new > 0.0, sez_du_b * sc_z_new + sez_new_s * sh_du_new, zeros_m)
            sum_ez = sez_old_s + sez_new_s
            sum_es = prev_sum_es * sc_s_old + ses_b * sc_s_new
            du_min = torch.minimum(du_min + sh_du_old, dmin_b + sh_du_new)
            du_max = torch.maximum(du_max + sh_du_old, dmax_b + sh_du_new)
            max_z, max_s = mz_new, ms_new
            all_finite = (
                all_finite
                & torch.isfinite(sh_du_old).all()
                & torch.isfinite(sh_du_new).all()
                & torch.isfinite(sum_ez).all()
                & torch.isfinite(sum_es).all()
                & torch.isfinite(sum_ez_du).all()
                & torch.isfinite(du_min).all()
                & torch.isfinite(du_max).all()
            )

        if zst_r is not None:
            has_stream = True
            zst = zst_r.to(torch.float64)
            all_finite = all_finite & torch.isfinite(zst).all()
            mst_b = zst.amax(dim=-1)
            est_b = torch.exp(zst - mst_b.unsqueeze(-1))
            sest_b = est_b.sum(dim=-1)
            u_b = paired_du_f64(zs, zst, ms_b, mst_b)
            dust_b = paired_du_f64(zt, zst, mz_b, mst_b)
            all_finite = all_finite & torch.isfinite(u_b).all() & torch.isfinite(dust_b).all()
            ses_u_b = (es_b * u_b).sum(dim=-1)
            sez_u_b = (ez_b * u_b).sum(dim=-1)
            sez_dust_b = (ez_b * dust_b).sum(dim=-1)
            umin_b = u_b.amin(dim=-1)
            umax_b = u_b.amax(dim=-1)
            if v0 == 0:
                max_st = mst_b
                sum_est = sest_b
                sum_es_u = ses_u_b
                sum_ez_u = sez_u_b
                sum_ez_dust = sez_dust_b
                u_min, u_max = umin_b, umax_b
            else:
                mst_new = torch.maximum(max_st, mst_b)
                sc_st_old = torch.exp(max_st - mst_new)
                sc_st_new = torch.exp(mst_b - mst_new)
                sh_u_o = paired_du_f64(prev_max_s.unsqueeze(-1), max_st.unsqueeze(-1), ms_new, mst_new).squeeze(-1)
                sh_u_n = paired_du_f64(ms_b.unsqueeze(-1), mst_b.unsqueeze(-1), ms_new, mst_new).squeeze(-1)
                sh_dust_o = paired_du_f64(prev_max_z.unsqueeze(-1), max_st.unsqueeze(-1), mz_new, mst_new).squeeze(-1)
                sh_dust_n = paired_du_f64(mz_b.unsqueeze(-1), mst_b.unsqueeze(-1), mz_new, mst_new).squeeze(-1)
                ses_old_s = prev_sum_es * sc_s_old
                ses_new_s = ses_b * sc_s_new
                sum_es_u = torch.where(sc_s_old > 0.0, sum_es_u * sc_s_old + ses_old_s * sh_u_o, zeros_m) + torch.where(
                    sc_s_new > 0.0, ses_u_b * sc_s_new + ses_new_s * sh_u_n, zeros_m
                )
                sum_ez_u = torch.where(sc_z_old > 0.0, sum_ez_u * sc_z_old + sez_old_s * sh_u_o, zeros_m) + torch.where(
                    sc_z_new > 0.0, sez_u_b * sc_z_new + sez_new_s * sh_u_n, zeros_m
                )
                sum_ez_dust = torch.where(
                    sc_z_old > 0.0, sum_ez_dust * sc_z_old + sez_old_s * sh_dust_o, zeros_m
                ) + torch.where(sc_z_new > 0.0, sez_dust_b * sc_z_new + sez_new_s * sh_dust_n, zeros_m)
                sum_est = sum_est * sc_st_old + sest_b * sc_st_new
                u_min = torch.minimum(u_min + sh_u_o, umin_b + sh_u_n)
                u_max = torch.maximum(u_max + sh_u_o, umax_b + sh_u_n)
                max_st = mst_new
                all_finite = (
                    all_finite
                    & torch.isfinite(sh_u_o).all()
                    & torch.isfinite(sh_u_n).all()
                    & torch.isfinite(sh_dust_o).all()
                    & torch.isfinite(sh_dust_n).all()
                    & torch.isfinite(sum_est).all()
                    & torch.isfinite(sum_es_u).all()
                    & torch.isfinite(sum_ez_u).all()
                    & torch.isfinite(sum_ez_dust).all()
                    & torch.isfinite(u_min).all()
                    & torch.isfinite(u_max).all()
                )

    mean_du_pz = sum_ez_du / sum_ez.clamp_min(1e-300)
    osc_du = (du_max - du_min).clamp_min(0.0)
    mean_u_ps = sum_es_u / sum_es.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    mean_du_st_pz = sum_ez_dust / sum_ez.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    osc_u = (u_max - u_min).clamp_min(0.0) if has_stream else torch.zeros_like(osc_du)

    # Pass 2: centered variance + non-negative Bregman residuals
    var_du_pz = zeros_m.clone()
    expm1_du_acc = zeros_m.clone()
    var_u_ps = zeros_m.clone()
    expm1_u_ps_acc = zeros_m.clone()
    expm1_du_st_acc = zeros_m.clone()
    ts_tail_uf = torch.zeros((m_tok,), dtype=torch.bool, device=device)
    st_tail_uf = torch.zeros((m_tok,), dtype=torch.bool, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        if pass2_tile_fn is not None and not has_stream:
            v_b, e_b = pass2_tile_fn(zt, zs, max_z, max_s, sum_ez, mean_du_pz)
            all_finite = all_finite & torch.isfinite(v_b).all() & torch.isfinite(e_b).all()
            var_du_pz = var_du_pz + v_b
            expm1_du_acc = expm1_du_acc + e_b
        else:
            zt_s = zt - max_z.unsqueeze(-1)
            inv_sez_col = 1.0 / sum_ez.unsqueeze(-1).clamp_min(1e-300)
            pz = torch.exp(zt_s) * inv_sez_col
            du = paired_du_f64(zt, zs, max_z, max_s)
            dc = du - mean_du_pz.unsqueeze(-1)
            var_du_pz = var_du_pz + torch.where(pz > 0.0, pz * (dc * dc), torch.zeros_like(pz)).sum(dim=-1)
            tail_uf = (zt_s < -700.0) & ((zt_s + dc) > -745.0)
            ts_tail_uf = ts_tail_uf | tail_uf.any(dim=-1)
            em1_term = torch.where(
                tail_uf,
                torch.exp((zt_s + dc).clamp(max=500.0)) * inv_sez_col,
                torch.where(pz > 0.0, pz * expm1_minus_x_f64(dc), torch.zeros_like(pz)),
            )
            expm1_du_acc = expm1_du_acc + em1_term.sum(dim=-1)

        if has_stream and zst_r is not None:
            zst = zst_r.to(torch.float64)
            zs_s = zs - max_s.unsqueeze(-1)
            inv_ses_col = 1.0 / sum_es.unsqueeze(-1).clamp_min(1e-300)
            ps = torch.exp(zs_s) * inv_ses_col
            u = paired_du_f64(zs, zst, max_s, max_st)
            uc = u - mean_u_ps.unsqueeze(-1)
            var_u_ps = var_u_ps + torch.where(ps > 0.0, ps * (uc * uc), torch.zeros_like(ps)).sum(dim=-1)
            tail_uf_u = (zs_s < -700.0) & ((zs_s + uc) > -745.0)
            st_tail_uf = st_tail_uf | tail_uf_u.any(dim=-1)
            em1_u_term = torch.where(
                tail_uf_u,
                torch.exp((zs_s + uc).clamp(max=500.0)) * inv_ses_col,
                torch.where(ps > 0.0, ps * expm1_minus_x_f64(uc), torch.zeros_like(ps)),
            )
            expm1_u_ps_acc = expm1_u_ps_acc + em1_u_term.sum(dim=-1)

            dust = paired_du_f64(zt, zst, max_z, max_st)
            dc_st = dust - mean_du_st_pz.unsqueeze(-1)
            tail_uf_st = (zt_s < -700.0) & ((zt_s + dc_st) > -745.0)
            st_tail_uf = st_tail_uf | tail_uf_st.any(dim=-1)
            em1_st_term = torch.where(
                tail_uf_st,
                torch.exp((zt_s + dc_st).clamp(max=500.0)) * inv_sez_col,
                torch.where(pz > 0.0, pz * expm1_minus_x_f64(dc_st), torch.zeros_like(pz)),
            )
            expm1_du_st_acc = expm1_du_st_acc + em1_st_term.sum(dim=-1)

    # Pass 3 (streamed only): zero-cancellation signed tilt + explicit FP64 rounding envelope
    tilt_small_acc = zeros_m.clone()
    tilt_direct_acc = zeros_m.clone()
    err_lin_small = zeros_m.clone()
    err_lin_large = zeros_m.clone()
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
            tilt_small_acc = tilt_small_acc + torch.where(pz > 0.0, dp_exact * uc, torch.zeros_like(pz)).sum(dim=-1)
            err_lin_small = err_lin_small + torch.where(pz > 0.0, dp_exact.abs() * uc.abs(), torch.zeros_like(pz)).sum(
                dim=-1
            )

            dp_dir = pz - ps
            tilt_direct_acc = tilt_direct_acc + torch.where(
                (pz > 0.0) | (ps > 0.0), dp_dir * uc, torch.zeros_like(pz)
            ).sum(dim=-1)
            err_lin_large = err_lin_large + (torch.maximum(pz, ps) * uc.abs()).sum(dim=-1)

    kl_ts_direct = (torch.log(sum_es) - torch.log(sum_ez) - mean_du_pz).clamp_min(0.0)
    kl_ts_small = torch.log1p(expm1_du_acc.clamp_min(0.0)).clamp_min(0.0)
    ts_use_tail = (ts_tail_uf | (expm1_du_acc > 0.0)) & (kl_ts_direct == 0.0)
    kl_ts_row = torch.where((osc_du <= 1.0) | ts_use_tail, kl_ts_small, kl_ts_direct)

    rad_tol = 64.0 * _EPS64
    phi_lo_du = phi_ooc29_f64(-osc_du)
    phi_hi_du = phi_ooc29_f64(osc_du)
    h_hi_du = h_cap_ooc29_f64(osc_du)
    in_phi_du = (
        (~ts_tail_uf) & (~ts_use_tail) & (osc_du <= 500.0) & torch.isfinite(phi_hi_du) & torch.isfinite(var_du_pz)
    )
    fisher_hi_du = torch.where(in_phi_du, phi_hi_du * var_du_pz, h_hi_du)
    ts_lb_row = (phi_lo_du * var_du_pz * (1.0 - rad_tol)).clamp_min(0.0)
    ts_ub_row = torch.minimum(fisher_hi_du, h_hi_du) * (1.0 + rad_tol)
    ts_sandwich_ok = all_finite & (ts_lb_row <= kl_ts_row).all() & (kl_ts_row <= ts_ub_row).all()

    if has_stream:
        kl_tst_direct = (torch.log(sum_est) - torch.log(sum_ez) - mean_du_st_pz).clamp_min(0.0)
        kl_tst_small = torch.log1p(expm1_du_st_acc.clamp_min(0.0)).clamp_min(0.0)
        st_use_tail_tst = (st_tail_uf | (expm1_du_st_acc > 0.0)) & (kl_tst_direct == 0.0)
        kl_tst_row = torch.where(((osc_du + osc_u) <= 1.0) | st_use_tail_tst, kl_tst_small, kl_tst_direct)

        use_small_tilt = osc_du <= 1.0
        tilt_row = torch.where(use_small_tilt, tilt_small_acc, tilt_direct_acc)
        err_lin_row = torch.where(use_small_tilt, rad_tol * err_lin_small, 32.0 * _EPS64 * err_lin_large)
        cgf_u_direct = (torch.log(sum_est) - torch.log(sum_es) - mean_u_ps).clamp_min(0.0)
        cgf_u_small = torch.log1p(expm1_u_ps_acc.clamp_min(0.0)).clamp_min(0.0)
        st_use_tail_u = (st_tail_uf | (expm1_u_ps_acc > 0.0)) & (cgf_u_direct == 0.0)
        cgf_u_row = torch.where((osc_u <= 1.0) | st_use_tail_u, cgf_u_small, cgf_u_direct)
        delta_kl_row = cgf_u_row - tilt_row

        phi_lo_u = phi_ooc29_f64(-osc_u)
        phi_hi_u = phi_ooc29_f64(osc_u)
        h_hi_u = h_cap_ooc29_f64(osc_u)
        in_phi_u = (
            (~st_tail_uf) & (~st_use_tail_u) & (osc_u <= 500.0) & torch.isfinite(phi_hi_u) & torch.isfinite(var_u_ps)
        )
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
