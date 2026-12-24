# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #67 (3-Band Phase-Invariant RoPE Envelope U67) & #68 (Bennett 2nd-Order, Tail Cert, KKT) pure-tensor math."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import compute_optimal_head_budgets_v80

__all__ = [
    "M68TailCertV80",
    "RoPEPlaneSpecV80",
    "build_m67_level_bands_v80",
    "build_rope_plane_spec_v80",
    "compute_m68_kkt_head_budgets_v80",
    "compute_m68_tail_cert_v80",
    "eval_m67_u67_enclosures_v80",
    "eval_m68_bennett_closed_moments_v80",
    "extract_plane_pairs_v80",
    "phi68_bennett_v80",
    "rotate_plane_pairs_v80",
]


@dataclass(frozen=True)
class RoPEPlaneSpecV80:
    """Dynamic arbitrary-spectrum rotary plane layout (half-split, interleaved, partial-RoPE, NoPE, odd ``D``)."""

    head_dim: int
    n_planes: int
    odd_tail: bool
    omega: Tensor
    idx_re: Tensor
    idx_im: Tensor


@dataclass(frozen=True)
class M68TailCertV80:
    """Lean #68 certified closed-mass tail stopping & TV ceiling ``tau(ratio) = ratio / (1 + ratio)``."""

    certified_stop: Tensor
    log_ratio: Tensor
    ratio: Tensor
    tv_bound: Tensor


def _safe_pair_norm_v80(x_re: Tensor, x_im: Tensor) -> Tensor:
    """Overflow/underflow-safe Euclidean 2D plane norm ``sqrt(x_re^2 + x_im^2)`` (0 ``torch.linalg``, FakeCUDA-pure)."""
    mx = torch.maximum(x_re.abs(), x_im.abs())
    pos = mx > 0.0
    mx_s = torch.where(pos, mx, torch.ones_like(mx))
    xr = torch.where(pos, x_re / mx_s, torch.zeros_like(x_re))
    xi = torch.where(pos, x_im / mx_s, torch.zeros_like(x_im))
    return torch.where(pos, mx_s * torch.sqrt((xr * xr + xi * xi).clamp_min(0.0)), torch.zeros_like(mx))


@torch.no_grad()
def build_rope_plane_spec_v80(
    head_dim: int,
    *,
    device: torch.device,
    rope_theta: float = 1_000_000.0,
    rope_inv_freq: Tensor | tuple[float, ...] | list[float] | None = None,
    partial_rotary_factor: float = 1.0,
    rope_interleaved: bool = False,
) -> RoPEPlaneSpecV80:
    """Build dynamic arbitrary-spectrum RoPE plane descriptor (ZERO hardcoded model constants, 0 ``lift_fresh``)."""
    d_h = int(head_dim)
    if d_h < 1:
        raise ValueError(f"head_dim must be >= 1, got {head_dim}")
    n_planes = (d_h + 1) >> 1
    odd_tail = (d_h & 1) == 1
    omega = torch.zeros((n_planes,), device=device, dtype=torch.float64)

    if rope_inv_freq is not None:
        if isinstance(rope_inv_freq, Tensor):
            inv_f = rope_inv_freq.detach().to(device=device, dtype=torch.float64).reshape(-1)
        elif len(rope_inv_freq) > 0:
            inv_f = torch.cat([torch.full((1,), float(v), device=device, dtype=torch.float64) for v in rope_inv_freq])
        else:
            inv_f = torch.zeros((0,), device=device, dtype=torch.float64)
        n_rot = min(d_h >> 1, int(inv_f.numel()))
        if n_rot > 0:
            omega[:n_rot] = inv_f[:n_rot].abs()
    else:
        prf = max(0.0, min(1.0, float(partial_rotary_factor)))
        rot_d = max(0, min(d_h, int(round(d_h * prf)) & ~1))
        n_rot = rot_d >> 1
        if n_rot > 0 and math.isfinite(float(rope_theta)) and float(rope_theta) > 1.0:
            idx = torch.arange(n_rot, device=device, dtype=torch.float64)
            omega[:n_rot] = torch.exp((-2.0 * idx / float(rot_d)) * math.log(float(rope_theta)))

    if rope_interleaved:
        ar = torch.arange(n_planes, device=device, dtype=torch.int64)
        idx_re, idx_im = 2 * ar, 2 * ar + 1
    else:
        ar_r = torch.arange(n_rot, device=device, dtype=torch.int64)
        ar_t = torch.arange(n_planes - n_rot, device=device, dtype=torch.int64)
        idx_re = torch.cat((ar_r, (2 * n_rot) + (2 * ar_t)), dim=0)
        idx_im = torch.cat((n_rot + ar_r, (2 * n_rot) + (2 * ar_t) + 1), dim=0)

    return RoPEPlaneSpecV80(
        head_dim=d_h,
        n_planes=n_planes,
        odd_tail=odd_tail,
        omega=omega.contiguous(),
        idx_re=idx_re.contiguous(),
        idx_im=idx_im.contiguous(),
    )


def extract_plane_pairs_v80(x: Tensor, spec: RoPEPlaneSpecV80) -> tuple[Tensor, Tensor]:
    """Extract rotary coordinate pairs ``(x_re, x_im)`` with shape ``[..., n_planes]``."""
    x_p = F.pad(x, (0, 1)) if spec.odd_tail else x
    return x_p.index_select(-1, spec.idx_re), x_p.index_select(-1, spec.idx_im)


def rotate_plane_pairs_v80(
    x_re: Tensor,
    x_im: Tensor,
    cos_t: Tensor,
    sin_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact Lean #67 2D plane rotation ``rot67(theta, (x, y)) = (x cos - y sin, x sin + y cos)``."""
    return x_re * cos_t - x_im * sin_t, x_re * sin_t + x_im * cos_t


@torch.no_grad()
def build_m67_level_bands_v80(
    spec: RoPEPlaneSpecV80,
    page_size: int,
    num_levels: int,
    *,
    slow_cut_rad: float = 0.5 * math.pi,
    fast_cut_rad: float = math.pi,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact Lean #67 3-band masks ``(slow, mid, fast, chord_phi)`` of shape ``[L, P]`` using exact ``halfSpan``."""
    p_sz, n_lv = int(page_size), int(num_levels)
    if p_sz < 1 or n_lv < 1:
        raise ValueError(f"page_size and num_levels must be >= 1, got {(page_size, num_levels)}")
    sc, fc = float(slow_cut_rad), float(fast_cut_rad)
    if not (math.isfinite(sc) and math.isfinite(fc) and 0.0 < sc <= fc <= math.pi):
        raise ValueError(f"Lean #67 Cuts67 require 0 < slow_cut_rad <= fast_cut_rad <= pi, got {(sc, fc)}")
    dev = spec.omega.device
    spans = float(p_sz) * torch.exp2(torch.arange(n_lv, device=dev, dtype=torch.float64))
    delta = 0.5 * (spans - 1.0)
    phi = delta.unsqueeze(1) * spec.omega.unsqueeze(0)
    slow_mask = phi < sc
    mid_mask = (~slow_mask) & (phi < fc)
    fast_mask = phi >= fc
    chord_phi = 2.0 * torch.sin(0.5 * phi.clamp(0.0, math.pi))
    return (
        slow_mask.contiguous(),
        mid_mask.contiguous(),
        fast_mask.contiguous(),
        chord_phi.contiguous(),
    )


@torch.no_grad()
def eval_m67_u67_enclosures_v80(
    q_re: Tensor,
    q_im: Tensor,
    c_re: Tensor,
    c_im: Tensor,
    pair_r: Tensor,
    pair_rho: Tensor,
    slow_mask: Tensor,
    mid_mask: Tensor,
    chord_phi: Tensor,
    *,
    gamma_d: float,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Higham-sound Lean #67 two-sided ``(-U67(-q), U67(q))`` enclosures in anchor frame (4-dtype FakeCUDA pure)."""
    qr, qi = q_re.to(torch.float64), q_im.to(torch.float64)
    cr, ci = c_re.to(torch.float64), c_im.to(torch.float64)
    pr, prho = pair_r.to(torch.float64), pair_rho.to(torch.float64)
    ch = chord_phi.to(torch.float64)

    bad_in = (
        (~torch.isfinite(qr))
        | (~torch.isfinite(qi))
        | (~torch.isfinite(cr))
        | (~torch.isfinite(ci))
        | (~torch.isfinite(pr))
        | (~torch.isfinite(prho))
    ).any(dim=-1)

    qr_s, qi_s = torch.where(torch.isfinite(qr), qr, 0.0), torch.where(torch.isfinite(qi), qi, 0.0)
    cr_s, ci_s = torch.where(torch.isfinite(cr), cr, 0.0), torch.where(torch.isfinite(ci), ci, 0.0)
    pr_s = torch.where(torch.isfinite(pr), pr.clamp_min(0.0), 0.0)
    prho_s = torch.where(torch.isfinite(prho), prho.clamp_min(0.0), 0.0)

    q_n2 = _safe_pair_norm_v80(qr_s, qi_s)
    c_n2 = _safe_pair_norm_v80(cr_s, ci_s)
    dot_p = qr_s * cr_s + qi_s * ci_s
    margin = prho_s + ch * torch.minimum(pr_s, c_n2)
    l_hi = dot_p + margin * q_n2
    l_lo = dot_p - margin * q_n2
    d_hi = pr_s * q_n2
    d_lo = -d_hi

    u_p = torch.where(slow_mask, l_hi, torch.where(mid_mask, torch.minimum(l_hi, d_hi), d_hi))
    lo_p = torch.where(slow_mask, l_lo, torch.where(mid_mask, torch.maximum(l_lo, d_lo), d_lo))

    u_sum = u_p.sum(dim=-1)
    lo_sum = lo_p.sum(dim=-1)
    mag_sum = d_hi.sum(dim=-1)
    tiny_f = float(torch.finfo(out_dtype).tiny)
    err_67 = (2.0 * float(gamma_d)) * mag_sum + torch.where(mag_sum > 0.0, tiny_f, 0.0)

    nan_t = torch.full_like(u_sum, float("nan"))
    lo_out = torch.where(bad_in, nan_t, lo_sum - err_67).to(out_dtype)
    hi_out = torch.where(bad_in, nan_t, u_sum + err_67).to(out_dtype)
    return lo_out, hi_out


@torch.no_grad()
def phi68_bennett_v80(t: Tensor) -> Tensor:
    """Exact Lean #68 Bennett kernel ``phi68(t) = (exp(t) - 1 - t) / t^2`` with ``phi68(0) = 0.5`` (FP64-accurate)."""
    t64 = t.to(torch.float64)
    small = t64.abs() < 1.0e-2
    ts = torch.where(small, t64, torch.zeros_like(t64))
    phi_sm = 0.5 + ts * (
        (1.0 / 6.0)
        + ts * ((1.0 / 24.0) + ts * ((1.0 / 120.0) + ts * ((1.0 / 720.0) + ts * ((1.0 / 5040.0) + ts / 40320.0))))
    )
    t_nz = torch.where(small, torch.ones_like(t64), t64)
    t_cl = t_nz.clamp_max(700.0)
    phi_lg = (torch.expm1(t_cl) - t_nz) / (t_nz * t_nz)
    return torch.where(small, phi_sm, phi_lg)


@torch.no_grad()
def eval_m68_bennett_closed_moments_v80(
    bar_x: Tensor,
    a_low: Tensor,
    b_high: Tensor,
    var_s: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Lean #68 clipped 2nd-order Bennett log-moment sandwich ``(logL2nd68, logU2nd68, m_eff68)``."""
    bx = bar_x.to(torch.float64)
    a_s = a_low.to(torch.float64).clamp_min(0.0)
    b_s = b_high.to(torch.float64).clamp_min(0.0)
    var_c = torch.minimum(var_s.to(torch.float64).clamp_min(0.0), a_s * b_s)

    phi_lo = phi68_bennett_v80(-a_s)
    log_lo2nd = bx + torch.log1p((phi_lo * var_c).clamp_min(0.0))

    big_b = b_s > 500.0
    b_sm = torch.where(big_b, torch.zeros_like(b_s), b_s)
    lf_sm = torch.log1p((phi68_bennett_v80(b_sm) * var_c).clamp_min(0.0))

    b_lg = torch.where(big_b, b_s, torch.ones_like(b_s))
    has_v = var_c > 0.0
    v_pos = torch.where(has_v, var_c, torch.ones_like(var_c))
    lt_lg = b_lg - 2.0 * torch.log(b_lg) + torch.log(v_pos)
    lf_lg = torch.where(
        has_v,
        torch.where(lt_lg > 40.0, lt_lg, torch.log1p(torch.exp(lt_lg.clamp(-700.0, 40.0)))),
        torch.zeros_like(b_s),
    )
    log_fac_hi = torch.where(big_b, lf_lg, lf_sm)
    log_hi2nd = bx + torch.minimum(log_fac_hi, b_s)
    m_eff68 = 0.5 * (log_lo2nd + log_hi2nd)
    return log_lo2nd, log_hi2nd, m_eff68


@torch.no_grad()
def compute_m68_tail_cert_v80(
    lse_closed_upper: Tensor,
    lse_open_lower: Tensor,
    *,
    eps: float,
) -> M68TailCertV80:
    """Exact Lean #68 certified closed-mass tail guard ``Z_closed_upper / Z_open_lower <= eps`` & TV ceiling."""
    eps_f = float(eps)
    if not (math.isfinite(eps_f) and eps_f > 0.0):
        raise ValueError(f"eps must be finite > 0, got {eps}")
    cu = lse_closed_upper.to(torch.float64)
    ol = lse_open_lower.to(torch.float64)
    no_closed = torch.isneginf(cu)
    fin_ok = torch.isfinite(cu) & torch.isfinite(ol)
    diff = torch.where(fin_ok, cu - ol, torch.zeros_like(cu))
    log_ratio = torch.where(
        no_closed,
        torch.full_like(cu, -float("inf")),
        torch.where(fin_ok, diff, torch.full_like(cu, float("inf"))),
    )
    ratio = torch.where(
        no_closed,
        torch.zeros_like(cu),
        torch.where(fin_ok, torch.exp(diff.clamp_max(700.0)), torch.full_like(cu, float("inf"))),
    )
    tv_bound = torch.where(
        no_closed,
        torch.zeros_like(cu),
        torch.where(fin_ok, torch.sigmoid(diff), torch.ones_like(cu)),
    )
    certified_stop = no_closed | (fin_ok & (diff <= math.log(eps_f)))
    return M68TailCertV80(
        certified_stop=certified_stop,
        log_ratio=log_ratio,
        ratio=ratio,
        tv_bound=tv_bound,
    )


@torch.no_grad()
def compute_m68_kkt_head_budgets_v80(
    sensitivities: Tensor,
    total_budget: int,
    *,
    exponent_p: float = 1.0,
    min_open: int = 4,
    max_open: int = 128,
    validate_values: bool = True,
) -> Tensor:
    """Lean #68 discrete integer KKT per-head ``b_open[L, H]`` allocator with exact iso-slot conservation."""
    if isinstance(min_open, bool) or not isinstance(min_open, int) or min_open < 1:
        raise ValueError(f"min_open must be an int >= 1 for Lean #68 KKT allocation, got {min_open!r}")
    return compute_optimal_head_budgets_v80(
        sensitivities,
        total_budget,
        exponent_p=exponent_p,
        min_open=min_open,
        max_open=max_open,
        validate_values=validate_values,
    )
