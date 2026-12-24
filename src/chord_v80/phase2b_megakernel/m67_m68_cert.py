# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #67 (3-Band Phase-Invariant RoPE U67) & #68 (KKT b_open, Tail Stop, Bennett 2nd-Order Moments)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.phase2b_megakernel.key_envelope import eval_lean_m66_u_bound_v80

__all__ = [
    "M68_COV_RANK_V80", "allocate_kkt_head_b_open_v80", "build_rope_band_table_v80",
    "classify_rope_three_bands_v80", "compute_leaf_m67_m68_stats_v80", "compute_rope_frequencies_v80",
    "eval_bennett_closed_cell_m68_v80", "eval_u67_anchor_envelope_v80", "merge_m67_m68_stats_v80",
    "phi68_bennett_v80", "score_tree_nodes_m67_v80", "select_m67_m68_frontier_ref_v80",
]

M68_COV_RANK_V80: int = 4
_M68_SYM_DIM_V80: int = (M68_COV_RANK_V80 * (M68_COV_RANK_V80 + 1)) // 2
_M68_TRI_I: tuple[int, ...] = (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)
_M68_TRI_J: tuple[int, ...] = (0, 1, 2, 3, 1, 2, 3, 2, 3, 3)


def _cast_outward_m67_v80(x: Tensor, target_dtype: torch.dtype, *, up: bool) -> Tensor:
    if target_dtype == x.dtype or target_dtype in (torch.float32, torch.float64):
        return x.to(dtype=target_dtype)
    q = x.to(dtype=target_dtype)
    qf = q.to(dtype=x.dtype)
    eps = torch.finfo(target_dtype).eps
    nudge = torch.where(qf == 0.0, torch.full_like(qf, 1.0e-30), qf.abs() * float(eps))
    return torch.where(qf < x, qf + nudge, qf).to(dtype=target_dtype) if up else (
        torch.where(qf > x, qf - nudge, qf).to(dtype=target_dtype)
    )


def compute_rope_frequencies_v80(
    head_dim: int,
    *,
    rope_theta: float = 1_000_000.0,
    partial_rotary_factor: float = 1.0,
    rope_scaling_factor: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Exact Lean `#67` `geomFreq(rope_theta, m, rot_planes) / rope_scaling_factor` (strict Rule 7)."""
    if head_dim < 2 or (head_dim % 2) != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")
    if not math.isfinite(rope_theta) or rope_theta <= 1.0:
        raise ValueError(f"rope_theta must be finite and > 1, got {rope_theta}")
    if not math.isfinite(partial_rotary_factor) or not (0.0 <= partial_rotary_factor <= 1.0):
        raise ValueError(f"partial_rotary_factor must be in [0, 1], got {partial_rotary_factor}")
    if not math.isfinite(rope_scaling_factor) or rope_scaling_factor <= 0.0:
        raise ValueError(f"rope_scaling_factor must be finite and > 0, got {rope_scaling_factor}")
    m = head_dim // 2
    rot_planes = max(0, min(m, int(round(m * float(partial_rotary_factor)))))
    omega = torch.zeros((m,), device=torch.device(device), dtype=dtype)
    if rot_planes > 0:
        j = torch.arange(rot_planes, device=omega.device, dtype=dtype)
        omega[:rot_planes] = (float(rope_theta) ** (-j / float(rot_planes))) / float(rope_scaling_factor)
    return omega


def classify_rope_three_bands_v80(
    omega: Tensor,
    half_span: float,
    *,
    slow_cut: float = math.pi / 3.0,
    fast_cut: float = math.pi,
) -> Tensor:
    """Exact Lean `#67` `bandPartition67`: `0 = slow (|w|*d < a)`, `1 = mid (a <= |w|*d < b)`, `2 = fast`."""
    if slow_cut <= 0.0 or slow_cut > fast_cut or fast_cut > math.pi + 1.0e-12:
        raise ValueError(f"Invalid Cuts67 cutoffs: slow_cut={slow_cut}, fast_cut={fast_cut}")
    delta = max(0.0, float(half_span))
    phi = omega.abs() * delta
    bands = torch.full(omega.shape, 2, device=omega.device, dtype=torch.int8)
    bands = torch.where(phi < float(fast_cut), torch.ones_like(bands), bands)
    bands = torch.where(phi < float(slow_cut), torch.zeros_like(bands), bands)
    return bands


def build_rope_band_table_v80(
    head_dim: int,
    page_size: int,
    num_levels: int,
    *,
    rope_theta: float = 1_000_000.0,
    partial_rotary_factor: float = 1.0,
    rope_scaling_factor: float = 1.0,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Precompute `[num_levels, m]` int8 `#67` band table (`0=slow,1=mid,2=fast`) & `[num_levels]` slow flags."""
    omega = compute_rope_frequencies_v80(
        head_dim, rope_theta=rope_theta, partial_rotary_factor=partial_rotary_factor,
        rope_scaling_factor=rope_scaling_factor, device=device, dtype=torch.float64,
    )
    m = head_dim // 2
    dev = torch.device(device)
    band_tbl = torch.empty((num_levels, m), device=dev, dtype=torch.int8)
    has_slow = torch.zeros((num_levels,), device=dev, dtype=torch.int8)
    for lv in range(num_levels):
        span_tok = int(page_size) << lv
        half_span = 0.5 * float(max(0, span_tok - 1))
        b_lv = classify_rope_three_bands_v80(omega, half_span)
        band_tbl[lv] = b_lv
        has_slow[lv] = (b_lv == 0).any().to(torch.int8)
    return band_tbl, has_slow


@torch.no_grad()
def eval_u67_anchor_envelope_v80(
    q_anchor: Tensor,
    c_anchor: Tensor,
    pair_r: Tensor,
    pair_rho: Tensor,
    omega: Tensor,
    half_span: float,
    *,
    slow_cut: float = math.pi / 3.0,
    fast_cut: float = math.pi,
) -> Tensor:
    """Exact Lean `#67` `U67` 3-band anchor-frame envelope (`localBound` on S, `min(local, disk)` on M, `disk` on F)."""
    m = int(omega.numel())
    work_dt = torch.float64 if q_anchor.dtype == torch.float64 else torch.float32
    qa, ca = q_anchor.to(work_dt), c_anchor.to(work_dt)
    qx, qy = qa[..., :m], qa[..., m : 2 * m]
    cx, cy = ca[..., :m], ca[..., m : 2 * m]
    qn = torch.sqrt((qx * qx + qy * qy).clamp_min(0.0))
    cn = torch.sqrt((cx * cx + cy * cy).clamp_min(0.0))
    dot_qc = qx * cx + qy * cy
    r_p = pair_r.to(device=qa.device, dtype=work_dt)
    rho_p = pair_rho.to(device=qa.device, dtype=work_dt)
    om = omega.to(device=qa.device, dtype=work_dt)
    phi = (om.abs() * max(0.0, float(half_span))).clamp_max(math.pi)
    chord_phi = 2.0 * torch.sin(0.5 * phi)
    loc = dot_qc + (rho_p + chord_phi * torch.minimum(r_p, cn)) * qn
    disk = r_p * qn
    bands = classify_rope_three_bands_v80(om, half_span, slow_cut=slow_cut, fast_cut=fast_cut)
    plane_u = torch.where(bands == 0, loc, torch.where(bands == 1, torch.minimum(loc, disk), disk))
    return plane_u.sum(dim=-1)


@torch.no_grad()
def compute_leaf_m67_m68_stats_v80(
    k_leaf: Tensor,
    k_mean: Tensor,
    w_k_basis: Tensor,
    *,
    box_dtype: torch.dtype,
    acc_dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute `#67` (`pair_r`, `pair_rho`) & `#68` (`cov_proj [10]`, `var_perp`) for leaf pages `[B,H,P,S,D]`."""
    kf = k_leaf.to(acc_dtype)
    km = k_mean.to(acc_dtype)
    kc = kf - km.unsqueeze(3)
    d = int(kf.size(-1))
    m = d // 2
    pr_raw = torch.sqrt((kf[..., :m] ** 2 + kf[..., m : 2 * m] ** 2).clamp_min(0.0)).amax(dim=3)
    rho_raw = torch.sqrt((kc[..., :m] ** 2 + kc[..., m : 2 * m] ** 2).clamp_min(0.0)).amax(dim=3)
    pair_r = _cast_outward_m67_v80(pr_raw, box_dtype, up=True)
    pair_rho = _cast_outward_m67_v80(rho_raw, box_dtype, up=True)

    # #68 Minkowski-certified variance decomposition in W_k[:, :r_c] (r_c <= 4 -> 10 symmetric FP32 floats/node!)
    r_c = min(M68_COV_RANK_V80, int(w_k_basis.size(-1)))
    w4 = w_k_basis[:, :, :r_c].to(device=kf.device, dtype=acc_dtype).view(1, int(kf.size(1)), 1, 1, d, r_c)
    zc = torch.matmul(kc.unsqueeze(-2), w4).squeeze(-2)  # [B, H, P, S, r_c]
    cov_mat = torch.matmul(zc.transpose(-1, -2), zc) / float(max(1, int(kf.size(3))))
    if r_c < M68_COV_RANK_V80:
        cov_full = torch.zeros((*cov_mat.shape[:-2], M68_COV_RANK_V80, M68_COV_RANK_V80),
                               device=kf.device, dtype=acc_dtype)
        cov_full[..., :r_c, :r_c] = cov_mat
    else:
        cov_full = cov_mat
    cov_proj = torch.stack([cov_full[..., i, j] for i, j in zip(_M68_TRI_I, _M68_TRI_J, strict=True)], dim=-1)
    kc_par = torch.matmul(zc.unsqueeze(-2), w4.transpose(-1, -2)).squeeze(-2)
    kc_perp = kc - kc_par
    var_perp = (kc_perp * kc_perp).sum(dim=-1).mean(dim=3).clamp_min(0.0)
    return pair_r, pair_rho, cov_proj, var_perp


@torch.no_grad()
def merge_m67_m68_stats_v80(
    pair_r_l: Tensor, pair_r_r: Tensor,
    pair_rho_l: Tensor, pair_rho_r: Tensor,
    cov_l: Tensor, cov_r: Tensor,
    vp_l: Tensor, vp_r: Tensor,
    dl: Tensor, dr: Tensor,
    nl: Tensor, nr: Tensor,
    w_k_basis: Tensor,
    *,
    box_dtype: torch.dtype,
    acc_dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact associative `#67` pair merge (`merge67`) + `#68` Chan covariance merge (`varMerge68`)."""
    d = int(dl.size(-1))
    m = d // 2
    dl_f, dr_f = dl.to(acc_dtype), dr.to(acc_dtype)
    ndl_p = torch.sqrt((dl_f[..., :m] ** 2 + dl_f[..., m : 2 * m] ** 2).clamp_min(0.0))
    ndr_p = torch.sqrt((dr_f[..., :m] ** 2 + dr_f[..., m : 2 * m] ** 2).clamp_min(0.0))
    pr_p = torch.maximum(pair_r_l, pair_r_r)
    rho_p = _cast_outward_m67_v80(
        torch.maximum(pair_rho_l.to(acc_dtype) + ndl_p, pair_rho_r.to(acc_dtype) + ndr_p),
        box_dtype, up=True,
    )

    np_ = (nl + nr).to(acc_dtype).clamp_min(1.0)
    wl, wr = (nl.to(acc_dtype) / np_), (nr.to(acc_dtype) / np_)
    r_c = min(M68_COV_RANK_V80, int(w_k_basis.size(-1)))
    w4 = w_k_basis[:, :, :r_c].to(device=dl.device, dtype=acc_dtype).view(1, int(dl.size(1)), 1, d, r_c)
    dz_l = torch.matmul(dl_f.unsqueeze(-2), w4).squeeze(-2)
    dz_r = torch.matmul(dr_f.unsqueeze(-2), w4).squeeze(-2)
    if r_c < M68_COV_RANK_V80:
        pad_z = torch.zeros((*dz_l.shape[:-1], M68_COV_RANK_V80 - r_c), device=dl.device, dtype=acc_dtype)
        dz_l = torch.cat((dz_l, pad_z), dim=-1)
        dz_r = torch.cat((dz_r, pad_z), dim=-1)
    # Exact Chan merge: Cov_P = w_L (Cov_L + dz_L dz_L^T) + w_R (Cov_R + dz_R dz_R^T)
    outer_l = torch.stack([dz_l[..., i] * dz_l[..., j] for i, j in zip(_M68_TRI_I, _M68_TRI_J, strict=True)], dim=-1)
    outer_r = torch.stack([dz_r[..., i] * dz_r[..., j] for i, j in zip(_M68_TRI_I, _M68_TRI_J, strict=True)], dim=-1)
    cov_p = wl.unsqueeze(-1) * (cov_l.to(acc_dtype) + outer_l) + wr.unsqueeze(-1) * (cov_r.to(acc_dtype) + outer_r)

    # Exact Chan merge for residual variance E[||e_t - e_P||^2]
    dl_par = torch.matmul(dz_l[..., :r_c].unsqueeze(-2), w4.transpose(-1, -2)).squeeze(-2)
    dr_par = torch.matmul(dz_r[..., :r_c].unsqueeze(-2), w4.transpose(-1, -2)).squeeze(-2)
    de_l = dl_f - dl_par
    de_r = dr_f - dr_par
    vp_p = (
        wl * (vp_l.to(acc_dtype) + (de_l * de_l).sum(dim=-1))
        + wr * (vp_r.to(acc_dtype) + (de_r * de_r).sum(dim=-1))
    ).clamp_min(0.0)
    return pr_p, rho_p, cov_p, vp_p


def phi68_bennett_v80(t: Tensor) -> Tensor:
    """Exact Lean `#68` Bennett kernel `phi(t) = (exp(t) - 1 - t) / t^2` (outward-safe `+inf` past exp overflow)."""
    hi_lim = 700.0 if t.dtype == torch.float64 else 80.0
    ovf = t > hi_lim
    tc = t.clamp_max(hi_lim)
    small = tc.abs() < 1.0e-3
    t_safe = torch.where(small, torch.ones_like(tc), tc)
    exact = (torch.expm1(t_safe) - t_safe) / (t_safe * t_safe)
    taylor = 0.5 + tc * ((1.0 / 6.0) + tc * (1.0 / 24.0))
    val = torch.where(small, taylor, exact).clamp_min(1.0e-30)
    return torch.where(ovf, torch.full_like(val, float("inf")), val)


@torch.no_grad()
def eval_bennett_closed_cell_m68_v80(
    q_exp: Tensor,
    w_k_head: Tensor,
    cov_proj: Tensor,
    var_perp: Tensor,
    bar_x: Tensor,
    lo_x: Tensor,
    u_cap: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Lean `#68` §3 clipped 2nd-order Bennett log-mass sandwich `(log_lo, log_hi, m_ben68 <= u_cap)`."""
    work_dt = torch.float64 if q_exp.dtype == torch.float64 else torch.float32
    qf = q_exp.to(work_dt)
    r_c = min(M68_COV_RANK_V80, int(w_k_head.size(-1)))
    w4 = w_k_head[:, :r_c].to(device=qf.device, dtype=work_dt)
    qz = torch.matmul(qf, w4)  # [N, r_c]
    q_par = torch.matmul(qz, w4.transpose(-1, -2))
    q_perp = qf - q_par
    q_perp_n = torch.sqrt((q_perp * q_perp).sum(dim=-1).clamp_min(0.0))
    if r_c < M68_COV_RANK_V80:
        qz = torch.cat((qz, torch.zeros((int(qf.size(0)), M68_COV_RANK_V80 - r_c),
                                        device=qf.device, dtype=work_dt)), dim=-1)
    cp = cov_proj.to(device=qf.device, dtype=work_dt)
    # Exact quadratic form qz^T Cov_z qz from packed 10-entry upper triangle
    var_x = torch.zeros((int(qf.size(0)),), device=qf.device, dtype=work_dt)
    for k_idx, (i, j) in enumerate(zip(_M68_TRI_I, _M68_TRI_J, strict=True)):
        w_ij = 1.0 if i == j else 2.0
        var_x = var_x + w_ij * qz[:, i] * qz[:, j] * cp[:, k_idx]
    sig_x = torch.sqrt(var_x.clamp_min(0.0))
    sig_y_hi = q_perp_n * torch.sqrt(var_perp.to(device=qf.device, dtype=work_dt).clamp_min(0.0))

    bx = bar_x.to(work_dt)
    a = (bx - lo_x.to(work_dt)).clamp_min(0.0)
    b = (u_cap.to(work_dt) - bx).clamp_min(0.0)
    var_lo = (sig_x - sig_y_hi).clamp_min(0.0).square().clamp_max(a * b)
    var_hi = (sig_x + sig_y_hi).square().clamp_max(a * b)

    log_lo = bx + torch.log1p((phi68_bennett_v80(-a) * var_lo).clamp_min(0.0))
    # Outward-safe log-domain upper bound when b > 40 (avoids exp overflow & preserves monotonicity!)
    b_small = b.clamp_max(40.0)
    bh_sm = torch.log1p((phi68_bennett_v80(b_small) * var_hi).clamp_min(0.0))
    l_hi = b + torch.log(var_hi.clamp_min(1.0e-300)) - 2.0 * torch.log(b.clamp_min(1.0))
    bh_lg = torch.where(var_hi > 0.0, l_hi.clamp_min(0.0) + torch.log1p(torch.exp(-l_hi.abs())), torch.zeros_like(b))
    log_ben_hi = bx + torch.where(b <= 40.0, bh_sm, bh_lg)
    log_hi = torch.minimum(log_ben_hi, bx + b)
    log_lo = torch.minimum(log_lo, log_hi)
    # Lean #63/#66/#69 wide_cell_constant_slack_cap=0: midpoint ONLY on tight cells (w <= 1.0);
    # wide cells use certified Bennett lower bound log_lo (0.0000 penalty vs bar_x, zero exp(+11..100) blowup!).
    m_ben = torch.where((a + b) <= 1.0, 0.5 * (log_lo + log_hi), log_lo)
    return log_lo.to(bar_x.dtype), log_hi.to(bar_x.dtype), m_ben.to(bar_x.dtype)


def allocate_kkt_head_b_open_v80(
    sensitivities: Sequence[float] | Tensor,
    *,
    target_mean_b_open: int = 32,
    b_min: int = 4,
    b_max: int = 96,
    exponent_p: float = 1.0,
) -> list[int]:
    """Exact Lean `#68` §1 discrete box-constrained KKT integer optimizer (`integerKKT`, `powerDiscrete`)."""
    raw = (
        [float(x) for x in sensitivities.detach().to("cpu").reshape(-1).tolist()]
        if isinstance(sensitivities, Tensor)
        else [float(x) for x in sensitivities]
    )
    n = len(raw)
    if n == 0:
        raise ValueError("sensitivities must be non-empty")
    if b_min < 1 or b_max < b_min or exponent_p <= 0.0:
        raise ValueError(f"Invalid KKT bounds/exponent: b_min={b_min}, b_max={b_max}, p={exponent_p}")
    weights = [max(0.0, w) if math.isfinite(w) else 0.0 for w in raw]
    total_budget = max(n * int(b_min), min(n * int(b_max), n * int(target_mean_b_open)))
    alloc = [int(b_min)] * n
    rem = total_budget - n * int(b_min)
    if rem == 0:
        return alloc
    if sum(weights) <= 1.0e-30:
        weights = [1.0] * n
    p = float(exponent_p)

    def _marg(i: int) -> float:
        bi = alloc[i]
        if bi >= b_max:
            return -1.0
        return weights[i] * ((float(bi) ** (-p)) - (float(bi + 1) ** (-p)))

    gains = [_marg(i) for i in range(n)]
    for _ in range(rem):
        best_i = max(range(n), key=lambda idx: (gains[idx], weights[idx], -alloc[idx]))
        alloc[best_i] += 1
        gains[best_i] = _marg(best_i)
    return alloc


@torch.no_grad()
def score_tree_nodes_m67_v80(
    state: Any,
    bi: int,
    hkvi: int,
    nids: Tensor,
    lvs: Tensor,
    qv: Tensor,
    q_norm: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact `#67` 3-band `U67` node scorer (`min(box, local_ball, disk)` per band) + slow-band `U_slow` + `bar_x`."""
    safe = nids.clamp(0, state.n_nodes - 1)
    d = int(qv.size(-1))
    m = d // 2
    kmn = state.k_min[bi, hkvi].index_select(0, safe).to(torch.float32)
    kmx = state.k_max[bi, hkvi].index_select(0, safe).to(torch.float32)
    km = state.k_mean[bi, hkvi].index_select(0, safe).to(torch.float32)
    pr = state.pair_r[bi, hkvi].index_select(0, safe).to(torch.float32)
    prho = state.pair_rho[bi, hkvi].index_select(0, safe).to(torch.float32)
    rad = state.radius[bi, hkvi].index_select(0, safe).to(torch.float32)
    qf = qv.to(torch.float32)
    qx, qy = qf[:m].unsqueeze(0), qf[m : 2 * m].unsqueeze(0)
    qn_p = torch.sqrt((qx * qx + qy * qy).clamp_min(0.0))

    # Plane-wise exact AABB with Higham FP32 dot margin
    bx_x = torch.where(qx >= 0.0, qx * kmx[:, :m], qx * kmn[:, :m])
    bx_y = torch.where(qy >= 0.0, qy * kmx[:, m : 2 * m], qy * kmn[:, m : 2 * m])
    abs_p = qx.abs() * torch.maximum(kmn[:, :m].abs(), kmx[:, :m].abs()) + (
        qy.abs() * torch.maximum(kmn[:, m : 2 * m].abs(), kmx[:, m : 2 * m].abs())
    )
    box_p = (bx_x + bx_y) + (float(d + 2) * 1.1920929e-7) * abs_p
    dot_c = qx * km[:, :m] + qy * km[:, m : 2 * m]
    loc_p = dot_c + prho * qn_p
    disk_p = pr * qn_p

    lv_c = lvs.clamp(0, state.num_levels - 1)
    bands = state.rope_band_table.index_select(0, lv_c)  # [K, m] int8: 0=slow, 1=mid, 2=fast
    u_p = torch.where(
        bands == 0,
        torch.minimum(box_p, loc_p),
        torch.where(bands == 1, torch.minimum(torch.minimum(box_p, loc_p), disk_p), torch.minimum(box_p, disk_p)),
    )
    u_3band = u_p.sum(dim=-1)
    bar_x = dot_c.sum(dim=-1)
    u_ball = bar_x + q_norm.to(torch.float32) * rad
    u_67 = torch.minimum(u_3band, u_ball)
    has_slow = state.rope_band_has_slow.index_select(0, lv_c) > 0
    u_slow = torch.where(has_slow, torch.where(bands == 0, u_p, torch.zeros_like(u_p)).sum(dim=-1), u_67)
    return u_67, u_slow, bar_x


@torch.no_grad()
def select_m67_m68_frontier_ref_v80(
    state: Any,
    bi: int,
    hkvi: int,
    n_rem_pg: int,
    qv: Tensor,
    q_norm: Tensor,
    b_op_t: Tensor,
    *,
    beam_width: int = 4,
    max_splits: int = 112,
    tail_eps: float = 0.05,
    base_m: Tensor | None = None,
    base_z: Tensor | None = None,
    hybrid_routing: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Static-shape `#67/#68` traversal: `U67` 3-band Additive Beam + `#68` Certified Tail-Mass Stop/Rescue."""
    dev = qv.device
    max_op, max_fr, max_cl = 256, 544, 1024
    i64, b_dt, f32 = torch.int64, torch.bool, torch.float32
    ninf = torch.full((), float("-inf"), device=dev, dtype=f32)
    z0, z_i64 = torch.zeros((), device=dev, dtype=f32), torch.zeros((), device=dev, dtype=i64)
    idx_op = torch.arange(max_op, device=dev, dtype=i64)
    idx_fr, idx_cl = torch.arange(max_fr, device=dev, dtype=i64), torch.arange(max_cl, device=dev, dtype=i64)
    cl_nids, cl_val = torch.zeros((max_cl,), device=dev, dtype=i64), torch.zeros((max_cl,), device=dev, dtype=b_dt)
    op_pgs, op_val = torch.zeros((max_op,), device=dev, dtype=i64), torch.zeros((max_op,), device=dev, dtype=b_dt)
    op_cnt, cl_cnt = torch.zeros((), device=dev, dtype=i64), torch.zeros((), device=dev, dtype=i64)

    # Track certified lower bound on opened mass (sink+local exact base + Jensen M0 of opened leaves!)
    m_open_lo = ninf.clone() if base_m is None else base_m.to(device=dev, dtype=torch.float32).reshape(())
    z_open_lo = z0.clone() if base_z is None else base_z.to(device=dev, dtype=torch.float32).reshape(())

    cur_nids = torch.zeros((max_fr,), device=dev, dtype=torch.int64)
    cur_val = torch.zeros((max_fr,), device=dev, dtype=torch.bool)
    rem_mask = torch.zeros((max_fr,), device=dev, dtype=torch.bool)
    b_t = b_op_t.to(device=dev, dtype=torch.int64).clamp(0, max_op)
    k_beam = max(1, min(64, int(beam_width)))

    # Precompute exact dyadic root (at most 1 per level) covering [0, n_rem_pg)
    top_lv = min(state.num_levels - 1, max(0, n_rem_pg.bit_length() - 1)) if n_rem_pg > 0 else 0
    level_roots: dict[int, list[int]] = {}
    pos_pg = 0
    for lv in range(top_lv, -1, -1):
        span_lv = 1 << lv
        while pos_pg + span_lv <= n_rem_pg:
            level_roots.setdefault(lv, []).append(int(state.level_offsets[lv]) + (pos_pg >> lv))
            pos_pg += span_lv

    host_has_slow = getattr(state, "host_band_has_slow", None)

    def _append_roots(c_nids: Tensor, c_val: Tensor, lv_r: int) -> tuple[Tensor, Tensor]:
        roots_lv = level_roots.get(lv_r)
        if not roots_lv:
            return c_nids, c_val
        c_cnt = c_val.to(torch.int64).sum()
        for rnid in roots_lv:
            slot = c_cnt.clamp(0, max_fr - 1)
            ok = c_cnt < max_fr
            m_sl = (idx_fr == slot) & ok
            c_nids = torch.where(m_sl, torch.full_like(c_nids, rnid), c_nids)
            c_val = c_val | m_sl
            c_cnt = c_cnt + ok.to(torch.int64)
        return c_nids, c_val

    z_i, z_b1 = torch.zeros((max_fr,), device=dev, dtype=i64), torch.zeros((max_fr + 1,), device=dev, dtype=b_dt)
    z_i1, z_bo1 = torch.zeros((max_fr + 1,), device=dev, dtype=i64), torch.zeros((max_op + 1,), device=dev, dtype=b_dt)
    z_io1, z_bc1 = torch.zeros((max_op + 1,), device=dev, dtype=i64), torch.zeros((max_cl + 1,), device=dev, dtype=b_dt)
    z_ic1, pg_f = torch.zeros((max_cl + 1,), device=dev, dtype=i64), float(state.page_size)

    def _safe_exp_sub(a: Tensor, b: Tensor) -> Tensor:
        return torch.where(torch.isfinite(a) & torch.isfinite(b), torch.exp((a - b).clamp_max(0.0)), z0)

    def _push_vec(
        c_n: Tensor, c_v: Tensor, c_cnt: Tensor, mask: Tensor, src: Tensor, cap: int, zb: Tensor, zi: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        ord_i = torch.cumsum(mask.to(torch.int64), dim=0) - 1
        ok = mask & ((c_cnt + ord_i) < cap)
        sl = torch.where(ok, c_cnt + ord_i, cap)
        hit = zb.scatter(0, sl, ok)[:cap]
        vals = zi.scatter(0, sl, torch.where(ok, src, z_i64))[:cap]
        return torch.where(hit, vals, c_n), (c_v | hit), (c_cnt + mask.to(torch.int64).sum()).clamp_max(cap)

    def _push_cl(c_n: Tensor, c_v: Tensor, c_cnt: Tensor, mask: Tensor, src: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return _push_vec(c_n, c_v, c_cnt, mask, src, max_cl, z_bc1, z_ic1)

    wk_h = state.w_k_basis[hkvi].to(torch.float32) if hybrid_routing else None
    anc_h = state.k_anchor[hkvi].to(torch.float32) if hybrid_routing else None

    def _tight_u(nids_s: Tensor, u67_s: Tensor) -> Tensor:
        if not hybrid_routing or wk_h is None or anc_h is None:
            return u67_s
        n_s = int(nids_s.size(0))
        ns = nids_s.clamp(0, state.n_nodes - 1)
        return eval_lean_m66_u_bound_v80(
            qv.unsqueeze(0).expand(n_s, -1), wk_h.unsqueeze(0).expand(n_s, -1, -1),
            anc_h.unsqueeze(0).expand(n_s, -1), u67_s,
            state.kp_min[bi, hkvi].index_select(0, ns).to(torch.float32),
            state.kp_max[bi, hkvi].index_select(0, ns).to(torch.float32),
            state.r_par[bi, hkvi].index_select(0, ns).to(torch.float32),
            state.r_perp[bi, hkvi].index_select(0, ns).to(torch.float32),
            state.r_full[bi, hkvi].index_select(0, ns).to(torch.float32),
        )

    def _rank_desc(scores: Tensor) -> Tensor:
        ord_i = torch.argsort(scores, descending=True)
        rk = torch.empty((max_fr,), device=dev, dtype=torch.int64)
        rk.scatter_(0, ord_i, idx_fr)
        return rk

    # Stage 1: Decoupled navigation (bar_x or 50/50 hybrid bar_x+U_tight + additive k_sl=1 U_slow) with leaf-widening!
    for lv in range(top_lv, 0, -1):
        cur_nids, cur_val = _append_roots(cur_nids, cur_val, lv)
        lv_t = torch.full((max_fr,), lv, device=dev, dtype=torch.int64)
        u67_lv, uslow, bar_x = score_tree_nodes_m67_v80(state, bi, hkvi, cur_nids, lv_t, qv, q_norm)
        bx_dir, u_sl = torch.where(cur_val, bar_x, ninf), torch.where(cur_val, uslow, ninf)
        max_k_safe = (max_cl - cl_cnt - cur_val.to(i64).sum() - lv).clamp(0, 270)
        k_raw = (b_t + 1) // 2 if lv == 1 else ((b_t + 3) // 4 if lv == 2 else z_i64)
        k_lv_t = torch.minimum(torch.clamp_min(k_raw, k_beam).clamp(1, 128), max_k_safe)
        k_bx = torch.minimum(k_lv_t, torch.clamp_min(k_lv_t // 2, 1)) if hybrid_routing else k_lv_t
        keep = cur_val & (_rank_desc(bx_dir) < k_bx)
        if hybrid_routing:
            rem_u = cur_val & (~keep)
            ut_dir = torch.where(rem_u, _tight_u(cur_nids, u67_lv), ninf)
            keep = keep | (rem_u & (_rank_desc(ut_dir) < (k_lv_t - k_bx)))
        lv_has_slow = bool(host_has_slow[lv]) if host_has_slow is not None else True
        if lv >= 1 and lv_has_slow:
            rem_s = cur_val & (~keep)
            can_sl = (k_lv_t >= 2) & (k_lv_t < 128) & ((k_lv_t + 1) <= max_k_safe) & rem_s.any()
            top_s = torch.where(rem_s, u_sl, ninf).argmax()
            keep = keep | ((idx_fr == top_s) & can_sl)
        cl_nids, cl_val, cl_cnt = _push_cl(cl_nids, cl_val, cl_cnt, cur_val & (~keep), cur_nids)

        k_ord = torch.cumsum(keep.to(torch.int64), dim=0) - 1
        ch_l = int(state.level_offsets[lv - 1]) + 2 * (cur_nids - int(state.level_offsets[lv])).clamp_min(0)
        ok_l, ok_r = keep & ((2 * k_ord) < max_fr), keep & ((2 * k_ord + 1) < max_fr)
        sl_l, sl_r = torch.where(ok_l, 2 * k_ord, max_fr), torch.where(ok_r, 2 * k_ord + 1, max_fr)
        nxt_n = z_i1.scatter(0, sl_l, torch.where(ok_l, ch_l, z_i64))
        nxt_n = nxt_n.scatter(0, sl_r, torch.where(ok_r, ch_l + 1, z_i64))
        nxt_v = z_b1.scatter(0, sl_l, ok_l)[:max_fr] | z_b1.scatter(0, sl_r, ok_r)[:max_fr]
        cur_nids, cur_val = nxt_n[:max_fr], nxt_v

    # Stage 1 leaf selection: append any lv=0 root, select by bar_x (or 50/50 hybrid bar_x+U_tight)
    cur_nids, cur_val = _append_roots(cur_nids, cur_val, 0)
    u67_lv0, _, bx_lv0 = score_tree_nodes_m67_v80(state, bi, hkvi, cur_nids, z_i, qv, q_norm)
    k_bx0 = (b_t // 2) if hybrid_routing else b_t
    take_op = cur_val & (_rank_desc(torch.where(cur_val, bx_lv0, ninf)) < k_bx0)
    if hybrid_routing:
        rem_0 = cur_val & (~take_op)
        ut_0 = torch.where(rem_0, _tight_u(cur_nids, u67_lv0), ninf)
        take_op = take_op | (rem_0 & (_rank_desc(ut_0) < (b_t - k_bx0)))
    op_pgs, op_val, op_cnt = _push_vec(op_pgs, op_val, op_cnt, take_op, cur_nids, max_op, z_bo1, z_io1)
    m_new_o = torch.maximum(m_open_lo, torch.where(take_op, bx_lv0, ninf).amax())
    z_add = torch.where(take_op, pg_f * _safe_exp_sub(bx_lv0, m_new_o), z0).sum()
    z_open_lo, m_open_lo = z_open_lo * _safe_exp_sub(m_open_lo, m_new_o) + z_add, m_new_o
    cl_nids, cl_val, cl_cnt = _push_cl(cl_nids, cl_val, cl_cnt, cur_val & (~take_op), cur_nids)

    # Stage 2 (#68 §2 Certified Closed-Mass Tail Guard): certify stop via sound U_tight, pick split by bar_x / U_tight
    off_t = state.level_offsets_t
    eps_t = torch.full((), max(0.0, float(tail_eps)), device=dev, dtype=torch.float32)
    for _ in range(min(64, max(0, int(max_splits)))):
        cl_lvs = ((cl_nids.unsqueeze(1) >= off_t.unsqueeze(0)).to(torch.int64).sum(dim=1) - 1).clamp(
            0, state.num_levels - 1
        )
        u_cl, _, bx_cl = score_tree_nodes_m67_v80(state, bi, hkvi, cl_nids, cl_lvs, qv, q_norm)
        u_cl = _tight_u(cl_nids, u_cl)
        cnt_cl = state.counts[bi, hkvi].index_select(0, cl_nids.clamp(0, state.n_nodes - 1)).to(torch.float32)
        m_ref = torch.maximum(m_open_lo, torch.where(cl_val, u_cl, ninf).amax())
        u_cl_hi = torch.where(cl_val, cnt_cl * _safe_exp_sub(u_cl, m_ref), z0).sum()
        l_op_sc = z_open_lo * _safe_exp_sub(m_open_lo, m_ref)
        need_more = (u_cl_hi > eps_t * l_op_sc) & (op_cnt < b_t) & cl_val.any()
        elig = (cl_val & (cl_lvs == 0)) | (cl_val & (cl_lvs > 0) & (cl_cnt < max_cl))
        best_i = torch.where(elig, u_cl if hybrid_routing else bx_cl, ninf).argmax()
        best_1 = best_i.reshape(1)
        elig_b, cl_lv_b = elig.index_select(0, best_1).squeeze(0), cl_lvs.index_select(0, best_1).squeeze(0)
        cl_nid_b, bx_b = cl_nids.index_select(0, best_1).squeeze(0), bx_cl.index_select(0, best_1).squeeze(0)
        do_act = need_more & elig_b
        is_leaf_act, is_int_act = do_act & (cl_lv_b == 0), do_act & (cl_lv_b > 0)

        op_slot = op_cnt.clamp(0, max_op - 1)
        op_pgs = torch.where((idx_op == op_slot) & is_leaf_act, cl_nid_b, op_pgs)
        op_val, op_cnt = op_val | ((idx_op == op_slot) & is_leaf_act), op_cnt + is_leaf_act.to(torch.int64)
        m_n2 = torch.where(is_leaf_act, torch.maximum(m_open_lo, bx_b), m_open_lo)
        z_new = z_open_lo * _safe_exp_sub(m_open_lo, m_n2) + pg_f * _safe_exp_sub(bx_b, m_n2)
        z_open_lo, m_open_lo = torch.where(is_leaf_act, z_new, z_open_lo), m_n2

        lv_b = cl_lv_b.clamp_min(1)
        off_cur = off_t.index_select(0, lv_b.reshape(1)).squeeze(0)
        off_ch = off_t.index_select(0, (lv_b - 1).reshape(1)).squeeze(0)
        ch_l_b, app_slot = off_ch + 2 * (cl_nid_b - off_cur).clamp_min(0), cl_cnt.clamp(0, max_cl - 1)
        cl_nids = torch.where((idx_cl == best_i) & is_int_act, ch_l_b, cl_nids)
        cl_nids = torch.where((idx_cl == app_slot) & is_int_act, ch_l_b + 1, cl_nids)
        cl_val = torch.where((idx_cl == best_i) & is_leaf_act, rem_mask[0], cl_val)
        cl_val = cl_val | ((idx_cl == app_slot) & is_int_act)
        cl_cnt = (cl_cnt + is_int_act.to(torch.int64)).clamp_max(max_cl)

    return op_pgs, op_val, cl_nids, cl_val
