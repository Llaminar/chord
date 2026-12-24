# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean Module #66 coupled projected-key-ball envelope (44 B/node) & clipped secant-minimax tilt."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.numerics.jacobi import top_k_eigh_f64

__all__ = [
    "build_key_envelope_basis_v80",
    "compute_leaf_key_envelope_v80",
    "eval_clipped_secant_tilt_v80",
    "eval_lean_m66_u_bound_v80",
    "merge_key_envelope_v80",
    "score_tree_nodes_m66_v80",
    "select_m66_frontier_ref_v80",
]


@torch.no_grad()
def _cast_outward_key_v80(x: Tensor, dst_dtype: torch.dtype, *, up: bool) -> Tensor:
    """Directed outward rounding ``x -> dst_dtype`` (down for kp_min, up for kp_max; 0 FakeCUDA traps)."""
    if x.dtype == dst_dtype:
        return x
    y = x.to(dst_dtype)
    yf = y.to(x.dtype)
    need = (yf < x) if up else (yf > x)
    lim = torch.full_like(y, float("inf") if up else -float("inf"))
    return torch.where(need, torch.nextafter(y, lim), y)


@torch.no_grad()
def eval_clipped_secant_tilt_v80(
    cnt_g: Tensor,
    lo_x: Tensor,
    bar_x: Tensor,
    width: Tensor,
) -> Tensor:
    """Exact Lean Module #66 clipped secant-minimax tilt ``b* = min(b64, sec66(-a_eff, h))``.

    Uses negative-exponent normalization ``affineTilt66`` so ``exp(-(a_eff + h)) <= 1`` is strictly
    overflow-free while preserving the universal ``w_i >= 1/64`` floor (``admissibleFloor66``).
    """
    acc_dt = torch.float64 if bar_x.dtype == torch.float64 else torch.float32
    w_a = width.to(acc_dt).clamp_min(0.0)
    bx_a = bar_x.to(acc_dt)
    lo_a = lo_x.to(acc_dt)
    cnt_a = cnt_g.to(acc_dt).clamp_min(1.0)
    a_raw = (bx_a - lo_a).clamp_min(0.0)
    h_raw = (w_a - a_raw).clamp_min(0.0)
    a_eff = torch.minimum(a_raw, (cnt_a - 1.0).clamp_min(0.0) * h_raw)
    b64 = 1.0 / ((64.0 / 63.0) * a_eff).clamp_min(1.0)
    sum_ah = a_eff + h_raw
    e_d = torch.exp(-sum_ah)
    sec_num = -torch.expm1(-sum_ah)
    sec_den = (h_raw * e_d + a_eff).clamp_min(1.0e-30)
    sec_ok = (a_eff > 1.0e-12) & (h_raw > 1.0e-12)
    sec_b = torch.where(sec_ok, sec_num / sec_den, b64)
    return torch.minimum(b64, sec_b)


@torch.no_grad()
def build_key_envelope_basis_v80(
    num_kv_heads: int,
    head_dim: int,
    key_rank_r: int,
    *,
    k_samples: Tensor | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Construct orthonormal key-envelope basis ``W_k [H_kv, D, r_k]`` (``W_k^T W_k = I_{r_k}``; 0 ``torch.linalg``)."""
    h_kv, d_h, r_k = int(num_kv_heads), int(head_dim), int(key_rank_r)
    if h_kv < 1 or d_h < 1 or r_k < 1 or r_k > d_h:
        raise ValueError(f"Invalid key basis dims (H_kv={h_kv}, D={d_h}, r_k={r_k}); require 1 <= r_k <= D")
    dev = torch.device(device)
    if k_samples is not None:
        if k_samples.ndim != 3 or int(k_samples.size(0)) != h_kv or int(k_samples.size(2)) != d_h:
            raise ValueError(f"k_samples shape {tuple(k_samples.shape)} != ({h_kv}, N, {d_h})")
        k_f64 = k_samples.to(device=dev, dtype=torch.float64)
        gram = torch.matmul(k_f64.transpose(-1, -2), k_f64)
        w_mat = torch.stack([top_k_eigh_f64(gram[h], r_k, use_cuda_graph=False)[1] for h in range(h_kv)], dim=0)
        return w_mat.contiguous().to(dtype=dtype)

    w_dt = torch.float64 if dtype == torch.float64 else torch.float32
    n_idx = torch.arange(d_h, device=dev, dtype=w_dt).unsqueeze(1)
    k_idx = torch.arange(r_k, device=dev, dtype=w_dt).unsqueeze(0)
    angle = (math.pi / float(d_h)) * (n_idx + 0.5) * k_idx
    scale = torch.where(
        k_idx == 0.0,
        torch.full((1, r_k), math.sqrt(1.0 / float(d_h)), device=dev, dtype=w_dt),
        torch.full((1, r_k), math.sqrt(2.0 / float(d_h)), device=dev, dtype=w_dt),
    )
    w_1 = (torch.cos(angle) * scale).contiguous()
    return w_1.unsqueeze(0).expand(h_kv, d_h, r_k).contiguous().to(dtype=dtype)


@torch.no_grad()
def compute_leaf_key_envelope_v80(
    k_leaf: Tensor,     # [B, H_kv, n_p, page_size, D]
    w_k_basis: Tensor,  # [H_kv, D, r_k]
    k_anchor: Tensor,   # [H_kv, D]
    *,
    box_dtype: torch.dtype,
    acc_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact fixed-anchor leaf projected box + orthogonal radii ``(kp_min, kp_max, r_par, r_perp, r_full)``."""
    h_kv, d_h, r_k = int(w_k_basis.size(0)), int(w_k_basis.size(1)), int(w_k_basis.size(2))
    x = k_leaf.to(acc_dtype) - k_anchor.to(acc_dtype).view(1, h_kv, 1, 1, d_h)
    w_a = w_k_basis.to(acc_dtype).view(1, h_kv, 1, 1, d_h, r_k)
    z = torch.matmul(x.unsqueeze(-2), w_a).squeeze(-2)  # [B, H_kv, n_p, page_size, r_k]
    x_res = x - torch.matmul(z.unsqueeze(-2), w_a.transpose(-1, -2)).squeeze(-2)
    x_n2 = (x * x).sum(dim=-1).clamp_min(0.0)
    z_n2 = (z * z).sum(dim=-1).clamp_min(0.0)
    e_n2 = (x_res * x_res).sum(dim=-1).clamp_min(0.0)
    kp_min = _cast_outward_key_v80(z.amin(dim=3), box_dtype, up=False)
    kp_max = _cast_outward_key_v80(z.amax(dim=3), box_dtype, up=True)
    r_par = torch.sqrt(z_n2).amax(dim=-1)
    r_perp = torch.sqrt(e_n2).amax(dim=-1)
    r_full = torch.sqrt(x_n2).amax(dim=-1)
    return kp_min, kp_max, r_par, r_perp, r_full


@torch.no_grad()
def merge_key_envelope_v80(
    kp_min_l: Tensor,
    kp_min_r: Tensor,
    kp_max_l: Tensor,
    kp_max_r: Tensor,
    r_par_l: Tensor,
    r_par_r: Tensor,
    r_perp_l: Tensor,
    r_perp_r: Tensor,
    r_full_l: Tensor,
    r_full_r: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact associative Lean Module #66 ``merge66`` for fixed-anchor projected boxes & radii (0 drift!)."""
    return (
        torch.minimum(kp_min_l, kp_min_r),
        torch.maximum(kp_max_l, kp_max_r),
        torch.maximum(r_par_l, r_par_r),
        torch.maximum(r_perp_l, r_perp_r),
        torch.maximum(r_full_l, r_full_r),
    )


@torch.no_grad()
def eval_lean_m66_u_bound_v80(
    q_sc: Tensor,       # [..., D]
    w_k_basis: Tensor,  # [..., D, r_k]
    k_anchor: Tensor,   # [..., D]
    u_old: Tensor,      # [...]
    kp_min: Tensor,     # [..., r_k]
    kp_max: Tensor,     # [..., r_k]
    r_par: Tensor,      # [...]
    r_perp: Tensor,     # [...]
    r_full: Tensor,     # [...]
) -> Tensor:
    """Evaluate exact Lean #66 ``U_66 = min(u_old, u_ball_anc, u_split, u_coupled)``."""
    acc_dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    q_a = q_sc.to(acc_dt)
    w_a = w_k_basis.to(acc_dt)
    c_a = k_anchor.to(acc_dt)
    kmn = kp_min.to(acc_dt)
    kmx = kp_max.to(acc_dt)
    rp = r_par.to(acc_dt).clamp_min(0.0)
    re = r_perp.to(acc_dt).clamp_min(0.0)
    rf = r_full.to(acc_dt).clamp_min(0.0)

    q_proj = torch.matmul(q_a.unsqueeze(-2), w_a).squeeze(-2)  # [..., r_k]
    q_res = q_a - torch.matmul(q_proj.unsqueeze(-2), w_a.transpose(-1, -2)).squeeze(-2)
    q_anc = (q_a * c_a).sum(dim=-1)
    q_n2 = (q_a * q_a).sum(dim=-1).clamp_min(0.0)
    a2 = (q_proj * q_proj).sum(dim=-1).clamp_min(0.0)
    b2 = (q_res * q_res).sum(dim=-1).clamp_min(0.0)
    q_norm = torch.sqrt(q_n2)
    a_norm = torch.sqrt(a2)
    b_norm = torch.sqrt(b2)

    r_k = int(q_proj.size(-1))
    eps_u = 2.220446049250313e-16 if acc_dt == torch.float64 else 1.1920929e-7
    abs_p = (q_proj.abs() * torch.maximum(kmn.abs(), kmx.abs())).sum(dim=-1)
    b_proj = (q_proj * torch.where(q_proj >= 0.0, kmx, kmn)).sum(dim=-1) + (float(r_k + 2) * eps_u) * abs_p
    cap_par = torch.minimum(b_proj, a_norm * rp)

    u_ball_anc = q_anc + q_norm * rf
    u_split = q_anc + cap_par + b_norm * re

    # Zero-extra-metadata Coupled Projected-Ball Tangent Cap (Lean #66 coupled66 & strictJoint66!)
    a_safe = a_norm.clamp_min(1.0e-12)
    x_cap = cap_par / a_safe
    y_sq = (rf * rf - x_cap * x_cap).clamp_min(0.0)
    y_cap = torch.sqrt(y_sq)
    coupled_ok = (a_norm > 1.0e-12) & (rf > 0.0) & (x_cap < rf) & (y_cap > 0.0) & (b_norm * x_cap <= a_norm * y_cap)
    inf_t = torch.full_like(u_split, float("inf"))
    u_coupled = torch.where(coupled_ok, q_anc + a_norm * x_cap + b_norm * y_cap, inf_t)

    u_best = torch.minimum(torch.minimum(u_old.to(acc_dt), u_ball_anc), torch.minimum(u_split, u_coupled))
    return u_best.to(dtype=q_sc.dtype)


@torch.no_grad()
def score_tree_nodes_m66_v80(
    state: object,
    bi: int,
    hkvi: int,
    nids_s: Tensor,
    lvls_s: Tensor,
    qv: Tensor,
    qn_t: Tensor,
    wk_h: Tensor,
    anc_h: Tensor,
) -> tuple[Tensor, Tensor]:
    """Score tree nodes with Lean #66 ``U_66`` and universal RoPE unspun slow-band ``U_slow`` (0 FakeCUDA traps)."""
    n_s = int(nids_s.size(0))
    kmn_s = state.k_min[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    kmx_s = state.k_max[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    km_s = state.k_mean[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    rad_s = state.radius[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    qe_s = qv.unsqueeze(0).expand(n_s, -1)
    bx_s = (qe_s * km_s).sum(dim=-1)
    u_coords = qe_s * torch.where(qe_s >= 0.0, kmx_s, kmn_s)
    hi_s = u_coords.sum(dim=-1)
    u_old_s = torch.minimum(hi_s, bx_s + qn_t * rad_s)
    u66 = eval_lean_m66_u_bound_v80(
        qe_s, wk_h.unsqueeze(0).expand(n_s, -1, -1), anc_h.unsqueeze(0).expand(n_s, -1), u_old_s,
        state.kp_min[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
        state.kp_max[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
        state.r_par[bi, hkvi].index_select(0, nids_s).to(torch.float32),   # type: ignore[attr-defined]
        state.r_perp[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
        state.r_full[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
    )
    sm_n = state.level_slow_mask_bool.index_select(0, lvls_s)  # type: ignore[attr-defined]
    sa_n = state.level_slow_active_bool.index_select(0, lvls_s)  # type: ignore[attr-defined]
    u_slow = torch.where(sa_n, torch.where(sm_n, u_coords, torch.zeros_like(u_coords)).sum(dim=-1), u66)
    return u66, u_slow


@torch.no_grad()
def _score_dir_and_u66_v80(
    state: object,
    bi: int,
    hkvi: int,
    nids_s: Tensor,
    lvls_s: Tensor,
    qv: Tensor,
    qn_t: Tensor,
    wk_h: Tensor,
    anc_h: Tensor,
    *,
    compute_u66: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    n_s = int(nids_s.size(0))
    kmn_s = state.k_min[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    kmx_s = state.k_max[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    km_s = state.k_mean[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    rad_s = state.radius[bi, hkvi].index_select(0, nids_s).to(torch.float32)  # type: ignore[attr-defined]
    qe_s = qv.unsqueeze(0).expand(n_s, -1)
    u_coords = qe_s * torch.where(qe_s >= 0.0, kmx_s, kmn_s)
    u_old = torch.minimum(u_coords.sum(dim=-1), (qe_s * km_s).sum(dim=-1) + qn_t * rad_s)
    u66 = (
        eval_lean_m66_u_bound_v80(
            qe_s, wk_h.unsqueeze(0).expand(n_s, -1, -1), anc_h.unsqueeze(0).expand(n_s, -1), u_old,
            state.kp_min[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
            state.kp_max[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
            state.r_par[bi, hkvi].index_select(0, nids_s).to(torch.float32),   # type: ignore[attr-defined]
            state.r_perp[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
            state.r_full[bi, hkvi].index_select(0, nids_s).to(torch.float32),  # type: ignore[attr-defined]
        )
        if compute_u66
        else u_old
    )
    sm_n = state.level_slow_mask_bool.index_select(0, lvls_s)  # type: ignore[attr-defined]
    sa_n = state.level_slow_active_bool.index_select(0, lvls_s)  # type: ignore[attr-defined]
    u_slow = torch.where(sa_n, torch.where(sm_n, u_coords, torch.zeros_like(u_coords)).sum(dim=-1), u_old)
    return u_old, u66, u_slow


def _pack_closed_nids_v80(
    cl_nids: Tensor,
    cl_val: Tensor,
    add_nids: Tensor,
    add_val: Tensor,
) -> tuple[Tensor, Tensor]:
    """Static-shape append of masked ``add_nids`` into free slots of ``(cl_nids, cl_val)`` (0 FakeCUDA traps)."""
    ar = torch.arange(128, device=cl_nids.device, dtype=torch.int64)
    n_cur = cl_val.to(torch.int64).sum()
    ord_a = torch.argsort(add_val.to(torch.int64), descending=True, stable=True)
    n_add = add_val.to(torch.int64).sum()
    src_i = (ar - n_cur).clamp(0, 127)
    put_m = (ar >= n_cur) & (ar < (n_cur + n_add).clamp_max(128))
    packed = add_nids.index_select(0, ord_a).index_select(0, src_i)
    return torch.where(put_m, packed, cl_nids), cl_val | put_m


@torch.no_grad()
def select_m66_frontier_ref_v80(
    state: object,
    bi: int,
    hkvi: int,
    n_rem_pg: int,
    qv: Tensor,
    qn_t: Tensor,
    wk_h: Tensor,
    anc_h: Tensor,
    b_op_t: Tensor,
    *,
    beam_width: int,
    max_splits: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact static-shape PyTorch ref matching CUDA Stage 1 Additive Quota66 Beam + Stage 2 Lvl-1 Rescue."""
    dev = qv.device
    n_nodes: int = int(state.n_nodes)  # type: ignore[attr-defined]
    num_levels: int = int(state.num_levels)  # type: ignore[attr-defined]
    lvl_offs: list[int] = state.level_offsets  # type: ignore[attr-defined]
    ar128 = torch.arange(128, device=dev, dtype=torch.int64)
    big_k = torch.full((128,), 1 << 60, device=dev, dtype=torch.int64)
    ninf0 = torch.full((), -float("inf"), device=dev, dtype=torch.float32)
    z0_i = torch.zeros((), device=dev, dtype=torch.int64)
    act_h = b_op_t > 0

    c_idx = torch.zeros((128,), device=dev, dtype=torch.int64)
    c_ub = torch.full((128,), -float("inf"), device=dev, dtype=torch.float32)
    c_ul = torch.full((128,), -float("inf"), device=dev, dtype=torch.float32)
    c_val = torch.zeros((128,), device=dev, dtype=torch.bool)
    cl_nids = torch.zeros((128,), device=dev, dtype=torch.int64)
    cl_val = torch.zeros((128,), device=dev, dtype=torch.bool)
    cl1_idx = torch.zeros((128,), device=dev, dtype=torch.int64)
    cl1_ub = torch.full((128,), -float("inf"), device=dev, dtype=torch.float32)
    cl1_val = torch.zeros((128,), device=dev, dtype=torch.bool)
    splits_t = torch.zeros((), device=dev, dtype=torch.int64)

    # Stage 1: Additive Top-Down Beam (Lean #66 quota66: k_sm by U_old + additive k_low=1 by U_slow!)
    for lv in range(num_levels - 1, -1, -1):
        if (n_rem_pg >> lv) & 1:
            r_idx = (n_rem_pg >> lv) - 1
            r_nid_t = torch.tensor([lvl_offs[lv] + r_idx], device=dev, dtype=torch.int64)
            r_lv_t = torch.tensor([lv], device=dev, dtype=torch.int64)
            r_uo, _, r_ul = _score_dir_and_u66_v80(
                state, bi, hkvi, r_nid_t, r_lv_t, qv, qn_t, wk_h, anc_h, compute_u66=False
            )
            slot0 = torch.argsort((~c_val).to(torch.int64), descending=True, stable=True)[0]
            put_r = (ar128 == slot0) & (c_val.to(torch.int64).sum() < 128)
            c_idx = torch.where(put_r, torch.full_like(c_idx, r_idx), c_idx)
            c_ub = torch.where(put_r, r_uo[0], c_ub)
            c_ul = torch.where(put_r, r_ul[0], c_ul)
            c_val = c_val | put_r
        if lv == 0:
            break
        k_sm_t = (
            torch.clamp_min((b_op_t + 1) // 2, beam_width)
            if lv == 1
            else (
                torch.clamp_min((b_op_t + 3) // 4, beam_width)
                if lv == 2
                else torch.full_like(b_op_t, beam_width)
            )
        )
        max_kp = torch.minimum(torch.full_like(b_op_t, 64), (max_splits - splits_t).clamp_min(0))
        n_u_t = torch.where(act_h, torch.minimum(k_sm_t, max_kp), z0_i)
        ord_i = torch.argsort(torch.where(c_val, c_idx, big_k), descending=False, stable=True)
        ord_u = ord_i.index_select(
            0, torch.argsort(torch.where(c_val.index_select(0, ord_i), c_ub.index_select(0, ord_i), ninf0),
                             descending=True, stable=True)
        )
        rk_u = torch.empty((128,), device=dev, dtype=torch.int64)
        rk_u.scatter_(0, ord_u, ar128)
        chosen = c_val & (rk_u < n_u_t)
        rem_m = c_val & (~chosen)
        best_sl = ord_i.index_select(
            0, torch.argmax(torch.where(rem_m.index_select(0, ord_i), c_ul.index_select(0, ord_i), ninf0)).unsqueeze(0)
        ).squeeze(0)
        do_sl = (
            state.level_slow_active_bool[lv]  # type: ignore[attr-defined]
            & act_h
            & rem_m.any()
            & (chosen.to(torch.int64).sum() < max_kp)
        )
        chosen = chosen | (do_sl & (ar128 == best_sl))
        un_m = c_val & (~chosen)
        if lv == 1:
            cl1_idx, cl1_ub, cl1_val = c_idx, c_ub, un_m
        else:
            cl_nids, cl_val = _pack_closed_nids_v80(cl_nids, cl_val, lvl_offs[lv] + c_idx, un_m)
        splits_t = splits_t + chosen.to(torch.int64).sum()

        ord_ch = torch.argsort(chosen.to(torch.int64), descending=True, stable=True)[:64]
        p_idx = c_idx.index_select(0, ord_ch)
        p_ub = c_ub.index_select(0, ord_ch)
        p_val = chosen.index_select(0, ord_ch)
        ch_idx = torch.stack((p_idx << 1, (p_idx << 1) + 1), dim=1).reshape(128)
        ch_pub = torch.stack((p_ub, p_ub), dim=1).reshape(128)
        ch_val = torch.stack((p_val, p_val), dim=1).reshape(128)
        ch_nids = (lvl_offs[lv - 1] + ch_idx).clamp(0, n_nodes - 1)
        ch_lvs = torch.full((128,), lv - 1, device=dev, dtype=torch.int64)
        ch_uo, _, ch_ul = _score_dir_and_u66_v80(
            state, bi, hkvi, ch_nids, ch_lvs, qv, qn_t, wk_h, anc_h, compute_u66=False
        )
        c_idx, c_ub, c_ul, c_val = ch_idx, torch.minimum(ch_pub, ch_uo), ch_ul, ch_val

    # Stage 2: Tighten leaves + bounded Run66 lvl==1 phantom-corner rescue with Lean #66 U_66!
    nids0 = (lvl_offs[0] + c_idx).clamp(0, n_nodes - 1)
    lvs0 = torch.zeros((128,), device=dev, dtype=torch.int64)
    _, u6_0, _ = _score_dir_and_u66_v80(state, bi, hkvi, nids0, lvs0, qv, qn_t, wk_h, anc_h, compute_u66=True)
    c_ub = torch.minimum(c_ub, u6_0)
    if num_levels >= 2:
        nids1 = (lvl_offs[1] + cl1_idx).clamp(0, n_nodes - 1)
        lvs1 = torch.ones((128,), device=dev, dtype=torch.int64)
        _, u6_1, _ = _score_dir_and_u66_v80(state, bi, hkvi, nids1, lvs1, qv, qn_t, wk_h, anc_h, compute_u66=True)
        cl1_ub = torch.minimum(cl1_ub, u6_1)
        for _ in range(16):
            srt_u, _ = torch.sort(torch.where(c_val, c_ub, ninf0), descending=True)
            k_i = (b_op_t - 1).clamp(0, 127)
            kth_u = torch.where(
                c_val.to(torch.int64).sum() >= b_op_t, srt_u.index_select(0, k_i.unsqueeze(0)).squeeze(0), ninf0
            )
            ord1 = torch.argsort(torch.where(cl1_val, cl1_idx, big_k), descending=False, stable=True)
            u1_o = torch.where(cl1_val.index_select(0, ord1), cl1_ub.index_select(0, ord1), ninf0)
            best_i = ord1.index_select(0, torch.argmax(u1_o).unsqueeze(0)).squeeze(0)
            b_u6 = cl1_ub.index_select(0, best_i.unsqueeze(0)).squeeze(0)
            b_idx = cl1_idx.index_select(0, best_i.unsqueeze(0)).squeeze(0)
            do_r = (
                cl1_val.any() & act_h & (splits_t < max_splits) & (c_val.to(torch.int64).sum() <= 126) & (b_u6 > kth_u)
            )
            cl1_val = cl1_val & (~(do_r & (ar128 == best_i)))
            kids_i = torch.stack((b_idx << 1, (b_idx << 1) + 1))
            kids_n = (lvl_offs[0] + kids_i).clamp(0, n_nodes - 1)
            _, k_u6, k_ul = _score_dir_and_u66_v80(
                state, bi, hkvi, kids_n, torch.zeros((2,), device=dev, dtype=torch.int64),
                qv, qn_t, wk_h, anc_h, compute_u66=True,
            )
            k_u6 = torch.minimum(b_u6, k_u6)
            free2 = torch.argsort((~c_val).to(torch.int64), descending=True, stable=True)[:2]
            s0, s1 = (ar128 == free2[0]) & do_r, (ar128 == free2[1]) & do_r
            c_idx = torch.where(s0, kids_i[0], torch.where(s1, kids_i[1], c_idx))
            c_ub = torch.where(s0, k_u6[0], torch.where(s1, k_u6[1], c_ub))
            c_ul = torch.where(s0, k_ul[0], torch.where(s1, k_ul[1], c_ul))
            c_val = c_val | s0 | s1
            splits_t = splits_t + do_r.to(torch.int64)
        cl_nids, cl_val = _pack_closed_nids_v80(cl_nids, cl_val, lvl_offs[1] + cl1_idx, cl1_val)

    # Leaf opening: top (b_op - k_low0) by U_66 + k_low0 by U_slow (protected64!)
    n_c = c_val.to(torch.int64).sum()
    n_op_t = torch.minimum(n_c, b_op_t.clamp(0, 128))
    k_low0 = torch.where(
        (n_op_t >= 2) & state.level_slow_active_bool[0] & (n_c > n_op_t),  # type: ignore[attr-defined]
        torch.ones_like(b_op_t), z0_i,
    )
    ord_li = torch.argsort(torch.where(c_val, c_idx, big_k), descending=False, stable=True)
    ord_lu = ord_li.index_select(
        0, torch.argsort(torch.where(c_val.index_select(0, ord_li), c_ub.index_select(0, ord_li), ninf0),
                         descending=True, stable=True)
    )
    rk_l = torch.empty((128,), device=dev, dtype=torch.int64)
    rk_l.scatter_(0, ord_lu, ar128)
    op_val = c_val & (rk_l < (n_op_t - k_low0))
    rem_l = c_val & (~op_val)
    best_lsl = ord_li.index_select(
        0, torch.argmax(torch.where(rem_l.index_select(0, ord_li), c_ul.index_select(0, ord_li), ninf0)).unsqueeze(0)
    ).squeeze(0)
    op_val = op_val | ((k_low0 > 0) & rem_l.any() & (ar128 == best_lsl))
    cl_nids, cl_val = _pack_closed_nids_v80(cl_nids, cl_val, lvl_offs[0] + c_idx, c_val & (~op_val))
    return c_idx, op_val, cl_nids, cl_val
