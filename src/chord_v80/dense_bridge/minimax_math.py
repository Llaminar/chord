# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Sterbenz-exact Minimax Positive Affine Exponential math & dyadic moment tree (Lean #48, `B06/B13/B14`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "DyadicMomentTreeV80", "PerQueryCoverV80", "build_dyadic_moment_tree_v80", "build_per_query_cover_v80",
    "compact_tree_slots_v80", "compute_cell_enclosures_v80", "evaluate_certificate_bounds_v80", "higham_gamma_v80",
    "logaddexp_safe_v80", "minimax_alpha_and_gap_v80", "minimax_fitted_score_v80", "minimax_slope_v80",
    "node_bytes_v80", "precompute_chunk_node_enclosures_v80",
]


def node_bytes_v80(d_head: int) -> int:
    """Exact FP32 summary node size ``4 * (d^2 + 5d + 2)`` matching Lean ``DenseAttentionBridge.nodeBytes``."""
    d = int(d_head)
    if d < 1:
        raise ValueError(f"d_head must be >= 1, got {d}")
    return 4 * (d * d + 5 * d + 2)


def compact_tree_slots_v80(n_leaves: int) -> int:
    """Exact Lean compact tree slot recurrence ``slots(n) = n + slots(n // 2)`` (``18 -> 34``, ``256 -> 511``)."""
    cur = max(0, int(n_leaves))
    total = 0
    while cur > 0:
        total += cur
        cur //= 2
    return total


def higham_gamma_v80(d_head: int, dtype: torch.dtype) -> float:
    """Conservative Higham dot-product cancellation factor ``(2*d + 8) * u`` (`B06`)."""
    if dtype == torch.float64:
        u = 2.0 ** -53
    elif dtype == torch.float32:
        u = 2.0 ** -24
    elif dtype == torch.float16:
        u = 2.0 ** -11
    else:
        u = 2.0 ** -8
    return float((2 * int(d_head) + 8) * u)


def _safe_l2_norm_v80(x: Tensor, *, dim: int = -1, keepdim: bool = False) -> Tensor:
    """Underflow/overflow-free L2 norm ``s * sqrt(sum((x/s)^2))`` sound down to MIN_SUBNORMAL (`B06`, `B07`)."""
    scale = x.abs().amax(dim=dim, keepdim=True)
    nz = scale > 0.0
    scale_safe = torch.where(nz, scale, torch.ones_like(scale))
    x_s = torch.where(nz, x / scale_safe, torch.zeros_like(x))
    nrm = torch.where(
        nz,
        scale * torch.sqrt((x_s * x_s).sum(dim=dim, keepdim=True).clamp_min(1.0)),
        torch.zeros_like(scale),
    )
    tiny_f = float(torch.finfo(x.dtype).tiny)
    nrm = torch.where(nz & (scale < tiny_f), torch.nextafter(nrm, torch.full_like(nrm, float("inf"))), nrm)
    return nrm if keepdim else nrm.squeeze(dim)


def logaddexp_safe_v80(a: Tensor, b: Tensor, a_valid: Tensor | None = None, b_valid: Tensor | None = None) -> Tensor:
    """Boolean-masked overflow-safe logaddexp with ZERO finite-sentinel collisions (`B13`)."""
    if a_valid is None and b_valid is None:
        hi = torch.maximum(a, b)
        lo = torch.minimum(a, b)
        both_ninf = torch.isneginf(hi)
        diff = torch.where(both_ninf, torch.zeros_like(hi), (lo - hi).clamp_max(0.0))
        return torch.where(both_ninf, hi, hi + torch.log1p(torch.exp(diff)))
    av = torch.isfinite(a) if a_valid is None else a_valid
    bv = torch.isfinite(b) if b_valid is None else b_valid
    both = av & bv
    hi = torch.maximum(a, b)
    lo = torch.minimum(a, b)
    diff = torch.where(both, (lo - hi).clamp_max(0.0), torch.zeros_like(hi))
    merged = hi + torch.log1p(torch.exp(diff))
    return torch.where(both, merged, torch.where(av, a, torch.where(bv, b, torch.full_like(a, -float("inf")))))


def minimax_alpha_and_gap_v80(width: Tensor) -> tuple[Tensor, Tensor]:
    """FP64-exact overflow-free ``alpha(D) = (1 - exp(-D)) / D`` & ``E(D) = log s(D) - 1 + 1 / s(D)`` (`B13`)."""
    orig_dt = width.dtype
    d_pos = width.to(torch.float64).clamp_min(0.0)
    is_small = d_pos < 1.0e-3
    d_safe = torch.where(is_small, torch.ones_like(d_pos), d_pos)
    neg_expm1 = (-torch.expm1(-d_safe)).clamp_min(1.0e-300)
    alpha_big = neg_expm1 / d_safe
    alpha_small = 1.0 - d_pos * (0.5 - d_pos * ((1.0 / 6.0) - d_pos * (1.0 / 24.0)))
    alpha = torch.where(is_small, alpha_small, alpha_big)

    exp_neg = torch.exp(-d_safe)
    gap_big = (d_safe + torch.log(alpha_big.clamp_min(1.0e-300)) - 1.0 + exp_neg / alpha_big).clamp_min(0.0)
    d2 = d_pos * d_pos
    gap_small = d2 * (0.125 - d2 * (1.0 / 576.0))
    gap = torch.where(is_small, gap_small, gap_big)
    if orig_dt == torch.float64:
        return alpha, gap
    return alpha.to(orig_dt), gap.to(orig_dt)


def minimax_slope_v80(width: Tensor) -> Tensor:
    """Exact secant slope ``s(D) = expm1(D) / D`` (``s(0) = 1``) matching Lean ``slope``."""
    orig_dt = width.dtype
    d_pos = width.to(torch.float64).clamp_min(0.0)
    is_small = d_pos < 1.0e-4
    d_safe = torch.where(is_small, torch.ones_like(d_pos), d_pos)
    s_big = torch.expm1(d_safe) / d_safe
    s_small = 1.0 + d_pos * (0.5 + d_pos * ((1.0 / 6.0) + d_pos * (1.0 / 24.0)))
    res = torch.where(is_small, s_small, s_big)
    return res if orig_dt == torch.float64 else res.to(orig_dt)


def minimax_fitted_score_v80(lo: Tensor, width: Tensor, x: Tensor) -> Tensor:
    """Exact overflow/underflow-free surrogate log-weight ``fitted(l, D, x)`` for ALL ``D >= 0`` (`B13`)."""
    orig_dt = x.dtype
    lo64, d64, x64 = lo.to(torch.float64), width.to(torch.float64).clamp_min(0.0), x.to(torch.float64)
    alpha64, gap64 = minimax_alpha_and_gap_v80(d64)
    dx = (x64 - lo64).clamp_min(0.0)
    has_dx = dx > 0.0
    log_term2 = torch.where(
        has_dx,
        torch.log(alpha64.clamp_min(1.0e-300)) + torch.log(torch.where(has_dx, dx, torch.ones_like(dx))),
        torch.full_like(d64, -float("inf")),
    )
    out64 = (lo64 + d64) - 0.5 * gap64 + logaddexp_safe_v80(-d64, log_term2)
    return out64 if orig_dt == torch.float64 else out64.to(orig_dt)


def evaluate_certificate_bounds_v80(max_width: Tensor, max_v_norm: Tensor) -> dict[str, Tensor]:
    """Exact Lean #48 ``certify`` bounds: ``eps = E(D)/2``, ``kl_ub = E(2*eps)``, ``out_ub = 2*M*tanh(eps/2)``."""
    _, gap_d = minimax_alpha_and_gap_v80(max_width)
    eps = 0.5 * gap_d
    _, kl_ub = minimax_alpha_and_gap_v80(2.0 * eps)
    out_ub = 2.0 * max_v_norm.clamp_min(0.0) * torch.tanh(0.5 * eps)
    return {
        "eps": eps, "eps_quad_ub": (max_width.clamp_min(0.0).square()) * (1.0 / 16.0),
        "kl_ub": kl_ub, "kl_quad_ub": 0.5 * eps * eps, "out_ub": out_ub,
    }


@dataclass(frozen=True)
class DyadicMomentTreeV80:
    """Compact sink-aligned GQA dyadic tree storing centered moments & Higham-sound ``Box ∩ Ball`` geometry."""

    page_size: int
    sink_len: int
    t_len: int
    n_leaves_valid: int
    n_leaves_pow2: int
    num_levels: int
    level_offsets: tuple[int, ...]
    n_nodes: int
    compact_slots: int
    counts: Tensor           # [B, H_kv, N_nodes]
    k_sum: Tensor            # [B, H_kv, N_nodes, D]
    v_sum: Tensor            # [B, H_kv, N_nodes, D]
    c_cent: Tensor           # [B, H_kv, N_nodes, D, D]  sum_{i in g} (k_i - c_g) v_i^T
    k_min: Tensor            # [B, H_kv, N_nodes, D]
    k_max: Tensor            # [B, H_kv, N_nodes, D]
    k_mean: Tensor           # [B, H_kv, N_nodes, D]
    radius: Tensor           # [B, H_kv, N_nodes]
    is_exact_const: Tensor   # [B, H_kv, N_nodes] bool (all keys in cell identical!)
    node_level: Tensor       # [N_nodes] int64
    node_start: Tensor       # [N_nodes] int64 (immutable leaf page start index `local_idx << lvl` for B02!)
    level_offsets_t: Tensor  # [num_levels] int64
    left_child: Tensor       # [N_nodes] int64 (-1 for leaves)
    right_child: Tensor      # [N_nodes] int64 (-1 for leaves)
    leaf_page: Tensor        # [N_nodes] int64 (sink-aligned page idx for leaves, -1 for internal)


@dataclass(frozen=True)
class PerQueryCoverV80:
    """Strictly causal per-query disjoint dyadic cover of `[S, S + p_hi(t)*P)` for `[q_start, q_end)`."""

    q_start: int
    q_end: int
    page_size: int
    sink_len: int
    local_window: int
    f_init: int
    p_hi_q: Tensor      # [Q_len] int64  number of full remote pages before local window
    init_nodes: Tensor  # [Q_len, F_init] int64
    init_valid: Tensor  # [Q_len, F_init] bool


@torch.no_grad()
def build_dyadic_moment_tree_v80(
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 0,
    page_size: int = 16,
    acc_dtype: torch.dtype | None = None,
) -> DyadicMomentTreeV80:
    """Build compact sink-aligned GQA dyadic moment tree via Tensor-Core GEMMs + Chan merge (`B06`, `B14`)."""
    p_sz = int(page_size)
    s_len = int(sink_len)
    if p_sz < 1 or (p_sz & (p_sz - 1)) != 0:
        raise ValueError(f"page_size must be a positive power of 2, got {p_sz}")
    if s_len < 0:
        raise ValueError(f"sink_len must be >= 0, got {s_len}")
    if k.ndim != 4 or v.ndim != 4 or tuple(k.shape) != tuple(v.shape):
        raise ValueError(f"k and v must share 4D shape [B, H_kv, T, D], got {tuple(k.shape)} vs {tuple(v.shape)}")

    b_sz, h_kv, t_len, d_h = (int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3)))
    dev = k.device
    dt = acc_dtype if acc_dtype is not None else (torch.float64 if k.dtype == torch.float64 else torch.float32)
    gamma_r = higham_gamma_v80(d_h, dt)

    rem_avail = max(0, t_len - s_len)
    n_valid = rem_avail // p_sz
    n_pow2 = 1
    while n_pow2 < max(1, n_valid):
        n_pow2 *= 2
    num_levels = int(math.log2(n_pow2)) + 1

    offsets: list[int] = []
    cur_off = 0
    for lvl in range(num_levels):
        offsets.append(cur_off)
        cur_off += n_pow2 >> lvl
    n_nodes = cur_off

    counts = torch.zeros((b_sz, h_kv, n_nodes), device=dev, dtype=dt)
    k_sum = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=dt)
    v_sum = torch.zeros_like(k_sum)
    c_cent = torch.zeros((b_sz, h_kv, n_nodes, d_h, d_h), device=dev, dtype=dt)
    k_min, k_max = torch.zeros_like(k_sum), torch.zeros_like(k_sum)
    k_mean, radius = torch.zeros_like(k_sum), torch.zeros_like(counts)
    is_exact_const = torch.ones((b_sz, h_kv, n_nodes), device=dev, dtype=torch.bool)

    if n_valid > 0:
        t_end = s_len + n_valid * p_sz
        k_l = k[:, :, s_len:t_end, :].to(dt).reshape(b_sz, h_kv, n_valid, p_sz, d_h)
        v_l = v[:, :, s_len:t_end, :].to(dt).reshape(b_sz, h_kv, n_valid, p_sz, d_h)
        kmin_l = k_l.amin(dim=3)
        kmax_l = k_l.amax(dim=3)
        const_c_l = kmin_l == kmax_l  # per-coordinate constant mask (`B09/B11/B13`)
        const_l = const_c_l.all(dim=-1)
        ks_l = k_l.sum(dim=3)
        vs_l = v_l.sum(dim=3)
        # Overflow-free leaf mean `(k_l / P).sum` + per-coord exact constant centroid (`B06/B07/B09/B11/B13`)!
        km_l = torch.where(const_c_l, kmin_l, (k_l / float(p_sz)).sum(dim=3))
        kc_l = torch.where(const_c_l.unsqueeze(3), torch.zeros_like(k_l), k_l - km_l.unsqueeze(3))
        cc_l = torch.matmul(kc_l.transpose(-1, -2), v_l)
        cc_l = torch.where(const_c_l.unsqueeze(-1), torch.zeros_like(cc_l), cc_l)
        r_raw = _safe_l2_norm_v80(kc_l, dim=-1).amax(dim=-1)
        k_nrm_max = _safe_l2_norm_v80(k_l, dim=-1).amax(dim=-1)
        km_nrm = _safe_l2_norm_v80(km_l, dim=-1)
        # Distribute gamma_r BEFORE summing norms so ~1e38 norms never overflow FP32 (`B06/B07`)!
        r_err_l = (gamma_r * r_raw) + (gamma_r * k_nrm_max) + (gamma_r * km_nrm)
        r_l = torch.where(const_l, torch.zeros_like(r_raw), r_raw + r_err_l)

        counts[:, :, :n_valid].fill_(float(p_sz))
        k_sum[:, :, :n_valid, :] = ks_l
        v_sum[:, :, :n_valid, :] = vs_l
        c_cent[:, :, :n_valid, :, :] = cc_l
        k_min[:, :, :n_valid, :] = kmin_l
        k_max[:, :, :n_valid, :] = kmax_l
        k_mean[:, :, :n_valid, :] = km_l
        radius[:, :, :n_valid] = r_l
        is_exact_const[:, :, :n_valid] = const_l

    for lvl in range(1, num_levels):
        c_off = offsets[lvl - 1]
        p_off = offsets[lvl]
        n_par = n_pow2 >> lvl
        idx_l = c_off + 2 * torch.arange(n_par, device=dev, dtype=torch.int64)
        idx_r = idx_l + 1

        nl, nr = counts.index_select(2, idx_l), counts.index_select(2, idx_r)
        np_ = nl + nr
        has_l, has_r = nl > 0.0, nr > 0.0
        has_both = has_l & has_r
        np_safe = np_.clamp_min(1.0)

        ksl, ksr = k_sum.index_select(2, idx_l), k_sum.index_select(2, idx_r)
        vsl, vsr = v_sum.index_select(2, idx_l), v_sum.index_select(2, idx_r)
        kml, kmr = k_mean.index_select(2, idx_l), k_mean.index_select(2, idx_r)
        ccl, ccr = c_cent.index_select(2, idx_l), c_cent.index_select(2, idx_r)
        kminl, kminr = k_min.index_select(2, idx_l), k_min.index_select(2, idx_r)
        kmaxl, kmaxr = k_max.index_select(2, idx_l), k_max.index_select(2, idx_r)
        rl, rr = radius.index_select(2, idx_l), radius.index_select(2, idx_r)
        cl_c, cr_c = is_exact_const.index_select(2, idx_l), is_exact_const.index_select(2, idx_r)

        ksp, vsp = ksl + ksr, vsl + vsr
        kminp = torch.where(
            has_both.unsqueeze(-1), torch.minimum(kminl, kminr), torch.where(has_l.unsqueeze(-1), kminl, kminr)
        )
        kmaxp = torch.where(
            has_both.unsqueeze(-1), torch.maximum(kmaxl, kmaxr), torch.where(has_l.unsqueeze(-1), kmaxl, kmaxr)
        )
        const_c_p = (kminp == kmaxp) & (np_ > 0.0).unsqueeze(-1)
        const_p = torch.where(has_both, cl_c & cr_c & (kminp == kmaxp).all(dim=-1), torch.where(has_l, cl_c, cr_c))
        wl, wr = (nl / np_safe).unsqueeze(-1), (nr / np_safe).unsqueeze(-1)
        kmp = torch.where(
            const_c_p, kminp, torch.where((np_ > 0.0).unsqueeze(-1), wl * kml + wr * kmr, torch.zeros_like(kml))
        )
        dl = torch.where(const_c_p, torch.zeros_like(kml), kml - kmp)
        dr = torch.where(const_c_p, torch.zeros_like(kmr), kmr - kmp)
        ccp_raw = ccl + ccr + dl.unsqueeze(-1) * vsl.unsqueeze(-2) + dr.unsqueeze(-1) * vsr.unsqueeze(-2)
        ccp = torch.where(const_c_p.unsqueeze(-1), torch.zeros_like(ccp_raw), ccp_raw)
        rl_m = torch.where(has_l, rl + _safe_l2_norm_v80(dl, dim=-1), torch.zeros_like(rl))
        rr_m = torch.where(has_r, rr + _safe_l2_norm_v80(dr, dim=-1), torch.zeros_like(rr))
        rp_raw = torch.maximum(rl_m, rr_m)
        rp_err = (
            (gamma_r * rp_raw) + (gamma_r * _safe_l2_norm_v80(kml, dim=-1))
            + (gamma_r * _safe_l2_norm_v80(kmr, dim=-1)) + (gamma_r * _safe_l2_norm_v80(kmp, dim=-1))
        )
        rp = torch.where(const_p, torch.zeros_like(rp_raw), rp_raw + rp_err)

        counts[:, :, p_off : p_off + n_par] = np_
        k_sum[:, :, p_off : p_off + n_par, :] = ksp
        v_sum[:, :, p_off : p_off + n_par, :] = vsp
        c_cent[:, :, p_off : p_off + n_par, :, :] = ccp
        k_min[:, :, p_off : p_off + n_par, :] = kminp
        k_max[:, :, p_off : p_off + n_par, :] = kmaxp
        k_mean[:, :, p_off : p_off + n_par, :] = kmp
        radius[:, :, p_off : p_off + n_par] = rp
        is_exact_const[:, :, p_off : p_off + n_par] = const_p

    node_lvl_l, node_st_l, left_l, right_l, leaf_p_l = [], [], [], [], []
    for lvl in range(num_levels):
        cnt = n_pow2 >> lvl
        ar = torch.arange(cnt, device=dev, dtype=torch.int64)
        node_lvl_l.append(torch.full((cnt,), lvl, device=dev, dtype=torch.int64))
        node_st_l.append(ar << lvl)
        if lvl == 0:
            left_l.append(torch.full((cnt,), -1, device=dev, dtype=torch.int64))
            right_l.append(torch.full((cnt,), -1, device=dev, dtype=torch.int64))
            leaf_p_l.append(ar)
        else:
            c_off = offsets[lvl - 1]
            left_l.append(c_off + 2 * ar)
            right_l.append(c_off + 2 * ar + 1)
            leaf_p_l.append(torch.full((cnt,), -1, device=dev, dtype=torch.int64))

    lvl_sizes = torch.cat([torch.full((1,), n_pow2 >> lvl, device=dev, dtype=torch.int64) for lvl in range(num_levels)])
    lvl_offs_t = torch.cumsum(lvl_sizes, dim=0) - lvl_sizes
    return DyadicMomentTreeV80(
        page_size=p_sz, sink_len=s_len, t_len=t_len, n_leaves_valid=n_valid, n_leaves_pow2=n_pow2,
        num_levels=num_levels, level_offsets=tuple(offsets), n_nodes=n_nodes,
        compact_slots=compact_tree_slots_v80(n_valid), counts=counts, k_sum=k_sum, v_sum=v_sum,
        c_cent=c_cent, k_min=k_min, k_max=k_max, k_mean=k_mean, radius=radius, is_exact_const=is_exact_const,
        node_level=torch.cat(node_lvl_l, dim=0), node_start=torch.cat(node_st_l, dim=0),
        level_offsets_t=lvl_offs_t, left_child=torch.cat(left_l, dim=0),
        right_child=torch.cat(right_l, dim=0), leaf_page=torch.cat(leaf_p_l, dim=0),
    )


@torch.no_grad()
def build_per_query_cover_v80(
    *,
    q_start: int,
    q_end: int,
    local_window: int,
    tree: DyadicMomentTreeV80,
    device: torch.device,
) -> PerQueryCoverV80:
    """Build exact strictly-causal per-query disjoint dyadic cover of ``[S, S + p_hi(t)*P)`` (`B02`, `B14`)."""
    qs, qe = int(q_start), int(q_end)
    q_len = max(0, qe - qs)
    p_sz, s_len = tree.page_size, tree.sink_len
    f_init = max(1, tree.num_levels)

    t_pos = torch.arange(qs, qe, device=device, dtype=torch.int64)
    # Exact remote interval for query t is [s_len, max(s_len, t - local_window + 1)) -> p_hi full pages!
    rem_len = (t_pos - int(local_window) + 1 - s_len).clamp_min(0)
    p_hi_q = (rem_len // p_sz).clamp_max(tree.n_leaves_valid)

    # Exact disjoint binary decomposition of [0, p_hi_q): at most `num_levels` cells (one per 1-bit of p_hi_q!)
    r_cur = p_hi_q.clone()
    node_cols: list[Tensor] = []
    valid_cols: list[Tensor] = []
    for lvl in range(tree.num_levels):
        off_l = tree.level_offsets[lvl]
        emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        node_cols.append(torch.where(emit_r, off_l + r_dec, torch.zeros_like(r_cur)))
        valid_cols.append(emit_r)
        r_cur = torch.where(emit_r, r_dec, r_cur) >> 1

    init_nodes = (
        torch.stack(node_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.int64)
    )
    init_valid = (
        torch.stack(valid_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.bool)
    )
    return PerQueryCoverV80(
        q_start=qs, q_end=qe, page_size=p_sz, sink_len=s_len, local_window=int(local_window),
        f_init=f_init, p_hi_q=p_hi_q, init_nodes=init_nodes, init_valid=init_valid,
    )


@torch.no_grad()
def compute_cell_enclosures_v80(
    q_sc: Tensor,           # [B, H_q, Q_len, D] scaled queries (1/sqrt(D) already absorbed!)
    tree: DyadicMomentTreeV80,
    node_ids: Tensor,       # [B, H_q, Q_len, F] int64
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute Higham-sound ``Box ∩ Ball`` enclosures ``(lo, hi, width, bar_x, bar_x_err)`` (`B06/B07`)."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, f_cnt, dt, dev = int(tree.k_mean.size(1)), int(node_ids.size(-1)), tree.k_mean.dtype, q_sc.device
    g_rep, gamma_d = h_q // h_kv, higham_gamma_v80(d_h, dt)
    lo_out = torch.empty((b_sz, h_q, q_len, f_cnt), device=dev, dtype=dt)
    hi_out = torch.empty_like(lo_out)
    w_out, bx_out, bx_err_out = torch.empty_like(lo_out), torch.empty_like(lo_out), torch.empty_like(lo_out)
    q_step = max(1, min(32, q_len))
    for q0 in range(0, q_len, q_step):
        q1 = min(q_len, q0 + q_step)
        ql = q1 - q0
        q_w = q_sc[:, :, q0:q1, :].to(dt)
        q_pos, q_neg, q_abs = F.relu(q_w), -F.relu(-q_w), q_w.abs()
        is_zero_q = q_abs.amax(dim=-1, keepdim=True) == 0.0
        q_norm = _safe_l2_norm_v80(q_w, dim=-1, keepdim=True)
        idx_kv = node_ids[:, :, q0:q1, :].clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * ql * f_cnt)
        idx_kv_d = idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)
        kmin_g = torch.gather(tree.k_min, 2, idx_kv_d).reshape(b_sz, h_q, ql, f_cnt, d_h)
        kmax_g = torch.gather(tree.k_max, 2, idx_kv_d).reshape(b_sz, h_q, ql, f_cnt, d_h)
        u_box = (
            torch.matmul(q_pos.unsqueeze(3), kmax_g.transpose(-1, -2)).squeeze(3)
            + torch.matmul(q_neg.unsqueeze(3), kmin_g.transpose(-1, -2)).squeeze(3)
        )
        l_box = (
            torch.matmul(q_pos.unsqueeze(3), kmin_g.transpose(-1, -2)).squeeze(3)
            + torch.matmul(q_neg.unsqueeze(3), kmax_g.transpose(-1, -2)).squeeze(3)
        )
        k_abs_max = torch.maximum(kmin_g.abs(), kmax_g.abs())
        nnz_any = ((q_w.unsqueeze(3) != 0.0) & (k_abs_max != 0.0)).sum(dim=-1)
        const_on_q = ((q_w.unsqueeze(3) == 0.0) | (kmin_g == kmax_g)).all(dim=-1)
        tiny_f = float(torch.finfo(dt).tiny)
        err_floor = torch.where(nnz_any > 0, torch.full_like(u_box, tiny_f), torch.zeros_like(u_box))
        box_err = gamma_d * torch.matmul(q_abs.unsqueeze(3), k_abs_max.transpose(-1, -2)).squeeze(3) + err_floor
        del kmin_g, kmax_g, k_abs_max, q_pos, q_neg
        kmean_g = torch.gather(tree.k_mean, 2, idx_kv_d).reshape(b_sz, h_q, ql, f_cnt, d_h)
        bar_x = torch.matmul(q_w.unsqueeze(3), kmean_g.transpose(-1, -2)).squeeze(3)
        bx_err = gamma_d * torch.matmul(q_abs.unsqueeze(3), kmean_g.abs().transpose(-1, -2)).squeeze(3) + err_floor
        del kmean_g, idx_kv_d, q_w, q_abs
        rad_g = torch.gather(tree.radius, 2, idx_kv).reshape(b_sz, h_q, ql, f_cnt)
        const_g = torch.gather(tree.is_exact_const, 2, idx_kv).reshape(b_sz, h_q, ql, f_cnt) | const_on_q
        ball_half = q_norm * rad_g * (1.0 + gamma_d) + bx_err
        exact_zero = is_zero_q | (nnz_any == 0)
        lo_gen = torch.minimum(torch.maximum(l_box - box_err, bar_x - ball_half), bar_x)
        hi_gen = torch.maximum(torch.minimum(u_box + box_err, bar_x + ball_half), bar_x)
        lo_s = torch.where(exact_zero, bar_x, torch.where(const_g, bar_x - bx_err, lo_gen))
        hi_s = torch.where(exact_zero, bar_x, torch.where(const_g, bar_x + bx_err, hi_gen))
        lo_out[:, :, q0:q1, :], hi_out[:, :, q0:q1, :] = lo_s, hi_s
        w_out[:, :, q0:q1, :] = torch.where(exact_zero, torch.zeros_like(lo_s), (hi_s - lo_s).clamp_min(0.0))
        bx_out[:, :, q0:q1, :] = bar_x
        bx_err_out[:, :, q0:q1, :] = torch.where(exact_zero, torch.zeros_like(bx_err), bx_err)
        del u_box, l_box, box_err, ball_half, rad_g, const_g, q_norm
    return lo_out, hi_out, w_out, bx_out, bx_err_out


def _active_level_layout_v80(
    p_hi: int, tree: DyadicMomentTreeV80, dev: torch.device
) -> tuple[Tensor, Tensor, list[int]]:
    """Build strictly-causal active node IDs & validity mask for `p_hi` pages (independent of `tree.t_len`!)."""
    ids_l, val_l, lvl_offs, cur, lvl = [], [], [], 0, 0
    while (p_hi >> lvl) > 0:
        cnt = p_hi >> lvl
        lvl_offs.append(cur)
        loc = torch.arange(cnt, device=dev, dtype=torch.int64)
        if lvl < tree.num_levels:
            ids_l.append((tree.level_offsets[lvl] + loc).clamp_max(tree.n_nodes - 1))
            val_l.append(loc < (tree.n_leaves_pow2 >> lvl))
        else:
            ids_l.append(torch.zeros((cnt,), device=dev, dtype=torch.int64))
            val_l.append(torch.zeros((cnt,), device=dev, dtype=torch.bool))
        cur += cnt
        lvl += 1
    return torch.cat(ids_l), torch.cat(val_l), lvl_offs


@torch.no_grad()
def precompute_chunk_node_enclosures_v80(
    q_sc: Tensor,
    tree: DyadicMomentTreeV80,
    cover: PerQueryCoverV80,
    *,
    max_nodes: int = 1024,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None:
    """Precompute Higham-sound enclosures for causal-active nodes (`<= max_nodes`) via pure 4D TC GEMMs (`B02/B06`)."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    n_nodes = int(tree.n_nodes)
    if n_nodes == 0 or q_len == 0 or int(max_nodes) < 1:
        return None
    h_kv, dt, dev = int(tree.k_mean.size(1)), tree.k_mean.dtype, q_sc.device
    g_rep, gamma_d, tiny_f = h_q // h_kv, higham_gamma_v80(d_h, dt), float(torch.finfo(dt).tiny)
    z0 = torch.zeros((), device=dev, dtype=dt)

    q_start, q_end = cover.q_start, cover.q_end
    t0_first, t0_last = (q_start // 16) * 16, ((q_end - 1) // 16) * 16
    p_hi_chunk = max(0, (t0_last + 16 - cover.local_window - tree.sink_len) // tree.page_size)
    n_act_chunk = compact_tree_slots_v80(p_hi_chunk)
    if n_act_chunk > int(max_nodes):
        return None

    nid_to_slot = torch.zeros((n_nodes,), device=dev, dtype=torch.int64)
    if n_act_chunk == 0:
        z_out = torch.zeros((b_sz, h_q, q_len, 1), device=dev, dtype=dt)
        c_out = torch.ones((b_sz, h_q, q_len, 1), device=dev, dtype=torch.bool)
        return z_out, z_out.clone(), z_out.clone(), z_out.clone(), z_out.clone(), c_out, nid_to_slot

    c_ids, c_val, c_offs = _active_level_layout_v80(p_hi_chunk, tree, dev)
    slot_ar = torch.arange(n_act_chunk, device=dev, dtype=torch.int64)
    nid_to_slot.scatter_(0, torch.where(c_val, c_ids, torch.zeros_like(c_ids)), torch.where(c_val, slot_ar, 0))
    del c_ids, c_val, slot_ar

    lo_out = torch.zeros((b_sz, h_q, q_len, n_act_chunk), device=dev, dtype=dt)
    hi_out, w_out = torch.zeros_like(lo_out), torch.zeros_like(lo_out)
    bx_out, bx_err_out = torch.zeros_like(lo_out), torch.zeros_like(lo_out)
    const_out = torch.ones((b_sz, h_q, q_len, n_act_chunk), device=dev, dtype=torch.bool)
    k_abs_all = torch.maximum(tree.k_min.abs(), tree.k_max.abs())

    for t0 in range(t0_first, q_end, 16):
        p_hi_t = max(0, (t0 + 16 - cover.local_window - tree.sink_len) // tree.page_size)
        if p_hi_t == 0:
            continue
        s0, s1 = max(t0, q_start), min(t0 + 16, q_end)
        r0, r1, a0, a1 = s0 - q_start, s1 - q_start, s0 - t0, s1 - t0
        t_ids, t_val, _ = _active_level_layout_v80(p_hi_t, tree, dev)
        t_to_c = torch.cat([
            c_offs[lv] + torch.arange(p_hi_t >> lv, device=dev, dtype=torch.int64)
            for lv in range(len(c_offs)) if (p_hi_t >> lv) > 0
        ])
        n_act_t = int(t_ids.size(0))

        q_tile = torch.zeros((b_sz, h_q, 16, d_h), device=dev, dtype=dt)
        q_tile[:, :, a0:a1, :] = q_sc[:, :, r0:r1, :].to(dt)
        q_abs = q_tile.abs()
        is_zero_q = q_abs[:, :, a0:a1, :].amax(dim=-1, keepdim=True) == 0.0
        q_norm = _safe_l2_norm_v80(q_tile[:, :, a0:a1, :], dim=-1, keepdim=True)

        def _mm4(
            q_in: Tensor, k_src: Tensor, _ids: Tensor = t_ids, _val: Tensor = t_val,
            _na: int = n_act_t, _a0: int = a0, _a1: int = a1,
        ) -> Tensor:
            k_sel = torch.where(_val.reshape(1, 1, _na, 1), k_src.index_select(2, _ids), z0)
            q4 = q_in.reshape(b_sz, h_kv, g_rep * 16, d_h)
            return torch.matmul(q4, k_sel.transpose(-1, -2)).reshape(b_sz, h_q, 16, _na)[:, :, _a0:_a1, :]

        q_nz = (q_tile != 0.0).to(dt)
        nnz_pos = _mm4(q_nz, (k_abs_all != 0.0).to(dt)) > 0.5
        const_on_q = _mm4(q_nz, (tree.k_min != tree.k_max).to(dt)) < 0.5
        del q_nz
        const_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, const_on_q)
        exact_zero = is_zero_q | (~nnz_pos)
        err_floor = torch.where(nnz_pos, torch.full_like(nnz_pos, tiny_f, dtype=dt), z0)
        del nnz_pos

        bar_x = _mm4(q_tile, tree.k_mean)
        bx_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, bar_x)
        bx_err = gamma_d * _mm4(q_abs, tree.k_mean.abs()) + err_floor
        bx_err_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, torch.where(exact_zero, z0, bx_err))
        box_err = gamma_d * _mm4(q_abs, k_abs_all) + err_floor
        del q_abs, err_floor

        rad_t = torch.where(t_val.reshape(1, 1, n_act_t), tree.radius.index_select(2, t_ids), z0)
        ct_t = torch.where(t_val.reshape(1, 1, n_act_t), tree.is_exact_const.index_select(2, t_ids), True)
        rad_g = (rad_t.repeat_interleave(g_rep, dim=1) if g_rep > 1 else rad_t).unsqueeze(2)
        const_g = (ct_t.repeat_interleave(g_rep, dim=1) if g_rep > 1 else ct_t).unsqueeze(2) | const_on_q
        ball_half = q_norm * rad_g * (1.0 + gamma_d) + bx_err
        del rad_t, ct_t, rad_g, const_on_q

        q_p, q_n = F.relu(q_tile), -F.relu(-q_tile)
        del q_tile
        l_box = _mm4(q_p, tree.k_min) + _mm4(q_n, tree.k_max)
        lo_g = torch.minimum(torch.maximum(l_box - box_err, bar_x - ball_half), bar_x)
        lo_s = torch.where(exact_zero, bar_x, torch.where(const_g, bar_x - bx_err, lo_g))
        del l_box, lo_g
        u_box = _mm4(q_p, tree.k_max) + _mm4(q_n, tree.k_min)
        del q_p, q_n
        hi_g = torch.maximum(torch.minimum(u_box + box_err, bar_x + ball_half), bar_x)
        hi_s = torch.where(exact_zero, bar_x, torch.where(const_g, bar_x + bx_err, hi_g))
        del u_box, hi_g, box_err, bx_err, ball_half, const_g, bar_x
        lo_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, lo_s)
        hi_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, hi_s)
        w_out[:, :, r0:r1, :].index_copy_(-1, t_to_c, torch.where(exact_zero, z0, (hi_s - lo_s).clamp_min(0.0)))
        del lo_s, hi_s, exact_zero
    return lo_out, hi_out, w_out, bx_out, bx_err_out, const_out, nid_to_slot
