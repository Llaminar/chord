# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 Width-vs-Compute Rate-Distortion Sweep, Geometry Drivers & GPU Correlations.

Pure-PyTorch GPU-native implementation (zero NumPy, zero ``torch.linalg``, zero ``[B, H, T, T]``):
- ``compute_head_geometry_drivers_v80``: scale-invariant effective rank (``r_eff``, ``kv_r90``), zero-drift
  masked temporal Hölder exponent ``beta``, cell-local dyadic doubling dimension ``d_eff``, and ``m_outlier``.
- ``sweep_layer_rate_distortion_v80``: sweeps ``B in budgets`` on strictly sub-quadratic ``Q_s < T`` queries
  across ``P0/P1/P2`` with O(1)-dispatch page-gathered fitted score evaluation (`F04`, `F10`, `F13`, `F14`).
- ``fit_rate_distortion_laws_v80``: post-clamp constrained log-log OLS for single ``c * B^{-alpha}`` AND
  two-phase ``c * (B - m)^{-alpha}`` laws (returning ``c=0, r2=0`` on zero curves & ``r2=0`` on increasing).
- ``compute_gpu_correlations_v80``: scale-invariant pure-GPU Pearson ``r`` and tie-aware Spearman ``rho``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from chord_v80.adaptive_compute.basis_probes import _pca_normalized_spectrum_v80
from chord_v80.adaptive_compute.metadata_and_ledger import _normalize_needle_spec_v80
from chord_v80.adaptive_compute.peel_and_priority import (
    PeeledDyadicTreeV80,
    PriorityFrontierV80,
    _device_vec_f64,
    _safe_l2_norm,
    build_peeled_dyadic_tree_v80,
    select_priority_frontier_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    PerQueryCoverV80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_fitted_score_v80,
)

__all__ = [
    "DEFAULT_RD_BUDGETS_V80",
    "_build_sampled_cover_v80",
    "_eval_fitted_scores_on_tokens_v80",
    "_exact_prefix_bounds_for_indices_v80",
    "compute_gpu_correlations_v80",
    "compute_head_geometry_drivers_v80",
    "fit_rate_distortion_laws_v80",
    "sweep_layer_rate_distortion_v80",
]

DEFAULT_RD_BUDGETS_V80: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _ols_slope_intercept_r2(x: Tensor, y: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form vectorized OLS ``y ≈ intercept + slope * x`` along last dim (zero ``torch.linalg``)."""
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    m = torch.ones_like(yf) if mask is None else mask.to(torch.float64)
    n = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mx = (xf * m).sum(dim=-1, keepdim=True) / n
    my = (yf * m).sum(dim=-1, keepdim=True) / n
    dx = (xf - mx) * m
    dy = (yf - my) * m
    sxx = (dx * dx).sum(dim=-1)
    sxy = (dx * dy).sum(dim=-1)
    syy = (dy * dy).sum(dim=-1)
    slope = torch.where(sxx > 1.0e-24, sxy / sxx.clamp_min(1.0e-24), torch.zeros_like(sxx))
    intercept = my.squeeze(-1) - slope * mx.squeeze(-1)
    pred = intercept.unsqueeze(-1) + slope.unsqueeze(-1) * xf
    ss_res = (((yf - pred) * m) ** 2).sum(dim=-1)
    r2 = torch.where(
        syy > 1.0e-24,
        (1.0 - ss_res / syy.clamp_min(1.0e-24)).clamp(0.0, 1.0),
        torch.where(ss_res <= 1.0e-20, torch.ones_like(syy), torch.zeros_like(syy)),
    )
    return slope, intercept, r2


def _fit_nonneg_decay_ols(x_log: Tensor, y_log: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Constrained non-increasing log-log OLS ``log y ≈ log c - alpha * log x`` with ``alpha >= 0`` (F06)."""
    xf = x_log.to(torch.float64)
    yf = y_log.to(torch.float64)
    m = mask.to(torch.float64)
    n_pts = mask.to(torch.int64).sum(dim=-1)
    has_fit = n_pts >= 2
    n = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mx = (xf * m).sum(dim=-1, keepdim=True) / n
    my = (yf * m).sum(dim=-1, keepdim=True) / n
    dx = (xf - mx) * m
    dy = (yf - my) * m
    sxx = (dx * dx).sum(dim=-1)
    sxy = (dx * dy).sum(dim=-1)
    syy = (dy * dy).sum(dim=-1)
    sl_raw = torch.where(sxx > 1.0e-24, sxy / sxx.clamp_min(1.0e-24), torch.zeros_like(sxx))
    alpha = (-sl_raw).clamp_min(0.0)
    # Recompute constrained intercept & R^2 AFTER clamping alpha >= 0!
    ic_c = my.squeeze(-1) + alpha * mx.squeeze(-1)
    pred_c = ic_c.unsqueeze(-1) - alpha.unsqueeze(-1) * xf
    ss_res = (((yf - pred_c) * m) ** 2).sum(dim=-1)
    r2_raw = torch.where(
        syy > 1.0e-24,
        (1.0 - ss_res / syy.clamp_min(1.0e-24)).clamp(0.0, 1.0),
        torch.where(ss_res <= 1.0e-20, torch.ones_like(syy), torch.zeros_like(syy)),
    )
    c_val = torch.where(has_fit, torch.exp(ic_c.clamp(-50.0, 50.0)), torch.zeros_like(ic_c))
    alpha_out = torch.where(has_fit, alpha, torch.zeros_like(alpha))
    r2_out = torch.where(has_fit, r2_raw, torch.zeros_like(r2_raw))
    return c_val, alpha_out, r2_out


def _build_sampled_cover_v80(
    q_indices: Tensor,
    *,
    local_window: int,
    tree: PeeledDyadicTreeV80,
) -> PerQueryCoverV80:
    """Build exact strictly-causal disjoint dyadic cover for arbitrary sampled query positions ``q_indices``."""
    lw = int(local_window)
    if lw < 0:
        raise ValueError(f"local_window must be >= 0 (strict causality); got {lw}")
    dev = q_indices.device
    q_len = int(q_indices.numel())
    p_sz, s_len = tree.page_size, tree.sink_len
    f_init = max(1, tree.num_levels)
    rem_len = (q_indices - lw + 1 - s_len).clamp_min(0)
    p_hi_q = (rem_len // p_sz).clamp_max(tree.n_leaves_valid)

    r_cur = p_hi_q.clone()
    node_cols: list[Tensor] = []
    valid_cols: list[Tensor] = []
    for lv in range(tree.num_levels):
        off_l = tree.level_offsets[lv]
        emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        node_cols.append(torch.where(emit_r, off_l + r_dec, torch.zeros_like(r_cur)))
        valid_cols.append(emit_r)
        r_cur = torch.where(emit_r, r_dec, r_cur) >> 1

    init_nodes = (
        torch.stack(node_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=dev, dtype=torch.int64)
    )
    init_valid = (
        torch.stack(valid_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=dev, dtype=torch.bool)
    )
    return PerQueryCoverV80(
        q_start=0, q_end=q_len, page_size=p_sz, sink_len=s_len, local_window=lw,
        f_init=f_init, p_hi_q=p_hi_q, init_nodes=init_nodes, init_valid=init_valid,
    )


def _exact_prefix_bounds_for_indices_v80(
    q_sc: Tensor, k: Tensor, q_indices: Tensor, cover: PerQueryCoverV80
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact certified FP64 lower logZ over sink + local window for arbitrary sampled query positions."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep, dev, dt = h_q // h_kv, q_sc.device, torch.float64
    gamma_d = higham_gamma_v80(d_h, dt)
    q_dt, k_dt = q_sc.to(dt), k.to(dt)
    q_abs, k_abs = q_dt.abs(), k_dt.abs()

    def _masked_lse(sc: Tensor, m: Tensor) -> Tensor:
        has = m.any(dim=-1)
        sc_m = torch.where(m, sc, torch.full_like(sc, -float("inf")))
        mx = torch.where(has, sc_m.amax(dim=-1), torch.zeros_like(sc[..., 0]))
        sm = torch.where(m, torch.exp((sc_m - mx.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
        return torch.where(has, mx + torch.log(sm.clamp_min(1.0e-300)), torch.full_like(mx, -float("inf")))

    lse_ex = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=dt)
    lse_low, rem_max = torch.full_like(lse_ex, -float("inf")), torch.full_like(lse_ex, -float("inf"))
    s_eff = min(cover.sink_len, t_len)
    if s_eff > 0 and q_len > 0:
        ks, ksa = k_dt[:, :, :s_eff, :], k_abs[:, :, :s_eff, :]
        if g_rep > 1:
            ks, ksa = ks.repeat_interleave(g_rep, dim=1), ksa.repeat_interleave(g_rep, dim=1)
        # Per-query M=1 GEMV ([B,H,Q,1,D] @ [B,H,1,D,S]) guarantees Q-invariant bit-identical FP64 reductions (R8-01!)
        sc_s = torch.matmul(q_dt.unsqueeze(3), ks.unsqueeze(2).transpose(-1, -2)).squeeze(3)
        er_s = gamma_d * torch.matmul(q_abs.unsqueeze(3), ksa.unsqueeze(2).transpose(-1, -2)).squeeze(3)
        kp = torch.arange(s_eff, device=dev, dtype=torch.int64)
        ms = (kp[None, :] <= q_indices[:, None]).reshape(1, 1, q_len, s_eff)
        lse_ex, lse_low = _masked_lse(sc_s, ms), _masked_lse(sc_s - er_s, ms)

    loc_span = min(cover.local_window + cover.page_size, max(0, t_len - s_eff))
    if loc_span > 0 and q_len > 0 and t_len > 0:
        win_s = torch.where(
            cover.p_hi_q > 0, cover.sink_len + cover.p_hi_q * cover.page_size, torch.full_like(q_indices, s_eff)
        )
        offs_l = torch.arange(loc_span, device=dev, dtype=torch.int64)[None, :]
        q_step = min(32, max(1, t_len - 1)) if t_len > 1 else 1
        for q0 in range(0, q_len, q_step):
            q1 = min(q_len, q0 + q_step)
            ql = q1 - q0
            k_idx = win_s[q0:q1, None] + offs_l
            k_ok = (k_idx >= s_eff) & (k_idx < t_len) & (k_idx <= q_indices[q0:q1, None])
            k_safe = k_idx.clamp(0, t_len - 1).reshape(-1)
            kl = k_dt.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            kla = k_abs.index_select(2, k_safe).reshape(b_sz, h_kv, ql, loc_span, d_h)
            if g_rep > 1:
                kl, kla = kl.repeat_interleave(g_rep, dim=1), kla.repeat_interleave(g_rep, dim=1)
            sc_r = torch.matmul(q_dt[:, :, q0:q1, :].unsqueeze(3), kl.transpose(-1, -2)).squeeze(3)
            er_r = gamma_d * torch.matmul(q_abs[:, :, q0:q1, :].unsqueeze(3), kla.transpose(-1, -2)).squeeze(3)
            mr = k_ok.reshape(1, 1, ql, loc_span)
            lse_ex[:, :, q0:q1] = logaddexp_safe_v80(lse_ex[:, :, q0:q1], _masked_lse(sc_r, mr))
            lse_low[:, :, q0:q1] = logaddexp_safe_v80(lse_low[:, :, q0:q1], _masked_lse(sc_r - er_r, mr))
    return lse_ex, lse_low, rem_max


@torch.no_grad()
def _eval_fitted_scores_on_tokens_v80(
    x_scores: Tensor,          # [B, H_q, Q_s, T] float64
    causal: Tensor,            # [1, 1, Q_s, T] bool
    tree: PeeledDyadicTreeV80,
    fr: PriorityFrontierV80,
) -> Tensor:
    """Vectorized O(1)-dispatch per-token minimax fitted score vector ``y_j`` (F14 fix)."""
    b_sz, h_q, _, t_len = (int(x_scores.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    dev = x_scores.device
    n_leaves = tree.n_leaves_valid
    f_cnt = int(fr.closed_nodes.size(-1))
    if n_leaves <= 0 or f_cnt <= 0 or t_len <= 0:
        return x_scores.clone()

    k_pos = torch.arange(t_len, device=dev, dtype=torch.int64)
    in_rem = (k_pos >= tree.sink_len) & (k_pos < tree.sink_len + n_leaves * tree.page_size)
    tok_page = torch.where(in_rem, (k_pos - tree.sink_len) // tree.page_size, torch.zeros_like(k_pos))

    peel_cnt = torch.zeros((b_sz, h_kv, t_len + 1), device=dev, dtype=torch.int64)
    if tree.m_out > 0:
        o_pos = torch.where(
            tree.outlier_valid, tree.outlier_idx.clamp(0, t_len - 1), torch.full_like(tree.outlier_idx, t_len)
        )
        peel_cnt.scatter_add_(2, o_pos, tree.outlier_valid.to(torch.int64))
    peel_tok = peel_cnt[:, :, :t_len] > 0
    not_peel = ~(peel_tok.repeat_interleave(g_rep, dim=1) if g_rep > 1 else peel_tok).unsqueeze(2)

    nid = fr.closed_nodes.clamp(0, tree.n_nodes - 1)
    sp = tree.node_start[nid]
    ep = tree.node_start[nid] + (1 << tree.node_level[nid])
    pg_ar = torch.arange(n_leaves, device=dev, dtype=torch.int64).reshape(1, 1, 1, 1, n_leaves)
    q_s = int(x_scores.size(2))
    # Chunk along Q so [B, H_q, qs, f_cnt, n_leaves] stays <= 16 MiB (kills 1.815 GiB Stage 1C tensor; F13!)
    bytes_per_q = max(1, b_sz * h_q * f_cnt * n_leaves * 8)
    q_step = max(1, (16 * 1024 * 1024) // bytes_per_q)
    pg_closed = torch.empty((b_sz, h_q, q_s, n_leaves), device=dev, dtype=torch.bool)
    pg_lo = torch.empty((b_sz, h_q, q_s, n_leaves), device=dev, dtype=torch.float64)
    pg_w = torch.empty((b_sz, h_q, q_s, n_leaves), device=dev, dtype=torch.float64)
    for q0 in range(0, q_s, q_step):
        q1 = min(q_s, q0 + q_step)
        in_pg = fr.closed_valid[:, :, q0:q1, :].unsqueeze(-1) & (pg_ar >= sp[:, :, q0:q1, :].unsqueeze(-1)) & (
            pg_ar < ep[:, :, q0:q1, :].unsqueeze(-1)
        )
        pg_closed[:, :, q0:q1, :] = in_pg.any(dim=-2)
        lo_q = fr.closed_lo[:, :, q0:q1, :].to(torch.float64).unsqueeze(-1)
        w_q = fr.closed_width[:, :, q0:q1, :].to(torch.float64).unsqueeze(-1)
        # Mask invalid slots with torch.where BEFORE summing (kills 0*NaN invalid-slot leak; F01!)
        pg_lo[:, :, q0:q1, :] = torch.where(in_pg, lo_q, torch.zeros_like(lo_q)).sum(dim=-2)
        pg_w[:, :, q0:q1, :] = torch.where(in_pg, w_q, torch.zeros_like(w_q)).sum(dim=-2)

    tok_closed = pg_closed.index_select(-1, tok_page) & in_rem.reshape(1, 1, 1, t_len) & not_peel & causal
    tok_lo = pg_lo.index_select(-1, tok_page)
    tok_w = pg_w.index_select(-1, tok_page)
    y_fit = minimax_fitted_score_v80(tok_lo, tok_w, x_scores)
    return torch.where(tok_closed, y_fit, x_scores)


@torch.no_grad()
def compute_head_geometry_drivers_v80(
    k: Tensor,
    *,
    sink_len: int = 4,
    page_size: int = 16,
    drift_deltas: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    outlier_z_thresh: float = 3.0,
    n_sweeps: int | None = None,
) -> dict[str, Tensor]:
    """Compute scale-invariant per-KV-head intrinsic geometry drivers purely on GPU (F06 fixes).

    Returns ``dict[str, Tensor]`` of shape ``[H_kv]`` (float64):
    ``r_eff``, ``kv_r90``, ``beta_holder``, ``d_eff_doubling``, ``m_outlier``.
    """
    if k.ndim != 4:
        raise ValueError(f"Expected 4D K [B, H_kv, T, D]; got {tuple(k.shape)}")
    _, h_kv, t_len, d_h = (int(k.size(s)) for s in range(4))
    dev = k.device

    # 1. Scale-invariant effective rank r_eff & kv_r90 from normalized spectrum (invariant across 1e-200..1e200; F06!)
    evals_n, sk_max, _ = _pca_normalized_spectrum_v80(k, sink_len=sink_len, n_sweeps=n_sweeps)
    e_max = evals_n.amax(dim=-1, keepdim=True)
    has_var = (sk_max.squeeze(-1) > 0.0) & (e_max.squeeze(-1) > 0.0)
    e_n = evals_n / torch.where(e_max > 0.0, e_max, torch.ones_like(e_max))
    e_sum = e_n.sum(dim=-1)
    e_sq = e_n.square().sum(dim=-1)
    r_eff = torch.where(has_var, (e_sum * e_sum) / e_sq.clamp_min(1.0e-30), torch.zeros_like(e_sum))
    cum_frac = torch.cumsum(e_n, dim=-1) / e_sum.clamp_min(1.0e-30).unsqueeze(-1)
    kv_r90 = torch.where(
        has_var,
        ((cum_frac < (0.90 - 1.0e-12)).to(torch.float64).sum(dim=-1) + 1.0).clamp_max(float(d_h)),
        torch.zeros_like(e_sum),
    )

    # 2. Temporal key-drift Hölder exponent beta with zero-drift masking
    valid_deltas = [int(dl) for dl in drift_deltas if 1 <= int(dl) < t_len]
    if len(valid_deltas) >= 2:
        k64 = k.to(torch.float64)
        drifts: list[Tensor] = []
        for dl in valid_deltas:
            diff_n = _safe_l2_norm(k64[:, :, dl:, :] - k64[:, :, :-dl, :], dim=-1)
            drifts.append(diff_n.mean(dim=(0, 2)))
        drift_mat = torch.stack(drifts, dim=-1)
        max_dr = drift_mat.amax(dim=-1, keepdim=True)
        dr_ok = drift_mat > (1.0e-12 * max_dr)
        enough_dr = (max_dr.squeeze(-1) > 0.0) & (dr_ok.to(torch.int64).sum(dim=-1) >= 2)
        log_d = torch.log(_device_vec_f64(valid_deltas, dev)).unsqueeze(0).expand(h_kv, -1)
        beta_raw, _, _ = _ols_slope_intercept_r2(log_d, torch.log(drift_mat.clamp_min(1.0e-300)), mask=dr_ok)
        beta_holder = torch.where(enough_dr, beta_raw, torch.zeros_like(beta_raw))
    else:
        beta_holder = torch.zeros((h_kv,), device=dev, dtype=torch.float64)

    # 3. Cell-local dyadic doubling dimension d_eff from cell box diameter ||k_max - k_min||_2 across levels
    v_dummy = torch.zeros_like(k)
    tree = build_peeled_dyadic_tree_v80(k, v_dummy, sink_len=sink_len, page_size=page_size, m_out=0)
    if tree.num_levels >= 2 and tree.n_leaves_valid >= 2:
        lvl_diams: list[Tensor] = []
        for lv in range(tree.num_levels):
            off = tree.level_offsets[lv]
            nc = tree.n_leaves_pow2 >> lv
            span_lv = tree.k_max[:, :, off : off + nc, :] - tree.k_min[:, :, off : off + nc, :]
            d_lv = _safe_l2_norm(span_lv, dim=-1)
            c_lv = (tree.counts[:, :, off : off + nc] > 0.0).to(torch.float64)
            mean_d = (d_lv * c_lv).sum(dim=(0, 2)) / c_lv.sum(dim=(0, 2)).clamp_min(1.0)
            lvl_diams.append(mean_d)
        diam_mat = torch.stack(lvl_diams, dim=-1)
        max_dm = diam_mat.amax(dim=-1, keepdim=True)
        dm_ok = diam_mat > (1.0e-12 * max_dm)
        enough_dm = (max_dm.squeeze(-1) > 0.0) & (dm_ok.to(torch.int64).sum(dim=-1) >= 2)
        x_lv = torch.arange(tree.num_levels, device=dev, dtype=torch.float64).unsqueeze(0).expand(h_kv, -1)
        slope_lv, _, _ = _ols_slope_intercept_r2(x_lv, torch.log2(diam_mat.clamp_min(1.0e-300)), mask=dm_ok)
        d_eff_doubling = torch.where(
            enough_dm & (slope_lv > 1.0e-6),
            (1.0 / slope_lv.clamp_min(1.0e-6)).clamp_max(float(d_h) * 4.0),
            torch.zeros_like(slope_lv),
        )
    else:
        d_eff_doubling = torch.zeros((h_kv,), device=dev, dtype=torch.float64)

    # 4. Scale-invariant outlier sparsity m_outlier relative to strictly-causal sink center (1e±200 safe; F06!)
    s_eff = min(max(0, int(sink_len)), t_len)
    if t_len > s_eff:
        k_rem = k[:, :, s_eff:, :].to(torch.float64)
        dist = _safe_l2_norm(k_rem - tree.z_ref.unsqueeze(2), dim=-1)
        d_max = dist.amax(dim=-1, keepdim=True)
        dn = dist / torch.where(d_max > 0.0, d_max, torch.ones_like(d_max))
        mu_d = dn.mean(dim=-1, keepdim=True)
        sd_d = dn.std(dim=-1, keepdim=True, unbiased=False)
        is_out = (d_max > 0.0) & (dn > (mu_d + float(outlier_z_thresh) * sd_d)) & (sd_d > 0.0)
        m_outlier = is_out.to(torch.float64).sum(dim=-1).mean(dim=0)
    else:
        m_outlier = torch.zeros((h_kv,), device=dev, dtype=torch.float64)

    return {
        "r_eff": r_eff, "kv_r90": kv_r90, "beta_holder": beta_holder,
        "d_eff_doubling": d_eff_doubling, "m_outlier": m_outlier,
    }


@torch.no_grad()
def sweep_layer_rate_distortion_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    budgets: Sequence[int] = DEFAULT_RD_BUDGETS_V80,
    priority_mode: str = "P1",
    m_out: int = 0,
    sink_len: int = 4,
    page_size: int = 16,
    local_window: int = 64,
    sample_q: int = 64,
    needle_positions: Tensor | None = None,
    needle_mask: Tensor | None = None,
    z_ref: Tensor | None = None,
    outlier_tau: Tensor | None = None,
) -> dict[str, Tensor]:
    """Sweep split budget ``B in budgets`` on ``Q_s < T`` sampled queries (zero ``[B, H, T, T]`` allocations)."""
    lw = int(local_window)
    if lw < 0:
        raise ValueError(f"local_window must be >= 0 (strict causality); got {lw}")
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    b_list = [max(0, int(b)) for b in budgets]
    k_b = len(b_list)
    if k_b == 0:
        raise ValueError("budgets must be non-empty")

    # Strictly sub-quadratic q_s < t_len (when t_len > 1) & final query t_len - 1 when q_s == 1 (F04, F13)!
    q_s = min(max(1, int(sample_q)), max(1, t_len - 1)) if t_len > 1 else 1
    q_lo = min(max(0, int(sink_len) + lw), max(0, t_len - 1))
    if q_s == 1:
        q_idx = torch.full((1,), max(0, t_len - 1), device=dev, dtype=torch.int64)
    elif t_len - q_lo >= q_s:
        q_idx = torch.linspace(q_lo, t_len - 1, steps=q_s, device=dev).round().to(torch.int64)
    else:
        q_idx = torch.linspace(0, max(0, t_len - 1), steps=q_s, device=dev).round().to(torch.int64)

    scale_f = 1.0 / math.sqrt(float(d_h))
    q_sub = q.index_select(2, q_idx)
    q_sc = q_sub.to(torch.float64) * scale_f
    k64 = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float64)
    v64 = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(torch.float64)

    k_pos = torch.arange(t_len, device=dev, dtype=torch.int64)
    causal = (k_pos[None, :] <= q_idx[:, None]).reshape(1, 1, q_s, t_len)
    x_scores = torch.matmul(q_sc, k64.transpose(-1, -2))
    x_masked = torch.where(causal, x_scores, torch.full_like(x_scores, -float("inf")))
    lse_dense = torch.logsumexp(x_masked, dim=-1)
    p_dense = torch.softmax(x_masked, dim=-1)
    o_dense = torch.matmul(p_dense, v64)

    tree = build_peeled_dyadic_tree_v80(
        k, v, sink_len=sink_len, page_size=page_size, m_out=m_out, z_ref=z_ref, outlier_tau=outlier_tau
    )
    cover = _build_sampled_cover_v80(q_idx, local_window=lw, tree=tree)
    ex_bounds = _exact_prefix_bounds_for_indices_v80(q_sc, k, q_idx, cover)

    nd_mask_4d: Tensor | None = None
    p_nd: Tensor | None = None
    has_nd: Tensor | None = None
    if needle_mask is not None:
        nm_b = _normalize_needle_spec_v80(needle_mask, b_sz, t_len, dev, require_bool=True)
        nd_mask_4d = nm_b.reshape(b_sz, 1, 1, t_len) & causal
    elif needle_positions is not None:
        nm_p = _normalize_needle_spec_v80(needle_positions, b_sz, t_len, dev, require_bool=False)
        nd_mask_4d = nm_p.reshape(b_sz, 1, 1, t_len) & causal
    if nd_mask_4d is not None:
        p_nd = torch.where(nd_mask_4d, p_dense, torch.zeros_like(p_dense)).sum(dim=-1)
        has_nd = p_nd > 1.0e-12

    out_shape = (h_q, k_b)
    d_max_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    d_mean_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    cert_w_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    kl_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    tv_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    lse_err_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    o_err_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    tight_t = torch.zeros(out_shape, device=dev, dtype=torch.float64)
    nd_ret_t = torch.ones(out_shape, device=dev, dtype=torch.float64)
    base_w_contrib = torch.zeros((b_sz, h_q, q_s, cover.f_init), device=dev, dtype=torch.float64)

    for bi, b_val in enumerate(b_list):
        fr = select_priority_frontier_v80(
            q_sc, k, tree, cover, b_open=b_val, priority_mode=priority_mode,
            q_positions=q_idx, exact_prefix_bounds=ex_bounds,
        )
        if bi == 0:
            base_w_contrib = fr.closed_w_contrib

        y_scores = _eval_fitted_scores_on_tokens_v80(x_scores, causal, tree, fr)
        y_masked = torch.where(causal, y_scores, torch.full_like(y_scores, -float("inf")))
        lse_y = torch.logsumexp(y_masked, dim=-1)
        p_y = torch.softmax(y_masked, dim=-1)
        o_y = torch.matmul(p_y, v64)

        log_p = torch.where(causal, x_masked - lse_dense.unsqueeze(-1), torch.zeros_like(x_masked))
        log_q = torch.where(causal, y_masked - lse_y.unsqueeze(-1), torch.zeros_like(y_masked))
        kl_row = (p_dense * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        tv_row = 0.5 * (p_y - p_dense).abs().sum(dim=-1)
        lse_row = (lse_y - lse_dense).abs()
        o_row = _safe_l2_norm(o_y - o_dense, dim=-1)

        d_max_t[:, bi] = fr.d_max.mean(dim=(0, 2))
        d_mean_t[:, bi] = fr.d_mean.mean(dim=(0, 2))
        cert_w_t[:, bi] = fr.certified_w.mean(dim=(0, 2))
        kl_t[:, bi] = kl_row.mean(dim=(0, 2))
        tv_t[:, bi] = tv_row.mean(dim=(0, 2))
        lse_err_t[:, bi] = lse_row.mean(dim=(0, 2))
        o_err_t[:, bi] = o_row.mean(dim=(0, 2))
        tight_t[:, bi] = (2.0 * cert_w_t[:, bi]) / kl_t[:, bi].clamp_min(1.0e-12)

        if nd_mask_4d is not None and p_nd is not None and has_nd is not None:
            q_nd = torch.where(nd_mask_4d, p_y, torch.zeros_like(p_y)).sum(dim=-1)
            ratio_nd = torch.where(has_nd, q_nd / p_nd.clamp_min(1.0e-12), torch.ones_like(p_nd))
            cnt_nd = has_nd.to(torch.float64).sum(dim=(0, 2)).clamp_min(1.0)
            nd_ret_t[:, bi] = torch.where(has_nd, ratio_nd, torch.zeros_like(ratio_nd)).sum(dim=(0, 2)) / cnt_nd

    return {
        "d_max": d_max_t, "d_mean": d_mean_t, "certified_w": cert_w_t,
        "kl_head": kl_t, "tv_head": tv_t, "lse_err": lse_err_t, "o_err": o_err_t,
        "cert_tightness": tight_t, "needle_retention": nd_ret_t, "base_w_contrib": base_w_contrib,
    }


@torch.no_grad()
def fit_rate_distortion_laws_v80(
    budgets: Sequence[int],
    curve_vals: Tensor,
    *,
    spike_candidates: Sequence[int] = (0, 1, 2, 4, 8, 16, 32),
) -> dict[str, Tensor]:
    """Fit constrained single ``c * B^{-alpha}`` AND two-phase ``c * (B - m)^{-alpha}`` laws on GPU (F06)."""
    b_t = _device_vec_f64(budgets, curve_vals.device)
    if int(b_t.numel()) != int(curve_vals.size(-1)) or int(b_t.numel()) < 2:
        raise ValueError(f"Expected >= 2 budgets matching curve last dim; got {len(budgets)} vs {curve_vals.size(-1)}")
    y = curve_vals.to(torch.float64)
    lead_shape = y.shape[:-1]
    # Scale-normalize by per-curve max so tiny curves (e.g. W=1e-20/B) fit accurately (F07!)
    y_max = y.amax(dim=-1, keepdim=True)
    has_pos = y_max > 0.0
    y_norm = y / torch.where(has_pos, y_max, torch.ones_like(y_max))
    pos_b = b_t > 0.0
    pos_y = has_pos & (y_norm > 1.0e-15)
    mask0 = pos_b.expand_as(y) & pos_y
    x0 = torch.log(b_t.clamp_min(1.0)).expand_as(y)
    ly = torch.log(y_norm.clamp_min(1.0e-15))
    c_n0, alpha_single, r2_0 = _fit_nonneg_decay_ols(x0, ly, mask0)
    c_single = c_n0 * y_max.squeeze(-1)

    best_r2 = r2_0.clone()
    best_m = torch.zeros(lead_shape, device=y.device, dtype=torch.float64)
    best_c = c_single.clone()
    best_alpha = alpha_single.clone()

    for m_val in spike_candidates:
        mf = float(m_val)
        if mf <= 0.0:
            continue
        shifted = b_t - mf
        valid_pts = (shifted > 0.0).expand_as(y) & pos_y
        enough = valid_pts.to(torch.int64).sum(dim=-1) >= 3
        xm = torch.log(shifted.clamp_min(1.0)).expand_as(y)
        cm_n, am, r2m = _fit_nonneg_decay_ols(xm, ly, valid_pts)
        cm = cm_n * y_max.squeeze(-1)
        # Fair same-subset baseline so dropping noisy early points alone cannot win!
        _, _, r2_single_tail = _fit_nonneg_decay_ols(x0, ly, valid_pts)
        better = enough & (r2m > r2_single_tail + 1.0e-6) & (r2m > best_r2 + 1.0e-9)
        best_r2 = torch.where(better, r2m, best_r2)
        best_m = torch.where(better, torch.full_like(best_m, mf), best_m)
        best_c = torch.where(better, cm, best_c)
        best_alpha = torch.where(better, am, best_alpha)

    return {
        "single_c": c_single, "single_alpha": alpha_single, "single_r2": r2_0,
        "two_phase_m": best_m, "two_phase_c": best_c, "two_phase_alpha": best_alpha, "two_phase_r2": best_r2,
    }


def _mid_ranks_1d(x: Tensor) -> Tensor:
    """Pure-GPU exact average-rank (tie-aware) for 1D tensor without loops or ``nonzero``."""
    n = int(x.numel())
    dev = x.device
    if n == 0:
        return torch.zeros((0,), device=dev, dtype=torch.float64)
    ar = torch.arange(n, device=dev, dtype=torch.float64)
    ord_fwd = torch.argsort(x, dim=0, descending=False, stable=True)
    r_fwd = torch.empty((n,), device=dev, dtype=torch.float64)
    r_fwd.scatter_(0, ord_fwd, ar)

    x_rev = torch.flip(x, dims=(0,))
    ord_rev = torch.argsort(x_rev, dim=0, descending=False, stable=True)
    r_rev_flip = torch.empty((n,), device=dev, dtype=torch.float64)
    r_rev_flip.scatter_(0, ord_rev, ar)
    r_rev = torch.flip(r_rev_flip, dims=(0,))
    return 0.5 * (r_fwd + r_rev)


@torch.no_grad()
def compute_gpu_correlations_v80(x: Tensor, y: Tensor) -> dict[str, Tensor]:
    """Scale-invariant pure-GPU Pearson ``r`` and tie-aware Spearman ``rho`` (handles 1e-200 .. 1e200)."""
    xf = x.reshape(-1).to(torch.float64)
    yf = y.reshape(-1).to(torch.float64)
    if int(xf.numel()) != int(yf.numel()):
        raise ValueError(f"Mismatched correlation lengths: {xf.numel()} vs {yf.numel()}")
    if int(xf.numel()) < 2:
        z = torch.zeros((), device=xf.device, dtype=torch.float64)
        return {"pearson": z, "spearman": z}

    def _pearson(a: Tensor, b: Tensor) -> Tensor:
        da = a - a.mean()
        db = b - b.mean()
        sa = da.abs().amax()
        sb = db.abs().amax()
        has_v = (sa > 0.0) & (sb > 0.0)
        na = da / torch.where(sa > 0.0, sa, torch.ones_like(sa))
        nb = db / torch.where(sb > 0.0, sb, torch.ones_like(sb))
        denom = torch.sqrt((na * na).sum() * (nb * nb).sum())
        num = (na * nb).sum()
        return torch.where(
            has_v & (denom > 0.0), num / denom.clamp_min(1.0e-300), torch.zeros_like(denom)
        ).clamp(-1.0, 1.0)

    return {"pearson": _pearson(xf, yf), "spearman": _pearson(_mid_ranks_1d(xf), _mid_ranks_1d(yf))}
