# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2 Dual-Role / Regime-Switching Head Census & Pure-GPU Online Query-Gate Predictor (`#1396`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_to_hybrid.solvers import _pure_spd_cholesky_solve_device_f64
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

CANONICAL_FIRING_GRID_V80: tuple[tuple[float, float], ...] = (
    (0.10, 2.5),
    (0.20, 2.0),
    (0.35, 1.5),
)


@torch.no_grad()
def compute_regime_firing_grid_gpu_v80(
    m_peak8: Tensor,   # [B, H_q, T] exact remote top-8 peak mass
    h1_rem: Tensor,    # [B, H_q, T]
    *,
    grid: Sequence[tuple[float, float]] = CANONICAL_FIRING_GRID_V80,
) -> dict[str, dict[str, Tensor]]:
    """Compute token-level firing indicators `F_{l,h}(t)` & per-head rates across the 3-point sensitivity grid."""
    if m_peak8.shape != h1_rem.shape or m_peak8.ndim != 3:
        raise ValueError(
            f"m_peak8 and h1_rem must share 3D shape [B, H, T], got {tuple(m_peak8.shape)}/{tuple(h1_rem.shape)}"
        )
    out: dict[str, dict[str, Tensor]] = {}
    for th_m, th_h in grid:
        if th_m <= 0.0 or th_m > 1.0 or th_h <= 0.0:
            raise ValueError(f"Invalid firing threshold pair ({th_m}, {th_h})")
        fire = (m_peak8 >= float(th_m)) & (h1_rem <= float(th_h))
        rate = fire.to(torch.float64).mean(dim=(0, 2))
        out[f"m{th_m:.2f}_h{th_h:.1f}"] = {"fire_mask": fire, "fire_rate": rate}
    return out


def classify_4way_head_taxonomy_v80(
    domain_stats: Mapping[str, Mapping[str, float]],
    *,
    cond_kl_ratio: float | None = None,
    smooth_h1_min: float = 1.5,
) -> str:
    """Classify head `(l, h)` into Stage-2 classes (`#1396` §3, `B07`: exact 5x surge without unspec'd 2% floor)."""
    if not domain_stats:
        raise ValueError("domain_stats must be non-empty")
    fire_rates = {dom: float(rec["fire_rate"]) for dom, rec in domain_stats.items()}
    max_fire = max(fire_rates.values())
    prose_fire = fire_rates.get("prose", min(fire_rates.values()))
    non_prose_max = max((r for d, r in fire_rates.items() if d != "prose"), default=prose_fire)
    n_dom = float(len(domain_stats))
    mean_sink_loc = sum(float(rec["m_sink"]) + float(rec["m_loc"]) for rec in domain_stats.values()) / n_dom
    mean_smooth = sum(float(rec["m_smooth"]) for rec in domain_stats.values()) / n_dom
    mean_h1_rem = sum(float(rec.get("h1_rem", 2.0)) for rec in domain_stats.values()) / n_dom

    if prose_fire >= 0.15:
        return "persistent_sparse"
    surge_ratio = non_prose_max / max(prose_fire, 1e-4)
    if prose_fire <= 0.05 and (
        (non_prose_max > 0.0 and surge_ratio >= 5.0)
        or (cond_kl_ratio is not None and cond_kl_ratio >= 10.0)
    ):
        return "dual_role"
    if max_fire < 0.01 and mean_sink_loc >= 0.90:
        return "pure_sink_local"
    if max_fire < 0.02 and mean_smooth >= 0.10 and mean_h1_rem >= float(smooth_h1_min):
        return "smooth_associative"
    return "mixed_intermediate"


@torch.no_grad()
def compute_auroc_prauc_gpu_v80(scores: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Exact tied-score-aware pure-GPU AUROC & PR-AUC (`B07`, ZERO NumPy/sklearn, 100% FakeCUDA pure!)."""
    if scores.ndim != 1 or labels.ndim != 1 or int(scores.size(0)) != int(labels.size(0)):
        raise ValueError("scores and labels must be 1D tensors of equal length")
    n = int(scores.size(0))
    dev = scores.device
    if n == 0:
        z = torch.zeros((), device=dev, dtype=torch.float64)
        return z, z

    sc64 = scores.to(torch.float64)
    order = torch.argsort(sc64, descending=True, stable=True)
    s_ord = sc64.index_select(0, order)
    y = labels.to(device=dev, dtype=torch.float64).index_select(0, order)
    n_pos = y.sum()
    n_neg = float(n) - n_pos
    has_both = (n_pos > 0.0) & (n_neg > 0.0)

    ones_1 = torch.ones((1,), device=dev, dtype=torch.bool)
    is_end = torch.cat([s_ord[:-1] != s_ord[1:], ones_1], dim=0) if n > 1 else ones_1
    tp_cum = torch.cumsum(y, dim=0)
    fp_cum = torch.cumsum(1.0 - y, dim=0)

    end_f = is_end.to(torch.float64)
    tp_at_end = torch.where(is_end, tp_cum, torch.zeros_like(tp_cum))
    fp_at_end = torch.where(is_end, fp_cum, torch.zeros_like(fp_cum))
    z1 = torch.zeros((1,), device=dev, dtype=torch.float64)
    prev_tp = torch.cat([z1, torch.cummax(tp_at_end, dim=0).values[:-1]])
    prev_fp = torch.cat([z1, torch.cummax(fp_at_end, dim=0).values[:-1]])

    dp = (tp_cum - prev_tp) * end_f
    dn = (fp_cum - prev_fp) * end_f
    auroc_num = (dn * (prev_tp + 0.5 * dp)).sum()
    auroc_raw = auroc_num / (n_pos * n_neg).clamp_min(1.0)
    prec_end = tp_cum / (tp_cum + fp_cum).clamp_min(1.0)
    prauc_raw = (dp * prec_end).sum() / n_pos.clamp_min(1.0)

    half = torch.full((), 0.5, device=dev, dtype=torch.float64)
    auroc = torch.where(has_both, auroc_raw.clamp(0.0, 1.0), half)
    prauc = torch.where(n_pos > 0.0, prauc_raw.clamp(0.0, 1.0), torch.zeros((), device=dev, dtype=torch.float64))
    return auroc, prauc


@torch.no_grad()
def compute_online_query_gate_features_gpu_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    *,
    sink_len: int = 4,
    local_window: int = 64,
    dp_state_norm: Tensor | None = None,
    q_block: int = 128,
    w_block: int = 64,
) -> dict[str, Tensor]:
    """Strictly causal tiled O(W)/O(d) online query-side features (`B08`/`B16`: `< 150 MB` at 7B, ZERO `[B,H,T,T]`!)."""
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float32)
    q_f32 = q.to(torch.float32)

    # 1. Strictly tiled local-window O(W) LSE: BOTH q_step < T and w_step < T (`B16`: zero [B,H,T,T] & <150 MB at 7B!)
    w_eff = min(max(1, int(local_window)), t_len)
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    wb_step = min(int(w_block), w_eff, max(1, t_len - 1)) if t_len > 1 else 1
    lse_loc = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float32)
    neg_inf = -1.0e30

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_start = (q_pos - local_window + 1).clamp_min(sink_len)[:, None]
        q_blk = q_f32[:, :, q0:q1, :]  # [B, H, qb, D]
        m_l = torch.full((b_sz, h_q, qb), neg_inf, device=dev, dtype=torch.float32)
        s_l = torch.zeros((b_sz, h_q, qb), device=dev, dtype=torch.float32)
        has_any = torch.zeros((qb,), device=dev, dtype=torch.bool)

        for w0 in range(0, w_eff, wb_step):
            w1 = min(w_eff, w0 + wb_step)
            wb = w1 - w0
            deltas = torch.arange(w0, w1, device=dev, dtype=torch.int64)
            k_idx = q_pos[:, None] - deltas[None, :]  # [qb, wb]
            valid_w = (k_idx >= loc_start) & (k_idx <= q_pos[:, None]) & (k_idx >= 0)
            has_any = has_any | valid_w.any(dim=-1)
            safe_k = k_idx.clamp(0, max(0, t_len - 1))
            k_win = k_exp.index_select(2, safe_k.reshape(-1)).reshape(b_sz, h_q, qb, wb, d_h)
            sc = (q_blk.unsqueeze(3) * k_win).sum(dim=-1) * scale_f
            sc_m = torch.where(valid_w[None, None, :, :], sc, torch.full_like(sc, neg_inf))
            nm = torch.maximum(m_l, sc_m.max(dim=-1).values)
            el = torch.where(
                valid_w[None, None, :, :], torch.exp((sc_m - nm.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc)
            )
            s_l = s_l * torch.exp(
                torch.where(m_l > -1.0e29, m_l - nm, torch.full_like(m_l, neg_inf))
            ) + el.sum(dim=-1)
            m_l = nm

        lse_blk = m_l + torch.log(s_l.clamp_min(1e-30))
        lse_loc[:, :, q0:q1] = torch.where(has_any[None, None, :], lse_blk, torch.zeros_like(lse_blk))

    # 2. Strictly causal O(d) root-level dyadic box upper bound over [S, t - W] via running cummin/cummax
    t_idx = torch.arange(t_len, device=dev, dtype=torch.int64)
    rem_mask_k = t_idx >= sink_len
    k_for_min = torch.where(rem_mask_k[None, None, :, None], k_exp, torch.full_like(k_exp, 1.0e30))
    k_for_max = torch.where(rem_mask_k[None, None, :, None], k_exp, torch.full_like(k_exp, -1.0e30))
    pref_min = torch.cummin(k_for_min, dim=2).values
    pref_max = torch.cummax(k_for_max, dim=2).values
    rem_end = t_idx - local_window
    has_rem = rem_end >= sink_len
    safe_re = rem_end.clamp(0, max(0, t_len - 1))
    b_min, b_max = pref_min.index_select(2, safe_re), pref_max.index_select(2, safe_re)
    ub_raw = torch.maximum(q_f32 * b_min, q_f32 * b_max).sum(dim=-1) * scale_f
    root_ub = torch.where(has_rem[None, None, :], ub_raw, torch.zeros_like(ub_raw))

    dp_n = torch.zeros_like(lse_loc) if dp_state_norm is None else dp_state_norm.to(device=dev, dtype=torch.float32)
    return {
        "lse_loc": lse_loc.to(torch.float64),
        "root_ub": root_ub.to(torch.float64),
        "dp_state_norm": dp_n.to(torch.float64),
    }


@torch.no_grad()
def compute_kl_weighted_fn_leak_gpu_v80(
    scores_1d: Tensor,
    labels_1d: Tensor,
    *,
    token_kl_1d: Tensor | None = None,
    wake_rates: Sequence[float] = (0.05, 0.10),
    return_stats: bool = False,
) -> Any:
    """Pure-GPU false-negative leak at each wake rate (KL-weighted when `token_kl_1d` is given, else count, `B08`)."""
    n_te = int(scores_1d.size(0))
    dev = scores_1d.device
    ord_te = torch.argsort(scores_1d.to(torch.float64), descending=True, stable=True)
    y_te = labels_1d.to(device=dev, dtype=torch.float64)
    w_val = torch.ones_like(y_te) if token_kl_1d is None else token_kl_1d.to(device=dev, dtype=torch.float64)
    pos_mask, zeros_1d = (y_te > 0.5), torch.zeros_like(y_te)
    tot_pos = torch.where(pos_mask, w_val, zeros_1d).sum()
    out, missed_out = ({}, {})
    for wr in wake_rates:
        k_wake = max(1, min(n_te, int(round(float(wr) * n_te))))
        wake_mask = torch.zeros((n_te,), device=dev, dtype=torch.bool)
        wake_mask.index_fill_(0, ord_te[:k_wake], True)
        w_key = f"wake_{int(round(100 * wr))}pct"
        num = torch.where(pos_mask & (~wake_mask), w_val, zeros_1d).sum()
        missed_out[w_key] = num
        out[w_key] = torch.where(tot_pos > 0.0, num / tot_pos.clamp_min(1e-30), torch.zeros_like(num))
    return (out, missed_out, tot_pos) if return_stats else out


@torch.no_grad()
def fit_causal_online_query_gate_scores_gpu_v80(
    q: Tensor,              # [B, H_q, T, D]
    lse_loc: Tensor,        # [B, H_q, T]
    dp_state_norm: Tensor,  # [B, H_q, T]
    root_ub: Tensor,        # [B, H_q, T]
    fire_mask: Tensor,      # [B, H_q, T] bool
    *,
    ridge: float = 1e-2,
) -> Tensor:
    """Vectorized `O(T)` strictly causal 5-feature ridge gate scores (ZERO `for t`, ZERO `linalg`, `0.0` leak)."""
    b_sz, h_q, t_len, _ = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    dev = q.device
    q_norm = q.to(torch.float64).square().sum(dim=-1).sqrt()
    raw4 = torch.stack(
        [q_norm, lse_loc.to(torch.float64), dp_state_norm.to(torch.float64), root_ub.to(torch.float64)], dim=-1
    )  # [B, H, T, 4]
    y_all = fire_mask.to(device=dev, dtype=torch.float64)

    # Strictly causal bounded cold-start standardization (damped std >= 1.0 + [-10, 10] clamp -> ZERO blowup, `B08`!)
    z4 = torch.zeros((b_sz, h_q, 1, 4), device=dev, dtype=torch.float64)
    n_past = torch.arange(t_len, device=dev, dtype=torch.float64)[None, None, :, None].clamp_min(1.0)
    s1_p = torch.cat((z4, torch.cumsum(raw4, dim=2)[:, :, :-1, :]), dim=2)
    s2_p = torch.cat((z4, torch.cumsum(raw4 * raw4, dim=2)[:, :, :-1, :]), dim=2)
    mu_p = s1_p / n_past
    var_p = (s2_p / n_past - mu_p * mu_p).clamp_min(0.0)
    sd_p = torch.sqrt(var_p + 1.0)
    x_std = torch.clamp((raw4 - mu_p) / sd_p, -10.0, 10.0)
    x_norm = torch.cat((torch.ones((b_sz, h_q, t_len, 1), device=dev, dtype=torch.float64), x_std), dim=-1)

    # Strictly causal prefix Gram with scale-relative SPD ridge (`cond <= 5000`, ZERO pivot failure!)
    xx = x_norm.unsqueeze(-1) * x_norm.unsqueeze(-2)  # [B, H, T, 5, 5]
    xy = x_norm * y_all.unsqueeze(-1)                 # [B, H, T, 5]
    z55 = torch.zeros((b_sz, h_q, 1, 5, 5), device=dev, dtype=torch.float64)
    z5 = torch.zeros((b_sz, h_q, 1, 5), device=dev, dtype=torch.float64)
    eye5 = torch.eye(5, device=dev, dtype=torch.float64)[None, None, None, :, :]
    g_raw = torch.cat((z55, torch.cumsum(xx, dim=2)[:, :, :-1, :, :]), dim=2)
    tr_g = g_raw[..., 0, 0] + g_raw[..., 1, 1] + g_raw[..., 2, 2] + g_raw[..., 3, 3] + g_raw[..., 4, 4]
    reg_t = torch.maximum(torch.full_like(tr_g, float(ridge)), 1.0e-3 * (tr_g / 5.0))
    g_all = g_raw + reg_t[..., None, None] * eye5
    rhs_all = torch.cat((z5, torch.cumsum(xy, dim=2)[:, :, :-1, :]), dim=2)

    # Unrolled batched 5x5 SPD Cholesky solve purely on GPU (ZERO linalg, ZERO loops over T or H!)
    z_ch = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    l_cols: list[list[Tensor]] = [[z_ch for _ in range(5)] for _ in range(5)]
    piv_ok = torch.ones((), device=dev, dtype=torch.bool)
    for i in range(5):
        s_diag = g_all[..., i, i]
        for k_i in range(i):
            s_diag = s_diag - l_cols[i][k_i] * l_cols[i][k_i]
        piv_ok = piv_ok & (s_diag > 0.0).all()
        l_ii = s_diag.clamp_min(1e-30).sqrt()
        l_cols[i][i] = l_ii
        for j in range(i + 1, 5):
            s_off = g_all[..., j, i]
            for k_i in range(i):
                s_off = s_off - l_cols[j][k_i] * l_cols[i][k_i]
            l_cols[j][i] = s_off / l_ii

    y_sol: list[Tensor] = []
    for i in range(5):
        s_y = rhs_all[..., i]
        for k_i in range(i):
            s_y = s_y - l_cols[i][k_i] * y_sol[k_i]
        y_sol.append(s_y / l_cols[i][i])

    w_rev: list[Tensor] = [torch.zeros_like(y_sol[0]) for _ in range(5)]
    for i in range(4, -1, -1):
        s_w = y_sol[i]
        for k_i in range(i + 1, 5):
            s_w = s_w - l_cols[k_i][i] * w_rev[k_i]
        w_rev[i] = s_w / l_cols[i][i]
    w_all = torch.stack(w_rev, dim=-1)  # [B, H, T, 5]
    # Single batched residual certificate (fail-closed if ill-conditioned, ZERO per-head sync!)
    res_vec = torch.einsum("bhtij,bhtj->bhti", g_all, w_all) - rhs_all
    rel_res = res_vec.abs().amax() / (rhs_all.abs().amax() + 1.0)
    if not _is_fake_mode_active() and not (bool(piv_ok.item()) and bool((rel_res < 1e-6).item())):
        raise RuntimeError("Causal online ridge Cholesky residual/SPD check failed (`B08`)")
    return (x_norm * w_all).sum(dim=-1)


@torch.no_grad()
def evaluate_query_gate_predictability_gpu_v80(
    q: Tensor,              # [B, H_q, T, D]
    lse_loc: Tensor,        # [B, H_q, T] strictly local-window O(W) LSE
    dp_state_norm: Tensor,  # [B, H_q, T] strictly causal Rank-1 DP state energy
    root_ub: Tensor,        # [B, H_q, T] strictly causal root-level dyadic box bound
    fire_mask: Tensor,      # [B, H_q, T] bool
    *,
    token_kl: Tensor | None = None,  # [B, T] or [B, H_q, T] FP64 KL per token (`B08`)
    wake_rates: Sequence[float] = (0.05, 0.10),
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """Fit O(d) online query-side gate on first half; return out-of-sample AUROC, PR-AUC, FN KL leak & causal scores."""
    b_sz, h_q, t_len, _ = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    dev = q.device
    q_norm = q.to(torch.float64).square().sum(dim=-1).sqrt()
    ones = torch.ones_like(q_norm)
    feats = torch.stack(
        [ones, q_norm, lse_loc.to(torch.float64), dp_state_norm.to(torch.float64), root_ub.to(torch.float64)],
        dim=-1,
    )
    y_all = fire_mask.to(torch.float64)
    n_tot = b_sz * t_len
    n_tr = max(1, n_tot // 2)
    n_te = max(1, n_tot - n_tr)

    auroc_h = torch.zeros((h_q,), device=dev, dtype=torch.float64)
    prauc_h = torch.zeros((h_q,), device=dev, dtype=torch.float64)
    fn_leak_by_wake: dict[str, Tensor] = {
        f"wake_{int(round(100 * w))}pct": torch.zeros((h_q,), device=dev, dtype=torch.float64)
        for w in wake_rates
    }
    pred_scores = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    kl_t: Tensor | None = None
    if token_kl is not None:
        kl_t = token_kl.to(device=dev, dtype=torch.float64)
        if kl_t.ndim == 2:
            kl_t = kl_t.unsqueeze(1).expand(b_sz, h_q, t_len)

    eye5 = torch.eye(5, device=dev, dtype=torch.float64)
    all_ok_w = torch.ones((), device=dev, dtype=torch.bool)
    for h in range(h_q):
        xh = feats[:, h, :, :].reshape(n_tot, 5)
        yh = y_all[:, h, :].reshape(n_tot)
        x_tr, y_tr = xh[:n_tr], yh[:n_tr]
        x_te, y_te = xh[n_tr : n_tr + n_te], yh[n_tr : n_tr + n_te]

        mu = x_tr[:, 1:].mean(dim=0, keepdim=True)
        sd = torch.sqrt(x_tr[:, 1:].var(dim=0, unbiased=False, keepdim=True).clamp_min(0.0) + 1.0)
        x_tr_n = torch.cat([x_tr[:, :1], torch.clamp((x_tr[:, 1:] - mu) / sd, -10.0, 10.0)], dim=-1)
        x_te_n = torch.cat([x_te[:, :1], torch.clamp((x_te[:, 1:] - mu) / sd, -10.0, 10.0)], dim=-1)
        x_all_n = torch.cat([xh[:, :1], torch.clamp((xh[:, 1:] - mu) / sd, -10.0, 10.0)], dim=-1)

        g_mat = torch.matmul(x_tr_n.t(), x_tr_n) + float(ridge) * eye5
        rhs = torch.matmul(x_tr_n.t(), y_tr.unsqueeze(-1))
        w_sol, ok_w = _pure_spd_cholesky_solve_device_f64(g_mat, rhs)
        all_ok_w = all_ok_w & ok_w.all().to(device=dev, dtype=torch.bool)
        sc_te = torch.matmul(x_te_n, w_sol).squeeze(-1)
        pred_scores[:, h, :] = torch.matmul(x_all_n, w_sol).squeeze(-1).reshape(b_sz, t_len)

        au, pr = compute_auroc_prauc_gpu_v80(sc_te, y_te)
        auroc_h[h], prauc_h[h] = au, pr

        kl_te_h = None if kl_t is None else kl_t[:, h, :].reshape(n_tot)[n_tr : n_tr + n_te]
        fn_h = compute_kl_weighted_fn_leak_gpu_v80(sc_te, y_te, token_kl_1d=kl_te_h, wake_rates=wake_rates)
        for w_key, val in fn_h.items():
            fn_leak_by_wake[w_key][h] = val
    if not _is_fake_mode_active() and not bool(all_ok_w.item()):
        raise RuntimeError("SPD Cholesky failed in online query-gate ridge fit")

    return {
        "auroc_per_head": auroc_h,
        "prauc_per_head": prauc_h,
        "fn_leak_by_wake": fn_leak_by_wake,
        "pred_scores": pred_scores,
        "kl_weighted": token_kl is not None,
    }


def _normal_upper_quantile_v80(p_upper: float) -> float:
    """Pure-Python bisection for normal upper quantile `Phi^{-1}(1 - p_upper)` (ZERO tensor allocs / FakeCUDA traps)."""
    p = min(max(float(p_upper), 1e-7), 1.0 - 1e-7)
    lo, hi = -6.0, 6.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid * inv_sqrt2) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def _causal_budget_capped_gate_v80(score: Tensor, wake_rate: float) -> Tensor:
    """Vectorized `O(T)` strictly causal online wake mask with exact budget cap (ZERO `for t`, `0.0` leak, `B08`)."""
    b_sz, h_q, t_len = int(score.size(0)), int(score.size(1)), int(score.size(2))
    dev = score.device
    out = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool)
    wr = float(wake_rate)
    if wr <= 0.0 or t_len <= 1:
        return out
    m_step = max(1, int(math.ceil(1.0 / min(wr, 1.0) - 1e-9)))
    start_off = m_step - 1
    if start_off >= t_len:
        return out

    s64 = score.to(torch.float64)
    z1 = torch.zeros((b_sz, h_q, 1), device=dev, dtype=torch.float64)
    n_p = torch.arange(t_len, device=dev, dtype=torch.float64)[None, None, :].clamp_min(1.0)
    s1 = torch.cat((z1, torch.cumsum(s64, dim=2)[:, :, :-1]), dim=2)
    s2 = torch.cat((z1, torch.cumsum(s64 * s64, dim=2)[:, :, :-1]), dim=2)
    mu_t = s1 / n_p
    sd_t = (s2 / n_p - mu_t * mu_t).clamp_min(0.0).sqrt()
    pmax = torch.cummax(s64, dim=2).values
    inf1 = torch.full((b_sz, h_q, 1), float("inf"), device=dev, dtype=torch.float64)
    prev_max_t = torch.cat((inf1, pmax[:, :, :-1]), dim=2)

    z_thr = _normal_upper_quantile_v80(wr)
    cand = (sd_t > 1e-12) & ((s64 > (mu_t + z_thr * sd_t)) | (s64 > prev_max_t))

    c_tail = cand[:, :, start_off:]
    tail_len = int(c_tail.size(2))
    pad = (m_step - (tail_len % m_step)) % m_step
    c_pad = F.pad(c_tail, (0, pad), value=False) if pad > 0 else c_tail
    c_blk = c_pad.reshape(b_sz, h_q, -1, m_step)
    wake_blk = c_blk & (torch.cumsum(c_blk.to(torch.int64), dim=-1) == 1)
    out[:, :, start_off:] = wake_blk.reshape(b_sz, h_q, -1)[:, :, :tail_len]
    return out


@torch.no_grad()
def summarize_conditional_firing_kl_gpu_v80(token_kl: Tensor, fire_mask: Tensor) -> dict[str, float]:
    """Compute exact conditional KL when firing (`F=1`) vs dormant (`F=0`) and firing/dormant ratio."""
    if token_kl.shape != fire_mask.shape:
        raise ValueError(f"token_kl shape {tuple(token_kl.shape)} != fire_mask shape {tuple(fire_mask.shape)}")
    kl64 = token_kl.to(torch.float64)
    fm = fire_mask.to(torch.bool)
    n_f = fm.to(torch.float64).sum()
    n_d = (~fm).to(torch.float64).sum()
    kl_f = torch.where(fm, kl64, torch.zeros_like(kl64)).sum() / n_f.clamp_min(1.0)
    kl_d = torch.where(~fm, kl64, torch.zeros_like(kl64)).sum() / n_d.clamp_min(1.0)
    if _is_fake_mode_active():
        return {
            "firing_tokens": 0, "dormant_tokens": 0, "kl_when_firing": 0.0,
            "kl_when_dormant": 0.0, "firing_to_dormant_ratio": 1.0,
        }
    kf, kd = float(kl_f.item()), float(kl_d.item())
    return {
        "firing_tokens": int(round(float(n_f.item()))),
        "dormant_tokens": int(round(float(n_d.item()))),
        "kl_when_firing": kf,
        "kl_when_dormant": kd,
        "firing_to_dormant_ratio": kf / max(kd, 1e-12),
    }


def _pool_numeric_tree_v80(items: Sequence[Any], key: str = "") -> Any:
    """Recursively pool equal-weight microbatch outputs (identity-keyed list union, dict key union, None-safe)."""
    vals = [x for x in items if x is not None]
    if not vals:
        return None
    first = vals[0]
    if isinstance(first, (bool, str)):
        return first
    if isinstance(first, (int, float)):
        if key in (
            "layer_idx", "head_idx", "source_layer", "target_layer",
            "num_layers", "num_q_heads", "num_kv_heads", "head_dim", "seq_len", "batch_size",
        ):
            return int(first)
        if key in ("firing_tokens", "dormant_tokens"):
            return int(sum(int(x) for x in vals))
        if key == "mass_conservation_max_err":
            return float(max(float(x) for x in vals))
        return float(sum(float(x) for x in vals) / float(len(vals)))
    if isinstance(first, list):
        if key == "top_sites":
            return sorted({int(x) for lst in vals for x in lst})
        non_empty = [lst for lst in vals if lst]
        if not non_empty:
            return []
        sample = non_empty[0][0]
        if isinstance(sample, dict):
            id_cands = (("source_layer", "target_layer"), ("layer_idx", "head_idx"), ("layer_idx",))
            id_keys = next((ks for ks in id_cands if all(k in sample for k in ks)), None)
            if id_keys is not None:
                grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
                for lst in non_empty:
                    for row in lst:
                        gk = tuple(row[k] for k in id_keys)
                        grouped.setdefault(gk, []).append(row)
                return [_pool_numeric_tree_v80(grouped[gk], key=key) for gk in sorted(grouped.keys())]
        min_len = min(len(lst) for lst in non_empty)
        return [_pool_numeric_tree_v80([lst[i] for lst in non_empty], key=key) for i in range(min_len)]
    if isinstance(first, dict):
        if "firing_tokens" in first and "kl_when_firing" in first:
            nf = sum(int(x["firing_tokens"]) for x in vals)
            nd = sum(int(x["dormant_tokens"]) for x in vals)
            kf = sum(float(x["kl_when_firing"]) * int(x["firing_tokens"]) for x in vals) / max(1, nf)
            kd = sum(float(x["kl_when_dormant"]) * int(x["dormant_tokens"]) for x in vals) / max(1, nd)
            out_c: dict[str, Any] = {
                "firing_tokens": nf, "dormant_tokens": nd,
                "kl_when_firing": kf, "kl_when_dormant": kd, "firing_to_dormant_ratio": kf / max(kd, 1e-12),
            }
            stats_rows = [
                x for x in vals if "query_gate_fn_kl_missed" in x and "query_gate_fn_kl_total_pos" in x
            ]
            if stats_rows:
                tot_pos_sum = float(sum(float(x["query_gate_fn_kl_total_pos"]) for x in stats_rows))
                w_keys = list(dict.fromkeys(wk for x in stats_rows for wk in x["query_gate_fn_kl_missed"]))
                missed_sum = {
                    wk: float(sum(float(x["query_gate_fn_kl_missed"].get(wk, 0.0)) for x in stats_rows))
                    for wk in w_keys
                }
                out_c["query_gate_fn_kl_missed"] = missed_sum
                out_c["query_gate_fn_kl_total_pos"] = tot_pos_sum
                out_c["query_gate_fn_kl_leak"] = {
                    wk: (missed_sum[wk] / tot_pos_sum if tot_pos_sum > 0.0 else 0.0) for wk in w_keys
                }
            else:
                kl_leaks = [x["query_gate_fn_kl_leak"] for x in vals if "query_gate_fn_kl_leak" in x]
                if kl_leaks:
                    out_c["query_gate_fn_kl_leak"] = _pool_numeric_tree_v80(kl_leaks)
            return out_c
        all_keys = list(dict.fromkeys(k for d in vals for k in d))
        return {k: _pool_numeric_tree_v80([d[k] for d in vals if k in d], key=k) for k in all_keys}
    return first


def _pool_microbatch_observatory_reports_v80(mb_reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool ALL sequential microbatches into top-level Stage 1/2/3 aggregates + recomputed taxonomy (`B12`)."""
    if len(mb_reports) == 1:
        return {**mb_reports[0], "quantile_pooling_mode": "single_microbatch_exact"}
    mb0_only = ("multidecoy_competition_sweep", "two_hop_associative_probe")
    stripped = [{k: v for k, v in r.items() if k not in mb0_only} for r in mb_reports]
    pooled = _pool_numeric_tree_v80(stripped)
    pooled["multidecoy_competition_sweep"] = mb_reports[0].get("multidecoy_competition_sweep", {})
    pooled["two_hop_associative_probe"] = mb_reports[0].get("two_hop_associative_probe")
    pooled["quantile_pooling_mode"] = "mean_of_microbatch_quantiles"
    doms = list(pooled["domains"])
    s1_by_dom = pooled["stage1_operator_decomp"]
    s2_by_dom = pooled["stage2_dual_role"]["per_domain"]
    cond_kl = pooled["stage2_dual_role"]["top_individual_head_conditional_kl"]
    n_l, h_q = int(pooled["num_layers"]), int(pooled["num_q_heads"])
    tax_counts = {
        "pure_sink_local": 0, "smooth_associative": 0, "persistent_sparse": 0, "dual_role": 0, "mixed_intermediate": 0
    }
    tax_heads: list[dict[str, Any]] = []
    for li_pos in range(n_l):
        l_idx = int(s1_by_dom[doms[0]][li_pos]["layer_idx"])
        for hi in range(h_q):
            d_stats = {
                d: {
                    "fire_rate": float(s2_by_dom[d][li_pos]["firing_grid"]["m0.20_h2.0"][hi]),
                    "m_sink": float(s1_by_dom[d][li_pos]["mass_dist"]["sink"]["mean"][hi]),
                    "m_loc": float(s1_by_dom[d][li_pos]["mass_dist"]["loc"]["mean"][hi]),
                    "m_smooth": float(s1_by_dom[d][li_pos]["mass_dist"]["smooth"]["mean"][hi]),
                    "h1_rem": float(s1_by_dom[d][li_pos]["renyi_mean"]["h1_rem"][hi]),
                }
                for d in doms
            }
            hk = f"L{l_idx}_H{hi}"
            ck_r = (
                max((float(v["firing_to_dormant_ratio"]) for v in cond_kl[hk].values()), default=0.0)
                if hk in cond_kl
                else None
            )
            cls_n = classify_4way_head_taxonomy_v80(d_stats, cond_kl_ratio=ck_r)
            tax_counts[cls_n] += 1
            tax_heads.append({"layer_idx": l_idx, "head_idx": hi, "class": cls_n})
    pooled["stage2_dual_role"]["head_taxonomy"] = {"counts": tax_counts, "heads": tax_heads}
    return pooled
