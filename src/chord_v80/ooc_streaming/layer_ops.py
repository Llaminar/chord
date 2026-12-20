# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU layer operators (width grid, dual-ridge refit, MoE compression, microbatched GQA)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.ooc_streaming.kernels import (
    _apply_rope_device_v80,
    _device_spd_cholesky_solve_f64,
    _rms_norm_device_v80,
    _tiled_causal_gqa_v80,
    tiled_dual_ridge_and_woodbury_obs_v80,
)


def _ffn_candidate_width_grid(f_dim: int, keep_ratio: float) -> tuple[list[int], int]:
    """Build deterministic discrete width grid guaranteed feasible for ``total_budget = L * target``."""
    target = max(1, min(f_dim, int(round(f_dim * keep_ratio))))
    if f_dim <= 4:
        grid = sorted({1, target, f_dim})
        return grid, target
    lo = max(1, min(target, int(round(f_dim * max(0.10, keep_ratio - 0.25)))))
    hi = min(f_dim, max(target, int(round(f_dim * min(1.0, keep_ratio + 0.25)))))
    grid = sorted({lo, target, hi, f_dim})
    return grid, target


def _effective_ridge_mu_device_v80(
    a_tiles: Sequence[Tensor],
    *,
    ridge_mu: float,
    ridge_rel_floor: float = 5e-4,
) -> Tensor:
    """Pure-device scale-relative ridge floor ``mu_eff = max(mu, c * ||A||_F^2)`` (0 host syncs).

    Using ``||A||_F^2 = tr(A A^T) >= lambda_max(A A^T)`` provably guarantees Cholesky pivot
    stability and Woodbury non-cancellation across layers with ``10^7x`` massive activations
    while preserving NaN/Inf fail-closed propagation.
    """
    dev = a_tiles[0].device
    mu_t = torch.full((), float(ridge_mu), dtype=torch.float64, device=dev)
    if float(ridge_rel_floor) <= 0.0:
        return mu_t
    frob_sq = torch.zeros((), dtype=torch.float64, device=dev)
    for a_t in a_tiles:
        a64 = a_t.to(torch.float64)
        frob_sq = frob_sq + a64.pow(2).sum()
    safe_frob = torch.where(torch.isfinite(frob_sq), frob_sq, torch.zeros_like(frob_sq))
    return torch.maximum(mu_t, float(ridge_rel_floor) * safe_frob)


def _scaled_tiled_woodbury_obs_v80(
    a_tiles: Sequence[Tensor],
    y_target: Tensor,
    *,
    ridge_mu: float,
    ridge_rel_floor: float = 5e-4,
    w_down_tiles: Sequence[Tensor] | None = None,
    w_down_norm_sq_tiles: Sequence[Tensor] | None = None,
    fisher_diag: Tensor | None = None,
    min_pivot: float = 1e-5,
    compute_w_ridge: bool = False,
) -> tuple[dict[str, Any], Tensor]:
    """Exact scale-invariant tiled Woodbury OBS at ``mu_eff = max(mu, c * ||A||_F^2)`` (0 host syncs)."""
    mu_eff = _effective_ridge_mu_device_v80(a_tiles, ridge_mu=ridge_mu, ridge_rel_floor=ridge_rel_floor)
    ratio = mu_eff / float(ridge_mu)
    scale = torch.rsqrt(ratio)
    a_scaled = [a_t.to(torch.float64) * scale for a_t in a_tiles]
    obs = tiled_dual_ridge_and_woodbury_obs_v80(
        a_scaled,
        y_target,
        ridge_mu=ridge_mu,
        w_down_tiles=w_down_tiles,
        w_down_norm_sq_tiles=w_down_norm_sq_tiles,
        fisher_diag=fisher_diag,
        min_pivot=min_pivot,
        compute_w_ridge=compute_w_ridge,
    )
    if obs["salience_tiles"] is not None:
        obs["salience_tiles"] = [s_t * ratio for s_t in obs["salience_tiles"]]
    obs["h_inv_diag_tiles"] = [h_t / ratio for h_t in obs["h_inv_diag_tiles"]]
    return obs, mu_eff


def _refit_kept_down_proj_device_v80(
    a_kept: Tensor,
    y_target: Tensor,
    w_down_kept_init: Tensor,
    *,
    ridge_mu: float,
    orig_dtype: torch.dtype,
    min_pivot: float = 1e-5,
    ridge_rel_floor: float = 5e-4,
) -> tuple[Tensor, Tensor]:
    """Exact ``O(N_cal^2)`` ΔW-centered Tikhonov dual-ridge refit (never forms ``[f, f]``).

    Solves ``min_W ||A W^T - Y||_F^2 + mu_eff ||W - W_init||_F^2`` via the exact dual identity
    ``W = W_init + (Y - A W_init^T)^T (A A^T + mu_eff I)^{-1} A``, preserving 100% of
    pretrained orthogonal nullspace weights when ``N_cal < F_keep``.
    """
    n_cal, _ = a_kept.shape
    dev = a_kept.device
    a64 = a_kept.to(torch.float64)
    y64 = y_target.to(torch.float64)
    w_init_64 = w_down_kept_init.to(torch.float64)
    mu_eff = _effective_ridge_mu_device_v80([a64], ridge_mu=ridge_mu, ridge_rel_floor=ridge_rel_floor)

    resid64 = y64 - a64 @ w_init_64.transpose(0, 1)
    m_dual = a64 @ a64.transpose(0, 1) + mu_eff * torch.eye(n_cal, dtype=torch.float64, device=dev)
    u_sol, ok = _device_spd_cholesky_solve_f64(m_dual, resid64, min_pivot=min_pivot)
    w_new_64 = w_init_64 + u_sol.transpose(0, 1) @ a64

    w_cand = w_new_64.to(orig_dtype)
    ok_final = ok & torch.isfinite(w_cand).all()
    return torch.where(ok_final, w_cand, w_down_kept_init.to(orig_dtype)), ok_final


def _compute_obs_distortion_curve_from_salience_v80(
    salience: Tensor,
    width_grid: Sequence[int],
) -> Tensor:
    """Compute exact per-layer cumulative OBS pruning distortion for each width in ``width_grid``."""
    f_dim = salience.shape[0]
    dev = salience.device
    sorted_sal, _ = torch.sort(salience.to(torch.float64), descending=False)
    cumsum_drop = torch.cat(
        [torch.zeros((1,), dtype=torch.float64, device=dev), torch.cumsum(sorted_sal, dim=0)],
        dim=0,
    )
    vals: list[Tensor] = []
    for w in width_grid:
        n_drop = max(0, min(f_dim, f_dim - int(w)))
        vals.append(cumsum_drop[n_drop])
    return torch.stack(vals, dim=0)


def _compress_moe_expert_device_v80(
    x_t64: Tensor,
    x_s64: Tensor,
    w_tok_t: Tensor,
    w_tok_s: Tensor,
    has_route_t: Tensor,
    has_route_s: Tensor,
    wg: Tensor,
    wu: Tensor,
    wd: Tensor,
    *,
    f_exp_keep: int,
    ridge_mu: float,
    compute_dtype: torch.dtype,
    fisher_diag: Tensor | None = None,
    ridge_rel_floor: float = 5e-4,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compress one MoE expert on GPU via weighted Dual Ridge + Woodbury OBS (0 host syncs)."""
    wg64 = wg.to(torch.float64)
    wu64 = wu.to(torch.float64)
    wd64 = wd.to(torch.float64)
    f_exp = wg64.shape[0]

    act_t_raw = F.silu(x_t64 @ wg64.transpose(0, 1)) * (x_t64 @ wu64.transpose(0, 1))
    act_s_raw = F.silu(x_s64 @ wg64.transpose(0, 1)) * (x_s64 @ wu64.transpose(0, 1))
    y_t_raw = act_t_raw @ wd64.transpose(0, 1)
    y_t_safe = torch.where(has_route_t, y_t_raw, torch.zeros_like(y_t_raw))
    y_t_contrib = torch.where(has_route_t, w_tok_t * y_t_safe, torch.zeros_like(y_t_safe))

    if f_exp_keep >= f_exp:
        y_s_raw = act_s_raw @ wd64.transpose(0, 1)
        y_s_safe = torch.where(has_route_s, y_s_raw, torch.zeros_like(y_s_raw))
        y_s_contrib = torch.where(has_route_s, w_tok_s * y_s_safe, torch.zeros_like(y_s_safe))
        ok = torch.isfinite(wg).all() & torch.isfinite(wu).all() & torch.isfinite(wd).all()
        return y_t_contrib, y_s_contrib, wg.to(compute_dtype), wu.to(compute_dtype), wd.to(compute_dtype), ok

    sw_t = torch.where(has_route_t, torch.sqrt(w_tok_t.clamp_min(0.0)), torch.zeros_like(w_tok_t))
    sw_s = torch.where(has_route_s, torch.sqrt(w_tok_s.clamp_min(0.0)), torch.zeros_like(w_tok_s))
    a_t_w = torch.where(has_route_t, sw_t * act_t_raw, torch.zeros_like(act_t_raw))
    a_s_w = torch.where(has_route_s, sw_s * act_s_raw, torch.zeros_like(act_s_raw))
    y_t_w = torch.where(has_route_t, sw_t * y_t_safe, torch.zeros_like(y_t_safe))

    obs_e, _ = _scaled_tiled_woodbury_obs_v80(
        [a_t_w],
        y_t_w,
        ridge_mu=ridge_mu,
        ridge_rel_floor=ridge_rel_floor,
        w_down_tiles=[wd64],
        fisher_diag=fisher_diag,
        compute_w_ridge=False,
    )
    sal_e = obs_e["salience_tiles"][0]
    _, top_i = torch.topk(sal_e, f_exp_keep, largest=True, sorted=True)
    keep_i, _ = torch.sort(top_i)

    wg_k = wg.to(compute_dtype).index_select(0, keep_i)
    wu_k = wu.to(compute_dtype).index_select(0, keep_i)
    wd_k_init = wd.to(compute_dtype).index_select(1, keep_i)
    a_s_k_w = a_s_w.index_select(1, keep_i)
    wd_k, refit_ok = _refit_kept_down_proj_device_v80(
        a_s_k_w,
        y_t_w,
        wd_k_init,
        ridge_mu=ridge_mu,
        orig_dtype=compute_dtype,
        ridge_rel_floor=ridge_rel_floor,
    )
    ok_all = (
        obs_e["ok"]
        & refit_ok
        & torch.isfinite(wg_k).all()
        & torch.isfinite(wu_k).all()
        & torch.isfinite(wd_k).all()
    )

    act_s_k = act_s_raw.index_select(1, keep_i)
    y_s_k_raw = act_s_k @ wd_k.to(torch.float64).transpose(0, 1)
    y_s_k_safe = torch.where(has_route_s, y_s_k_raw, torch.zeros_like(y_s_k_raw))
    y_s_contrib = torch.where(has_route_s, w_tok_s * y_s_k_safe, torch.zeros_like(y_s_k_safe))
    return y_t_contrib, y_s_contrib, wg_k, wu_k, wd_k, ok_all


def _run_mixer_microbatched_device_v80(
    h_in: Tensor,
    in_norm_w: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    bq: Tensor | None,
    bk: Tensor | None,
    bv: Tensor | None,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    rope_linear_factor: float,
    q_chunk: int,
    k_chunk: int,
    microbatch_m: int,
    doc_ids: Tensor | None,
) -> Tensor:
    """Microbatched pure-GPU mixer forward honoring planner ``microbatch_m`` (0 host syncs)."""
    bsz, seq_len, _ = h_in.shape
    seq_step = max(1, min(bsz, microbatch_m // max(1, seq_len)))
    if seq_step >= bsz:
        xn = _rms_norm_device_v80(h_in, in_norm_w, eps=rms_eps)
        q = F.linear(xn, wq, bq).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = F.linear(xn, wk, bk).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(xn, wv, bv).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        q, k = _apply_rope_device_v80(q, k, rope_theta=rope_theta, rope_linear_factor=rope_linear_factor)
        attn = _tiled_causal_gqa_v80(q, k, v, q_chunk=q_chunk, k_chunk=k_chunk, doc_ids=doc_ids)
        attn_f = attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
        return h_in + F.linear(attn_f, wo)

    out_chunks: list[Tensor] = []
    for b0 in range(0, bsz, seq_step):
        b1 = min(bsz, b0 + seq_step)
        hb = h_in[b0:b1]
        db = doc_ids[b0:b1] if doc_ids is not None else None
        cur_b = b1 - b0
        xn = _rms_norm_device_v80(hb, in_norm_w, eps=rms_eps)
        q = F.linear(xn, wq, bq).view(cur_b, seq_len, num_heads, head_dim).transpose(1, 2)
        k = F.linear(xn, wk, bk).view(cur_b, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(xn, wv, bv).view(cur_b, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        q, k = _apply_rope_device_v80(q, k, rope_theta=rope_theta, rope_linear_factor=rope_linear_factor)
        attn = _tiled_causal_gqa_v80(q, k, v, q_chunk=q_chunk, k_chunk=k_chunk, doc_ids=db)
        attn_f = attn.transpose(1, 2).contiguous().view(cur_b, seq_len, num_heads * head_dim)
        out_chunks.append(hb + F.linear(attn_f, wo))
    return torch.cat(out_chunks, dim=0)


def _gather_kept_ffn_weights_pure_device_v80(
    tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor, Tensor, Tensor]]],
    keep_idx: Tensor,
    *,
    d: int,
    compute_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU tiled gather of kept FFN neurons (zero CPU dicts/cat/index_select)."""
    f_keep = keep_idx.shape[0]
    wg_kept = torch.zeros((f_keep, d), dtype=compute_dtype, device=device)
    wu_kept = torch.zeros((f_keep, d), dtype=compute_dtype, device=device)
    wd_kept = torch.zeros((d, f_keep), dtype=compute_dtype, device=device)
    for f0, f1, g_wg, g_wu, g_wd in tile_iter_fn():
        in_tile = (keep_idx >= f0) & (keep_idx < f1)
        loc = torch.where(in_tile, keep_idx - f0, torch.zeros_like(keep_idx))
        m_row = in_tile.unsqueeze(1)
        m_col = in_tile.unsqueeze(0)
        wg_kept = wg_kept + torch.where(m_row, g_wg.index_select(0, loc), torch.zeros_like(wg_kept))
        wu_kept = wu_kept + torch.where(m_row, g_wu.index_select(0, loc), torch.zeros_like(wu_kept))
        wd_kept = wd_kept + torch.where(m_col, g_wd.index_select(1, loc), torch.zeros_like(wd_kept))
    return wg_kept, wu_kept, wd_kept
