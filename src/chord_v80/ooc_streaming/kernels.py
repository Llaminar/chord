# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU OOC kernels: RMSNorm, Block-Schur, RoPE, tiled causal GQA, MoE tile forward, and FFN DP."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.numerics.cholesky_woodbury import (
    spd_cholesky_solve_f64,
    tiled_dual_ridge_and_woodbury_obs_v80,
)
from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.ooc_streaming.ledger import _validate_float, _validate_int

_EPS64: float = float(torch.finfo(torch.float64).eps)


def _device_spd_cholesky_solve_f64(
    mat: Tensor,
    rhs: Tensor,
    *,
    min_pivot: float = 1e-5,
    rel_tol: float = 1e-6,
    max_eq_cond: float = 1e10,
) -> tuple[Tensor, Tensor]:
    """Thin adapter delegating to shared ``chord_v80.numerics.spd_cholesky_solve_f64``."""
    return spd_cholesky_solve_f64(mat, rhs, min_pivot=min_pivot, max_eq_cond=max_eq_cond, rel_tol=rel_tol)


def _sym_eig_jacobi_device_f64(mat: Tensor, *, sweeps: int = 12) -> tuple[Tensor, Tensor, Tensor]:
    """Thin adapter delegating to shared ``chord_v80.numerics.jacobi_eigh_f64``."""
    evals, evecs, ok, _, _ = jacobi_eigh_f64(mat, n_sweeps=sweeps)
    return evals, evecs, ok


def _rms_norm_device_v80(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    cast_before_gain: bool = True,
) -> Tensor:
    """Exact Qwen2-compatible RMSNorm purely on device (zero host syncs)."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = x_f32 * inv_rms
    if cast_before_gain:
        return normed.to(orig_dtype) * weight.to(orig_dtype)
    return (normed * weight.to(torch.float32)).to(orig_dtype)


def block_schur_solve_v80(
    p_block: Tensor,
    q_block: Tensor,
    d_block: Tensor,
    u_rhs: Tensor,
    v_rhs: Tensor,
    *,
    min_pivot: float = 1e-5,
    min_schur_diag_ratio: float = 1e-8,
    rel_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Block-Schur elimination solver (Lean OOC52) in FP64 (100% pure device)."""
    p64 = p_block.to(torch.float64)
    q64 = q_block.to(torch.float64)
    d64 = d_block.to(torch.float64)
    u64 = u_rhs.to(torch.float64)
    v64 = v_rhs.to(torch.float64)
    n_p = p64.shape[0]
    n_d = d64.shape[0]
    k_rhs = u64.shape[1]
    if q64.shape != (n_p, n_d) or d64.shape != (n_d, n_d) or u64.shape[0] != n_p or v64.shape != (n_d, k_rhs):
        raise ValueError("Incompatible block_schur_solve_v80 dimensions")

    eye_p = torch.eye(n_p, dtype=torch.float64, device=p64.device)
    rhs_p = torch.cat([q64, u64, eye_p], dim=1)
    sol_p, ok_p = _device_spd_cholesky_solve_f64(p64, rhs_p, min_pivot=min_pivot, rel_tol=rel_tol)
    p_inv_q = sol_p[:, :n_d]
    p_inv_u = sol_p[:, n_d : n_d + k_rhs]
    p_inv = sol_p[:, n_d + k_rhs :]

    d_diag = torch.diagonal(d64)
    d_norm = torch.linalg.vector_norm(d64)
    d_asym = torch.linalg.vector_norm(d64 - d64.transpose(0, 1))
    d_sym_ok = torch.isfinite(d64).all() & (d_norm > 0.0) & (d_asym <= 1e-6 * d_norm) & (d_diag > 0.0).all()

    p_norm = torch.linalg.vector_norm(p64)
    q_norm = torch.linalg.vector_norm(q64)
    cond_p_est = torch.linalg.vector_norm(p_inv) * p_norm
    blk_scale = torch.maximum(torch.maximum(p_norm, q_norm), d_norm)
    p_min_diag = torch.diagonal(p64).amin().clamp_min(1e-300)
    schur_pert_scale = d_norm + (q_norm * q_norm) / p_min_diag
    schur_noise_floor = 1e3 * _EPS64 * cond_p_est * blk_scale
    schur_eig_floor = 1e4 * _EPS64 * cond_p_est * torch.maximum(blk_scale, schur_pert_scale)

    schur = d64 - q64.transpose(0, 1) @ p_inv_q
    schur_sym = 0.5 * (schur + schur.transpose(0, 1))
    l_s_raw, info_s_raw = torch.linalg.cholesky_ex(schur_sym)
    min_piv_sq = torch.diagonal(l_s_raw).amin().pow(2)
    schur_min_req = torch.maximum(float(min_schur_diag_ratio) * d_diag, schur_noise_floor)
    schur_rank_ok = (
        (info_s_raw == 0)
        & torch.isfinite(min_piv_sq)
        & torch.isfinite(schur_eig_floor)
        & (min_piv_sq > schur_eig_floor)
        & (min_piv_sq > float(min_schur_diag_ratio) * d_diag.amin())
    )
    schur_scale_ok = (
        d_sym_ok
        & torch.isfinite(p_norm)
        & torch.isfinite(q_norm)
        & torch.isfinite(d_norm)
        & torch.isfinite(cond_p_est)
        & (torch.diagonal(schur) >= schur_min_req).all()
        & schur_rank_ok
    )
    schur_rhs = v64 - q64.transpose(0, 1) @ p_inv_u
    y_sol, ok_s = _device_spd_cholesky_solve_f64(schur, schur_rhs, min_pivot=min_pivot, rel_tol=rel_tol)
    x_sol = p_inv_u - p_inv_q @ y_sol

    res1 = torch.linalg.vector_norm(p64 @ x_sol + q64 @ y_sol - u64)
    res2 = torch.linalg.vector_norm(q64.transpose(0, 1) @ x_sol + d64 @ y_sol - v64)
    rhs_norm = torch.linalg.vector_norm(u64) + torch.linalg.vector_norm(v64)
    coupled_ok = (
        torch.isfinite(res1)
        & torch.isfinite(res2)
        & torch.isfinite(rhs_norm)
        & torch.where(
            rhs_norm > 0.0,
            (res1 <= float(rel_tol) * rhs_norm) & (res2 <= float(rel_tol) * rhs_norm),
            (res1 == 0.0) & (res2 == 0.0),
        )
    )

    ok = ok_p & schur_scale_ok & ok_s & coupled_ok & torch.isfinite(x_sol).all() & torch.isfinite(y_sol).all()
    return (
        torch.where(ok, x_sol, torch.zeros_like(u64)),
        torch.where(ok, y_sol, torch.zeros_like(v64)),
        ok,
    )


def _apply_rope_device_v80(
    q: Tensor,
    k: Tensor,
    *,
    rope_theta: float = 1_000_000.0,
    rope_linear_factor: float = 1.0,
    positions: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Standard NeoX half-split RoPE purely on device with linear scaling support."""
    bsz, _, seq_len, head_dim = q.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    lin_fac = _validate_float(rope_linear_factor, "rope_linear_factor", min_val=0.0, strict_min=True)
    dev = q.device
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / float(head_dim))
    )
    if positions is None:
        pos = torch.arange(seq_len, dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1)
    else:
        pos = positions.to(dtype=torch.float32, device=dev)
    if lin_fac != 1.0:
        pos = pos / float(lin_fac)
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = torch.cos(freqs).unsqueeze(1)
    sin = torch.sin(freqs).unsqueeze(1)

    def _rot(t: Tensor) -> Tensor:
        t32 = t.to(torch.float32)
        t1 = t32[..., :half]
        t2 = t32[..., half:]
        out = torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)
        return out.to(t.dtype)

    return _rot(q), _rot(k)


def _tiled_causal_gqa_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    q_chunk: int = 16,
    k_chunk: int = 16,
    doc_ids: Tensor | None = None,
) -> Tensor:
    """Strictly sub-quadratic tiled causal GQA with online FP64 softmax & future-NaN isolation."""
    bsz, n_heads, seq_len, head_dim = q.shape
    n_kv = k.shape[1]
    if n_heads % n_kv != 0:
        raise ValueError(f"n_heads={n_heads} not divisible by n_kv={n_kv}")
    repeat_factor = n_heads // n_kv
    orig_dtype = q.dtype
    dev = q.device

    if seq_len > 1:
        qc = min(_validate_int(q_chunk, "q_chunk", min_val=1), seq_len - 1)
        kc = min(_validate_int(k_chunk, "k_chunk", min_val=1), seq_len - 1)
    else:
        qc = 1
        kc = 1

    scale = 1.0 / math.sqrt(float(head_dim))
    if repeat_factor > 1:
        k_exp = (
            k.unsqueeze(2)
            .expand(bsz, n_kv, repeat_factor, seq_len, head_dim)
            .reshape(bsz, n_heads, seq_len, head_dim)
        )
        v_exp = (
            v.unsqueeze(2)
            .expand(bsz, n_kv, repeat_factor, seq_len, head_dim)
            .reshape(bsz, n_heads, seq_len, head_dim)
        )
    else:
        k_exp = k
        v_exp = v

    out_chunks: list[Tensor] = []
    for qs in range(0, seq_len, qc):
        qe = min(seq_len, qs + qc)
        q_len = qe - qs
        q_blk = q[:, :, qs:qe, :].to(torch.float64)
        q_pos = torch.arange(qs, qe, device=dev).view(1, 1, q_len, 1)
        q_doc = doc_ids[:, qs:qe].view(bsz, 1, q_len, 1) if doc_ids is not None else None

        m_running = torch.full((bsz, n_heads, q_len, 1), -float("inf"), dtype=torch.float64, device=dev)
        l_running = torch.zeros((bsz, n_heads, q_len, 1), dtype=torch.float64, device=dev)
        acc = torch.zeros((bsz, n_heads, q_len, head_dim), dtype=torch.float64, device=dev)
        row_has_nan = torch.zeros((bsz, n_heads, q_len, 1), dtype=torch.bool, device=dev)

        for ks in range(0, qe, kc):
            ke = min(qe, ks + kc)
            k_len = ke - ks
            k_pos = torch.arange(ks, ke, device=dev).view(1, 1, 1, k_len)
            valid = k_pos <= q_pos
            if q_doc is not None and doc_ids is not None:
                k_doc = doc_ids[:, ks:ke].view(bsz, 1, 1, k_len)
                valid = valid & (q_doc == k_doc)

            k_blk_raw = k_exp[:, :, ks:ke, :].to(torch.float64)
            v_blk_raw = v_exp[:, :, ks:ke, :].to(torch.float64)
            k_finite = torch.isfinite(k_blk_raw)
            v_finite = torch.isfinite(v_blk_raw)
            k_clean = torch.where(k_finite, k_blk_raw, torch.zeros_like(k_blk_raw))
            v_clean = torch.where(v_finite, v_blk_raw, torch.zeros_like(v_blk_raw))

            scores = torch.matmul(q_blk, k_clean.transpose(-1, -2)) * scale
            k_bad_tok = (~k_finite).any(dim=-1).unsqueeze(2)
            row_has_nan = row_has_nan | (valid & (k_bad_tok | torch.isnan(scores))).any(dim=-1, keepdim=True)
            scores = torch.where(valid & k_bad_tok, torch.full_like(scores, float("nan")), scores)
            scores = torch.where(valid, scores, torch.full_like(scores, -float("inf")))

            blk_max = scores.amax(dim=-1, keepdim=True)
            has_valid = torch.isfinite(blk_max)
            m_new = torch.where(has_valid, torch.maximum(m_running, blk_max), m_running)

            exp_old = torch.where(
                torch.isfinite(m_running) & torch.isfinite(m_new),
                torch.exp(m_running - m_new),
                torch.zeros_like(m_running),
            )
            p_blk = torch.where(
                valid & torch.isfinite(m_new),
                torch.exp(scores - torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))),
                torch.zeros_like(scores),
            )
            v_blk_acc = torch.matmul(p_blk, v_clean)
            attended_bad_v = torch.matmul(valid.to(torch.float64), (~v_finite).to(torch.float64)) > 0.0
            v_blk_acc = torch.where(attended_bad_v, torch.full_like(v_blk_acc, float("nan")), v_blk_acc)

            l_running = l_running * exp_old + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * exp_old + v_blk_acc
            m_running = m_new

        out_blk = acc / l_running.clamp_min(1e-30)
        out_blk = torch.where(row_has_nan, torch.full_like(out_blk, float("nan")), out_blk)
        out_chunks.append(out_blk.to(orig_dtype))

    return torch.cat(out_chunks, dim=2)


def _deterministic_topk_merge_device_v80(
    top_vals: Tensor,
    top_idx: Tensor,
    new_vals: Tensor,
    new_idx: Tensor,
    k_act: int,
) -> tuple[Tensor, Tensor]:
    """Deterministic partition-independent top-k merge breaking ties by smallest ``expert_id``."""
    cand_v = torch.cat([top_vals, new_vals], dim=-1)
    cand_i = torch.cat([top_idx, new_idx], dim=-1)
    ord_id = torch.argsort(cand_i, dim=-1, stable=True)
    v_by_id = torch.gather(cand_v, 1, ord_id)
    i_by_id = torch.gather(cand_i, 1, ord_id)
    v_sorted, ord_v = torch.sort(v_by_id, dim=-1, descending=True, stable=True)
    i_sorted = torch.gather(i_by_id, 1, ord_v)
    return v_sorted[:, :k_act], i_sorted[:, :k_act]


def moe_expert_tile_forward_device_v80(
    x: Tensor,
    router_weight: Tensor | Callable[[], Iterator[tuple[int, int, Tensor]]],
    expert_tiles: Iterable[tuple[int, int, Tensor, Tensor, Tensor]],
    *,
    topk: int,
    router_tile_e: int | None = None,
    num_experts: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU ``O(E_tile)`` VRAM MoE expert-tile forward with deterministic tie-breaking."""
    k_act = _validate_int(topk, "topk", min_val=1)
    orig_dtype = x.dtype
    m_tok = x.shape[0]
    dev = x.device
    x64 = x.to(torch.float64)

    top_vals = torch.full((m_tok, k_act), -float("inf"), dtype=torch.float64, device=dev)
    top_idx = torch.full((m_tok, k_act), 1 << 60, dtype=torch.long, device=dev)

    if isinstance(router_weight, Tensor):
        n_exp = router_weight.shape[0]
        if k_act > n_exp:
            raise ValueError(f"topk={k_act} exceeds num_experts={n_exp}")
        r_tile = (
            _validate_int(router_tile_e, "router_tile_e", min_val=1, max_val=n_exp)
            if router_tile_e is not None
            else min(n_exp, max(k_act, 16))
        )
        for e0 in range(0, n_exp, r_tile):
            e1 = min(n_exp, e0 + r_tile)
            rw_t = router_weight[e0:e1].to(torch.float64)
            logits_t = x64 @ rw_t.transpose(0, 1)
            idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(m_tok, -1)
            top_vals, top_idx = _deterministic_topk_merge_device_v80(top_vals, top_idx, logits_t, idx_t, k_act)
    else:
        seen_e = 0
        for e0, e1, rw_tile in router_weight():
            seen_e += e1 - e0
            logits_t = x64 @ rw_tile.to(torch.float64).transpose(0, 1)
            idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(m_tok, -1)
            top_vals, top_idx = _deterministic_topk_merge_device_v80(top_vals, top_idx, logits_t, idx_t, k_act)
        if seen_e < k_act:
            raise ValueError(f"Router tile iterator yielded {seen_e} experts < topk={k_act}")

    top_w = F.softmax(top_vals, dim=-1)
    expert_sorted_perm = torch.argsort(top_idx.reshape(-1), stable=True)

    out64 = torch.zeros_like(x64)
    saw_any = False
    for e_start, e_end, wg_tile, wu_tile, wd_tile in expert_tiles:
        saw_any = True
        n_e = e_end - e_start
        for local_e in range(n_e):
            eid = e_start + local_e
            mask_e = top_idx == eid
            has_route = mask_e.any(dim=-1, keepdim=True)
            w_tok = torch.where(mask_e, top_w, torch.zeros_like(top_w)).sum(dim=-1, keepdim=True)
            wg = wg_tile[local_e].to(torch.float64)
            wu = wu_tile[local_e].to(torch.float64)
            wd = wd_tile[local_e].to(torch.float64)
            h_act = F.silu(x64 @ wg.transpose(0, 1)) * (x64 @ wu.transpose(0, 1))
            y_e = h_act @ wd.transpose(0, 1)
            y_safe = torch.where(has_route, y_e, torch.zeros_like(y_e))
            out64 = out64 + torch.where(has_route, w_tok * y_safe, torch.zeros_like(y_safe))
    if not saw_any:
        raise ValueError("expert_tiles yielded zero tiles")
    return out64.to(orig_dtype), expert_sorted_perm


def solve_global_ffn_dp_device_v80(
    distortion_table: Tensor,
    width_grid: Sequence[int],
    total_width_budget: int,
    *,
    return_ok: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Exact pure-GPU global discrete Bellman DP for cross-layer FFN width allocation (OOC07/OOC49)."""
    if distortion_table.ndim != 2:
        raise ValueError(f"distortion_table must be 2D [L, K], got {tuple(distortion_table.shape)}")
    num_layers, k_cnt = distortion_table.shape
    if len(width_grid) != k_cnt or k_cnt == 0:
        raise ValueError("width_grid length must match distortion_table.shape[1] > 0")
    widths = [_validate_int(w, f"width_grid[{i}]", min_val=1) for i, w in enumerate(width_grid)]
    budget = _validate_int(total_width_budget, "total_width_budget", min_val=num_layers * min(widths))

    dev = distortion_table.device
    dist64 = distortion_table.to(torch.float64)
    inputs_finite = torch.isfinite(dist64).all()
    dist_safe = torch.where(inputs_finite, dist64, torch.zeros_like(dist64))
    w_t = torch.stack([torch.full((), w, dtype=torch.long, device=dev) for w in widths], dim=0)

    dp = torch.full((budget + 1,), float("inf"), dtype=torch.float64, device=dev)
    dp[0] = 0.0
    choice_hist: list[Tensor] = []

    for l_idx in range(num_layers):
        cands_list: list[Tensor] = []
        for k_idx, w_val in enumerate(widths):
            row = torch.full((budget + 1,), float("inf"), dtype=torch.float64, device=dev)
            if w_val <= budget:
                row[w_val:] = dp[: budget + 1 - w_val] + dist_safe[l_idx, k_idx]
            cands_list.append(row)
        cands = torch.stack(cands_list, dim=0)
        best_vals, best_k = cands.min(dim=0)
        dp = best_vals
        choice_hist.append(best_k)

    best_b = torch.argmin(dp)
    min_dist = dp.index_select(0, best_b).squeeze(0)
    dp_ok = inputs_finite & torch.isfinite(min_dist)

    chosen_rev: list[Tensor] = []
    cur_b = best_b
    for l_idx in range(num_layers - 1, -1, -1):
        k_sel = choice_hist[l_idx].index_select(0, cur_b).squeeze(0)
        w_sel = w_t.index_select(0, k_sel).squeeze(0)
        chosen_rev.append(w_sel)
        cur_b = (cur_b - w_sel).clamp_min(0)
    chosen_rev.reverse()
    chosen = torch.stack(chosen_rev, dim=0)
    min_dist_out = torch.where(dp_ok, min_dist, torch.full_like(min_dist, float("nan")))
    if return_ok:
        return chosen, min_dist_out, dp_ok
    return chosen, min_dist_out


__all__ = [
    "_apply_rope_device_v80",
    "_deterministic_topk_merge_device_v80",
    "_device_spd_cholesky_solve_f64",
    "_rms_norm_device_v80",
    "_sym_eig_jacobi_device_f64",
    "_tiled_causal_gqa_v80",
    "block_schur_solve_v80",
    "moe_expert_tile_forward_device_v80",
    "solve_global_ffn_dp_device_v80",
    "tiled_dual_ridge_and_woodbury_obs_v80",
]
