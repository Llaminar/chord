# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU OOC vocabulary row-tile SVD, centered diagonal Fisher, and terminal RMSNorm gain Newton."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.chunked_kl import (
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    h_cap_ooc29_f64,
    phi_ooc29_f64,
)
from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.ooc_streaming.ledger import _validate_int


def vocab_row_tile_svd_and_compile_v80(
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    *,
    vocab_size: int,
    hidden_dim: int,
    head_size: int,
    tail_rank: int,
    device: torch.device,
    orig_dtype: torch.dtype,
    jacobi_sweeps: int = 12,
    on_head_tile: Callable[[int, int, Tensor], None] | None = None,
    on_tail_u_tile: Callable[[int, int, Tensor], None] | None = None,
) -> dict[str, Any]:
    """``O(d^2 + c_v * d)`` VRAM row-tiled vocab Gram + Brent-Luk Jacobi SVD + Head-Tail compilation."""
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    d = _validate_int(hidden_dim, "hidden_dim", min_val=1)
    v_head = _validate_int(head_size, "head_size", min_val=0, max_val=v_tot)
    r_tail = _validate_int(tail_rank, "tail_rank", min_val=1)
    r_eff = min(r_tail, d)

    g_tail = torch.zeros((d, d), dtype=torch.float64, device=device)
    head_tiles: list[tuple[int, int, Tensor]] = []
    saw_any = False
    for r0, r1, w_tile in vocab_tile_iter_fn():
        saw_any = True
        if r1 - r0 >= v_tot:
            raise ValueError(f"Vocab tile width {r1 - r0} must be strictly < V={v_tot}")
        if r0 < v_head:
            h_end = min(r1, v_head) - r0
            h_sub = w_tile[:h_end]
            if on_head_tile is not None:
                on_head_tile(r0, min(r1, v_head), h_sub)
            else:
                head_tiles.append((r0, min(r1, v_head), h_sub.clone()))
        if r1 > v_head:
            t_start = max(0, v_head - r0)
            wt64 = w_tile[t_start:].to(torch.float64)
            g_tail = g_tail + wt64.transpose(0, 1) @ wt64
    if not saw_any:
        raise ValueError("vocab_tile_iter_fn yielded zero tiles")

    eigvals, eigvecs, eig_ok, _, _ = jacobi_eigh_f64(g_tail, n_sweeps=jacobi_sweeps)
    v_basis = eigvecs[:, :r_eff]

    tail_u_tiles: list[tuple[int, int, Tensor]] = []
    if v_tot > v_head:
        for r0, r1, w_tile in vocab_tile_iter_fn():
            if r1 > v_head:
                t_start = max(0, v_head - r0)
                wt64 = w_tile[t_start:].to(torch.float64)
                u_tile = (wt64 @ v_basis).to(orig_dtype)
                if on_tail_u_tile is not None:
                    on_tail_u_tile(max(r0, v_head), r1, u_tile)
                else:
                    tail_u_tiles.append((max(r0, v_head), r1, u_tile))

    return {
        "w_head": None,
        "head_tiles": head_tiles if on_head_tile is None else None,
        "v_basis": v_basis.to(orig_dtype),
        "v_basis_f64": v_basis,
        "tail_u_tiles": tail_u_tiles if on_tail_u_tile is None else None,
        "tail_eigvals": eigvals,
        "eig_ok": eig_ok,
        "head_size": v_head,
        "tail_rank": r_eff,
    }


def estimate_diagonal_fisher_jvp_device_v80(
    h_terminal: Tensor,
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    *,
    num_probes: int = 8,
    seed: int = 8001,
) -> Tensor:
    """Exact matrix-free ``O(N_cal * d + c_v * d)`` VRAM centered diagonal vocabulary Fisher (OOC42)."""
    _validate_int(num_probes, "num_probes", min_val=1)
    _validate_int(seed, "seed", min_val=0)
    m_tok, d = h_terminal.shape
    dev = h_terminal.device
    h64 = h_terminal.to(torch.float64)

    max_z = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        z_t = h64 @ w_tile.to(torch.float64).transpose(0, 1)
        max_z = torch.maximum(max_z, z_t.amax(dim=-1))

    sum_e = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    mean_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        w64 = w_tile.to(torch.float64)
        z_t = h64 @ w64.transpose(0, 1)
        e_t = torch.exp(z_t - max_z.unsqueeze(-1))
        sum_e = sum_e + e_t.sum(dim=-1)
        mean_w = mean_w + (e_t @ w64)

    inv_z = (1.0 / sum_e.clamp_min(1e-300)).unsqueeze(-1)
    ew = mean_w * inv_z

    var_acc = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        w64 = w_tile.to(torch.float64)
        z_t = h64 @ w64.transpose(0, 1)
        p_t = torch.exp(z_t - max_z.unsqueeze(-1)) * inv_z
        m_blk = min(m_tok, 4)
        for m0 in range(0, m_tok, m_blk):
            m1 = min(m_tok, m0 + m_blk)
            diff = w64.unsqueeze(0) - ew[m0:m1].unsqueeze(1)
            var_acc[m0:m1] = var_acc[m0:m1] + (p_t[m0:m1].unsqueeze(-1) * (diff * diff)).sum(dim=1)

    exact_diag = var_acc.clamp_min(0.0).mean(dim=0)
    finite = torch.isfinite(exact_diag).all() & torch.isfinite(h64).all()
    return torch.where(finite, exact_diag, torch.ones((d,), dtype=torch.float64, device=dev))


def fit_terminal_rms_gain_streamed_v80(
    h_teacher: Tensor,
    h_student_pre_norm: Tensor,
    norm_weight_init: Tensor,
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    vocab_tile_fetch_fn: Callable[[int, int], Tensor],
    *,
    vocab_size: int,
    chunk_v: int,
    rms_eps: float = 1e-6,
    ridge_eps: float = 1e-4,
    max_step_norm: float = 0.25,
    student_logit_tile_fn: Callable[[Tensor, int, int], Tensor] | None = None,
    student_vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Streamed damped diagonal Fisher-Newton step for terminal RMSNorm gain with atomic rollback."""
    dev = h_student_pre_norm.device
    orig_dtype = norm_weight_init.dtype
    m_tok, d = h_student_pre_norm.shape
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=vocab_size - 1)

    s_f32 = h_student_pre_norm.to(torch.float32)
    inv_rms = torch.rsqrt(s_f32.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
    s_norm_dep = (s_f32 * inv_rms).to(orig_dtype)
    s_norm64 = s_norm_dep.to(torch.float64)

    g_init = norm_weight_init.to(orig_dtype)
    h_stu_init = s_norm_dep * g_init

    def _make_tile_fn(h_stu_cur: Tensor) -> Callable[[int, int], tuple[Tensor, Tensor, Tensor | None]]:
        def _fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor | None]:
            wt = vocab_tile_fetch_fn(v0, v1)
            zt = h_teacher @ wt.to(h_teacher.dtype).transpose(0, 1)
            if student_logit_tile_fn is not None:
                zs = student_logit_tile_fn(h_stu_cur, v0, v1)
            else:
                zs = h_stu_cur @ wt.to(h_stu_cur.dtype).transpose(0, 1)
            return zt, zs, None

        return _fn

    cert_before = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        _make_tile_fn(h_stu_init), num_tokens=m_tok, vocab_size=vocab_size, chunk_v=c_v, device=dev
    )
    kl_before = cert_before["kl_ts"]

    stu_iter_fn = student_vocab_tile_iter_fn if student_vocab_tile_iter_fn is not None else vocab_tile_iter_fn
    h_t64 = h_teacher.to(torch.float64)
    h_s64 = h_stu_init.to(torch.float64)
    max_z = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    max_s = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    for _, _, wt in vocab_tile_iter_fn():
        max_z = torch.maximum(max_z, (h_t64 @ wt.to(torch.float64).transpose(0, 1)).amax(dim=-1))
    for _, _, ws in stu_iter_fn():
        max_s = torch.maximum(max_s, (h_s64 @ ws.to(torch.float64).transpose(0, 1)).amax(dim=-1))

    sum_ez = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    sum_es = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    ez_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    es_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for (_, _, wt), (_, _, ws) in zip(vocab_tile_iter_fn(), stu_iter_fn(), strict=True):
        wt64 = wt.to(torch.float64)
        ws64 = ws.to(torch.float64)
        ez = torch.exp(h_t64 @ wt64.transpose(0, 1) - max_z.unsqueeze(-1))
        es = torch.exp(h_s64 @ ws64.transpose(0, 1) - max_s.unsqueeze(-1))
        sum_ez = sum_ez + ez.sum(dim=-1)
        sum_es = sum_es + es.sum(dim=-1)
        ez_w = ez_w + (ez @ ws64)
        es_w = es_w + (es @ ws64)

    ew_z = ez_w / sum_ez.unsqueeze(-1).clamp_min(1e-300)
    ew_s = es_w / sum_es.unsqueeze(-1).clamp_min(1e-300)

    var_w_s = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    inv_es = (1.0 / sum_es.clamp_min(1e-300)).unsqueeze(-1)
    for _, _, ws in stu_iter_fn():
        ws64 = ws.to(torch.float64)
        ps = torch.exp(h_s64 @ ws64.transpose(0, 1) - max_s.unsqueeze(-1)) * inv_es
        m_blk = min(m_tok, 4)
        for m0 in range(0, m_tok, m_blk):
            m1 = min(m_tok, m0 + m_blk)
            diff = ws64.unsqueeze(0) - ew_s[m0:m1].unsqueeze(1)
            var_w_s[m0:m1] = var_w_s[m0:m1] + (ps[m0:m1].unsqueeze(-1) * (diff * diff)).sum(dim=1)
    var_w_s = var_w_s.clamp_min(0.0)

    grad = (s_norm64 * (ew_s - ew_z)).mean(dim=0)
    curv = ((s_norm64 * s_norm64) * var_w_s).mean(dim=0) + float(ridge_eps)
    step = -grad / curv
    step_norm = torch.linalg.vector_norm(step)
    scale = torch.where(
        step_norm > float(max_step_norm),
        float(max_step_norm) / step_norm.clamp_min(1e-30),
        torch.ones_like(step_norm),
    )
    g_cand = (g_init.to(torch.float64) + step * scale).to(orig_dtype)
    cand_finite = torch.isfinite(g_cand).all()
    g_cand_safe = torch.where(cand_finite, g_cand, g_init)

    cert_after = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        _make_tile_fn(s_norm_dep * g_cand_safe),
        num_tokens=m_tok,
        vocab_size=vocab_size,
        chunk_v=c_v,
        device=dev,
    )
    kl_after = cert_after["kl_ts"]
    accepted = cand_finite & cert_after["all_finite"] & (kl_after < kl_before)
    g_final = torch.where(accepted, g_cand_safe, g_init)
    kl_final = torch.where(accepted, kl_after, kl_before)
    return g_final, accepted, kl_before, kl_final


__all__ = [
    "estimate_diagonal_fisher_jvp_device_v80",
    "exact_vocab_tiled_kl_and_ooc29_cert_v80",
    "fit_terminal_rms_gain_streamed_v80",
    "h_cap_ooc29_f64",
    "phi_ooc29_f64",
    "vocab_row_tile_svd_and_compile_v80",
]
