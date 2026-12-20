# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU OOC vocabulary row-tile SVD, 1-pass Chan diagonal Fisher, and terminal RMSNorm Newton."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import Tensor

import chord_v80.numerics.jacobi as _jacobi_mod
from chord_v80.numerics.chunked_kl import (
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    h_cap_ooc29_f64,
    phi_ooc29_f64,
)
from chord_v80.ooc_streaming.ledger import _validate_int
from chord_v80.ooc_streaming.triton_ooc_kernels import (
    chan_mean_and_var_tile_v80,
    make_triton_kl_tile_hooks_v80,
)


def _chan_merge_moments_f64(
    m_cur: Tensor,
    s_cur: Tensor,
    mu_cur: Tensor,
    var_cur: Tensor,
    m_blk: Tensor,
    s_blk: Tensor,
    mu_blk: Tensor,
    var_blk: Tensor,
    *,
    is_first: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact online-max parallel Chan merge of weighted mean and variance (zero host syncs)."""
    if is_first:
        return m_blk, s_blk, mu_blk, var_blk
    m_new = torch.maximum(m_cur, m_blk)
    w_a = s_cur * torch.exp(m_cur - m_new)
    w_b = s_blk * torch.exp(m_blk - m_new)
    w_tot = (w_a + w_b).clamp_min(1e-300)
    wa_col = w_a.unsqueeze(-1)
    wb_col = w_b.unsqueeze(-1)
    wt_col = w_tot.unsqueeze(-1)
    delta = mu_blk - mu_cur
    mu_blend = torch.where(
        wb_col >= wa_col,
        mu_blk + (wa_col / wt_col) * (mu_cur - mu_blk),
        mu_cur + (wb_col / wt_col) * delta,
    )
    mu_new = torch.where(wa_col == 0.0, mu_blk, torch.where(wb_col == 0.0, mu_cur, mu_blend))
    cross = torch.where(
        (wa_col == 0.0) | (wb_col == 0.0), torch.zeros_like(delta), (wa_col * wb_col / wt_col) * delta.square()
    )
    var_blend = (wa_col * var_cur + wb_col * var_blk + cross) / wt_col
    var_new = torch.where(wa_col == 0.0, var_blk, torch.where(wb_col == 0.0, var_cur, var_blend))
    return m_new, w_a + w_b, mu_new, var_new.clamp_min(0.0)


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
    """``O(d^2 + c_v * d)`` VRAM row-tiled vocab Gram + fast top-r/Jacobi SVD + Head-Tail compile."""
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    d = _validate_int(hidden_dim, "hidden_dim", min_val=1)
    v_head = _validate_int(head_size, "head_size", min_val=0, max_val=v_tot)
    r_tail = _validate_int(tail_rank, "tail_rank", min_val=1)
    r_eff = min(r_tail, d)
    gemm_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32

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
            wt_g = w_tile[t_start:].to(gemm_dt)
            g_tail = g_tail + (wt_g.transpose(0, 1) @ wt_g).to(torch.float64)
    if not saw_any:
        raise ValueError("vocab_tile_iter_fn yielded zero tiles")

    top_k_fn = getattr(_jacobi_mod, "top_k_eigh_f64", None)
    if top_k_fn is not None and d > 64 and r_eff < d // 2:
        eigvals, eigvecs, eig_ok = top_k_fn(g_tail, r_eff)[:3]
        v_basis = eigvecs[:, :r_eff]
    else:
        eigvals, eigvecs, eig_ok, _, _ = _jacobi_mod.jacobi_eigh_f64(g_tail, n_sweeps=jacobi_sweeps)
        v_basis = eigvecs[:, :r_eff]

    v_basis_g = v_basis.to(gemm_dt)
    tail_u_tiles: list[tuple[int, int, Tensor]] = []
    if v_tot > v_head:
        for r0, r1, w_tile in vocab_tile_iter_fn():
            if r1 > v_head:
                t_start = max(0, v_head - r0)
                wt_g = w_tile[t_start:].to(gemm_dt)
                u_tile = (wt_g @ v_basis_g).to(orig_dtype)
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
    """Exact 1-pass ``O(N_cal * d + c_v * d)`` centered diagonal vocabulary Fisher (0 ``[4,c_v,d]`` alloc)."""
    _validate_int(num_probes, "num_probes", min_val=1)
    _validate_int(seed, "seed", min_val=0)
    m_tok, d = h_terminal.shape
    dev = h_terminal.device
    gemm_dt = torch.float64 if h_terminal.dtype == torch.float64 else torch.float32
    h_g = h_terminal.to(gemm_dt)

    m_cur = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    s_cur = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    mu_cur = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    var_cur = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    is_first = True

    for _, _, w_tile in vocab_tile_iter_fn():
        z_t = (h_g @ w_tile.to(gemm_dt).transpose(0, 1)).to(torch.float64)
        m_blk = z_t.amax(dim=-1)
        e_blk = torch.exp(z_t - m_blk.unsqueeze(-1))
        s_blk = e_blk.sum(dim=-1)
        p_blk = e_blk / s_blk.clamp_min(1e-300).unsqueeze(-1)
        w64 = w_tile.to(torch.float64)
        w_bar = w64.mean(dim=0)
        w_c = w64 - w_bar.unsqueeze(0)
        mu_blk, var_blk = chan_mean_and_var_tile_v80(p_blk, w64, w_bar, w_c)
        m_cur, s_cur, mu_cur, var_cur = _chan_merge_moments_f64(
            m_cur, s_cur, mu_cur, var_cur, m_blk, s_blk, mu_blk, var_blk, is_first=is_first
        )
        is_first = False

    exact_diag = var_cur.clamp_min(0.0).mean(dim=0)
    finite = torch.isfinite(exact_diag).all() & torch.isfinite(h_g).all()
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
    return_cert: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Streamed 1-pass Chan Fisher-Newton step for terminal RMSNorm gain with atomic rollback."""
    dev = h_student_pre_norm.device
    orig_dtype = norm_weight_init.dtype
    gemm_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
    m_tok, d = h_student_pre_norm.shape
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=vocab_size - 1)
    p1_hook, p2_hook = make_triton_kl_tile_hooks_v80(dev)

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
        _make_tile_fn(h_stu_init),
        num_tokens=m_tok,
        vocab_size=vocab_size,
        chunk_v=c_v,
        device=dev,
        pass1_tile_fn=p1_hook,
        pass2_tile_fn=p2_hook,
    )
    kl_before = cert_before["kl_ts"]

    h_tg = h_teacher.to(gemm_dt)
    h_sg = h_stu_init.to(gemm_dt)
    mz_cur = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    ms_cur = mz_cur.clone()
    sz_cur = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    ss_cur = sz_cur.clone()
    ew_z = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    ew_s = ew_z.clone()
    var_w_s = ew_z.clone()
    is_first = True

    shared_head = student_vocab_tile_iter_fn is None
    pair_iter = (
        ((t, t) for t in vocab_tile_iter_fn())
        if shared_head
        else zip(vocab_tile_iter_fn(), student_vocab_tile_iter_fn(), strict=True)
    )
    for (_, _, wt), (_, _, ws) in pair_iter:
        wt_g = wt.to(gemm_dt)
        ws_g = wt_g if shared_head else ws.to(gemm_dt)
        zt = (h_tg @ wt_g.transpose(0, 1)).to(torch.float64)
        zs = (h_sg @ ws_g.transpose(0, 1)).to(torch.float64)

        mz_b = zt.amax(dim=-1)
        ez_b = torch.exp(zt - mz_b.unsqueeze(-1))
        sz_b = ez_b.sum(dim=-1)
        pz_b = ez_b / sz_b.clamp_min(1e-300).unsqueeze(-1)

        ms_b = zs.amax(dim=-1)
        es_b = torch.exp(zs - ms_b.unsqueeze(-1))
        ss_b = es_b.sum(dim=-1)
        ps_b = es_b / ss_b.clamp_min(1e-300).unsqueeze(-1)

        ws64 = ws.to(torch.float64)
        ws_bar = ws64.mean(dim=0)
        ws_c = ws64 - ws_bar.unsqueeze(0)
        mu_z_b = pz_b @ ws64
        mu_s_b, var_s_b = chan_mean_and_var_tile_v80(ps_b, ws64, ws_bar, ws_c)

        if is_first:
            mz_cur, sz_cur, ew_z = mz_b, sz_b, mu_z_b
        else:
            mz_new = torch.maximum(mz_cur, mz_b)
            wa_z = sz_cur * torch.exp(mz_cur - mz_new)
            wb_z = sz_b * torch.exp(mz_b - mz_new)
            wa_zc = wa_z.unsqueeze(-1)
            wb_zc = wb_z.unsqueeze(-1)
            wt_z = (wa_z + wb_z).clamp_min(1e-300).unsqueeze(-1)
            ew_blend = torch.where(
                wb_zc >= wa_zc,
                mu_z_b + (wa_zc / wt_z) * (ew_z - mu_z_b),
                ew_z + (wb_zc / wt_z) * (mu_z_b - ew_z),
            )
            ew_z = torch.where(wa_zc == 0.0, mu_z_b, torch.where(wb_zc == 0.0, ew_z, ew_blend))
            mz_cur, sz_cur = mz_new, wa_z + wb_z

        ms_cur, ss_cur, ew_s, var_w_s = _chan_merge_moments_f64(
            ms_cur, ss_cur, ew_s, var_w_s, ms_b, ss_b, mu_s_b, var_s_b, is_first=is_first
        )
        is_first = False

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
        pass1_tile_fn=p1_hook,
        pass2_tile_fn=p2_hook,
    )
    kl_after = cert_after["kl_ts"]
    accepted = cand_finite & cert_after["all_finite"] & cert_after["ts_sandwich_ok"] & (kl_after < kl_before)
    g_final = torch.where(accepted, g_cand_safe, g_init)
    kl_final = torch.where(accepted, kl_after, kl_before)
    if return_cert:
        cert_final = {k: torch.where(accepted, cert_after[k], cert_before[k]) for k in cert_before}
        return g_final, accepted, kl_before, kl_final, cert_final
    return g_final, accepted, kl_before, kl_final


__all__ = [
    "estimate_diagonal_fisher_jvp_device_v80",
    "exact_vocab_tiled_kl_and_ooc29_cert_v80",
    "fit_terminal_rms_gain_streamed_v80",
    "h_cap_ooc29_f64",
    "phi_ooc29_f64",
    "vocab_row_tile_svd_and_compile_v80",
]
