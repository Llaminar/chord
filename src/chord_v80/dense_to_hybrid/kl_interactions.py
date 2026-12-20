# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streamed chunked-vocab KL, signed pairwise interactions, and 4-arm Shapley decomposition (§2.5)."""

from __future__ import annotations

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_float_strict,
    _validate_int_strict,
)


def streamed_terminal_kl_from_hidden_v80(
    teacher_hidden: Tensor,
    student_hidden: Tensor,
    teacher_head_w: Tensor,
    student_head_w: Tensor | None = None,
    *,
    teacher_bias: Tensor | None = None,
    student_bias: Tensor | None = None,
    vocab_chunk_size: int = 8192,
    token_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact streamed chunked-vocabulary forward KL ``D_KL(p_T || p_S)`` (ZERO ``[N, V]`` alloc, ``#666`` pure).

    Uses two-pass online log-sum-exp + centered expectation reduction in FP64 so ``[N, V]`` is NEVER
    materialized and arbitrarily shifted logits remain cancellation-free.
    Returns ``(mean_kl_scalar, per_token_kl [N])``.
    """
    if teacher_hidden.ndim != 2 or student_hidden.ndim != 2:
        raise ValueError("Expected 2D [N, D] hidden states")
    n_tok, d_m = int(teacher_hidden.size(0)), int(teacher_hidden.size(1))
    if tuple(student_hidden.shape) != (n_tok, d_m):
        raise ValueError("teacher_hidden and student_hidden shape mismatch")
    dev = teacher_hidden.device
    v_size = int(teacher_head_w.size(0))
    if int(teacher_head_w.size(1)) != d_m:
        raise ValueError("teacher_head_w hidden dim mismatch")
    s_head = teacher_head_w if student_head_w is None else student_head_w
    if tuple(s_head.shape) != (v_size, d_m):
        raise ValueError("student_head_w shape mismatch")
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1
    if n_tok == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return z0, torch.empty((0,), device=dev, dtype=torch.float64)

    with _no_autocast_ctx(dev):
        th = teacher_hidden.to(dtype=torch.float64)
        sh = student_hidden.to(dtype=torch.float64)

        mt = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zt = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        ms = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zs = torch.zeros((n_tok,), device=dev, dtype=torch.float64)

        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
            ws = s_head[v0:v1].to(dtype=torch.float64)
            zt_blk = th @ wt.t()
            zs_blk = sh @ ws.t()
            if teacher_bias is not None:
                zt_blk = zt_blk + teacher_bias[v0:v1].to(dtype=torch.float64)
            if student_bias is not None:
                zs_blk = zs_blk + student_bias[v0:v1].to(dtype=torch.float64)

            mt_b = zt_blk.amax(dim=-1)
            mt_n = torch.maximum(mt, mt_b)
            zt = zt * torch.where(zt > 0.0, torch.exp(mt - mt_n), torch.zeros_like(mt_n)) + torch.exp(
                zt_blk - mt_n.unsqueeze(-1)
            ).sum(dim=-1)
            mt = mt_n

            ms_b = zs_blk.amax(dim=-1)
            ms_n = torch.maximum(ms, ms_b)
            zs = zs * torch.where(zs > 0.0, torch.exp(ms - ms_n), torch.zeros_like(ms_n)) + torch.exp(
                zs_blk - ms_n.unsqueeze(-1)
            ).sum(dim=-1)
            ms = ms_n

        log_zt = torch.log(zt.clamp_min(1e-300))
        log_zs = torch.log(zs.clamp_min(1e-300))

        kl_tok = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
            ws = s_head[v0:v1].to(dtype=torch.float64)
            zt_blk = th @ wt.t()
            zs_blk = sh @ ws.t()
            if teacher_bias is not None:
                zt_blk = zt_blk + teacher_bias[v0:v1].to(dtype=torch.float64)
            if student_bias is not None:
                zs_blk = zs_blk + student_bias[v0:v1].to(dtype=torch.float64)
            log_pt = (zt_blk - mt.unsqueeze(-1)) - log_zt.unsqueeze(-1)
            log_ps = (zs_blk - ms.unsqueeze(-1)) - log_zs.unsqueeze(-1)
            pt = torch.exp(log_pt)
            kl_tok = kl_tok + (pt * (log_pt - log_ps)).sum(dim=-1)

        kl_tok = torch.where(torch.isfinite(kl_tok), kl_tok.clamp_min(0.0), kl_tok)
        if token_weights is not None:
            tw = token_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            mean_kl = (kl_tok * tw).sum() / tw.sum().clamp_min(1e-30)
        else:
            mean_kl = kl_tok.mean()
        return mean_kl, kl_tok


def compute_signed_pairwise_interaction_matrix_v80(
    k_base: Tensor,
    k_single: Tensor,
    k_pair: Tensor,
) -> Tensor:
    """Exact discrete mixed difference ``I_ij = K(S_ij) - K(S_i) - K(S_j) + K(S_0)`` with zero diagonal (§2.5)."""
    r = int(k_single.size(0))
    if tuple(k_pair.shape) != (r, r):
        raise ValueError(f"Expected k_pair ({r}, {r}), got {tuple(k_pair.shape)}")
    with _no_autocast_ctx(k_single.device):
        kb = k_base.to(dtype=torch.float64)
        ks = k_single.to(dtype=torch.float64)
        kp = 0.5 * (k_pair.to(dtype=torch.float64) + k_pair.to(dtype=torch.float64).t())
        inter = kp - ks.unsqueeze(1) - ks.unsqueeze(0) + kb
        diag_m = torch.eye(r, device=k_single.device, dtype=torch.bool)
        return torch.where(diag_m, torch.zeros_like(inter), inter)


def compute_control_a_four_arm_shapley_v80(
    k_00: float,
    k_10: float,
    k_01: float,
    k_11: float,
) -> dict[str, float]:
    """Exact 4-arm ``M00/M10/M01/M11`` vocabulary-vs-FFN Shapley decomposition (§2.5, ``FT70``)."""
    v00 = _validate_float_strict(k_00, "k_00")
    v10 = _validate_float_strict(k_10, "k_10")
    v01 = _validate_float_strict(k_01, "k_01")
    v11 = _validate_float_strict(k_11, "k_11")
    delta_v = v10 - v00
    delta_f = v01 - v00
    i_vf = v11 - v10 - v01 + v00
    phi_v = delta_v + 0.5 * i_vf
    phi_f = delta_f + 0.5 * i_vf
    total_excess = v11 - v00
    identity_residual = abs((phi_v + phi_f) - total_excess)
    return {
        "k_00": v00,
        "k_10_vocab_only": v10,
        "k_01_ffn_only": v01,
        "k_11_full": v11,
        "delta_v": delta_v,
        "delta_f": delta_f,
        "interaction_ivf": i_vf,
        "shapley_vocab_phi_v": phi_v,
        "shapley_ffn_phi_f": phi_f,
        "total_excess": total_excess,
        "identity_residual": identity_residual,
    }
