# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Recomputing streamed FP64 completion CE & masked byte-GKD autograd functions (B15/B17)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.triton_byte_gkd import (
    NUM_BYTE_BUCKETS_V80,
    compute_byte_level_divergences_v80,
)


class _RecomputingChunkedCELossFn(torch.autograd.Function):
    """Exact FP64 streamed completion CE with recomputing tiled backward (ZERO saved logit tiles, B15)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Tensor,
        targets: Tensor,
        mask: Tensor,
        lm_weight: Tensor,
        lm_bias: Tensor | None,
        vocab_chunk_size: int,
    ) -> Tensor:
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
        dev = hidden.device
        chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
        tgt_i64 = targets.to(device=dev, dtype=torch.int64)
        m64 = mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)

        max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        tgt_logit = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(hidden.detach(), lm_weight[start:end].detach().transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].detach().to(torch.float64).unsqueeze(0)
            tile_max = z_t.amax(dim=-1)
            new_max = torch.maximum(max_z, tile_max)
            sum_e = sum_e * torch.exp(max_z - new_max) + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
            max_z = new_max
            in_tile = (tgt_i64 >= start) & (tgt_i64 < end)
            loc = (tgt_i64 - start).clamp(0, end - start - 1).unsqueeze(-1)
            tgt_logit = tgt_logit + torch.where(in_tile, z_t.gather(1, loc).squeeze(-1), torch.zeros_like(tgt_logit))

        lse = max_z + torch.log(sum_e.clamp_min(1e-300))
        m_sum = m64.sum()
        denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
        loss = torch.where(m_sum > 0.0, ((lse - tgt_logit) * m64).sum() / denom, torch.zeros_like(m_sum))
        ctx.save_for_backward(hidden.detach(), tgt_i64, m64, lm_weight.detach(), lse, denom)
        ctx.lm_bias = lm_bias.detach() if lm_bias is not None else None
        ctx.chunk = chunk
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None, None, None, None]:
        hidden, tgt_i64, m64, lm_weight, lse, denom = ctx.saved_tensors
        lm_bias, chunk = ctx.lm_bias, int(ctx.chunk)
        v_size = int(lm_weight.shape[0])
        scale = (grad_out.to(torch.float64) * m64 / denom).unsqueeze(-1)
        grad_h = torch.zeros(hidden.shape, dtype=torch.float64, device=hidden.device)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t = lm_weight[start:end]
            z_t = torch.matmul(hidden, w_t.transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
            p_t = torch.exp(z_t - lse.unsqueeze(-1))
            cols = torch.arange(start, end, dtype=torch.int64, device=hidden.device).unsqueeze(0)
            dz = (p_t - (cols == tgt_i64.unsqueeze(-1)).to(torch.float64)) * scale
            grad_h = grad_h + torch.matmul(dz, w_t.to(torch.float64))
        return grad_h.to(dtype=hidden.dtype), None, None, None, None, None


def chunked_completion_ce_loss_v80(
    hidden: Tensor,
    targets: Tensor,
    mask: Tensor,
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> Tensor:
    """Memory-safe recomputing full-vocabulary completion cross-entropy (zero saved logit tiles)."""
    if hidden.ndim != 2 or targets.ndim != 1 or mask.ndim != 1:
        raise ValueError("Expected hidden [M, D], targets [M], mask [M]")
    return _RecomputingChunkedCELossFn.apply(hidden, targets, mask, lm_weight, lm_bias, int(vocab_chunk_size))


class _RecomputingMaskedByteGKDLossFn(torch.autograd.Function):
    """Exact FP64 masked byte-GKD loss with recomputing tiled backward (ZERO saved logit tiles, B15/B17)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Tensor,
        donor_probs: Tensor,
        row_mask: Tensor,
        lm_weight: Tensor,
        bucket_map: Tensor,
        lm_bias: Tensor | None,
        beta: float,
        objective: str,
        vocab_chunk_size: int,
    ) -> Tensor:
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
        dev = hidden.device
        chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
        bkt_i64 = bucket_map.to(device=dev, dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)

        max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(hidden.detach(), lm_weight[start:end].detach().transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].detach().to(torch.float64).unsqueeze(0)
            new_max = torch.maximum(max_z, z_t.amax(dim=-1))
            sum_e = sum_e * torch.exp(max_z - new_max) + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
            max_z = new_max
        lse = max_z + torch.log(sum_e.clamp_min(1e-300))

        probs = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(hidden.detach(), lm_weight[start:end].detach().transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].detach().to(torch.float64).unsqueeze(0)
            idx_b = bkt_i64[start:end].unsqueeze(0).expand(n_rows, -1)
            probs.scatter_add_(1, idx_b, torch.exp(z_t - lse.unsqueeze(-1)))

        divs = compute_byte_level_divergences_v80(donor_probs.detach(), probs, beta=float(beta), row_mask=row_mask)
        key = (
            "jsd_mean" if objective == "byte_jsd"
            else ("rev_kl_mean" if objective == "byte_rev_kl" else "fwd_kl_mean")
        )
        loss = divs[key]
        ctx.save_for_backward(
            hidden.detach(), donor_probs.detach(), probs, lse, row_mask.detach(), lm_weight.detach(), bkt_i64
        )
        ctx.lm_bias = lm_bias.detach() if lm_bias is not None else None
        ctx.beta = float(beta)
        ctx.objective = str(objective)
        ctx.chunk = chunk
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None, None, None, None, None, None, None]:
        hidden, donor_probs, probs, lse, row_mask, lm_weight, bkt_i64 = ctx.saved_tensors
        lm_bias, beta, objective, chunk = ctx.lm_bias, ctx.beta, ctx.objective, int(ctx.chunk)
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])

        with torch.enable_grad():
            pr_var = probs.detach().clone().requires_grad_(True)
            divs = compute_byte_level_divergences_v80(donor_probs, pr_var, beta=beta, row_mask=row_mask)
            key = (
                "jsd_mean" if objective == "byte_jsd"
                else ("rev_kl_mean" if objective == "byte_rev_kl" else "fwd_kl_mean")
            )
            (g_b,) = torch.autograd.grad(divs[key], (pr_var,), grad_outputs=(grad_out.to(torch.float64),))

        dot_row = (probs * g_b).sum(dim=-1, keepdim=True)
        grad_h = torch.zeros(hidden.shape, dtype=torch.float64, device=hidden.device)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t = lm_weight[start:end]
            z_t = torch.matmul(hidden, w_t.transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
            p_t = torch.exp(z_t - lse.unsqueeze(-1))
            g_v = g_b.gather(1, bkt_i64[start:end].unsqueeze(0).expand(n_rows, -1))
            grad_h = grad_h + torch.matmul(p_t * (g_v - dot_row), w_t.to(torch.float64))
        return grad_h.to(dtype=hidden.dtype), None, None, None, None, None, None, None, None


def chunked_masked_byte_gkd_loss_v80(
    hidden: Tensor,
    donor_probs: Tensor,
    row_mask: Tensor,
    lm_weight: Tensor,
    bucket_map: Tensor,
    *,
    lm_bias: Tensor | None = None,
    beta: float = 0.5,
    objective: str = "byte_jsd",
    vocab_chunk_size: int = 16384,
) -> Tensor:
    """Memory-safe recomputing masked byte-GKD loss (exact zero grad when ``row_mask == 0``)."""
    return _RecomputingMaskedByteGKDLossFn.apply(
        hidden, donor_probs, row_mask, lm_weight, bucket_map,
        lm_bias, float(beta), str(objective), int(vocab_chunk_size),
    )


def chunked_byte_probs_differentiable_v80(
    hidden: Tensor,
    lm_weight: Tensor,
    bucket_map: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> Tensor:
    """Differentiable streamed ``[M, 259]`` byte-event probabilities (prefer masked GKD fn for training)."""
    n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
    dev = hidden.device
    chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
    bkt_i64 = bucket_map.to(device=dev, dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)

    max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
    sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        z_t = torch.matmul(hidden, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        if lm_bias is not None:
            z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
        new_max = torch.maximum(max_z, z_t.amax(dim=-1).detach())
        sum_e = sum_e * torch.exp(max_z - new_max) + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
        max_z = new_max
    lse = max_z + torch.log(sum_e.clamp_min(1e-300))

    probs = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        z_t = torch.matmul(hidden, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        if lm_bias is not None:
            z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
        probs = probs.scatter_add(
            1, bkt_i64[start:end].unsqueeze(0).expand(n_rows, -1), torch.exp(z_t - lse.unsqueeze(-1))
        )
    return probs
