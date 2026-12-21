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


def _tile_sizes(n_rows: int, v_size: int, row_tile_size: int, vocab_chunk_size: int) -> tuple[int, int]:
    r_tile = max(1, min(int(row_tile_size), max(1, n_rows)))
    v_chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
    return r_tile, v_chunk


class _RecomputingChunkedCELossFn(torch.autograd.Function):
    """Exact FP64 row- & vocab-tiled completion CE with recomputing backward (zero saved logit tiles, B15)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Tensor,
        targets: Tensor,
        mask: Tensor,
        lm_weight: Tensor,
        lm_bias: Tensor | None,
        vocab_chunk_size: int,
        row_tile_size: int,
    ) -> Tensor:
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
        dev = hidden.device
        r_tile, chunk = _tile_sizes(n_rows, v_size, row_tile_size, vocab_chunk_size)
        h_det = hidden.detach()
        w_det = lm_weight.detach()
        b_det = lm_bias.detach() if lm_bias is not None else None
        tgt_i64 = targets.to(device=dev, dtype=torch.int64)
        m64 = mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)

        max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        tgt_logit = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t_tr = w_det[start:end].transpose(0, 1)
            b_t64 = b_det[start:end].to(torch.float64).unsqueeze(0) if b_det is not None else None
            for r0 in range(0, n_rows, r_tile):
                r1 = min(n_rows, r0 + r_tile)
                z_t = torch.matmul(h_det[r0:r1], w_t_tr).to(torch.float64)
                if b_t64 is not None:
                    z_t = z_t + b_t64
                mz_r = max_z[r0:r1]
                new_max = torch.maximum(mz_r, z_t.amax(dim=-1))
                sum_e[r0:r1] = (
                    sum_e[r0:r1] * torch.exp(mz_r - new_max)
                    + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
                )
                max_z[r0:r1] = new_max
                tgt_r = tgt_i64[r0:r1]
                in_tile = (tgt_r >= start) & (tgt_r < end)
                loc = (tgt_r - start).clamp(0, end - start - 1).unsqueeze(-1)
                tgt_logit[r0:r1] = tgt_logit[r0:r1] + torch.where(
                    in_tile, z_t.gather(1, loc).squeeze(-1), torch.zeros_like(mz_r)
                )

        lse = max_z + torch.log(sum_e.clamp_min(1e-300))
        m_sum = m64.sum()
        denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
        loss = torch.where(m_sum > 0.0, ((lse - tgt_logit) * m64).sum() / denom, torch.zeros_like(m_sum))
        ctx.save_for_backward(h_det, tgt_i64, m64, w_det, lse, denom)
        ctx.lm_bias = b_det
        ctx.chunk = chunk
        ctx.r_tile = r_tile
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None, None, None, None, None]:
        hidden, tgt_i64, m64, lm_weight, lse, denom = ctx.saved_tensors
        lm_bias, chunk, r_tile = ctx.lm_bias, int(ctx.chunk), int(ctx.r_tile)
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
        scale = (grad_out.to(torch.float64) * m64 / denom).unsqueeze(-1)
        grad_h = torch.zeros(hidden.shape, dtype=torch.float64, device=hidden.device)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t = lm_weight[start:end]
            w_t_tr = w_t.transpose(0, 1)
            w_t64 = w_t.to(torch.float64)
            b_t64 = lm_bias[start:end].to(torch.float64).unsqueeze(0) if lm_bias is not None else None
            cols = torch.arange(start, end, dtype=torch.int64, device=hidden.device).unsqueeze(0)
            for r0 in range(0, n_rows, r_tile):
                r1 = min(n_rows, r0 + r_tile)
                z_t = torch.matmul(hidden[r0:r1], w_t_tr).to(torch.float64)
                if b_t64 is not None:
                    z_t = z_t + b_t64
                p_t = torch.exp(z_t - lse[r0:r1].unsqueeze(-1))
                dz = (p_t - (cols == tgt_i64[r0:r1].unsqueeze(-1)).to(torch.float64)) * scale[r0:r1]
                grad_h[r0:r1].add_(torch.matmul(dz, w_t64))
        return grad_h.to(dtype=hidden.dtype), None, None, None, None, None, None


def chunked_completion_ce_loss_v80(
    hidden: Tensor,
    targets: Tensor,
    mask: Tensor,
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    row_tile_size: int = 256,
) -> Tensor:
    """Memory-safe row- & vocab-tiled recomputing completion cross-entropy (zero saved logit tiles)."""
    if hidden.ndim != 2 or targets.ndim != 1 or mask.ndim != 1:
        raise ValueError("Expected hidden [M, D], targets [M], mask [M]")
    return _RecomputingChunkedCELossFn.apply(
        hidden, targets, mask, lm_weight, lm_bias, int(vocab_chunk_size), int(row_tile_size)
    )


class _RecomputingMaskedByteGKDLossFn(torch.autograd.Function):
    """Exact FP64 row- & vocab-tiled masked byte-GKD loss with recomputing backward (B15/B17)."""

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
        row_tile_size: int,
    ) -> Tensor:
        n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
        dev = hidden.device
        r_tile, chunk = _tile_sizes(n_rows, v_size, row_tile_size, vocab_chunk_size)
        h_det = hidden.detach()
        w_det = lm_weight.detach()
        b_det = lm_bias.detach() if lm_bias is not None else None
        bkt_i64 = bucket_map.to(device=dev, dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)

        max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t_tr = w_det[start:end].transpose(0, 1)
            b_t64 = b_det[start:end].to(torch.float64).unsqueeze(0) if b_det is not None else None
            for r0 in range(0, n_rows, r_tile):
                r1 = min(n_rows, r0 + r_tile)
                z_t = torch.matmul(h_det[r0:r1], w_t_tr).to(torch.float64)
                if b_t64 is not None:
                    z_t = z_t + b_t64
                mz_r = max_z[r0:r1]
                new_max = torch.maximum(mz_r, z_t.amax(dim=-1))
                sum_e[r0:r1] = (
                    sum_e[r0:r1] * torch.exp(mz_r - new_max)
                    + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
                )
                max_z[r0:r1] = new_max
        lse = max_z + torch.log(sum_e.clamp_min(1e-300))

        probs = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            w_t_tr = w_det[start:end].transpose(0, 1)
            b_t64 = b_det[start:end].to(torch.float64).unsqueeze(0) if b_det is not None else None
            bkt_t = bkt_i64[start:end].unsqueeze(0)
            for r0 in range(0, n_rows, r_tile):
                r1 = min(n_rows, r0 + r_tile)
                z_t = torch.matmul(h_det[r0:r1], w_t_tr).to(torch.float64)
                if b_t64 is not None:
                    z_t = z_t + b_t64
                idx_b = bkt_t.expand(r1 - r0, -1)
                probs[r0:r1].scatter_add_(1, idx_b, torch.exp(z_t - lse[r0:r1].unsqueeze(-1)))

        divs = compute_byte_level_divergences_v80(donor_probs.detach(), probs, beta=float(beta), row_mask=row_mask)
        key = (
            "jsd_mean" if objective == "byte_jsd"
            else ("rev_kl_mean" if objective == "byte_rev_kl" else "fwd_kl_mean")
        )
        loss = divs[key]
        ctx.save_for_backward(h_det, donor_probs.detach(), probs, lse, row_mask.detach(), w_det, bkt_i64)
        ctx.lm_bias = b_det
        ctx.beta = float(beta)
        ctx.objective = str(objective)
        ctx.chunk = chunk
        ctx.r_tile = r_tile
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, None, None, None, None, None, None, None, None, None]:
        hidden, donor_probs, probs, lse, row_mask, lm_weight, bkt_i64 = ctx.saved_tensors
        lm_bias, beta, objective = ctx.lm_bias, ctx.beta, ctx.objective
        chunk, r_tile = int(ctx.chunk), int(ctx.r_tile)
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
            w_t_tr = w_t.transpose(0, 1)
            w_t64 = w_t.to(torch.float64)
            b_t64 = lm_bias[start:end].to(torch.float64).unsqueeze(0) if lm_bias is not None else None
            bkt_t = bkt_i64[start:end].unsqueeze(0)
            for r0 in range(0, n_rows, r_tile):
                r1 = min(n_rows, r0 + r_tile)
                z_t = torch.matmul(hidden[r0:r1], w_t_tr).to(torch.float64)
                if b_t64 is not None:
                    z_t = z_t + b_t64
                p_t = torch.exp(z_t - lse[r0:r1].unsqueeze(-1))
                g_v = g_b[r0:r1].gather(1, bkt_t.expand(r1 - r0, -1))
                grad_h[r0:r1].add_(torch.matmul(p_t * (g_v - dot_row[r0:r1]), w_t64))
        return grad_h.to(dtype=hidden.dtype), None, None, None, None, None, None, None, None, None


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
    row_tile_size: int = 256,
) -> Tensor:
    """Memory-safe row- & vocab-tiled recomputing masked byte-GKD loss (exact zero grad when ``row_mask == 0``)."""
    return _RecomputingMaskedByteGKDLossFn.apply(
        hidden, donor_probs, row_mask, lm_weight, bucket_map,
        lm_bias, float(beta), str(objective), int(vocab_chunk_size), int(row_tile_size),
    )


def chunked_byte_probs_differentiable_v80(
    hidden: Tensor,
    lm_weight: Tensor,
    bucket_map: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    row_tile_size: int = 256,
) -> Tensor:
    """Differentiable row- & vocab-streamed ``[M, 259]`` byte-event probs (prefer masked GKD fn for training)."""
    n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
    dev = hidden.device
    if n_rows == 0:
        z0 = (hidden.sum().to(torch.float64) * 0.0) + (lm_weight[:0].sum().to(torch.float64) * 0.0)
        if lm_bias is not None:
            z0 = z0 + (lm_bias[:0].sum().to(torch.float64) * 0.0)
        return torch.zeros((0, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev) + z0
    r_tile, chunk = _tile_sizes(n_rows, v_size, row_tile_size, vocab_chunk_size)
    bkt_i64 = bucket_map.to(device=dev, dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)
    out_parts: list[Tensor] = []
    for r0 in range(0, n_rows, r_tile):
        r1 = min(n_rows, r0 + r_tile)
        h_r = hidden[r0:r1]
        max_z = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(h_r, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
            new_max = torch.maximum(max_z, z_t.amax(dim=-1).detach())
            sum_e = sum_e * torch.exp(max_z - new_max) + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
            max_z = new_max
        lse_r = max_z + torch.log(sum_e.clamp_min(1e-300))

        p_r = torch.zeros((r1 - r0, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(h_r, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
            p_r = p_r.scatter_add(
                1, bkt_i64[start:end].unsqueeze(0).expand(r1 - r0, -1), torch.exp(z_t - lse_r.unsqueeze(-1))
            )
        out_parts.append(p_r)
    return torch.cat(out_parts, dim=0)
