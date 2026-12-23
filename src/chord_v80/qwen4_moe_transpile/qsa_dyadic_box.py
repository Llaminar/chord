# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact 11.52 MB Dyadic QSA key-box tree (Lean #60), HF Qwen4 RoPE/compression & Rule 6 #61 allocator."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._subclasses.fake_tensor import is_fake

from chord_v80.qwen4_moe_transpile.config_and_ledger import HeadBudgetScheduleV80, Qwen4OptionCConfigV80

__all__ = (
    "QSADyadicIndexerV80 Qwen4QSABoxTreeV80 allocate_qsa_head_budgets_tensor_v80 "
    "apply_qsa_rotary_pos_emb_v80 build_qsa_dyadic_box_tree_v80 calibrate_qsa_head_budget_schedule_v80 "
    "calibrate_qsa_head_budgets_v80 compress_qsa_index_keys_v80 compute_qsa_rope_cos_sin_v80 "
    "qsa_box_upper_bound_v80 qsa_indexer_score_v80 select_qsa_topk_groups_exact_v80"
).split()


def _rotate_half_v80(x: Tensor) -> Tensor:
    h = int(x.shape[-1]) // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def compute_qsa_rope_cos_sin_v80(
    positions: Tensor, rotary_dim: int, *, rope_theta: float = 10_000_000.0, dtype: torch.dtype = torch.float32
) -> tuple[Tensor, Tensor]:
    """Compute partial RoPE ``(cos, sin)`` ``[B, T, rotary_dim]`` matching HF ``Qwen4MoeTextRotaryEmbedding``."""
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be positive even int, got {rotary_dim}")
    pos = positions if positions.ndim == 2 else positions.unsqueeze(0)
    ar = torch.arange(0, rotary_dim, 2, device=pos.device, dtype=torch.float32) / float(rotary_dim)
    emb = (pos.to(torch.float32).unsqueeze(-1) * (1.0 / (float(rope_theta) ** ar)).view(1, 1, -1)).repeat(1, 1, 2)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_qsa_rotary_pos_emb_v80(x: Tensor, cos: Tensor, sin: Tensor, *, unsqueeze_dim: int = 2) -> Tensor:
    """Apply partial RoPE to ``x[..., :rotary_dim]`` matching HF ``apply_rotary_pos_emb``."""
    rd = int(cos.shape[-1])
    cu = cos.to(device=x.device, dtype=x.dtype).unsqueeze(unsqueeze_dim)
    su = sin.to(device=x.device, dtype=x.dtype).unsqueeze(unsqueeze_dim)
    return torch.cat(((x[..., :rd] * cu) + (_rotate_half_v80(x[..., :rd]) * su), x[..., rd:]), dim=-1)


def qsa_indexer_score_v80(q_idx: Tensor, k_idx: Tensor) -> Tensor:
    """Exact 4-head ReLU QSA indexer score ``(1 / sqrt(d_idx)) * sum_h ReLU(q_h^T k)`` (Lean #60 ``qsaScore``)."""
    if q_idx.ndim != 4 or k_idx.ndim != 3:
        raise ValueError("Expected q_idx [B, Q, H_idx, d_idx] and k_idx [B, G, d_idx]")
    if int(q_idx.shape[0]) != int(k_idx.shape[0]) or int(q_idx.shape[3]) != int(k_idx.shape[2]):
        raise ValueError("Batch or indexer_head_dim mismatch between q_idx and k_idx")
    dots = torch.einsum("bqhd,bgd->bqhg", q_idx.to(torch.float32), k_idx.to(torch.float32))
    return F.relu(dots).sum(dim=2) * (1.0 / math.sqrt(float(int(q_idx.shape[3]))))


def qsa_box_upper_bound_v80(
    q_idx: Tensor, box_lo: Tensor, box_hi: Tensor, *, include_fp_enclosure: bool = True
) -> Tensor:
    """Sound axis-aligned QSA box upper bound with optional IEEE-754 FP32 rounding enclosure (Lean #60)."""
    if q_idx.ndim != 4 or box_lo.ndim != 3 or box_hi.shape != box_lo.shape:
        raise ValueError("Expected q_idx [B, Q, H_idx, d] and matching box_lo/box_hi [B, N, d]")
    if int(q_idx.shape[0]) != int(box_lo.shape[0]) or int(q_idx.shape[3]) != int(box_lo.shape[2]):
        raise ValueError("Batch or indexer_head_dim mismatch in qsa_box_upper_bound_v80")
    d_idx = int(q_idx.shape[3])
    q32, lo32, hi32 = q_idx.to(torch.float32), box_lo.to(torch.float32), box_hi.to(torch.float32)
    head_ub = torch.einsum("bqhd,bnd->bqhn", q32.clamp_min(0.0), hi32) + torch.einsum(
        "bqhd,bnd->bqhn", q32.clamp_max(0.0), lo32
    )
    if include_fp_enclosure:
        eps_f32 = float(torch.finfo(torch.float32).eps)
        box_abs = torch.maximum(lo32.abs(), hi32.abs())
        head_ub = head_ub + (float(d_idx + 2) * eps_f32) * torch.einsum("bqhd,bnd->bqhn", q32.abs(), box_abs)
    bound = F.relu(head_ub).sum(dim=2) * (1.0 / math.sqrt(float(d_idx)))
    return bound * (1.0 + 4.0 * float(torch.finfo(torch.float32).eps)) if include_fp_enclosure else bound


def compress_qsa_index_keys_v80(
    raw_keys: Tensor,
    *,
    compress_ratio: int = 4,
    valid_mask: Tensor | None = None,
    k_layernorm_weight: Tensor | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    eps: float = 1.0e-6,
) -> dict[str, Tensor]:
    """Compress raw index keys ``[B, T, d_idx]`` in exact HF Qwen4 order: mean -> (1+w) RMSNorm -> grouped RoPE."""
    if raw_keys.ndim != 3 or int(raw_keys.shape[0]) == 0 or int(raw_keys.shape[1]) == 0:
        raise ValueError("raw_keys must be non-empty 3D [B, T, d_idx]")
    if compress_ratio <= 0:
        raise ValueError("compress_ratio must be positive")
    bsz, seq_len, d_idx = raw_keys.shape
    n_full, dev, dt = seq_len // compress_ratio, raw_keys.device, raw_keys.dtype
    tail_len = seq_len - n_full * compress_ratio
    k32 = raw_keys.to(torch.float32)
    vm = (
        torch.ones((bsz, seq_len), device=dev, dtype=torch.float32)
        if valid_mask is None
        else valid_mask.to(device=dev, dtype=torch.float32)
    )
    if n_full > 0:
        k_full = k32[:, : n_full * compress_ratio, :].reshape(bsz, n_full, compress_ratio, d_idx)
        m_full = vm[:, : n_full * compress_ratio].reshape(bsz, n_full, compress_ratio, 1)
        ka32 = ((k_full * m_full).sum(dim=2) / m_full.sum(dim=2).clamp_min(1.0)).to(dt).to(torch.float32)
        inv_rms = torch.rsqrt(ka32.square().mean(dim=-1, keepdim=True) + eps)
        w32 = (
            1.0 + k_layernorm_weight.to(device=dev, dtype=torch.float32).view(1, 1, d_idx)
            if k_layernorm_weight is not None
            else 1.0
        )
        k_normed = (ka32 * inv_rms * w32).to(dt)
        if cos is not None and sin is not None:
            cos_g, sin_g = (
                cos[:, : n_full * compress_ratio : compress_ratio, :],
                sin[:, : n_full * compress_ratio : compress_ratio, :],
            )
            if int(cos_g.shape[0]) == 1 and bsz > 1:
                cos_g, sin_g = cos_g.expand(bsz, -1, -1), sin_g.expand(bsz, -1, -1)
            k_normed = apply_qsa_rotary_pos_emb_v80(k_normed.unsqueeze(2), cos_g, sin_g, unsqueeze_dim=2).squeeze(2)
        group_valid = m_full.squeeze(-1).sum(dim=2) > 0.0
        k_groups = k_normed * group_valid.unsqueeze(-1).to(dt)
        group_end_pos = torch.arange(n_full, device=dev, dtype=torch.int64) * compress_ratio + (compress_ratio - 1)
    else:
        k_groups = torch.zeros((bsz, 0, d_idx), device=dev, dtype=dt)
        group_end_pos = torch.zeros((0,), device=dev, dtype=torch.int64)
        group_valid = torch.zeros((bsz, 0), device=dev, dtype=torch.bool)
    return {
        "compressed_keys": k_groups,
        "group_end_pos": group_end_pos,
        "group_valid": group_valid,
        "tail_len": torch.full((), tail_len, device=dev, dtype=torch.int64),
        "tail_positions": torch.arange(n_full * compress_ratio, seq_len, device=dev, dtype=torch.int64),
    }


def build_qsa_dyadic_box_tree_v80(
    compressed_keys: Tensor, *, leaf_size: int = 16, group_valid: Tensor | None = None
) -> dict[str, Tensor]:
    """Build exact axis-aligned Dyadic key-box tree (16 keys/leaf -> 1,023 nodes at 32K = 11.52 MB across 11 layers)."""
    if compressed_keys.ndim != 3 or int(compressed_keys.shape[0]) == 0 or int(compressed_keys.shape[2]) == 0:
        raise ValueError("compressed_keys must be non-empty 3D [B, G, d_idx]")
    if leaf_size <= 0:
        raise ValueError("leaf_size must be positive")
    bsz, n_groups, d_idx = compressed_keys.shape
    dev, n_leaves = compressed_keys.device, 1
    while n_leaves < max(1, (n_groups + leaf_size - 1) // leaf_size):
        n_leaves *= 2
    padded_g, k32 = n_leaves * leaf_size, compressed_keys.to(torch.float32)
    gv = (
        torch.ones((bsz, n_groups), device=dev, dtype=torch.bool)
        if group_valid is None
        else group_valid.to(device=dev, dtype=torch.bool)
    )
    if padded_g > n_groups:
        k_pad = torch.cat([k32, torch.zeros((bsz, padded_g - n_groups, d_idx), device=dev, dtype=torch.float32)], dim=1)
        v_pad = torch.cat([gv, torch.zeros((bsz, padded_g - n_groups), device=dev, dtype=torch.bool)], dim=1)
    else:
        k_pad, v_pad = k32, gv

    k_leaves, v_leaves = k_pad.reshape(bsz, n_leaves, leaf_size, d_idx), v_pad.reshape(bsz, n_leaves, leaf_size)
    leaf_lo = torch.where(v_leaves.unsqueeze(-1), k_leaves, torch.full_like(k_leaves, float("inf"))).amin(dim=2)
    leaf_hi = torch.where(v_leaves.unsqueeze(-1), k_leaves, torch.full_like(k_leaves, -float("inf"))).amax(dim=2)
    leaf_any = v_leaves.any(dim=2)
    leaf_lo = torch.where(leaf_any.unsqueeze(-1), leaf_lo, torch.zeros_like(leaf_lo))
    leaf_hi = torch.where(leaf_any.unsqueeze(-1), leaf_hi, torch.zeros_like(leaf_hi))

    levels_lo, levels_hi, levels_any = [leaf_lo], [leaf_hi], [leaf_any]
    cur_lo, cur_hi, cur_any = leaf_lo, leaf_hi, leaf_any
    while int(cur_lo.shape[1]) > 1:
        a0, a1 = cur_any[:, 0::2], cur_any[:, 1::2]
        both = (a0 & a1).unsqueeze(-1)
        a0u = a0.unsqueeze(-1)
        cur_lo = torch.where(
            both, torch.minimum(cur_lo[:, 0::2], cur_lo[:, 1::2]), torch.where(a0u, cur_lo[:, 0::2], cur_lo[:, 1::2])
        )
        cur_hi = torch.where(
            both, torch.maximum(cur_hi[:, 0::2], cur_hi[:, 1::2]), torch.where(a0u, cur_hi[:, 0::2], cur_hi[:, 1::2])
        )
        cur_any = a0 | a1
        levels_lo.append(cur_lo)
        levels_hi.append(cur_hi)
        levels_any.append(cur_any)

    return {
        "node_lo": torch.cat(list(reversed(levels_lo)), dim=1),
        "node_hi": torch.cat(list(reversed(levels_hi)), dim=1),
        "node_valid": torch.cat(list(reversed(levels_any)), dim=1),
        "leaf_lo": leaf_lo,
        "leaf_hi": leaf_hi,
        "leaf_valid": leaf_any,
        "padded_keys": k_pad,
        "padded_valid": v_pad,
        "num_leaves": torch.full((), n_leaves, device=dev, dtype=torch.int64),
        "num_nodes": torch.full((), 2 * n_leaves - 1, device=dev, dtype=torch.int64),
        "leaf_size": torch.full((), leaf_size, device=dev, dtype=torch.int64),
    }


@torch.no_grad()
def select_qsa_topk_groups_exact_v80(
    q_idx: Tensor,
    compressed_keys: Tensor,
    tree: dict[str, Tensor],
    *,
    topk_groups: int = 512,
    query_positions: Tensor | None = None,
    compress_ratio: int = 4,
    q_chunk_size: int = 256,
    leaf_block_size: int = 16,
) -> dict[str, Tensor]:
    """Bounded-memory chunked QSA Dyadic box-tree selector with exact deterministic lower-index tie-breaking."""
    if topk_groups <= 0:
        raise ValueError("topk_groups must be positive")
    bsz, n_q, _, d_idx = q_idx.shape
    n_groups, dev = int(compressed_keys.shape[1]), q_idx.device
    k_sel = min(topk_groups, max(1, n_groups))
    if n_groups == 0:
        return {
            "selected_groups": torch.zeros((bsz, n_q, 0), device=dev, dtype=torch.int64),
            "selected_scores": torch.zeros((bsz, n_q, 0), device=dev, dtype=torch.float32),
            "leaf_pruned_mask": torch.zeros((bsz, n_q, 0), device=dev, dtype=torch.bool),
            "pruned_fraction": torch.zeros((), device=dev, dtype=torch.float32),
        }

    leaf_lo, leaf_hi, leaf_valid = tree["leaf_lo"], tree["leaf_hi"], tree["leaf_valid"]
    padded_keys, padded_valid, n_leaves = tree["padded_keys"], tree["padded_valid"], int(leaf_lo.shape[1])
    leaf_size = int(padded_keys.shape[1]) // n_leaves
    k_leaves, v_leaves = (
        padded_keys.reshape(bsz, n_leaves, leaf_size, d_idx),
        padded_valid.reshape(bsz, n_leaves, leaf_size),
    )
    g_ids_all = torch.arange(n_leaves * leaf_size, device=dev, dtype=torch.int64)
    g_end_all, inv_sqrt_d = (g_ids_all + 1) * compress_ratio - 1, 1.0 / math.sqrt(float(d_idx))
    qp_full: Tensor | None = None
    if query_positions is not None:
        qp_full = query_positions.to(device=dev, dtype=torch.int64)
        qp_full = qp_full.unsqueeze(0).expand(bsz, n_q) if qp_full.ndim == 1 else qp_full

    n_seed = min(n_leaves, max(1, (k_sel + leaf_size - 1) // leaf_size))
    out_ids_chunks, out_scores_chunks, pruned_chunks = [], [], []
    causal_leaf_total = torch.zeros((), device=dev, dtype=torch.float32)
    pruned_leaf_total = torch.zeros((), device=dev, dtype=torch.float32)
    leaf_offs = torch.arange(leaf_size, device=dev, dtype=torch.int64)

    for q0 in range(0, n_q, max(1, q_chunk_size)):
        q1 = min(n_q, q0 + max(1, q_chunk_size))
        q_c, qc = q_idx[:, q0:q1], q1 - q0
        leaf_ub = qsa_box_upper_bound_v80(q_c, leaf_lo, leaf_hi, include_fp_enclosure=True)
        leaf_ub = torch.where(leaf_valid.unsqueeze(1), leaf_ub, torch.full_like(leaf_ub, -float("inf")))
        causal_g = (
            g_end_all.view(1, 1, -1) <= qp_full[:, q0:q1].unsqueeze(-1)
            if qp_full is not None
            else torch.ones((bsz, qc, n_leaves * leaf_size), device=dev, dtype=torch.bool)
        )
        valid_g = padded_valid.unsqueeze(1) & causal_g
        leaf_causal = valid_g.reshape(bsz, qc, n_leaves, leaf_size).any(dim=-1)
        leaf_ub = torch.where(leaf_causal, leaf_ub, torch.full_like(leaf_ub, -float("inf")))

        seed_idx = torch.topk(leaf_ub, k=n_seed, dim=-1, largest=True, sorted=False).indices
        seed_flat = seed_idx.reshape(bsz, qc * n_seed)
        seed_k = k_leaves.gather(
            1, seed_flat.unsqueeze(-1).unsqueeze(-1).expand(bsz, qc * n_seed, leaf_size, d_idx)
        ).reshape(bsz, qc, n_seed * leaf_size, d_idx)
        seed_v = v_leaves.gather(1, seed_flat.unsqueeze(-1).expand(bsz, qc * n_seed, leaf_size)).reshape(bsz, qc, -1)
        if qp_full is not None:
            seed_v = seed_v & (
                (((seed_idx.unsqueeze(-1) * leaf_size + leaf_offs).reshape(bsz, qc, -1) + 1) * compress_ratio - 1)
                <= qp_full[:, q0:q1].unsqueeze(-1)
            )
        seed_sc = F.relu(torch.einsum("bqhd,bqmd->bqhm", q_c.to(torch.float32), seed_k)).sum(dim=2) * inv_sqrt_d
        tau_k = torch.topk(
            torch.where(seed_v, seed_sc, torch.full_like(seed_sc, -float("inf"))),
            k=k_sel,
            dim=-1,
            largest=True,
            sorted=True,
        ).values[:, :, -1:]

        leaf_pruned = leaf_causal & (leaf_ub < tau_k)
        pruned_chunks.append(leaf_pruned)
        causal_leaf_total = causal_leaf_total + leaf_causal.to(torch.float32).sum()
        pruned_leaf_total = pruned_leaf_total + leaf_pruned.to(torch.float32).sum()

        # Stream leaf blocks in ascending index order; stable descending sort guarantees exact lower-index ties!
        best_s, best_i = None, None
        for lb0 in range(0, n_leaves, max(1, leaf_block_size)):
            lb1 = min(n_leaves, lb0 + max(1, leaf_block_size))
            g0, g1 = lb0 * leaf_size, min(n_groups, lb1 * leaf_size)
            if g0 >= n_groups:
                break
            sc_blk = qsa_indexer_score_v80(q_c, padded_keys[:, g0:g1])
            keep_l = (
                (~leaf_pruned[:, :, lb0:lb1])
                .unsqueeze(-1)
                .expand(bsz, qc, lb1 - lb0, leaf_size)
                .reshape(bsz, qc, -1)[:, :, : g1 - g0]
            )
            sc_blk = torch.where(keep_l & valid_g[:, :, g0:g1], sc_blk, torch.full_like(sc_blk, -float("inf")))
            id_blk = g_ids_all[g0:g1].view(1, 1, -1).expand(bsz, qc, g1 - g0)
            cand_s = sc_blk if best_s is None else torch.cat([best_s, sc_blk], dim=-1)
            cand_i = id_blk if best_i is None else torch.cat([best_i, id_blk], dim=-1)
            s_sorted, order = cand_s.sort(dim=-1, descending=True, stable=True)
            take = min(k_sel, int(cand_s.shape[-1]))
            best_s, best_i = s_sorted[:, :, :take], cand_i.gather(-1, order[:, :, :take])

        out_scores_chunks.append(best_s)
        out_ids_chunks.append(best_i)

    return {
        "selected_groups": torch.cat(out_ids_chunks, dim=1),
        "selected_scores": torch.cat(out_scores_chunks, dim=1),
        "leaf_pruned_mask": torch.cat(pruned_chunks, dim=1),
        "pruned_fraction": pruned_leaf_total / causal_leaf_total.clamp_min(1.0),
    }


def _marginal_gain_f64_v80(w: Tensor, b: Tensor, p: float) -> Tensor:
    bf = b.to(torch.float64)
    return w * (torch.pow(bf, -p) - torch.pow(bf + 1.0, -p))


@torch.no_grad()
def allocate_qsa_head_budgets_tensor_v80(
    sensitivities_j: Tensor,
    tail_constants_c: Tensor,
    *,
    total_budget: int,
    decay_exponent_p: float = 1.5,
    min_head_budget: int = 1,
    max_head_budget: int | None = None,
) -> dict[str, Tensor]:
    """Pure-tensor globally optimal separable-convex Rule 6 (#61) allocator (ZERO ``.item()``, FakeCUDA pure!)."""
    if sensitivities_j.ndim != 2 or tail_constants_c.shape != sensitivities_j.shape:
        raise ValueError("sensitivities_j and tail_constants_c must be matching 2D [L_qsa, H] tensors")
    n_layers, n_heads = int(sensitivities_j.shape[0]), int(sensitivities_j.shape[1])
    n_tot = n_layers * n_heads
    if n_tot == 0 or min_head_budget <= 0 or decay_exponent_p <= 0.0:
        raise ValueError("Non-empty [L, H], positive min_head_budget, and decay_exponent_p > 0 required")
    if total_budget < n_tot * min_head_budget:
        raise ValueError(f"total_budget ({total_budget}) < L*H*min_head_budget ({n_tot * min_head_budget})")
    cap = max_head_budget if max_head_budget is not None else total_budget
    if cap < min_head_budget or total_budget > n_tot * cap:
        raise ValueError("Infeasible max_head_budget cap for total_budget")

    dev, p_f = sensitivities_j.device, float(decay_exponent_p)
    j64 = sensitivities_j.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    c64 = tail_constants_c.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    w = (j64 * c64).reshape(-1)
    b_min_t = torch.full((n_tot,), min_head_budget, device=dev, dtype=torch.int64)
    b_cap_t = torch.full((n_tot,), cap, device=dev, dtype=torch.int64)

    def _b_of_lam(lam: Tensor) -> Tensor:
        b = torch.floor(torch.pow((p_f * w / lam.clamp_min(1.0e-300)).clamp_min(0.0), 1.0 / (p_f + 1.0))).to(
            torch.int64
        )
        b = b.clamp(min=min_head_budget, max=cap)
        for _ in range(2):
            b = torch.where((b < cap) & (_marginal_gain_f64_v80(w, b, p_f) > lam), b + 1, b)
        for _ in range(2):
            b = torch.where(
                (b > min_head_budget) & (_marginal_gain_f64_v80(w, (b - 1).clamp_min(min_head_budget), p_f) <= lam),
                b - 1,
                b,
            )
        return b

    if total_budget == n_tot * min_head_budget:
        alloc = b_min_t
    elif total_budget == n_tot * cap:
        alloc = b_cap_t
    else:
        lam_lo = torch.zeros((), device=dev, dtype=torch.float64)
        lam_hi = _marginal_gain_f64_v80(w, b_min_t, p_f).amax() + 1.0
        target = torch.full((), total_budget, device=dev, dtype=torch.int64)
        for _ in range(64):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            too_many = _b_of_lam(lam_mid).sum() > target
            lam_lo, lam_hi = torch.where(too_many, lam_mid, lam_lo), torch.where(too_many, lam_hi, lam_mid)
        alloc = _b_of_lam(lam_hi)
        idx_n = torch.arange(n_tot, device=dev, dtype=torch.int64)
        for _ in range(2):
            rem = (target - alloc.sum()).clamp_min(0)
            gain = torch.where(alloc < cap, _marginal_gain_f64_v80(w, alloc, p_f), torch.full_like(w, -1.0))
            inv_rank = torch.empty_like(idx_n).scatter_(0, torch.argsort(gain, descending=True, stable=True), idx_n)
            alloc = alloc + ((inv_rank < rem) & (alloc < cap)).to(torch.int64)

    sched_t = alloc.reshape(n_layers, n_heads).to(torch.int32)
    unif_b = float(total_budget) / float(n_tot)
    opt_loss = (j64 * c64 * torch.pow(sched_t.to(torch.float64), -p_f)).sum()
    unif_loss = (j64 * c64 * (unif_b ** (-p_f))).sum()
    return {
        "head_budget_schedule_tensor": sched_t,
        "optimal_proxy_error_tensor": opt_loss,
        "uniform_proxy_error_tensor": unif_loss,
        "strictly_beats_uniform_tensor": opt_loss < unif_loss,
        "j64": j64,
        "c64": c64,
    }


def _stat_dict_v80(t: Tensor) -> dict[str, float]:
    return {"min": float(t.amin().item()), "max": float(t.amax().item()), "mean": float(t.mean().item())}


@torch.no_grad()
def calibrate_qsa_head_budget_schedule_v80(
    sensitivities_j: Tensor,
    tail_constants_c: Tensor,
    *,
    total_budget: int,
    decay_exponent_p: float = 1.5,
    min_head_budget: int = 1,
    max_head_budget: int | None = None,
) -> dict[str, Any]:
    """Rule 6 (Lean Module #61) globally optimal per-head adaptive attention budget allocator (FakeCUDA pure)."""
    res = allocate_qsa_head_budgets_tensor_v80(
        sensitivities_j,
        tail_constants_c,
        total_budget=total_budget,
        decay_exponent_p=decay_exponent_p,
        min_head_budget=min_head_budget,
        max_head_budget=max_head_budget,
    )
    sched_t, j64, c64 = res["head_budget_schedule_tensor"], res["j64"], res["c64"]
    base_d: dict[str, Any] = {
        "budget_policy": "lean_m61_sensitivity_optimal",
        "head_budget_schedule_tensor": sched_t,
        "decay_exponent_p": float(decay_exponent_p),
        "total_budget": int(total_budget),
        "min_head_budget": int(min_head_budget),
    }
    if is_fake(sched_t):
        for k in ("optimal_proxy_error_tensor", "uniform_proxy_error_tensor", "strictly_beats_uniform_tensor"):
            base_d[k] = res[k]
        return base_d
    opt_l, uni_l = float(res["optimal_proxy_error_tensor"].item()), float(res["uniform_proxy_error_tensor"].item())
    sched_l = [[int(v) for v in row] for row in sched_t.detach().to("cpu").tolist()]
    base_d.update(
        head_budget_schedule=sched_l,
        optimal_proxy_error=opt_l,
        uniform_proxy_error=uni_l,
        strictly_beats_uniform=opt_l < uni_l,
        j_summary=_stat_dict_v80(j64),
        c_summary=_stat_dict_v80(c64),
    )
    return base_d


@torch.no_grad()
def calibrate_qsa_head_budgets_v80(*args: Any, **kwargs: Any) -> HeadBudgetScheduleV80:
    """Calibrate Rule 6 (Lean Module #61) per-head adaptive budgets and return ``HeadBudgetScheduleV80``."""
    rep = calibrate_qsa_head_budget_schedule_v80(*args, **kwargs)
    ks = (
        "budget_policy decay_exponent_p total_budget min_head_budget "
        "optimal_proxy_error uniform_proxy_error strictly_beats_uniform j_summary c_summary"
    ).split()
    return HeadBudgetScheduleV80(head_budget_schedule=rep["head_budget_schedule_tensor"], **{k: rep[k] for k in ks})


class Qwen4QSABoxTreeV80(nn.Module):
    """Exact HF ``Qwen4MoeTextQSAIndexer`` + Dyadic box-tree wrapper holding GPU-resident Rule 6 budgets."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        *,
        head_budget_schedule: HeadBudgetScheduleV80 | Tensor | None = None,
        layer_idx: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model, self.n_idx_heads, self.d_idx = cfg.hidden_size, cfg.indexer_n_heads, cfg.indexer_head_dim
        self.compress_ratio, self.leaf_size = cfg.indexer_compress_ratio, cfg.qsa_box_leaf_size
        self.rope_theta, self.rotary_dim = cfg.rope_theta, min(self.d_idx, cfg.rotary_dim)
        self.topk_groups = max(1, cfg.indexer_budget // cfg.indexer_compress_ratio)
        self.index_qk_proj = nn.Linear(
            self.d_model, (self.n_idx_heads + cfg.indexer_kv_heads) * self.d_idx, bias=False, dtype=dtype
        )
        # Zero-centered HF `Qwen4MoeTextRMSNorm` weights: effective scale is `(1.0 + weight)`.
        self.q_layernorm = nn.Parameter(torch.zeros(self.d_idx, dtype=dtype))
        self.k_layernorm = nn.Parameter(torch.zeros(self.d_idx, dtype=dtype))
        self.eps = 1.0e-6
        if isinstance(head_budget_schedule, HeadBudgetScheduleV80):
            hb_t = head_budget_schedule.layer_budgets(layer_idx).detach().to(torch.int32)
            self.budget_policy = head_budget_schedule.budget_policy
        elif head_budget_schedule is not None:
            hb_t, self.budget_policy = head_budget_schedule.detach().to(torch.int32), "lean_m61_sensitivity_optimal"
        else:
            hb_t = torch.full((cfg.num_attention_heads,), self.topk_groups, dtype=torch.int32)
            self.budget_policy = "uniform_uncalibrated_fallback"
        self.register_buffer("head_budget_schedule", hb_t, persistent=True)
        self.max_head_budget = self.topk_groups if is_fake(hb_t) else max(1, int(hb_t.max().item()))

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if not is_fake(self.head_budget_schedule):
            self.max_head_budget = max(1, int(self.head_budget_schedule.detach().max().item()))

    @property
    def head_budgets(self) -> Tensor:
        return self.head_budget_schedule

    def _rms(self, x: Tensor, w: Tensor) -> Tensor:
        x32 = x.to(torch.float32)
        w32 = 1.0 + w.to(device=x.device, dtype=torch.float32)
        return (x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.eps) * w32).to(x.dtype)

    def project_qk(self, x: Tensor, *, cos: Tensor | None = None, sin: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Project ``x [B, T, d]`` into RoPE'd normed queries ``[B, T, H_idx, d_idx]`` & raw keys ``[B, T, d_idx]``."""
        bsz, seq_len, _ = x.shape
        q_raw, k_raw = torch.split(self.index_qk_proj(x), [self.n_idx_heads * self.d_idx, self.d_idx], dim=-1)
        q = self._rms(q_raw.reshape(bsz, seq_len, self.n_idx_heads, self.d_idx), self.q_layernorm)
        if cos is not None and sin is not None:
            q = apply_qsa_rotary_pos_emb_v80(q, cos, sin, unsqueeze_dim=2)
        return q, k_raw

    def compress_keys(
        self, k_raw: Tensor, *, cos: Tensor | None = None, sin: Tensor | None = None, valid_mask: Tensor | None = None
    ) -> dict[str, Tensor]:
        return compress_qsa_index_keys_v80(
            k_raw,
            compress_ratio=self.compress_ratio,
            valid_mask=valid_mask,
            k_layernorm_weight=self.k_layernorm,
            cos=cos,
            sin=sin,
            eps=self.eps,
        )

    def score(self, q_idx: Tensor, k_idx: Tensor) -> Tensor:
        return qsa_indexer_score_v80(q_idx, k_idx)

    def build_tree(self, compressed_keys: Tensor, *, group_valid: Tensor | None = None) -> dict[str, Tensor]:
        return build_qsa_dyadic_box_tree_v80(compressed_keys, leaf_size=self.leaf_size, group_valid=group_valid)

    def select_topk(
        self,
        q_idx: Tensor,
        compressed_keys: Tensor,
        tree: dict[str, Tensor],
        *,
        topk_groups: int | None = None,
        query_positions: Tensor | None = None,
    ) -> dict[str, Tensor]:
        k_g = self.topk_groups if topk_groups is None else int(topk_groups)
        return select_qsa_topk_groups_exact_v80(
            q_idx,
            compressed_keys,
            tree,
            topk_groups=k_g,
            query_positions=query_positions,
            compress_ratio=self.compress_ratio,
        )

    def forward(
        self,
        x: Tensor,
        *,
        query_positions: Tensor | None = None,
        topk_groups: int | None = None,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len, _ = x.shape
        if cos is None or sin is None:
            pos = (
                torch.arange(seq_len, device=x.device, dtype=torch.int64)
                if query_positions is None
                else query_positions
            )
            pos = pos.unsqueeze(0).expand(bsz, -1) if pos.ndim == 1 else pos
            cos, sin = compute_qsa_rope_cos_sin_v80(pos, self.rotary_dim, rope_theta=self.rope_theta, dtype=x.dtype)
        q_idx, k_raw = self.project_qk(x, cos=cos, sin=sin)
        comp = self.compress_keys(k_raw, cos=cos, sin=sin)
        k_comp = comp["compressed_keys"]
        sel = self.select_topk(
            q_idx,
            k_comp,
            self.build_tree(k_comp, group_valid=comp["group_valid"]),
            topk_groups=topk_groups,
            query_positions=query_positions,
        )
        sel.update(
            compressed_keys=k_comp,
            tail_positions=comp["tail_positions"],
            head_budget_schedule=self.head_budget_schedule,
            budget_policy=self.budget_policy,
        )
        return sel


QSADyadicIndexerV80 = Qwen4QSABoxTreeV80
