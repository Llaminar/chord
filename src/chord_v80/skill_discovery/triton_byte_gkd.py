# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Triton megakernels + FP64 byte-level GKD, segmented-LSE chain rule & margin audits."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.chunked_kl import exact_vocab_tiled_kl_and_ooc29_cert_v80
from chord_v80.numerics.triton_eigh import can_use_cuda_triton
from chord_v80.skill_discovery.byte_align import extract_token_raw_bytes_v80
from chord_v80.skill_discovery.triton_byte_gkd_src import (
    TRITON_BYTE_GKD_KERNEL_SRC,
    get_triton_byte_gkd_mod_v80,
)
from chord_v80.skill_discovery.vocab_graph_cache import replay_or_capture_vocab_graph_v80

NUM_BYTE_BUCKETS_V80 = 259  # 0..255 first emitted UTF-8 byte, 256 EOS, 257 special, 258 unmappable
BYTE_BUCKET_EOS_V80 = 256
BYTE_BUCKET_SPECIAL_V80 = 257
BYTE_BUCKET_UNMAPPABLE_V80 = 258
SYNTAX_TOKEN_CLASSES_V80: tuple[str, ...] = (
    "indentation", "delimiter", "newline", "keyword_return", "eos", "identifier_other",
)

_get_triton_byte_gkd_mod = get_triton_byte_gkd_mod_v80

__all__ = ["TRITON_BYTE_GKD_KERNEL_SRC"]


def _check_block_v_pow2(block_v: int) -> int:
    b = int(block_v)
    if b < 16 or (b & (b - 1)) != 0:
        raise ValueError(f"block_v must be a power of two >= 16, got {block_v}")
    return b


def build_token_byte_bucket_map_v80(
    tokenizer: Any,
    vocab_size: int,
    *,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Map every token ID ``0..vocab_size-1`` to 259 exhaustive buckets using lossless raw bytes."""
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}
    raw_bytes = extract_token_raw_bytes_v80(tokenizer, int(vocab_size))
    buckets = [BYTE_BUCKET_UNMAPPABLE_V80] * int(vocab_size)
    for tid in range(int(vocab_size)):
        if eos_id is not None and tid == int(eos_id):
            buckets[tid] = BYTE_BUCKET_EOS_V80
        elif tid in special_ids:
            buckets[tid] = BYTE_BUCKET_SPECIAL_V80
        elif raw_bytes[tid] is not None and len(raw_bytes[tid]) > 0:
            buckets[tid] = int(raw_bytes[tid][0])
    return torch.tensor(buckets, dtype=torch.int64, device=device)


def classify_syntax_token_class_v80(token_text: str, *, is_eos: bool = False) -> str:
    """Deterministic Python syntax-sensitivity classifier for greedy trajectory margin audits."""
    if is_eos:
        return "eos"
    if "\n" in token_text or "\r" in token_text:
        return "newline"
    if token_text and all(ch in (" ", "\t") for ch in token_text):
        return "indentation"
    stripped = token_text.strip()
    if stripped in ("return", "def", "if", "elif", "else", "for", "while", "try", "except", "class"):
        return "keyword_return"
    if stripped and any(ch in stripped for ch in "():[]{},.;=+-*/%<>!"):
        return "delimiter"
    return "identifier_other"


@torch.no_grad()
def aggregate_chunked_byte_probs_v80(
    hidden: Tensor,
    lm_weight: Tensor,
    bucket_map: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    use_triton: bool = True,
    block_v: int = 256,
    use_cuda_graph: bool = True,
) -> tuple[Tensor, Tensor]:
    """Streamed full-vocabulary aggregation into ``[M, 259]`` FP64 byte-event probs (CUDAGraph-replayed, B24)."""
    if hidden.ndim != 2 or lm_weight.ndim != 2 or hidden.shape[1] != lm_weight.shape[1]:
        raise ValueError(f"Shape mismatch: hidden {tuple(hidden.shape)} vs lm_weight {tuple(lm_weight.shape)}")
    n_rows, v_size = int(hidden.shape[0]), int(lm_weight.shape[0])
    if bucket_map.ndim != 1 or int(bucket_map.shape[0]) != v_size:
        raise ValueError(f"bucket_map must be 1D [{v_size}], got {tuple(bucket_map.shape)}")
    if hidden.device != lm_weight.device or hidden.device != bucket_map.device:
        raise ValueError("hidden, lm_weight, and bucket_map must be on the same device")
    bv = _check_block_v_pow2(block_v)
    dev = hidden.device
    chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
    run_triton = bool(use_triton) and can_use_cuda_triton(hidden)

    def _run_agg(h_in: Tensor) -> tuple[Tensor, Tensor]:
        bkt_i64 = bucket_map.to(dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)
        max_z = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        sum_e = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(h_in, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
            tile_max = z_t.amax(dim=-1)
            new_max = torch.maximum(max_z, tile_max)
            sum_e = sum_e * torch.exp(max_z - new_max) + torch.exp(z_t - new_max.unsqueeze(-1)).sum(dim=-1)
            max_z = new_max
        lse = max_z + torch.log(sum_e.clamp_min(1e-300))

        probs = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            z_t = torch.matmul(h_in, lm_weight[start:end].transpose(0, 1)).to(torch.float64).contiguous()
            if lm_bias is not None:
                z_t = (z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)).contiguous()
            b_t = bkt_i64[start:end].contiguous()
            if run_triton:
                mod = _get_triton_byte_gkd_mod()
                mod._triton_byte_bucket_prob_tile_kernel[(n_rows,)](
                    z_t, lse, b_t, probs, n_rows, end - start,
                    int(z_t.stride(0)), int(probs.stride(0)), BLOCK_V=bv, num_warps=4,
                )
            else:
                p_t = torch.exp(z_t - lse.unsqueeze(-1))
                probs.scatter_add_(1, b_t.unsqueeze(0).expand(n_rows, -1), p_t)
        return probs, lse

    out_p, out_lse = replay_or_capture_vocab_graph_v80(
        "agg_byte_probs", (hidden,), (lm_weight, lm_bias, bucket_map), _run_agg,
        extra_key=(chunk, bv, run_triton), use_cuda_graph=use_cuda_graph,
    )
    return out_p, out_lse


def compute_byte_level_divergences_v80(
    p_donor: Tensor,
    p_recip: Tensor,
    *,
    beta: float = 0.5,
    eps: float = 1e-12,
    row_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Differentiable masked FP64 Forward-KL, Reverse-KL, Generalized JSD & exact entropy (B17/B19)."""
    if p_donor.shape != p_recip.shape or p_donor.ndim != 2:
        raise ValueError(f"Shape mismatch: {tuple(p_donor.shape)} vs {tuple(p_recip.shape)}")
    if not (0.0 <= float(beta) <= 1.0):
        raise ValueError(f"beta must be in [0, 1], got {beta}")

    pd_raw = p_donor.to(torch.float64)
    pr_raw = p_recip.to(torch.float64)
    pd_sum = pd_raw.sum(dim=-1, keepdim=True)
    pr_sum = pr_raw.sum(dim=-1, keepdim=True)
    valid_dist = (
        torch.isfinite(pd_raw).all()
        & torch.isfinite(pr_raw).all()
        & (pd_raw >= -1e-12).all()
        & (pr_raw >= -1e-12).all()
        & (pd_sum > 0.0).all()
        & (pr_sum > 0.0).all()
    )

    pd = pd_raw.clamp_min(0.0) / pd_sum.clamp_min(1e-30)
    pr = pr_raw.clamp_min(0.0) / pr_sum.clamp_min(1e-30)
    pd_s = pd.clamp_min(float(eps))
    pr_s = pr.clamp_min(float(eps))
    mix = (float(beta) * pd + (1.0 - float(beta)) * pr).clamp_min(float(eps))

    fwd_kl_row = (pd * (torch.log(pd_s) - torch.log(pr_s))).sum(dim=-1).clamp_min(0.0)
    rev_kl_row = (pr * (torch.log(pr_s) - torch.log(pd_s))).sum(dim=-1).clamp_min(0.0)
    jsd_row = (
        float(beta) * (pd * (torch.log(pd_s) - torch.log(mix))).sum(dim=-1)
        + (1.0 - float(beta)) * (pr * (torch.log(pr_s) - torch.log(mix))).sum(dim=-1)
    ).clamp_min(0.0)
    # Fixed operator precedence (B19): negate sum BEFORE clamping so ent([0.5, 0.5]) == log(2)!
    ent_donor = (-(pd * torch.log(pd_s)).sum(dim=-1)).clamp_min(0.0)
    ent_recip = (-(pr * torch.log(pr_s)).sum(dim=-1)).clamp_min(0.0)

    if row_mask is not None:
        if row_mask.ndim != 1 or row_mask.shape[0] != pd.shape[0]:
            raise ValueError(f"row_mask must be 1D [{pd.shape[0]}], got {tuple(row_mask.shape)}")
        w = row_mask.to(device=pd.device, dtype=torch.float64).clamp_min(0.0)
    else:
        w = torch.ones((pd.shape[0],), dtype=torch.float64, device=pd.device)
    w_sum = w.sum()
    has_w = w_sum > 0.0
    safe_w = torch.where(has_w, w_sum, torch.ones_like(w_sum))

    def _wmean(v: Tensor) -> Tensor:
        return torch.where(has_w, (v * w).sum() / safe_w, torch.zeros_like(w_sum))

    eos_idx = BYTE_BUCKET_EOS_V80 if pd.shape[1] > BYTE_BUCKET_EOS_V80 else -1
    return {
        "fwd_kl_per_row": fwd_kl_row,
        "rev_kl_per_row": rev_kl_row,
        "jsd_per_row": jsd_row,
        "fwd_kl_mean": _wmean(fwd_kl_row),
        "rev_kl_mean": _wmean(rev_kl_row),
        "jsd_mean": _wmean(jsd_row),
        "entropy_donor_mean": _wmean(ent_donor),
        "entropy_recip_mean": _wmean(ent_recip),
        "eos_mass_donor_mean": _wmean(pd[:, eos_idx]),
        "eos_mass_recip_mean": _wmean(pr[:, eos_idx]),
        "all_finite": valid_dist & torch.isfinite(jsd_row).all(),
    }


@torch.no_grad()
def compute_tiled_hidden_kl_v80(
    hidden_before: Tensor,
    hidden_after: Tensor,
    lm_weight_before: Tensor,
    lm_weight_after: Tensor,
    *,
    lm_bias_before: Tensor | None = None,
    lm_bias_after: Tensor | None = None,
    row_mask: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> dict[str, Tensor]:
    """Zero-``[M, V]`` shift-invariant FP64 vocab-tiled KLD + OOC29 sandwich with static row masking."""
    if hidden_before.shape != hidden_after.shape or hidden_before.ndim != 2:
        raise ValueError("hidden_before and hidden_after must share 2D shape [M, D]")
    if lm_weight_before.shape != lm_weight_after.shape or lm_weight_before.ndim != 2:
        raise ValueError("lm_weight_before and lm_weight_after must share 2D shape [V, D]")
    m_rows = int(hidden_before.shape[0])
    v_tot = int(lm_weight_before.shape[0])
    c_v = max(1, min(int(vocab_chunk_size), v_tot - 1))
    valid_2d: Tensor | None = None
    scale = torch.ones((), dtype=torch.float64, device=hidden_before.device)
    has_valid = torch.ones((), dtype=torch.bool, device=hidden_before.device)
    if row_mask is not None:
        m_bool = row_mask.to(device=hidden_before.device).reshape(-1) > 0
        valid_2d = m_bool.unsqueeze(-1)
        n_val = m_bool.to(torch.float64).sum()
        has_valid = n_val > 0.0
        scale = torch.where(has_valid, float(m_rows) / n_val.clamp_min(1.0), torch.zeros_like(n_val))

    def _tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor | None]:
        zt = torch.matmul(hidden_before, lm_weight_before[v0:v1].transpose(0, 1)).to(torch.float64)
        zs = torch.matmul(hidden_after, lm_weight_after[v0:v1].transpose(0, 1)).to(torch.float64)
        if lm_bias_before is not None:
            zt = zt + lm_bias_before[v0:v1].to(torch.float64).unsqueeze(0)
        if lm_bias_after is not None:
            zs = zs + lm_bias_after[v0:v1].to(torch.float64).unsqueeze(0)
        if valid_2d is not None:
            zs = torch.where(valid_2d, zs, zt)
        return zt, zs, None

    res = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        _tile_fn,
        num_tokens=m_rows,
        vocab_size=v_tot,
        chunk_v=c_v,
        device=hidden_before.device,
    )
    if row_mask is not None:
        for k in ("kl_ts", "kl_ts_lb", "kl_ts_ub", "kl_t_stream", "delta_kl", "ooc29_lb", "ooc29_ub"):
            res[k] = res[k] * scale
        res["ts_sandwich_ok"] = res["ts_sandwich_ok"] & has_valid
        res["all_finite"] = res["all_finite"] & has_valid
    return res


@torch.no_grad()
def _segmented_lse_rows_f64(log_vals: Tensor, group_ids: Tensor, num_groups: int) -> tuple[Tensor, Tensor]:
    """Exact overflow/underflow-free segmented log-sum-exp ``log(sum_{v in g} exp(log_vals[i, v]))``."""
    m_rows = int(log_vals.shape[0])
    dev = log_vals.device
    idx = group_ids.unsqueeze(0).expand(m_rows, -1)
    g_max = torch.full((m_rows, num_groups), float("-inf"), dtype=torch.float64, device=dev)
    g_max.scatter_reduce_(1, idx, log_vals, reduce="amax", include_self=True)
    has_g = torch.isfinite(g_max)
    g_max_safe = torch.where(has_g, g_max, torch.zeros_like(g_max))
    shifted = torch.exp((log_vals - g_max_safe.gather(1, idx)).clamp(max=0.0))
    g_sum = torch.zeros((m_rows, num_groups), dtype=torch.float64, device=dev)
    g_sum.scatter_add_(1, idx, shifted)
    log_mass = torch.where(has_g & (g_sum > 0.0), g_max_safe + torch.log(g_sum.clamp_min(1e-300)), g_max)
    return log_mass, has_g & (g_sum > 0.0)


@torch.no_grad()
def compute_multi_partition_chain_rule_v80(
    logits_before: Tensor,
    logits_after: Tensor,
    partitions: Mapping[str, tuple[Tensor, int]],
) -> dict[str, dict[str, Tensor]]:
    """Exact segmented-LSE partition KL chain rule ``D(P||Q) = D(P_g||Q_g) + D(P(.|g)||Q(.|g))`` (B20)."""
    if logits_before.shape != logits_after.shape or logits_before.ndim != 2:
        raise ValueError("logits_before and logits_after must share 2D shape [M, V]")
    zt = logits_before.to(torch.float64)
    zs = logits_after.to(torch.float64)
    dev = zt.device
    m_rows = int(zt.shape[0])
    log_pt = torch.log_softmax(zt, dim=-1)
    log_ps = torch.log_softmax(zs, dim=-1)
    pt = torch.exp(log_pt)
    in_fin = torch.isfinite(zt).all() & torch.isfinite(zs).all()
    kl_tot_rows = torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt)).sum(dim=-1)

    results: dict[str, dict[str, Tensor]] = {}
    for name, (group_ids, num_groups) in partitions.items():
        ng = int(num_groups)
        g_ids = group_ids.to(device=dev, dtype=torch.int64)
        g_ok = (g_ids >= 0).all() & (g_ids < ng).all()
        g_safe = g_ids.clamp(0, ng - 1)
        idx = g_safe.unsqueeze(0).expand(m_rows, -1)

        log_pm, has_p = _segmented_lse_rows_f64(log_pt, g_safe, ng)
        log_qm, has_q = _segmented_lse_rows_f64(log_ps, g_safe, ng)
        pm = torch.where(has_p, torch.exp(log_pm.clamp(max=0.0)), torch.zeros_like(log_pm))
        kl_macro_rows = torch.where(
            (pm > 0.0) & has_q, pm * (log_pm - log_qm), torch.zeros_like(pm)
        ).sum(dim=-1)

        log_p_cond = log_pt - log_pm.gather(1, idx)
        log_q_cond = log_ps - log_qm.gather(1, idx)
        kl_cond_rows = torch.where(
            pt > 0.0, pt * (log_p_cond - log_q_cond), torch.zeros_like(pt)
        ).sum(dim=-1)

        row_err = (kl_tot_rows - (kl_macro_rows + kl_cond_rows)).abs()
        max_row_err = row_err.amax()
        full_m, coarse_m, within_m = kl_tot_rows.mean(), kl_macro_rows.mean(), kl_cond_rows.mean()
        safe_f = torch.where(full_m > 0.0, full_m, torch.ones_like(full_m))
        hidden_frac = torch.where(full_m > 0.0, within_m / safe_f, torch.zeros_like(full_m))
        tol = 1e-10 * (1.0 + kl_tot_rows.abs().amax())
        results[name] = {
            "full_kl_mean": full_m,
            "coarse_kl_mean": coarse_m,
            "within_tail_kl_mean": within_m,
            "hidden_tail_frac": hidden_frac,
            "chain_identity_err_max": max_row_err,
            "ok": in_fin & g_ok & torch.isfinite(max_row_err) & (max_row_err <= tol),
        }
    return results


@torch.no_grad()
def compute_streamed_partition_chain_rule_v80(
    hidden_before: Tensor,
    hidden_after: Tensor,
    lm_weight: Tensor,
    partitions: Mapping[str, tuple[Tensor, int]],
    *,
    lm_bias: Tensor | None = None,
    row_mask: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> dict[str, dict[str, Tensor]]:
    """Zero-``[M, V]`` streamed 2-pass segmented-LSE multi-partition KL chain rule (B20)."""
    if hidden_before.shape != hidden_after.shape or hidden_before.ndim != 2:
        raise ValueError("hidden_before and hidden_after must share 2D shape [M, D]")
    n_rows, v_size = int(hidden_before.shape[0]), int(lm_weight.shape[0])
    dev = hidden_before.device
    chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))

    # Pass 1: global online LSE for P & Q + per-partition group maxima
    max_p = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
    max_q = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
    sum_p = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    sum_q = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    part_gmax_p: dict[str, Tensor] = {}
    part_gmax_q: dict[str, Tensor] = {}
    part_gids: dict[str, tuple[Tensor, int]] = {}
    for name, (g_ids, ng) in partitions.items():
        ng_i = int(ng)
        part_gids[name] = (g_ids.to(device=dev, dtype=torch.int64).clamp(0, ng_i - 1), ng_i)
        part_gmax_p[name] = torch.full((n_rows, ng_i), float("-inf"), dtype=torch.float64, device=dev)
        part_gmax_q[name] = torch.full((n_rows, ng_i), float("-inf"), dtype=torch.float64, device=dev)

    in_fin = torch.ones((), dtype=torch.bool, device=dev)
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        zp = torch.matmul(hidden_before, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        zq = torch.matmul(hidden_after, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        if lm_bias is not None:
            b_t = lm_bias[start:end].to(torch.float64).unsqueeze(0)
            zp, zq = zp + b_t, zq + b_t
        in_fin = in_fin & torch.isfinite(zp).all() & torch.isfinite(zq).all()
        mp_t, mq_t = zp.amax(dim=-1), zq.amax(dim=-1)
        new_mp, new_mq = torch.maximum(max_p, mp_t), torch.maximum(max_q, mq_t)
        sum_p = sum_p * torch.exp(max_p - new_mp) + torch.exp(zp - new_mp.unsqueeze(-1)).sum(dim=-1)
        sum_q = sum_q * torch.exp(max_q - new_mq) + torch.exp(zq - new_mq.unsqueeze(-1)).sum(dim=-1)
        max_p, max_q = new_mp, new_mq
        for name, (g_all, _ng) in part_gids.items():
            idx = g_all[start:end].unsqueeze(0).expand(n_rows, -1)
            part_gmax_p[name].scatter_reduce_(1, idx, zp, reduce="amax", include_self=True)
            part_gmax_q[name].scatter_reduce_(1, idx, zq, reduce="amax", include_self=True)

    lse_p = max_p + torch.log(sum_p.clamp_min(1e-300))
    lse_q = max_q + torch.log(sum_q.clamp_min(1e-300))

    # Pass 2: exact total KL + per-partition shifted exp sums -> exact log_pm, log_qm, kl_macro, kl_cond
    kl_tot_rows = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    part_gsum_p = {name: torch.zeros_like(gm) for name, gm in part_gmax_p.items()}
    part_gsum_q = {name: torch.zeros_like(gm) for name, gm in part_gmax_q.items()}
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        zp = torch.matmul(hidden_before, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        zq = torch.matmul(hidden_after, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        if lm_bias is not None:
            b_t = lm_bias[start:end].to(torch.float64).unsqueeze(0)
            zp, zq = zp + b_t, zq + b_t
        lp, lq = zp - lse_p.unsqueeze(-1), zq - lse_q.unsqueeze(-1)
        pt = torch.exp(lp)
        kl_tot_rows = kl_tot_rows + torch.where(pt > 0.0, pt * (lp - lq), torch.zeros_like(pt)).sum(dim=-1)
        for name, (g_all, _ng) in part_gids.items():
            idx = g_all[start:end].unsqueeze(0).expand(n_rows, -1)
            gp = torch.where(torch.isfinite(part_gmax_p[name]), part_gmax_p[name], torch.zeros_like(part_gmax_p[name]))
            gq = torch.where(torch.isfinite(part_gmax_q[name]), part_gmax_q[name], torch.zeros_like(part_gmax_q[name]))
            part_gsum_p[name].scatter_add_(1, idx, torch.exp((zp - gp.gather(1, idx)).clamp(max=0.0)))
            part_gsum_q[name].scatter_add_(1, idx, torch.exp((zq - gq.gather(1, idx)).clamp(max=0.0)))

    results: dict[str, dict[str, Tensor]] = {}
    for name, (g_all, _ng) in part_gids.items():
        hp = torch.isfinite(part_gmax_p[name]) & (part_gsum_p[name] > 0.0)
        hq = torch.isfinite(part_gmax_q[name]) & (part_gsum_q[name] > 0.0)
        lse_gp = part_gmax_p[name] + torch.log(part_gsum_p[name].clamp_min(1e-300)) - lse_p.unsqueeze(-1)
        lse_gq = part_gmax_q[name] + torch.log(part_gsum_q[name].clamp_min(1e-300)) - lse_q.unsqueeze(-1)
        log_pm = torch.where(hp, lse_gp, part_gmax_p[name])
        log_qm = torch.where(hq, lse_gq, part_gmax_q[name])
        pm = torch.where(hp, torch.exp(log_pm.clamp(max=0.0)), torch.zeros_like(log_pm))
        kl_macro_rows = torch.where((pm > 0.0) & hq, pm * (log_pm - log_qm), torch.zeros_like(pm)).sum(dim=-1)
        # Pass 3 (lightweight cond verification directly over tiles)
        kl_cond_rows = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            zp = torch.matmul(hidden_before, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
            zq = torch.matmul(hidden_after, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
            if lm_bias is not None:
                b_t = lm_bias[start:end].to(torch.float64).unsqueeze(0)
                zp, zq = zp + b_t, zq + b_t
            lp, lq = zp - lse_p.unsqueeze(-1), zq - lse_q.unsqueeze(-1)
            pt = torch.exp(lp)
            idx = g_all[start:end].unsqueeze(0).expand(n_rows, -1)
            lpc, lqc = lp - log_pm.gather(1, idx), lq - log_qm.gather(1, idx)
            kl_cond_rows = kl_cond_rows + torch.where(pt > 0.0, pt * (lpc - lqc), torch.zeros_like(pt)).sum(dim=-1)
        row_w = (
            (row_mask.to(device=dev, dtype=torch.float64).reshape(-1) > 0.0).to(torch.float64)
            if row_mask is not None
            else torch.ones((n_rows,), dtype=torch.float64, device=dev)
        )
        w_sum = row_w.sum()
        w_den = w_sum.clamp_min(1.0)
        max_row_err = ((kl_tot_rows - (kl_macro_rows + kl_cond_rows)).abs() * row_w).amax()
        full_m = torch.where(w_sum > 0.0, (kl_tot_rows * row_w).sum() / w_den, torch.zeros_like(w_sum))
        coarse_m = torch.where(w_sum > 0.0, (kl_macro_rows * row_w).sum() / w_den, torch.zeros_like(w_sum))
        within_m = torch.where(w_sum > 0.0, (kl_cond_rows * row_w).sum() / w_den, torch.zeros_like(w_sum))
        safe_f = torch.where(full_m > 0.0, full_m, torch.ones_like(full_m))
        tol = 1e-10 * (1.0 + (kl_tot_rows.abs() * row_w).amax())
        results[name] = {
            "full_kl_mean": full_m,
            "coarse_kl_mean": coarse_m,
            "within_tail_kl_mean": within_m,
            "hidden_tail_frac": torch.where(full_m > 0.0, within_m / safe_f, torch.zeros_like(full_m)),
            "chain_identity_err_max": max_row_err,
            "ok": in_fin & (w_sum > 0.0) & torch.isfinite(max_row_err) & (max_row_err <= tol),
        }
    return results


@torch.no_grad()
def compute_chunked_greedy_margin_stability_v80(
    hidden_before: Tensor,
    hidden_after: Tensor,
    lm_weight_before: Tensor,
    lm_weight_after: Tensor,
    *,
    lm_bias_before: Tensor | None = None,
    lm_bias_after: Tensor | None = None,
    row_mask: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    use_triton: bool = True,
    block_v: int = 256,
    use_cuda_graph: bool = True,
) -> dict[str, Tensor]:
    """Streamed FP64 greedy margin preservation audit (CUDAGraph-replayed, B19/B24)."""
    if hidden_before.shape != hidden_after.shape or hidden_before.ndim != 2:
        raise ValueError("hidden_before and hidden_after must share 2D shape [M, D]")
    if lm_weight_before.shape != lm_weight_after.shape or lm_weight_before.ndim != 2:
        raise ValueError("lm_weight_before and lm_weight_after must share 2D shape [V, D]")
    bv = _check_block_v_pow2(block_v)
    n_rows, v_size = int(hidden_before.shape[0]), int(lm_weight_before.shape[0])
    dev = hidden_before.device
    chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))
    run_triton = bool(use_triton) and can_use_cuda_triton(hidden_before)

    def _run_margin(hb_in: Tensor, ha_in: Tensor, rm_in: Tensor | None = None) -> tuple[Tensor, ...]:
        win_val = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        win_id = torch.full((n_rows,), v_size, dtype=torch.int64, device=dev)
        win_edit = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        all_fin = torch.ones((), dtype=torch.bool, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            zb = torch.matmul(hb_in, lm_weight_before[start:end].transpose(0, 1)).to(torch.float64)
            ze = torch.matmul(ha_in, lm_weight_after[start:end].transpose(0, 1)).to(torch.float64)
            if lm_bias_before is not None:
                zb = zb + lm_bias_before[start:end].to(torch.float64).unsqueeze(0)
            if lm_bias_after is not None:
                ze = ze + lm_bias_after[start:end].to(torch.float64).unsqueeze(0)
            all_fin = all_fin & torch.isfinite(zb).all() & torch.isfinite(ze).all()
            zb_safe = torch.where(torch.isfinite(zb), zb, torch.full_like(zb, float("-inf")))
            t_max = zb_safe.amax(dim=-1)
            cols = torch.arange(start, end, dtype=torch.int64, device=dev).unsqueeze(0)
            is_t = torch.isfinite(zb) & (zb_safe == t_max.unsqueeze(-1))
            cand_id = torch.where(is_t, cols, torch.full_like(cols, v_size)).amin(dim=-1)
            better = torch.isfinite(t_max) & ((t_max > win_val) | ((t_max == win_val) & (cand_id < win_id)))
            local_idx = (cand_id - start).clamp(0, end - start - 1).unsqueeze(-1)
            ze_at_cand = ze.gather(1, local_idx).squeeze(-1)
            win_val = torch.where(better, t_max, win_val)
            win_id = torch.where(better, cand_id, win_id)
            win_edit = torch.where(better, ze_at_cand, win_edit)

        min_margin = torch.full((n_rows,), math.inf, dtype=torch.float64, device=dev)
        min_rem = torch.full((n_rows,), math.inf, dtype=torch.float64, device=dev)
        flipped = torch.zeros((n_rows,), dtype=torch.bool, device=dev)
        for start in range(0, v_size, chunk):
            end = min(v_size, start + chunk)
            zb = torch.matmul(hb_in, lm_weight_before[start:end].transpose(0, 1)).to(torch.float64).contiguous()
            ze = torch.matmul(ha_in, lm_weight_after[start:end].transpose(0, 1)).to(torch.float64).contiguous()
            if lm_bias_before is not None:
                zb = (zb + lm_bias_before[start:end].to(torch.float64).unsqueeze(0)).contiguous()
            if lm_bias_after is not None:
                ze = (ze + lm_bias_after[start:end].to(torch.float64).unsqueeze(0)).contiguous()
            cols = torch.arange(start, end, dtype=torch.int64, device=dev).unsqueeze(0)
            not_win = cols != win_id.unsqueeze(-1)
            rival_beats = not_win & (
                (~torch.isfinite(ze)) | (ze > win_edit.unsqueeze(-1))
                | ((ze == win_edit.unsqueeze(-1)) & (cols < win_id.unsqueeze(-1)))
            )
            flipped = flipped | rival_beats.any(dim=-1)
            if run_triton:
                t_m = torch.empty((n_rows,), dtype=torch.float64, device=dev)
                t_r = torch.empty((n_rows,), dtype=torch.float64, device=dev)
                mod = _get_triton_byte_gkd_mod()
                mod._triton_syntax_margin_tile_kernel[(n_rows,)](
                    zb, ze, win_id, win_val, win_edit, t_m, t_r,
                    n_rows, end - start, start, int(zb.stride(0)), BLOCK_V=bv, num_warps=4,
                )
                min_margin, min_rem = torch.minimum(min_margin, t_m), torch.minimum(min_rem, t_r)
            else:
                m_tile = torch.where(not_win, win_val.unsqueeze(-1) - zb, torch.full_like(zb, math.inf)).amin(dim=-1)
                r_tile = torch.where(not_win, win_edit.unsqueeze(-1) - ze, torch.full_like(ze, math.inf)).amin(dim=-1)
                min_margin, min_rem = torch.minimum(min_margin, m_tile), torch.minimum(min_rem, r_tile)

        margin_ok = all_fin & ((v_size == 1) | (torch.isfinite(min_margin).all() & torch.isfinite(min_rem).all()))
        row_ok = (min_rem > 0.0) <= (~flipped)
        if rm_in is not None:
            m_bool = rm_in.to(device=dev).reshape(-1) > 0
            w_f = m_bool.to(torch.float64)
            w_s = w_f.sum()
            f_num = (flipped.to(torch.float64) * w_f).sum()
            flip_r = torch.where(w_s > 0.0, f_num / w_s.clamp_min(1.0), torch.zeros_like(w_s))
            cert_ok = (w_s > 0.0) & margin_ok & torch.where(m_bool, row_ok, torch.ones_like(m_bool)).all()
            base_m_out = torch.where(m_bool, min_margin, torch.full_like(min_margin, math.inf))
            rem_m_out = torch.where(m_bool, min_rem, torch.full_like(min_rem, math.inf))
        else:
            flip_r, cert_ok = flipped.to(torch.float64).mean(), margin_ok & row_ok.all()
            base_m_out, rem_m_out = min_margin, min_rem
        return win_id, base_m_out, rem_m_out, flipped, flip_r, all_fin, cert_ok

    mut_in = (hidden_before, hidden_after, row_mask) if row_mask is not None else (hidden_before, hidden_after)
    res_t = replay_or_capture_vocab_graph_v80(
        "greedy_margin", mut_in, (lm_weight_before, lm_weight_after, lm_bias_before, lm_bias_after), _run_margin,
        extra_key=(chunk, bv, run_triton, row_mask is not None), use_cuda_graph=use_cuda_graph,
    )
    return {
        "winner_ids": res_t[0], "baseline_margin": res_t[1], "remaining_margin": res_t[2],
        "greedy_flipped": res_t[3], "flip_rate": res_t[4], "all_finite": res_t[5], "preserved_cert_ok": res_t[6],
    }
