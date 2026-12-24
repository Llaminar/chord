# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""White-box long-context retrieval telemetry: Needle Mass Recall, Envelope Slack, & Per-Head KL/Rel-L2 (#2749)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

__all__ = [
    "RETRIEVAL_DIAGNOSTICS_SCHEMA_V80",
    "LayerHeadDiagnosticProbeV80",
    "TreeLevelEnvelopeV80",
    "aggregate_retrieval_diagnostics_v80",
    "build_token_span_mask_v80",
    "compute_envelope_slack_for_level_v80",
    "compute_exact_attention_reference_v80",
    "compute_next_token_logit_kl_v80",
    "diagnose_layer_head_retrieval_v80",
]

RETRIEVAL_DIAGNOSTICS_SCHEMA_V80 = "chord.v8_0.retrieval_diagnostics.v1"


@dataclass(frozen=True)
class TreeLevelEnvelopeV80:
    """Certified per-node upper bounds ``U_node`` at one dyadic tree level for a single layer."""

    tree_level: int
    node_token_starts: Tensor              # [N_nodes] int64 (inclusive)
    node_token_ends: Tensor                # [N_nodes] int64 (exclusive)
    u_node: Tensor                         # [H_q, N_nodes] float
    node_opened_mask: Tensor | None = None  # [H_q, N_nodes] bool


@dataclass(frozen=True)
class LayerHeadDiagnosticProbeV80:
    """White-box probe comparing Chord vs Exact BF16 AND Exact INT8-KV on one ``(layer, query_step)``."""

    layer_idx: int
    q_scaled: Tensor                              # [H_q, D] (already scaled by 1/sqrt(D))
    k_bf16: Tensor                                # [H_kv, T, D]
    v_bf16: Tensor                                # [H_kv, T, D]
    chord_attn_out: Tensor                        # [H_q, D]
    opened_token_mask: Tensor                     # [H_q, T] bool (sink + local + opened leaves)
    needle_token_mask: Tensor                     # [T] bool
    k_int8_deq: Tensor | None = None              # [H_kv, T, D]
    v_int8_deq: Tensor | None = None              # [H_kv, T, D]
    chord_logits: Tensor | None = None            # [H_q, T] optional effective sparse logits
    chord_attn_probs: Tensor | None = None        # [H_q, T] optional effective attention weights
    decoy_token_mask: Tensor | None = None        # [T] bool
    tree_nodes: Sequence[TreeLevelEnvelopeV80] = ()


def build_token_span_mask_v80(
    seq_len: int,
    spans: Sequence[tuple[int, int]],
    *,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Construct exact boolean token mask ``[seq_len]`` covering half-open ``[start, end)`` spans."""
    n = max(0, int(seq_len))
    mask = torch.zeros((n,), device=torch.device(device), dtype=torch.bool)
    for raw_s, raw_e in spans:
        s = max(0, min(n, int(raw_s)))
        e = max(s, min(n, int(raw_e)))
        if e > s:
            mask[s:e] = True
    return mask


@torch.no_grad()
def compute_exact_attention_reference_v80(
    q_scaled: Tensor,
    k_ref: Tensor,
    v_ref: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-``repeat_interleave`` exact GQA attention returning ``(logits [H_q, T], probs [H_q, T], out [H_q, D])``."""
    if q_scaled.ndim != 2 or k_ref.ndim != 3 or v_ref.ndim != 3:
        raise ValueError(
            f"Expected q [H_q, D], k/v [H_kv, T, D]; got {tuple(q_scaled.shape)}, "
            f"{tuple(k_ref.shape)}, {tuple(v_ref.shape)}"
        )
    h_q, d_h = int(q_scaled.size(0)), int(q_scaled.size(1))
    h_kv, t_len, d_k = int(k_ref.size(0)), int(k_ref.size(1)), int(k_ref.size(2))
    if d_k != d_h or tuple(v_ref.shape) != (h_kv, t_len, d_h) or h_q % h_kv != 0:
        raise ValueError(
            f"Incompatible GQA shapes: q={tuple(q_scaled.shape)}, k={tuple(k_ref.shape)}, v={tuple(v_ref.shape)}"
        )
    g_rep = h_q // h_kv
    work_dt = torch.float64 if q_scaled.dtype == torch.float64 else torch.float32
    dev = q_scaled.device
    q_g = q_scaled.to(device=dev, dtype=work_dt).reshape(h_kv, g_rep, d_h)
    k_w = k_ref.to(device=dev, dtype=work_dt)
    v_w = v_ref.to(device=dev, dtype=work_dt)
    logits = torch.matmul(q_g, k_w.transpose(-1, -2)).reshape(h_q, t_len)
    probs = torch.softmax(logits.to(torch.float64), dim=-1)
    out = torch.matmul(probs.to(dtype=work_dt).reshape(h_kv, g_rep, t_len), v_w).reshape(h_q, d_h)
    return logits, probs, out


def _distribution_kl_tv_f64_v80(p_ref: Tensor, p_cand: Tensor, *, eps: float = 1.0e-30) -> tuple[Tensor, Tensor]:
    """Per-head exact FP64 ``KL(p_ref || p_cand)`` and total variation ``0.5 * ||p_ref - p_cand||_1``."""
    pr = p_ref.to(torch.float64).clamp_min(0.0)
    pr = pr / pr.sum(dim=-1, keepdim=True).clamp_min(eps)
    pc = p_cand.to(torch.float64).clamp_min(0.0)
    pc = pc / pc.sum(dim=-1, keepdim=True).clamp_min(eps)
    kl = (pr * (torch.log(pr.clamp_min(eps)) - torch.log(pc.clamp_min(eps)))).sum(dim=-1).clamp_min(0.0)
    tv = 0.5 * (pr - pc).abs().sum(dim=-1)
    return kl, tv


def _vector_rel_l2_cos_f64_v80(ref: Tensor, cand: Tensor, *, eps: float = 1.0e-12) -> tuple[Tensor, Tensor]:
    """Per-head exact FP64 relative L2 error and cosine similarity."""
    r = ref.to(torch.float64)
    c = cand.to(torch.float64)
    r_norm = torch.sqrt((r * r).sum(dim=-1).clamp_min(0.0))
    c_norm = torch.sqrt((c * c).sum(dim=-1).clamp_min(0.0))
    diff_norm = torch.sqrt(((c - r) ** 2).sum(dim=-1).clamp_min(0.0))
    rel_l2 = diff_norm / r_norm.clamp_min(eps)
    cos = (r * c).sum(dim=-1) / (r_norm * c_norm).clamp_min(eps)
    return rel_l2, cos.clamp(-1.0, 1.0)


def _quantile_sorted_v80(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    pos = max(0.0, min(float(len(s) - 1), float(q) * float(len(s) - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


@torch.no_grad()
def compute_envelope_slack_for_level_v80(
    exact_logits: Tensor,
    level_env: TreeLevelEnvelopeV80,
    *,
    needle_token_mask: Tensor | None = None,
    violation_tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Compute per-`(head, node)` envelope slack ``U_node - true_max_logit`` at ``level_env.tree_level``."""
    h_q, t_len = int(exact_logits.size(0)), int(exact_logits.size(1))
    starts = [int(x) for x in level_env.node_token_starts.detach().to("cpu").reshape(-1).tolist()]
    ends = [int(x) for x in level_env.node_token_ends.detach().to("cpu").reshape(-1).tolist()]
    n_nodes = len(starts)
    if len(ends) != n_nodes or tuple(level_env.u_node.shape) != (h_q, n_nodes):
        raise ValueError(
            f"TreeLevelEnvelopeV80 shape mismatch: starts={n_nodes}, ends={len(ends)}, "
            f"u_node={tuple(level_env.u_node.shape)} vs ({h_q}, {n_nodes})"
        )
    if n_nodes == 0:
        return {
            "tree_level": int(level_env.tree_level),
            "num_nodes": 0,
            "soundness_violation_count": 0,
            "min_slack": 0.0,
            "mean_slack": 0.0,
            "p95_slack": 0.0,
            "max_slack": 0.0,
            "per_head_mean_slack": [0.0] * h_q,
            "needle_node_count": 0,
            "needle_node_min_slack": None,
            "needle_node_mean_slack": None,
            "needle_node_max_slack": None,
            "per_head_needle_mean_slack": None,
            "overall_open_rate": None,
            "needle_node_open_rate": None,
        }

    logits_f64 = exact_logits.to(torch.float64)
    u_f64 = level_env.u_node.to(device=logits_f64.device, dtype=torch.float64)
    true_max_cols: list[Tensor] = []
    needle_flags: list[bool] = []
    n_mask_cpu = (
        needle_token_mask.detach().to(device="cpu", dtype=torch.bool).reshape(-1)
        if needle_token_mask is not None
        else None
    )
    for s_raw, e_raw in zip(starts, ends, strict=True):
        s = max(0, min(t_len, s_raw))
        e = max(s, min(t_len, e_raw))
        if e <= s:
            raise ValueError(f"Empty or out-of-bounds tree node span [{s_raw}, {e_raw}) for seq_len={t_len}")
        true_max_cols.append(logits_f64[:, s:e].amax(dim=-1))
        needle_flags.append(bool(n_mask_cpu[s:e].any().item()) if n_mask_cpu is not None else False)

    true_max = torch.stack(true_max_cols, dim=1)  # [H_q, N_nodes]
    slack = u_f64 - true_max
    slack_cpu = slack.detach().to("cpu")
    flat_vals = [float(x) for x in slack_cpu.reshape(-1).tolist()]
    viol_cnt = int((slack_cpu < -float(violation_tol)).sum().item())
    per_head_mean = [float(x) for x in slack_cpu.mean(dim=-1).tolist()]

    n_idxs = [i for i, flg in enumerate(needle_flags) if flg]
    needle_min: float | None = None
    needle_mean: float | None = None
    needle_max: float | None = None
    per_head_n_mean: list[float] | None = None
    if n_idxs:
        idx_t = torch.tensor(n_idxs, dtype=torch.int64)
        n_sl = slack_cpu.index_select(1, idx_t)
        needle_min = float(n_sl.amin().item())
        needle_mean = float(n_sl.mean().item())
        needle_max = float(n_sl.amax().item())
        per_head_n_mean = [float(x) for x in n_sl.mean(dim=-1).tolist()]

    overall_open_rate: float | None = None
    needle_open_rate: float | None = None
    if level_env.node_opened_mask is not None:
        if tuple(level_env.node_opened_mask.shape) != (h_q, n_nodes):
            raise ValueError(
                f"node_opened_mask shape {tuple(level_env.node_opened_mask.shape)} != ({h_q}, {n_nodes})"
            )
        om = level_env.node_opened_mask.detach().to(device="cpu", dtype=torch.float64)
        overall_open_rate = float(om.mean().item())
        if n_idxs:
            needle_open_rate = float(om.index_select(1, torch.tensor(n_idxs, dtype=torch.int64)).mean().item())

    return {
        "tree_level": int(level_env.tree_level),
        "num_nodes": n_nodes,
        "soundness_violation_count": viol_cnt,
        "min_slack": min(flat_vals),
        "mean_slack": sum(flat_vals) / float(len(flat_vals)),
        "p95_slack": _quantile_sorted_v80(flat_vals, 0.95),
        "max_slack": max(flat_vals),
        "per_head_mean_slack": per_head_mean,
        "needle_node_count": len(n_idxs),
        "needle_node_min_slack": needle_min,
        "needle_node_mean_slack": needle_mean,
        "needle_node_max_slack": needle_max,
        "per_head_needle_mean_slack": per_head_n_mean,
        "overall_open_rate": overall_open_rate,
        "needle_node_open_rate": needle_open_rate,
    }


@torch.no_grad()
def compute_next_token_logit_kl_v80(
    ref_logits: Tensor,
    cand_logits: Tensor,
    *,
    eps: float = 1.0e-30,
) -> dict[str, float]:
    """Exact FP64 next-token distribution KL/TV/top-1 parity between reference & candidate LM-head logits."""
    if ref_logits.shape != cand_logits.shape or ref_logits.ndim not in (1, 2):
        raise ValueError(
            f"Expected matching 1D/2D logit tensors, got {tuple(ref_logits.shape)} vs {tuple(cand_logits.shape)}"
        )
    r2 = ref_logits.to(torch.float64).reshape(-1, int(ref_logits.size(-1)))
    c2 = cand_logits.to(device=r2.device, dtype=torch.float64).reshape(-1, int(cand_logits.size(-1)))
    lp = torch.log_softmax(r2, dim=-1)
    lq = torch.log_softmax(c2, dim=-1)
    p = torch.exp(lp)
    q = torch.exp(lq)
    kl_f = (p * (lp - lq)).sum(dim=-1).clamp_min(0.0).mean()
    kl_r = (q * (lq - lp)).sum(dim=-1).clamp_min(0.0).mean()
    tv = (0.5 * (p - q).abs().sum(dim=-1)).mean()
    r_top2 = torch.topk(r2, k=min(2, int(r2.size(-1))), dim=-1)
    r_top1 = r_top2.indices[:, 0]
    c_top1 = c2.argmax(dim=-1)
    top1_match = (r_top1 == c_top1).to(torch.float64).mean()
    margin = (
        (r_top2.values[:, 0] - r_top2.values[:, 1]).mean()
        if r2.size(-1) >= 2
        else torch.zeros((), dtype=torch.float64)
    )
    c_at_r1 = c2.gather(1, r_top1.unsqueeze(1))
    rank_r1 = (c2 > c_at_r1).to(torch.float64).sum(dim=-1).mean()
    max_diff = (r2 - c2).abs().amax()
    del eps
    return {
        "kl_forward": float(kl_f.item()),
        "kl_reverse": float(kl_r.item()),
        "tv_distance": float(tv.item()),
        "top1_match": float(top1_match.item()),
        "top1_margin_ref": float(margin.item()),
        "cand_rank_of_ref_top1": float(rank_r1.item()),
        "max_abs_logit_diff": float(max_diff.item()),
    }


@torch.no_grad()
def diagnose_layer_head_retrieval_v80(
    probe: LayerHeadDiagnosticProbeV80,
    *,
    violation_tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Compute white-box per-`(head, tree_level)` retrieval telemetry vs Exact BF16 & Exact INT8-KV."""
    h_q = int(probe.q_scaled.size(0))
    t_len = int(probe.k_bf16.size(1))
    dev = probe.q_scaled.device
    if tuple(probe.opened_token_mask.shape) != (h_q, t_len):
        raise ValueError(f"opened_token_mask shape {tuple(probe.opened_token_mask.shape)} != ({h_q}, {t_len})")
    if tuple(probe.needle_token_mask.shape) != (t_len,):
        raise ValueError(f"needle_token_mask shape {tuple(probe.needle_token_mask.shape)} != ({t_len},)")

    logits_bf16, probs_bf16, out_bf16 = compute_exact_attention_reference_v80(
        probe.q_scaled, probe.k_bf16, probe.v_bf16
    )
    rel_l2_bf16, cos_bf16 = _vector_rel_l2_cos_f64_v80(out_bf16, probe.chord_attn_out.to(device=dev))

    open_m = probe.opened_token_mask.to(device=dev, dtype=torch.bool)
    needle_m = probe.needle_token_mask.to(device=dev, dtype=torch.bool).unsqueeze(0)
    decoy_m = (
        probe.decoy_token_mask.to(device=dev, dtype=torch.bool).unsqueeze(0)
        if probe.decoy_token_mask is not None
        else None
    )

    n_tot_bf16 = (probs_bf16 * needle_m.to(torch.float64)).sum(dim=-1)
    n_open_bf16 = (probs_bf16 * (needle_m & open_m).to(torch.float64)).sum(dim=-1)
    n_closed_bf16 = (n_tot_bf16 - n_open_bf16).clamp_min(0.0)
    n_rec_bf16 = torch.where(
        n_tot_bf16 > 1.0e-12,
        (n_open_bf16 / n_tot_bf16.clamp_min(1.0e-30)).clamp(0.0, 1.0),
        torch.ones_like(n_tot_bf16),
    )
    open_frac = open_m.to(torch.float64).mean(dim=-1)

    d_tot_bf16 = (probs_bf16 * decoy_m.to(torch.float64)).sum(dim=-1) if decoy_m is not None else None
    d_open_bf16 = (probs_bf16 * (decoy_m & open_m).to(torch.float64)).sum(dim=-1) if decoy_m is not None else None

    chord_probs: Tensor | None = None
    if probe.chord_attn_probs is not None:
        chord_probs = probe.chord_attn_probs.to(device=dev, dtype=torch.float64)
    elif probe.chord_logits is not None:
        chord_probs = torch.softmax(probe.chord_logits.to(device=dev, dtype=torch.float64), dim=-1)
    kl_bf16, tv_bf16 = (
        _distribution_kl_tv_f64_v80(probs_bf16, chord_probs) if chord_probs is not None else (None, None)
    )

    has_int8 = (probe.k_int8_deq is not None) and (probe.v_int8_deq is not None)
    logits_i8: Tensor | None = None
    rel_l2_i8: Tensor | None = None
    cos_i8: Tensor | None = None
    n_tot_i8: Tensor | None = None
    n_rec_i8: Tensor | None = None
    i8_vs_bf16_l2: Tensor | None = None
    i8_vs_bf16_kl: Tensor | None = None
    i8_vs_bf16_tv: Tensor | None = None
    kl_i8: Tensor | None = None
    tv_i8: Tensor | None = None
    if has_int8:
        logits_i8, probs_i8, out_i8 = compute_exact_attention_reference_v80(
            probe.q_scaled, probe.k_int8_deq, probe.v_int8_deq  # type: ignore[arg-type]
        )
        rel_l2_i8, cos_i8 = _vector_rel_l2_cos_f64_v80(out_i8, probe.chord_attn_out.to(device=dev))
        i8_vs_bf16_l2, _ = _vector_rel_l2_cos_f64_v80(out_bf16, out_i8)
        i8_vs_bf16_kl, i8_vs_bf16_tv = _distribution_kl_tv_f64_v80(probs_bf16, probs_i8)
        n_tot_i8 = (probs_i8 * needle_m.to(torch.float64)).sum(dim=-1)
        n_open_i8 = (probs_i8 * (needle_m & open_m).to(torch.float64)).sum(dim=-1)
        n_rec_i8 = torch.where(
            n_tot_i8 > 1.0e-12,
            (n_open_i8 / n_tot_i8.clamp_min(1.0e-30)).clamp(0.0, 1.0),
            torch.ones_like(n_tot_i8),
        )
        if chord_probs is not None:
            kl_i8, tv_i8 = _distribution_kl_tv_f64_v80(probs_i8, chord_probs)

    per_head: list[dict[str, Any]] = []
    for h in range(h_q):
        rec: dict[str, Any] = {
            "layer_idx": int(probe.layer_idx),
            "head_idx": h,
            "open_token_fraction": float(open_frac[h].item()),
            "needle_mass_total_bf16": float(n_tot_bf16[h].item()),
            "needle_mass_opened_bf16": float(n_open_bf16[h].item()),
            "needle_mass_closed_bf16": float(n_closed_bf16[h].item()),
            "needle_mass_recall_bf16": float(n_rec_bf16[h].item()),
            "attn_out_rel_l2_vs_bf16": float(rel_l2_bf16[h].item()),
            "attn_out_cos_vs_bf16": float(cos_bf16[h].item()),
        }
        if d_tot_bf16 is not None and d_open_bf16 is not None:
            rec["decoy_mass_total_bf16"] = float(d_tot_bf16[h].item())
            rec["decoy_mass_opened_bf16"] = float(d_open_bf16[h].item())
        if kl_bf16 is not None and tv_bf16 is not None:
            rec["attn_kl_vs_bf16"] = float(kl_bf16[h].item())
            rec["attn_tv_vs_bf16"] = float(tv_bf16[h].item())
        if has_int8 and rel_l2_i8 is not None and cos_i8 is not None and n_tot_i8 is not None and n_rec_i8 is not None:
            rec["needle_mass_total_int8"] = float(n_tot_i8[h].item())
            rec["needle_mass_recall_int8"] = float(n_rec_i8[h].item())
            rec["attn_out_rel_l2_vs_int8_kv"] = float(rel_l2_i8[h].item())
            rec["attn_out_cos_vs_int8_kv"] = float(cos_i8[h].item())
            rec["int8_vs_bf16_attn_out_rel_l2"] = float(i8_vs_bf16_l2[h].item())  # type: ignore[index]
            rec["int8_vs_bf16_attn_kl"] = float(i8_vs_bf16_kl[h].item())  # type: ignore[index]
            rec["int8_vs_bf16_attn_tv"] = float(i8_vs_bf16_tv[h].item())  # type: ignore[index]
            if kl_i8 is not None and tv_i8 is not None:
                rec["attn_kl_vs_int8_kv"] = float(kl_i8[h].item())
                rec["attn_tv_vs_int8_kv"] = float(tv_i8[h].item())
        per_head.append(rec)

    tree_bf16 = [
        compute_envelope_slack_for_level_v80(
            logits_bf16, env, needle_token_mask=probe.needle_token_mask, violation_tol=violation_tol
        )
        for env in probe.tree_nodes
    ]
    tree_i8 = (
        [
            compute_envelope_slack_for_level_v80(
                logits_i8, env, needle_token_mask=probe.needle_token_mask, violation_tol=violation_tol
            )
            for env in probe.tree_nodes
        ]
        if logits_i8 is not None
        else []
    )

    tot_n_mass = float(n_tot_bf16.sum().item())
    weighted_rec = float(n_open_bf16.sum().item()) / tot_n_mass if tot_n_mass > 1.0e-12 else 1.0
    layer_out: dict[str, Any] = {
        "layer_idx": int(probe.layer_idx),
        "num_q_heads": h_q,
        "seq_len": t_len,
        "has_int8_kv_control": has_int8,
        "mean_open_token_fraction": float(open_frac.mean().item()),
        "total_needle_mass_bf16": tot_n_mass,
        "mean_needle_mass_recall_bf16": float(n_rec_bf16.mean().item()),
        "weighted_needle_mass_recall_bf16": max(0.0, min(1.0, weighted_rec)),
        "mean_attn_out_rel_l2_vs_bf16": float(rel_l2_bf16.mean().item()),
        "max_attn_out_rel_l2_vs_bf16": float(rel_l2_bf16.amax().item()),
        "per_head": per_head,
        "tree_levels_vs_bf16": tree_bf16,
    }
    if kl_bf16 is not None:
        layer_out["mean_attn_kl_vs_bf16"] = float(kl_bf16.mean().item())
    if has_int8 and rel_l2_i8 is not None and i8_vs_bf16_l2 is not None and i8_vs_bf16_kl is not None:
        layer_out["mean_attn_out_rel_l2_vs_int8_kv"] = float(rel_l2_i8.mean().item())
        layer_out["mean_int8_vs_bf16_attn_out_rel_l2"] = float(i8_vs_bf16_l2.mean().item())
        layer_out["mean_int8_vs_bf16_attn_kl"] = float(i8_vs_bf16_kl.mean().item())
        layer_out["tree_levels_vs_int8_kv"] = tree_i8
        if kl_i8 is not None:
            layer_out["mean_attn_kl_vs_int8_kv"] = float(kl_i8.mean().item())
    return layer_out


def aggregate_retrieval_diagnostics_v80(
    layer_reports: Sequence[Mapping[str, Any]],
    *,
    top_k_retrieval_heads: int = 16,
    retrieval_head_mass_threshold: float = 0.05,
    next_token_kl_vs_bf16: Mapping[str, float] | None = None,
    next_token_kl_vs_int8_kv: Mapping[str, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-`(layer, head, tree_level)` white-box telemetry across all probed layers."""
    all_heads: list[dict[str, Any]] = [dict(h) for rep in layer_reports for h in rep.get("per_head", ())]
    n_h = max(1, len(all_heads))
    tot_mass = sum(float(h["needle_mass_total_bf16"]) for h in all_heads)
    tot_open = sum(float(h["needle_mass_opened_bf16"]) for h in all_heads)
    weighted_rec = (tot_open / tot_mass) if tot_mass > 1.0e-12 else 1.0

    by_level_raw: dict[int, list[Mapping[str, Any]]] = {}
    for rep in layer_reports:
        for lv in rep.get("tree_levels_vs_bf16", ()):
            by_level_raw.setdefault(int(lv["tree_level"]), []).append(lv)
    by_tree_level: dict[str, dict[str, Any]] = {}
    total_violations = 0
    for lvl in sorted(by_level_raw):
        recs = by_level_raw[lvl]
        v_cnt = sum(int(r["soundness_violation_count"]) for r in recs)
        total_violations += v_cnt
        n_slacks = [float(r["needle_node_mean_slack"]) for r in recs if r["needle_node_mean_slack"] is not None]
        n_opens = [float(r["needle_node_open_rate"]) for r in recs if r["needle_node_open_rate"] is not None]
        by_tree_level[str(lvl)] = {
            "tree_level": lvl,
            "num_layer_entries": len(recs),
            "soundness_violation_count": v_cnt,
            "min_slack": min(float(r["min_slack"]) for r in recs),
            "mean_slack": sum(float(r["mean_slack"]) for r in recs) / float(len(recs)),
            "max_slack": max(float(r["max_slack"]) for r in recs),
            "needle_node_mean_slack": (sum(n_slacks) / float(len(n_slacks))) if n_slacks else None,
            "needle_node_open_rate": (sum(n_opens) / float(len(n_opens))) if n_opens else None,
        }

    k_top = max(1, int(top_k_retrieval_heads))
    top_heads = sorted(all_heads, key=lambda h: float(h["needle_mass_total_bf16"]), reverse=True)[:k_top]
    ret_heads = [h for h in all_heads if float(h["needle_mass_total_bf16"]) >= float(retrieval_head_mass_threshold)]
    worst_ret = sorted(ret_heads, key=lambda h: float(h["needle_mass_recall_bf16"]))[:k_top]

    has_i8 = any("attn_out_rel_l2_vs_int8_kv" in h for h in all_heads)
    has_kl = any("attn_kl_vs_bf16" in h for h in all_heads)
    summary: dict[str, Any] = {
        "schema_version": RETRIEVAL_DIAGNOSTICS_SCHEMA_V80,
        "num_layers": len(layer_reports),
        "num_heads_total": len(all_heads),
        "mean_open_token_fraction": sum(float(h["open_token_fraction"]) for h in all_heads) / float(n_h),
        "weighted_needle_mass_recall_vs_bf16": max(0.0, min(1.0, weighted_rec)),
        "mean_needle_mass_recall_vs_bf16": sum(float(h["needle_mass_recall_bf16"]) for h in all_heads) / float(n_h),
        "mean_attn_out_rel_l2_vs_bf16": sum(float(h["attn_out_rel_l2_vs_bf16"]) for h in all_heads) / float(n_h),
        "max_attn_out_rel_l2_vs_bf16": max((float(h["attn_out_rel_l2_vs_bf16"]) for h in all_heads), default=0.0),
        "total_envelope_soundness_violations": total_violations,
        "by_tree_level_vs_bf16": by_tree_level,
        "top_retrieval_heads": top_heads,
        "worst_recall_retrieval_heads": worst_ret,
        "layers": [dict(r) for r in layer_reports],
    }
    if has_kl:
        kl_vals = [float(h["attn_kl_vs_bf16"]) for h in all_heads if "attn_kl_vs_bf16" in h]
        summary["mean_attn_kl_vs_bf16"] = sum(kl_vals) / float(len(kl_vals))
    if has_i8:
        i8_h = [h for h in all_heads if "attn_out_rel_l2_vs_int8_kv" in h]
        n_i8 = float(len(i8_h))
        summary["error_decomposition"] = {
            "mean_bf16_to_int8_kv_rel_l2": sum(float(h["int8_vs_bf16_attn_out_rel_l2"]) for h in i8_h) / n_i8,
            "mean_int8_kv_to_chord_rel_l2": sum(float(h["attn_out_rel_l2_vs_int8_kv"]) for h in i8_h) / n_i8,
            "mean_bf16_to_chord_rel_l2": sum(float(h["attn_out_rel_l2_vs_bf16"]) for h in i8_h) / n_i8,
            "mean_bf16_to_int8_kv_attn_kl": sum(float(h["int8_vs_bf16_attn_kl"]) for h in i8_h) / n_i8,
        }
    if next_token_kl_vs_bf16 is not None:
        summary["next_token_kl_vs_bf16"] = {str(k): float(v) for k, v in next_token_kl_vs_bf16.items()}
    if next_token_kl_vs_int8_kv is not None:
        summary["next_token_kl_vs_int8_kv"] = {str(k): float(v) for k, v in next_token_kl_vs_int8_kv.items()}
    if metadata is not None:
        summary["metadata"] = dict(metadata)
    return summary
