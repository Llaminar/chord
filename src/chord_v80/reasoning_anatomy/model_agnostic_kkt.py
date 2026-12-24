# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Model-agnostic Lean #70/#72 layer introspection, margin weighting, Grassmann sensitivity & KKT solver.

Zero hardcoded layer indices, zero model-name assumptions, zero ``torch.linalg.*`` calls:
  - Extracts ``0..L-1`` SwiGLU FFN layers from ANY HuggingFace causal LM or Chord hybrid model.
  - Computes exact tiled top1-top2 logit margins ``gamma_t`` (ZERO ``[M, V]`` allocation) and Lean ``#70``
    ``w_t ~ 1 / max(gamma_t, gamma_floor)^2`` weights (4-dtype FakeCUDA-pure).
  - Computes per-layer FP64 Grassmann subspace orthogonality ``1 - overlap(P_prose, P_reason)`` and
    prose-calibrated neuron-pruning loss on ``1/margin^2``-weighted reasoning activations.
  - Solves the exact Lean ``#72`` box-constrained KKT budget allocation ``b_l* ~ (s_l / c_l)^(1/(p+1))``
    with certified Cauchy-Schwarz gain ``>= 1.0`` over uniform allocation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.reasoning_anatomy.subspace_geometry import (
    accumulate_masked_gram_gpu_v80,
    compute_gram_rank_metrics_f64,
    compute_grassmann_angles_f64,
)
from chord_v80.reasoning_anatomy.types import (
    extract_hybrid_layers_v80,
    iter_vocab_logit_chunks_v80,
    resolve_vocab_components_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import extract_swiglu_layers_v80

__all__ = [
    "CausalFFNLayerRefV80",
    "accumulate_layer_sensitivity_stats_gpu_v80",
    "compute_chunked_top2_margins_v80",
    "compute_layer_pruning_sensitivity_gpu_v80",
    "compute_margin_weights_m70_v80",
    "extract_causal_ffn_layers_v80",
    "solve_kkt_layer_ffn_budget_m72_v80",
]


@dataclass(frozen=True)
class CausalFFNLayerRefV80:
    """Model-agnostic handle to one decoder layer's SwiGLU FFN block (``0..L-1``)."""

    layer_idx: int
    layer_module: nn.Module
    mlp_module: nn.Module
    post_attn_norm: nn.Module | None
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear
    d_model: int
    d_ff: int
    kind: str = "attn"


def _is_hybrid_model_v80(model: nn.Module) -> bool:
    return hasattr(model, "macro_blocks") or hasattr(model, "hybrid_layers")


def _extract_swiglu_projections(mlp: nn.Module, layer_idx: int) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    gp = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    dp = getattr(mlp, "down_proj", None)
    if not (isinstance(gp, nn.Linear) and isinstance(up, nn.Linear) and isinstance(dp, nn.Linear)):
        raise ValueError(
            f"Layer {layer_idx} MLP ({type(mlp).__name__}) must expose Linear gate_proj, up_proj, down_proj"
        )
    return gp, up, dp


def extract_causal_ffn_layers_v80(model: nn.Module) -> tuple[CausalFFNLayerRefV80, ...]:
    """Dynamically extract all ``0..L-1`` SwiGLU FFN layers from ANY HF causal LM or Chord hybrid model."""
    if _is_hybrid_model_v80(model):
        h_layers = extract_hybrid_layers_v80(model)
        refs: list[CausalFFNLayerRefV80] = []
        for lay in h_layers:
            gp, up, dp = _extract_swiglu_projections(lay.mlp, lay.layer_idx)
            refs.append(
                CausalFFNLayerRefV80(
                    layer_idx=int(lay.layer_idx),
                    layer_module=lay.module,
                    mlp_module=lay.mlp,
                    post_attn_norm=lay.post_attn_norm,
                    gate_proj=gp,
                    up_proj=up,
                    down_proj=dp,
                    d_model=int(gp.in_features),
                    d_ff=int(gp.out_features),
                    kind=str(lay.kind),
                )
            )
        return tuple(refs)

    _, s_refs = extract_swiglu_layers_v80(model)
    return tuple(
        CausalFFNLayerRefV80(
            layer_idx=int(r.layer_idx),
            layer_module=r.layer_module,
            mlp_module=r.mlp_module,
            post_attn_norm=r.post_attn_norm,
            gate_proj=r.gate_proj,
            up_proj=r.up_proj,
            down_proj=r.down_proj,
            d_model=int(r.d_model),
            d_ff=int(r.d_ff),
            kind="attn",
        )
        for r in s_refs
    )


def _resolve_lm_head_and_vocab_v80(model: nn.Module) -> tuple[Any, int, nn.Module]:
    """Resolve ``(lm_head, vocab_size, final_norm)`` across hybrid & generic HF causal LMs."""
    if _is_hybrid_model_v80(model):
        _, fn, head, v_sz, _ = resolve_vocab_components_v80(model)
        return head, v_sz, fn
    backbone, _ = extract_swiglu_layers_v80(model)
    head = backbone.lm_head
    v_sz = int(head.weight.shape[0]) if hasattr(head, "weight") else int(backbone.embed_tokens.weight.shape[0])
    return head, v_sz, backbone.final_norm


@torch.no_grad()
def compute_chunked_top2_margins_v80(
    lm_head: Any,
    h_flat: Tensor,
    *,
    vocab_size: int,
    vocab_chunk_size: int = 16384,
    compute_dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Compute exact top1 - top2 logit margins ``[M]`` via tiled vocab chunks (ZERO ``[M, V]`` alloc, FakeCUDA-pure)."""
    m_tok = int(h_flat.shape[0])
    dev = h_flat.device
    if int(vocab_size) < 2:
        return torch.zeros((m_tok,), device=dev, dtype=compute_dtype)
    top2 = torch.full((m_tok, 2), -torch.inf, device=dev, dtype=compute_dtype)
    for _, z_c in iter_vocab_logit_chunks_v80(
        lm_head, h_flat, vocab_size=vocab_size, vocab_chunk_size=vocab_chunk_size, compute_dtype=compute_dtype
    ):
        k_c = min(2, int(z_c.shape[-1]))
        z_safe = torch.where(torch.isfinite(z_c), z_c, torch.full_like(z_c, -torch.inf))
        cand = torch.topk(z_safe, k=k_c, dim=-1).values
        top2 = torch.topk(torch.cat((top2, cand), dim=-1), k=2, dim=-1).values
    raw_gap = top2[:, 0] - top2[:, 1]
    return torch.where(torch.isfinite(raw_gap), raw_gap.clamp_min(0.0), torch.zeros_like(raw_gap))


@torch.no_grad()
def compute_margin_weights_m70_v80(
    margins: Tensor,
    *,
    valid_mask: Tensor | None = None,
    gamma_floor: float = 0.25,
    max_weight_ratio: float = 64.0,
) -> Tensor:
    """Exact Lean ``#70`` ``w_t ~ 1 / max(gamma_t, gamma_floor)^2`` normalized to unit mean (FakeCUDA-pure)."""
    gf, mwr = float(gamma_floor), float(max_weight_ratio)
    if not math.isfinite(gf) or gf <= 0.0:
        raise ValueError(f"gamma_floor must be finite and > 0, got {gamma_floor}")
    if not math.isfinite(mwr) or mwr < 1.0:
        raise ValueError(f"max_weight_ratio must be finite and >= 1, got {max_weight_ratio}")
    g64 = margins.detach().to(dtype=torch.float64)
    g_safe = torch.where(torch.isfinite(g64), g64.clamp_min(gf), torch.full_like(g64, gf))
    w_raw = 1.0 / (g_safe * g_safe)
    m_bool = (
        torch.ones_like(g64, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=g64.device, dtype=torch.bool).reshape(g64.shape)
    )
    m_f = m_bool.to(dtype=torch.float64)
    w_min = torch.where(m_bool, w_raw, torch.full_like(w_raw, float("inf"))).amin()
    w_cap = torch.where(torch.isfinite(w_min), w_min * mwr, w_raw)
    w_clamped = torch.where(m_bool, torch.minimum(w_raw, w_cap), torch.zeros_like(w_raw))
    mean_w = (w_clamped.sum() / m_f.sum().clamp_min(1.0)).clamp_min(1.0e-30)
    return torch.where(m_bool, w_clamped / mean_w, torch.zeros_like(w_clamped))


@torch.no_grad()
def accumulate_layer_sensitivity_stats_gpu_v80(
    x_pre_mlp: Tensor,
    gate_proj: nn.Linear,
    up_proj: nn.Linear,
    weights: Tensor,
    gram_acc: Tensor,
    neuron_energy_acc: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU FP64 streaming accumulation of weighted input Gram ``[d, d]`` & SwiGLU energy ``[d_ff]``."""
    d_m = int(gram_acc.shape[0])
    x2 = x_pre_mlp.reshape(-1, d_m)
    w1 = weights.reshape(-1).to(device=x2.device, dtype=torch.float64)
    accumulate_masked_gram_gpu_v80(x2, w1, gram_acc)
    g_out = gate_proj(x2).to(dtype=torch.float64)
    u_out = up_proj(x2).to(dtype=torch.float64)
    act = F.silu(g_out) * u_out
    neuron_energy_acc.add_(((act * act) * w1.unsqueeze(-1)).sum(dim=0))
    return gram_acc, neuron_energy_acc


@torch.no_grad()
def compute_layer_pruning_sensitivity_gpu_v80(
    gram_prose: Tensor,
    gram_reason: Tensor,
    energy_prose: Tensor,
    energy_reason: Tensor,
    down_proj_weight: Tensor,
    *,
    keep_frac: float = 0.6667,
    grassmann_k: int = 64,
    alpha_orth: float = 0.5,
) -> dict[str, Tensor]:
    """Pure-GPU FP64 layer sensitivity ``s_l`` combining Grassmann orthogonality & prose-pruned reasoning loss."""
    kf, ao = float(keep_frac), float(alpha_orth)
    if not (0.0 < kf <= 1.0):
        raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
    if not (0.0 <= ao <= 1.0):
        raise ValueError(f"alpha_orth must be in [0, 1], got {alpha_orth}")

    d_m, d_ff = int(gram_prose.shape[0]), int(energy_prose.shape[0])
    k_eff = max(1, min(int(grassmann_k), d_m))
    mp = compute_gram_rank_metrics_f64(gram_prose)
    mr = compute_gram_rank_metrics_f64(gram_reason)
    ang = compute_grassmann_angles_f64(
        mp["evecs"], mr["evecs"], k_eff, rank_a=mp["positive_rank"], rank_b=mr["positive_rank"]
    )
    overlap = ang["mean_cos_sq_overlap"].clamp(0.0, 1.0)
    orth = (1.0 - overlap).clamp(0.0, 1.0)

    wd64 = down_proj_weight.detach().to(device=energy_prose.device, dtype=torch.float64)
    wd_col_sq = (wd64 * wd64).sum(dim=0)
    imp_prose = energy_prose.to(dtype=torch.float64).clamp_min(0.0) * wd_col_sq
    imp_reason = energy_reason.to(dtype=torch.float64).clamp_min(0.0) * wd_col_sq

    k_keep = max(1, min(d_ff, int(round(kf * float(d_ff)))))
    if k_keep >= d_ff:
        prune_err = torch.zeros((), device=imp_reason.device, dtype=torch.float64)
    else:
        keep_idx = torch.topk(imp_prose, k=k_keep, dim=-1).indices
        keep_m = torch.zeros((d_ff,), device=imp_reason.device, dtype=torch.float64)
        keep_m.scatter_(0, keep_idx, 1.0)
        tot_r = imp_reason.sum()
        prune_err = torch.where(
            tot_r > 0.0,
            ((1.0 - keep_m) * imp_reason).sum() / tot_r.clamp_min(1.0e-30),
            torch.zeros((), device=imp_reason.device, dtype=torch.float64),
        ).clamp(0.0, 1.0)

    comb_err = ao * orth + (1.0 - ao) * prune_err
    w_energy = imp_reason.sum() / float(max(1, d_ff))
    return {
        "grassmann_overlap": overlap,
        "subspace_orthogonality": orth,
        "pruning_error_ratio": prune_err,
        "weighted_ffn_energy": w_energy,
        "combined_orth_pruning_risk": comb_err,
        "sensitivity_s": (w_energy * comb_err).clamp_min(0.0),
    }


def solve_kkt_layer_ffn_budget_m72_v80(
    sensitivities: Sequence[float],
    layer_costs: Sequence[float] | None = None,
    *,
    target_mean_keep_frac: float = 0.75,
    min_keep_frac: float = 0.50,
    max_keep_frac: float = 1.0,
    exponent_p: float = 1.0,
    ffn_dims: Sequence[int] | None = None,
    width_granularity: int = 1,
) -> dict[str, Any]:
    """Exact Lean ``#72`` KKT layer allocation ``b_l* ~ (s_l / c_l)^(1/(p+1))`` + Cauchy-Schwarz gain."""
    n_l = len(sensitivities)
    if n_l == 0:
        raise ValueError("sensitivities must be non-empty")
    costs = [1.0] * n_l if layer_costs is None else [float(c) for c in layer_costs]
    if len(costs) != n_l or any((not math.isfinite(c)) or c <= 0.0 for c in costs):
        raise ValueError("layer_costs must match sensitivities length with finite positive values")
    b_lo, b_hi, b_tgt, p = float(min_keep_frac), float(max_keep_frac), float(target_mean_keep_frac), float(exponent_p)
    if not (0.0 < b_lo <= b_hi <= 1.0):
        raise ValueError(f"Require 0 < min_keep_frac <= max_keep_frac <= 1, got ({b_lo}, {b_hi})")
    if not (b_lo <= b_tgt <= b_hi):
        raise ValueError(f"target_mean_keep_frac={b_tgt} must lie in [{b_lo}, {b_hi}]")
    if not math.isfinite(p) or p <= 0.0:
        raise ValueError(f"exponent_p must be finite > 0, got {exponent_p}")
    gran = int(width_granularity)
    if gran < 1:
        raise ValueError(f"width_granularity must be >= 1, got {width_granularity}")

    s_clean = [max(0.0, float(x)) if math.isfinite(float(x)) else 0.0 for x in sensitivities]
    s_eff = [1.0] * n_l if sum(s_clean) <= 1.0e-30 else [max(x, 1.0e-18 * max(s_clean)) for x in s_clean]
    tot_cost = sum(costs)
    budget = b_tgt * tot_cost
    inv_exp = 1.0 / (p + 1.0)

    def _alloc_at(lam: float) -> list[float]:
        return [
            min(b_hi, max(b_lo, ((p * s_i) / (lam * c_i)) ** inv_exp))
            for s_i, c_i in zip(s_eff, costs, strict=True)
        ]

    def _spent(alloc: list[float]) -> float:
        return sum(c_i * b_i for c_i, b_i in zip(costs, alloc, strict=True))

    if b_tgt <= b_lo + 1.0e-15:
        b_star = [b_lo] * n_l
    elif b_tgt >= b_hi - 1.0e-15:
        b_star = [b_hi] * n_l
    else:
        ratios = [(p * s_i) / c_i for s_i, c_i in zip(s_eff, costs, strict=True)]
        lam_lo = max(1.0e-30, min(ratios) / (b_hi ** (p + 1.0)) * 0.5)
        lam_hi = max(lam_lo * 2.0, max(ratios) / (b_lo ** (p + 1.0)) * 2.0)
        for _ in range(96):
            mid = 0.5 * (lam_lo + lam_hi)
            if _spent(_alloc_at(mid)) > budget:
                lam_lo = mid
            else:
                lam_hi = mid
        b_star = _alloc_at(lam_hi)

    obj_unif = sum(s_i / (b_tgt**p) for s_i in s_clean)
    obj_kkt = sum(s_i / (b_i**p) for s_i, b_i in zip(s_clean, b_star, strict=True))
    cs_gain = max(1.0, float(obj_unif / obj_kkt)) if obj_kkt > 1.0e-30 else 1.0

    kkt_dims: list[int] | None = None
    if ffn_dims is not None:
        if len(ffn_dims) != n_l:
            raise ValueError(f"ffn_dims length ({len(ffn_dims)}) != n_layers ({n_l})")
        kkt_dims = [
            max(gran, min(int(d_f), int(round((b_i * float(d_f)) / float(gran))) * gran))
            for d_f, b_i in zip(ffn_dims, b_star, strict=True)
        ]

    ranked = sorted(range(n_l), key=lambda i: (-s_clean[i], i))
    protect_thresh = b_tgt + 0.5 * (b_hi - b_tgt)
    protected = sorted(i for i in range(n_l) if b_star[i] >= protect_thresh - 1.0e-9 and s_clean[i] > 0.0)
    if not protected:
        protected = [ranked[0]]

    return {
        "n_layers": n_l,
        "keep_fracs": [round(float(x), 6) for x in b_star],
        "kkt_ffn_dims": kkt_dims,
        "mean_keep_frac": float(_spent(b_star) / tot_cost),
        "target_mean_keep_frac": b_tgt,
        "uniform_objective": float(obj_unif),
        "kkt_objective": float(obj_kkt),
        "cauchy_schwarz_gain": float(cs_gain),
        "ranked_layers_desc": ranked,
        "protected_layers": protected,
    }
