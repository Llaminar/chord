# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean Module #70 model-agnostic ``1 / margin^2``-weighted transpilation, KL+hinge loss & loop telemetry.

Implements the exact minimax weighting law from ``Chord/AutoregressiveTerminationStabilityV80.lean``
(``twoRole70``, ``roleWitness70``, ``HeadEffort70``):
  - Equalizing relative perturbation risk ``K_t / gamma_t^2 = r`` across tokens corresponds to
    inverse-margin-squared weighting ``w_t ~ 1 / max(gamma_t, gamma_floor)^2`` computed directly
    from Teacher top-1 vs top-2 logit margins ``gamma_t = z_T^(1) - z_T^(2)`` (100% model-agnostic,
    zero hardcoded token IDs, FakeCUDA-pure across all 4 dtypes).
  - Combines ``1 / margin^2``-weighted forward KL with a zero-extra-``[N, V]``-allocation student
    margin-preservation floor hinge ``max(0, rho * gamma_T - gamma_S)``.
  - Provides automatic ``eos_closure_rate``, ``cap_exhaustion_rate``, and Z-algorithm
    ``periodic_loop_rate`` termination-stability telemetry for free-generation competency runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.reasoning_anatomy.tail_loop_ops import _detect_terminal_periodic_block_v80

__all__ = (
    "DEFAULT_GAMMA_FLOOR_M70_V80",
    "DEFAULT_MARGIN_HINGE_ALPHA_M70_V80",
    "DEFAULT_MARGIN_SAFETY_RATIO_M70_V80",
    "DEFAULT_MAX_WEIGHT_RATIO_M70_V80",
    "MarginWeightConfigM70V80",
    "allocate_head_effort_m70_v80",
    "compute_chunked_teacher_margin_weights_v80",
    "compute_teacher_margin_weights_v80",
    "compute_teacher_margins_v80",
    "detect_periodic_loop_and_eos_metrics_v80",
    "margin_weighted_kl_and_hinge_loss_v80",
    "verify_two_role_minimax_m70_v80",
)

DEFAULT_GAMMA_FLOOR_M70_V80: float = 0.5
DEFAULT_MAX_WEIGHT_RATIO_M70_V80: float = 36.0
DEFAULT_MARGIN_HINGE_ALPHA_M70_V80: float = 0.25
DEFAULT_MARGIN_SAFETY_RATIO_M70_V80: float = 0.5


@dataclass(frozen=True)
class MarginWeightConfigM70V80:
    """Validated Lean #70 inverse-margin-squared weighting & hinge hyperparameters."""

    gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80
    max_weight_ratio: float = DEFAULT_MAX_WEIGHT_RATIO_M70_V80
    margin_hinge_alpha: float = DEFAULT_MARGIN_HINGE_ALPHA_M70_V80
    margin_safety_ratio: float = DEFAULT_MARGIN_SAFETY_RATIO_M70_V80

    def validate(self) -> None:
        if not (math.isfinite(self.gamma_floor) and self.gamma_floor > 0.0):
            raise ValueError(f"gamma_floor must be finite > 0, got {self.gamma_floor}")
        if not (math.isfinite(self.max_weight_ratio) and self.max_weight_ratio >= 1.0):
            raise ValueError(f"max_weight_ratio must be finite >= 1, got {self.max_weight_ratio}")
        if not (math.isfinite(self.margin_hinge_alpha) and self.margin_hinge_alpha >= 0.0):
            raise ValueError(f"margin_hinge_alpha must be finite >= 0, got {self.margin_hinge_alpha}")
        if not (math.isfinite(self.margin_safety_ratio) and 0.0 <= self.margin_safety_ratio <= 1.0):
            raise ValueError(f"margin_safety_ratio must be in [0, 1], got {self.margin_safety_ratio}")


def compute_teacher_margins_v80(teacher_logits: Tensor) -> tuple[Tensor, Tensor]:
    """Compute exact FP32 Teacher top-1 vs top-2 logit margin ``gamma_t >= 0`` and ``top1_idx``."""
    if teacher_logits.ndim < 2 or int(teacher_logits.shape[-1]) < 2:
        raise ValueError(f"teacher_logits must have ndim >= 2 and vocab >= 2, got {tuple(teacher_logits.shape)}")
    t32 = teacher_logits.detach().to(torch.float32)
    top2_val, top2_idx = torch.topk(t32, k=2, dim=-1, largest=True, sorted=True)
    gamma = (top2_val[..., 0] - top2_val[..., 1]).clamp_min(0.0)
    return gamma, top2_idx[..., 0]


def compute_teacher_margin_weights_v80(
    teacher_logits: Tensor,
    *,
    gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    max_weight_ratio: float = DEFAULT_MAX_WEIGHT_RATIO_M70_V80,
) -> Tensor:
    """Compute mean-normalized ``1 / max(gamma_t, gamma_floor)^2`` weights (capped ratio, FakeCUDA-pure)."""
    MarginWeightConfigM70V80(gamma_floor=gamma_floor, max_weight_ratio=max_weight_ratio).validate()
    gamma, _ = compute_teacher_margins_v80(teacher_logits)
    gamma_cap = float(gamma_floor) * math.sqrt(float(max_weight_ratio))
    gamma_eff = gamma.clamp(min=float(gamma_floor), max=gamma_cap)
    raw = 1.0 / gamma_eff.square()
    return raw / raw.mean().clamp_min(1.0e-12)


@torch.no_grad()
def compute_chunked_teacher_margin_weights_v80(
    teacher_hidden: Tensor,
    teacher_lm_head: Callable[[Tensor], Tensor],
    *,
    gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    max_weight_ratio: float = DEFAULT_MAX_WEIGHT_RATIO_M70_V80,
    token_chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Compute flat ``[N]`` margin weights & raw margins in bounded token chunks (zero ``[N, V]`` OOM)."""
    MarginWeightConfigM70V80(gamma_floor=gamma_floor, max_weight_ratio=max_weight_ratio).validate()
    if teacher_hidden.ndim < 2 or int(teacher_hidden.shape[-1]) == 0:
        raise ValueError(f"teacher_hidden must have ndim >= 2 and non-zero d_model, got {tuple(teacher_hidden.shape)}")
    if int(token_chunk_size) <= 0:
        raise ValueError(f"token_chunk_size must be positive, got {token_chunk_size}")
    h_flat = teacher_hidden.detach().reshape(-1, int(teacher_hidden.shape[-1]))
    n_tok = int(h_flat.shape[0])
    gamma_chunks: list[Tensor] = []
    for start in range(0, n_tok, int(token_chunk_size)):
        end = min(start + int(token_chunk_size), n_tok)
        g_c, _ = compute_teacher_margins_v80(teacher_lm_head(h_flat[start:end]))
        gamma_chunks.append(g_c)
    gamma_all = torch.cat(gamma_chunks, dim=0)
    gamma_cap = float(gamma_floor) * math.sqrt(float(max_weight_ratio))
    raw = 1.0 / gamma_all.clamp(min=float(gamma_floor), max=gamma_cap).square()
    weights = raw / raw.mean().clamp_min(1.0e-12)
    return weights, gamma_all


def margin_weighted_kl_and_hinge_loss_v80(
    teacher_logits: Tensor,
    student_logits: Tensor,
    *,
    gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    max_weight_ratio: float = DEFAULT_MAX_WEIGHT_RATIO_M70_V80,
    margin_hinge_alpha: float = DEFAULT_MARGIN_HINGE_ALPHA_M70_V80,
    margin_safety_ratio: float = DEFAULT_MARGIN_SAFETY_RATIO_M70_V80,
    token_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Fail-closed FP32 ``1 / margin^2``-weighted forward KL + tight-margin floor hinge (FakeCUDA-pure)."""
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: teacher_logits {tuple(teacher_logits.shape)} != "
            f"student_logits {tuple(student_logits.shape)}"
        )
    MarginWeightConfigM70V80(
        gamma_floor=gamma_floor,
        max_weight_ratio=max_weight_ratio,
        margin_hinge_alpha=margin_hinge_alpha,
        margin_safety_ratio=margin_safety_ratio,
    ).validate()

    t32 = teacher_logits.detach().to(torch.float32)
    s32 = student_logits.to(torch.float32)
    gamma_t, top1_t = compute_teacher_margins_v80(t32)
    if token_weights is None:
        gamma_cap = float(gamma_floor) * math.sqrt(float(max_weight_ratio))
        raw_w = 1.0 / gamma_t.clamp(min=float(gamma_floor), max=gamma_cap).square()
        weights = raw_w / raw_w.mean().clamp_min(1.0e-12)
    else:
        if token_weights.shape != gamma_t.shape:
            raise ValueError(
                f"token_weights shape {tuple(token_weights.shape)} != expected {tuple(gamma_t.shape)}"
            )
        weights = token_weights.detach().to(device=t32.device, dtype=torch.float32).clamp_min(0.0)

    t_logp = F.log_softmax(t32, dim=-1)
    s_logp = F.log_softmax(s32, dim=-1)
    kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
    unweighted_kl = kl_tok.mean()
    weighted_kl = (weights * kl_tok).mean()

    # Exact student margin on Teacher's argmax token a_t* with ZERO extra [N, V] allocations:
    # max_{v != a_t*} z_S(v) equals s_top2_val[1] if s_argmax == a_t* else s_top2_val[0].
    s_top2_val, s_top2_idx = torch.topk(s32, k=2, dim=-1, largest=True, sorted=True)
    s_target_logit = s32.gather(-1, top1_t.unsqueeze(-1)).squeeze(-1)
    s_max_other = torch.where(s_top2_idx[..., 0] == top1_t, s_top2_val[..., 1], s_top2_val[..., 0])
    gamma_s = s_target_logit - s_max_other
    hinge_tok = F.relu(float(margin_safety_ratio) * gamma_t - gamma_s)
    margin_hinge = (weights * hinge_tok).mean()

    total_loss = weighted_kl + float(margin_hinge_alpha) * margin_hinge
    agree_t = (top1_t == s_top2_idx[..., 0]).to(torch.float32).mean()
    return total_loss, {
        "weighted_kl": weighted_kl.detach(),
        "unweighted_kl": unweighted_kl.detach(),
        "margin_hinge": margin_hinge.detach(),
        "agree": agree_t.detach(),
        "mean_teacher_margin": gamma_t.mean().detach(),
        "mean_student_margin": gamma_s.mean().detach(),
    }


def allocate_head_effort_m70_v80(
    mu: Tensor,
    sensitivity: Tensor,
    margins: Tensor,
    *,
    total_budget: float,
    exponent_p: float = 1.0,
) -> dict[str, Tensor]:
    """Exact Lean #70 ``HeadEffort70`` / ``effort70`` minimax effort allocation ``a_i ~ w_i^(1/(p+1))``."""
    if mu.shape != sensitivity.shape or mu.shape != margins.shape or mu.ndim != 1 or int(mu.numel()) == 0:
        raise ValueError("mu, sensitivity, and margins must be matching non-empty 1D tensors")
    if not (math.isfinite(total_budget) and total_budget > 0.0):
        raise ValueError(f"total_budget must be finite > 0, got {total_budget}")
    if not (math.isfinite(exponent_p) and exponent_p > 0.0):
        raise ValueError(f"exponent_p must be finite > 0, got {exponent_p}")
    m64 = mu.to(torch.float64).clamp_min(1.0e-12)
    s64 = sensitivity.to(torch.float64).clamp_min(1.0e-12)
    g64 = margins.to(torch.float64).clamp_min(1.0e-12)
    w = m64 * s64 / g64.square()
    inv_exp = 1.0 / (float(exponent_p) + 1.0)
    raw = w.pow(inv_exp)
    alloc = float(total_budget) * (raw / raw.sum().clamp_min(1.0e-30))
    risk_opt = (w / alloc.pow(float(exponent_p))).sum()
    u_alloc = torch.full_like(alloc, float(total_budget) / float(alloc.numel()))
    risk_unif = (w / u_alloc.pow(float(exponent_p))).sum()
    return {
        "weights": w,
        "allocation": alloc,
        "risk_optimal": risk_opt,
        "risk_uniform": risk_unif,
        "risk_reduction_ratio": risk_unif / risk_opt.clamp_min(1.0e-30),
    }


def verify_two_role_minimax_m70_v80(
    alpha: float,
    g_crit: float,
    b_bulk: float,
    budget_k: float,
) -> dict[str, float | bool]:
    """Exact Lean #70 ``twoRole70`` / ``roleWitness70`` two-role iso-KL feasibility & minimax witness."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (0.0 < g_crit < b_bulk):
        raise ValueError(f"Expected 0 < g_crit < b_bulk, got {g_crit}, {b_bulk}")
    denom = alpha * (g_crit**2) + (1.0 - alpha) * (b_bulk**2)
    low_bound = (g_crit**2) / 8.0
    high_bound = denom / 8.0
    if not (low_bound < budget_k < high_bound):
        raise ValueError(f"budget_k={budget_k} must lie in ({low_bound}, {high_bound}) for twoRole70 separation")
    r_opt = budget_k / denom
    x_crit = r_opt * (g_crit**2)
    y_bulk = r_opt * (b_bulk**2)
    r_unif = budget_k / (g_crit**2)
    return {
        "r_opt": r_opt,
        "r_unif": r_unif,
        "risk_improvement_ratio": r_unif / r_opt,
        "x_crit": x_crit,
        "y_bulk": y_bulk,
        "crit_safe": bool(x_crit < (g_crit**2) / 8.0),
        "bulk_safe": bool(y_bulk < (b_bulk**2) / 8.0),
        "uniform_unsafe": bool(budget_k >= (g_crit**2) / 8.0),
    }


def detect_periodic_loop_and_eos_metrics_v80(
    token_ids_list: Sequence[Sequence[int]],
    *,
    eos_token_ids: Sequence[int] | set[int],
    max_new_tokens: int,
    min_copies: int = 3,
    min_span: int = 16,
) -> dict[str, Any]:
    """Compute exact ``eos_closure_rate``, ``cap_exhaustion_rate``, and Z-algorithm ``periodic_loop_rate``."""
    if int(max_new_tokens) <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    eos_set = {int(t) for t in eos_token_ids}
    n_seq = len(token_ids_list)
    if n_seq == 0:
        return {
            "num_sequences": 0,
            "eos_closed_count": 0,
            "eos_closure_rate": 0.0,
            "cap_exhausted_count": 0,
            "cap_exhaustion_rate": 0.0,
            "periodic_loop_count": 0,
            "periodic_loop_rate": 0.0,
            "mean_gen_len": 0.0,
            "max_gen_len": 0,
            "mean_loop_period": 0.0,
        }

    eos_closed = 0
    cap_exhausted = 0
    loop_count = 0
    total_len = 0
    max_len = 0
    loop_periods: list[int] = []
    cap_lim = int(max_new_tokens)

    for raw_seq in token_ids_list:
        seq = [int(t) for t in raw_seq]
        seq_len = len(seq)
        total_len += seq_len
        if seq_len > max_len:
            max_len = seq_len
        closed = bool(seq_len > 0 and seq[-1] in eos_set)
        if closed:
            eos_closed += 1
        elif seq_len >= cap_lim:
            cap_exhausted += 1
        span, period, _copies = _detect_terminal_periodic_block_v80(
            seq, min_copies=int(min_copies), min_span=int(min_span)
        )
        if span > 0:
            loop_count += 1
            loop_periods.append(int(period))

    denom = float(n_seq)
    return {
        "num_sequences": n_seq,
        "eos_closed_count": eos_closed,
        "eos_closure_rate": float(eos_closed) / denom,
        "cap_exhausted_count": cap_exhausted,
        "cap_exhaustion_rate": float(cap_exhausted) / denom,
        "periodic_loop_count": loop_count,
        "periodic_loop_rate": float(loop_count) / denom,
        "mean_gen_len": float(total_len) / denom,
        "max_gen_len": max_len,
        "mean_loop_period": (sum(loop_periods) / float(len(loop_periods))) if loop_periods else 0.0,
    }
