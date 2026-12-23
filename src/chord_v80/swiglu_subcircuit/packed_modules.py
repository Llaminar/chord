# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Physically packed BF16 SwiGLU modules & exact Qwen2.5-7B whole-model/Layer-27 byte ledgers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "QWEN25_7B_BF16_CHECKPOINT_BYTES",
    "QWEN25_7B_D_FF",
    "QWEN25_7B_D_MODEL",
    "QWEN25_7B_LAYER27_DENSE_BYTES",
    "QWEN25_7B_LAYER27_MATCHED_BYTES",
    "QWEN25_7B_N_LAYERS",
    "QWEN25_7B_SWIGLU_BYTES",
    "QWEN25_7B_WHOLE_MODEL_BUDGETS",
    "PackedLowRankAllSwiGLUV80",
    "PackedLowRankDownSwiGLUV80",
    "PackedWidthSwiGLUV80",
    "build_packed_width_swiglu_v80",
    "compute_exact_whole_model_width_plan_v80",
    "compute_matched_width_and_down_rank_v80",
    "solve_epsilon_robust_frontier_v80",
]

# Exact verified Qwen/Qwen2.5-7B-Instruct BF16 integer byte ledger (Astra design review §3.4 & §4.1)
QWEN25_7B_N_LAYERS: int = 28
QWEN25_7B_D_MODEL: int = 3584
QWEN25_7B_D_FF: int = 18944
QWEN25_7B_BF16_CHECKPOINT_BYTES: int = 15_231_233_024
QWEN25_7B_SWIGLU_BYTES: int = QWEN25_7B_N_LAYERS * 6 * QWEN25_7B_D_MODEL * QWEN25_7B_D_FF  # 11,406,409,728
QWEN25_7B_LAYER27_DENSE_BYTES: int = 6 * QWEN25_7B_D_MODEL * QWEN25_7B_D_FF  # 407,371,776
QWEN25_7B_LAYER27_MATCHED_BYTES: int = 6 * QWEN25_7B_D_MODEL * 17_792  # 382,599,168

QWEN25_7B_WHOLE_MODEL_BUDGETS: dict[str, dict[str, int]] = {
    "5pct": {
        "cut_pct": 5,
        "width_sum_28": 494_912,
        "rank_sum_per_family_28": 78_736,
        "exact_bf16_bytes": 14_467_410_944,
    },
    "15pct": {
        "cut_pct": 15,
        "width_sum_28": 423_808,
        "rank_sum_per_family_28": 67_424,
        "exact_bf16_bytes": 12_938_390_528,
    },
    "30pct": {
        "cut_pct": 30,
        "width_sum_28": 317_504,
        "rank_sum_per_family_28": 50_512,
        "exact_bf16_bytes": 10_652_429_312,
    },
    "45pct": {
        "cut_pct": 45,
        "width_sum_28": 211_200,
        "rank_sum_per_family_28": 33_600,
        "exact_bf16_bytes": 8_366_468_096,
    },
}


def compute_exact_whole_model_width_plan_v80(
    n_layers: int,
    d_model: int,
    d_ff: int,
    total_checkpoint_bytes: int,
    cut_fraction: float,
    *,
    align: int = 16,
    bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Compute exact aligned per-layer SwiGLU widths meeting a whole-model checkpoint byte cut.

    Uses the exact integer lattice step matching BOTH width-pruned and all-3-matrix low-rank
    byte budgets when feasible (reproducing Qwen2.5-7B 5%/15%/30%/45% byte budgets to the byte!).
    """
    n_l, d_m, d_f, bpe = int(n_layers), int(d_model), int(d_ff), int(bytes_per_elem)
    tot_b = int(total_checkpoint_bytes)
    cf = float(cut_fraction)
    if n_l < 1 or d_m < 1 or d_f < 1 or bpe < 1:
        raise ValueError(f"Invalid model dims: L={n_l}, d={d_m}, d_ff={d_f}, bpe={bpe}")
    if not (0.0 <= cf < 1.0):
        raise ValueError(f"cut_fraction must be in [0, 1), got {cf}")
    dense_swiglu_b = n_l * 3 * d_m * d_f * bpe
    other_b = tot_b - dense_swiglu_b
    if other_b < 0:
        raise ValueError(f"total_checkpoint_bytes={tot_b} < dense_swiglu_bytes={dense_swiglu_b}")

    a_eff = int(align) if d_f >= int(align) and int(align) >= 1 else 1
    target_total_b = int(math.floor((1.0 - cf) * float(tot_b) + 1.0e-9))
    target_swiglu_b = target_total_b - other_b
    per_chan_b = 3 * d_m * bpe
    if target_swiglu_b < n_l * a_eff * per_chan_b:
        raise ValueError(f"Requested cut_fraction={cf} exceeds SwiGLU capacity (target_swiglu_b={target_swiglu_b})")
    raw_w_sum = min(n_l * d_f, target_swiglu_b // per_chan_b)

    g_dm = math.gcd(d_m, d_m + d_f)
    step_w = a_eff * ((d_m + d_f) // g_dm)
    step_r = a_eff * (d_m // g_dm)
    if step_w <= raw_w_sum and (n_l * d_f) >= step_w and a_eff >= 16:
        units = raw_w_sum // step_w
        width_sum = units * step_w
        rank_sum_per_family = units * step_r
    else:
        width_sum = max(n_l * a_eff, (raw_w_sum // a_eff) * a_eff)
        rank_sum_per_family = (width_sum * d_m) // (d_m + d_f)

    total_blocks = width_sum // a_eff
    q_blk, r_blk = divmod(total_blocks, n_l)
    widths_by_layer = {li: (q_blk + (1 if li < r_blk else 0)) * a_eff for li in range(n_l)}
    exact_swiglu_b = width_sum * per_chan_b
    exact_total_b = other_b + exact_swiglu_b
    return {
        "widths_by_layer": widths_by_layer,
        "width_sum": width_sum,
        "rank_sum_per_family": rank_sum_per_family,
        "exact_swiglu_bytes": exact_swiglu_b,
        "exact_total_bytes": exact_total_b,
        "achieved_cut_fraction": float(tot_b - exact_total_b) / float(max(1, tot_b)),
    }


def compute_matched_width_and_down_rank_v80(
    d_model: int,
    d_ff: int,
    keep_width: int,
    *,
    bytes_per_elem: int = 2,
    require_feasible: bool = False,
) -> dict[str, Any]:
    """Compute exact BF16 storage for width ``keep_width`` vs matched-byte down-proj rank ``r``."""
    d_m, d_f, k_w, bpe = int(d_model), int(d_ff), int(keep_width), int(bytes_per_elem)
    if d_m < 1 or d_f < 1 or k_w < 1 or k_w > d_f or bpe < 1:
        raise ValueError(f"Invalid dimensions: d={d_m}, d_ff={d_f}, keep_width={k_w}, bpe={bpe}")
    dense_bytes = 3 * d_m * d_f * bpe
    width_bytes = 3 * d_m * k_w * bpe
    rem_elems = 3 * d_m * k_w - 2 * d_m * d_f
    rank_feasible = rem_elems >= (d_m + d_f)
    if not rank_feasible and require_feasible:
        raise ValueError(
            f"Infeasible matched down-proj rank: keep_width={k_w} leaves {rem_elems} elems < d+d_ff={d_m + d_f}"
        )
    r_down = min(d_m, d_f, rem_elems // (d_m + d_f)) if rank_feasible else 0
    rank_bytes = (2 * d_m * d_f + (d_m + d_f) * r_down) * bpe
    return {
        "dense_bytes": dense_bytes,
        "keep_width": k_w,
        "width_bytes": width_bytes,
        "rank_down": r_down,
        "rank_bytes": rank_bytes,
        "byte_delta": abs(width_bytes - rank_bytes),
        "rank_feasible": rank_feasible,
        "exact_byte_match": width_bytes == rank_bytes,
    }


class PackedWidthSwiGLUV80(nn.Module):
    """Genuinely packed smaller-width SwiGLU MLP (physically smaller parameter tensors, zero masking)."""

    def __init__(self, gate_weight: Tensor, up_weight: Tensor, down_weight: Tensor, kept_indices: Tensor) -> None:
        super().__init__()
        d_kept, d_model = int(gate_weight.shape[0]), int(gate_weight.shape[1])
        if tuple(up_weight.shape) != (d_kept, d_model) or tuple(down_weight.shape) != (d_model, d_kept):
            raise ValueError("PackedWidthSwiGLUV80 weight shape mismatch")
        self.d_model = d_model
        self.d_kept = d_kept
        self.gate_proj = nn.Linear(d_model, d_kept, bias=False, device=gate_weight.device, dtype=gate_weight.dtype)
        self.up_proj = nn.Linear(d_model, d_kept, bias=False, device=up_weight.device, dtype=up_weight.dtype)
        self.down_proj = nn.Linear(d_kept, d_model, bias=False, device=down_weight.device, dtype=down_weight.dtype)
        with torch.no_grad():
            self.gate_proj.weight.copy_(gate_weight)
            self.up_proj.weight.copy_(up_weight)
            self.down_proj.weight.copy_(down_weight)
        self.register_buffer("kept_indices", kept_indices.detach().to(torch.int64).clone())

    def matrix_payload_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.parameters())

    def serialized_payload_bytes(self) -> int:
        buf_b = int(self.kept_indices.numel()) * int(self.kept_indices.element_size())
        return self.matrix_payload_bytes() + buf_b

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PackedLowRankDownSwiGLUV80(nn.Module):
    """Genuinely packed full-gate/up + low-rank factored down-projection (executes factors directly!)."""

    def __init__(self, gate_weight: Tensor, up_weight: Tensor, down_u: Tensor, down_v: Tensor) -> None:
        super().__init__()
        d_ff, d_model = int(gate_weight.shape[0]), int(gate_weight.shape[1])
        rank = int(down_u.shape[1])
        if tuple(down_u.shape) != (d_model, rank) or tuple(down_v.shape) != (rank, d_ff):
            raise ValueError("PackedLowRankDownSwiGLUV80 factor shape mismatch")
        self.d_model = d_model
        self.d_ff = d_ff
        self.rank = rank
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, device=gate_weight.device, dtype=gate_weight.dtype)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, device=up_weight.device, dtype=up_weight.dtype)
        self.down_v = nn.Linear(d_ff, rank, bias=False, device=down_v.device, dtype=down_v.dtype)
        self.down_u = nn.Linear(rank, d_model, bias=False, device=down_u.device, dtype=down_u.dtype)
        with torch.no_grad():
            self.gate_proj.weight.copy_(gate_weight)
            self.up_proj.weight.copy_(up_weight)
            self.down_v.weight.copy_(down_v)
            self.down_u.weight.copy_(down_u)

    def serialized_payload_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        return self.down_u(self.down_v(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class PackedLowRankAllSwiGLUV80(nn.Module):
    """Genuinely packed all-3-matrix low-rank factored SwiGLU (executes all 6 factor matrices directly!)."""

    def __init__(
        self,
        gate_u: Tensor,
        gate_v: Tensor,
        up_u: Tensor,
        up_v: Tensor,
        down_u: Tensor,
        down_v: Tensor,
    ) -> None:
        super().__init__()
        d_ff, r_g = int(gate_u.shape[0]), int(gate_u.shape[1])
        d_model = int(gate_v.shape[1])
        r_u, r_d = int(up_u.shape[1]), int(down_u.shape[1])
        if (
            tuple(gate_v.shape) != (r_g, d_model)
            or tuple(up_u.shape) != (d_ff, r_u)
            or tuple(up_v.shape) != (r_u, d_model)
            or tuple(down_u.shape) != (d_model, r_d)
            or tuple(down_v.shape) != (r_d, d_ff)
        ):
            raise ValueError("PackedLowRankAllSwiGLUV80 factor shape mismatch")
        self.d_model, self.d_ff = d_model, d_ff
        self.gate_v = nn.Linear(d_model, r_g, bias=False, device=gate_v.device, dtype=gate_v.dtype)
        self.gate_u = nn.Linear(r_g, d_ff, bias=False, device=gate_u.device, dtype=gate_u.dtype)
        self.up_v = nn.Linear(d_model, r_u, bias=False, device=up_v.device, dtype=up_v.dtype)
        self.up_u = nn.Linear(r_u, d_ff, bias=False, device=up_u.device, dtype=up_u.dtype)
        self.down_v = nn.Linear(d_ff, r_d, bias=False, device=down_v.device, dtype=down_v.dtype)
        self.down_u = nn.Linear(r_d, d_model, bias=False, device=down_u.device, dtype=down_u.dtype)
        with torch.no_grad():
            self.gate_v.weight.copy_(gate_v)
            self.gate_u.weight.copy_(gate_u)
            self.up_v.weight.copy_(up_v)
            self.up_u.weight.copy_(up_u)
            self.down_v.weight.copy_(down_v)
            self.down_u.weight.copy_(down_u)

    def serialized_payload_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        return self.down_u(self.down_v(F.silu(self.gate_u(self.gate_v(x))) * self.up_u(self.up_v(x))))


@torch.no_grad()
def build_packed_width_swiglu_v80(
    gate_proj: nn.Linear,
    up_proj: nn.Linear,
    down_proj: nn.Linear,
    kept_indices: Tensor,
    *,
    delta_down: Tensor | None = None,
) -> PackedWidthSwiGLUV80:
    """Physically pack retained SwiGLU channels into a compact ``PackedWidthSwiGLUV80`` module."""
    idx = kept_indices.to(device=gate_proj.weight.device, dtype=torch.int64)
    wg = gate_proj.weight.detach().index_select(0, idx).contiguous()
    wu = up_proj.weight.detach().index_select(0, idx).contiguous()
    wd = down_proj.weight.detach().index_select(1, idx).contiguous()
    if delta_down is not None:
        wd_f64 = wd.to(torch.float64)
        wd_f64.add_(delta_down.to(device=wd.device, dtype=torch.float64))
        wd = wd_f64.to(wd.dtype).contiguous()
        del wd_f64
    return PackedWidthSwiGLUV80(wg, wu, wd, idx)


def solve_epsilon_robust_frontier_v80(
    candidates: Sequence[Mapping[str, Any]],
    *,
    byte_budget: int,
    eps_protected: Mapping[str, float],
    min_task_lcb: Mapping[str, float] | None = None,
    max_vram_bytes: int | None = None,
    priority_order: Sequence[str] = ("reasoning", "code", "scaffold"),
    world_tier_key: str = "world",
    tie_tol: float = 0.0,
) -> dict[str, Any]:
    """Solve Astra's ``epsilon``-constrained robust discrete frontier (§2.6, never rewarding Tier-4 damage!).

    Fails closed on NaN/Inf/missing distortions, missing ``peak_vram_bytes`` when ``max_vram_bytes``
    is enforced, and ``is_negative_control=True`` candidates. Uses exact unrounded float ordering
    unless an explicit positive ``tie_tol`` is specified.
    """
    for k, eps_v in eps_protected.items():
        if not math.isfinite(float(eps_v)) or float(eps_v) <= 0.0:
            raise ValueError(f"eps_protected[{k!r}] must be finite and > 0, got {eps_v}")
    prot_keys = [k for k in priority_order if k in eps_protected]
    if not prot_keys:
        raise ValueError("eps_protected must cover at least one key in priority_order")
    tol = float(tie_tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tie_tol must be finite and >= 0, got {tie_tol}")

    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for cand in candidates:
        name = str(cand["name"])
        reasons: list[str] = []
        if bool(cand.get("is_negative_control", False)):
            reasons.append("negative_control_excluded")
        c_bytes = int(cand["bytes"])
        u_map = cand.get("distortion_u", {})
        t_lcb = cand.get("task_lcb", {})
        if c_bytes > int(byte_budget):
            reasons.append("exceeds_byte_budget")
        if max_vram_bytes is not None:
            if "peak_vram_bytes" not in cand or cand["peak_vram_bytes"] is None:
                reasons.append("missing_peak_vram_bytes")
            elif int(cand["peak_vram_bytes"]) > int(max_vram_bytes):
                reasons.append("exceeds_vram_budget")
        ratios: dict[str, float] = {}
        for pk in prot_keys:
            if pk not in u_map or not math.isfinite(float(u_map[pk])) or float(u_map[pk]) < 0.0:
                reasons.append(f"invalid_distortion_{pk}")
                continue
            u_val = float(u_map[pk])
            ratios[pk] = u_val / float(eps_protected[pk])
            if u_val > float(eps_protected[pk]):
                reasons.append(f"exceeds_eps_{pk}")
        w_dist = float("nan")
        if world_tier_key not in u_map:
            reasons.append(f"missing_distortion_{world_tier_key}")
        else:
            w_val = float(u_map[world_tier_key])
            if not math.isfinite(w_val) or w_val < 0.0:
                reasons.append(f"invalid_distortion_{world_tier_key}")
            else:
                w_dist = w_val
        if min_task_lcb is not None:
            for tk, req in min_task_lcb.items():
                if tk not in t_lcb or not math.isfinite(float(t_lcb[tk])):
                    reasons.append(f"invalid_task_lcb_{tk}")
                elif float(t_lcb[tk]) < float(req):
                    reasons.append(f"below_task_lcb_{tk}")
        if reasons:
            rejected.append({"name": name, "reasons": reasons})
            continue
        feasible.append(
            {
                "name": name,
                "bytes": c_bytes,
                "max_eps_ratio": max(ratios.values()),
                "ratios": ratios,
                "world_distortion_u": w_dist,
                "candidate": dict(cand),
            }
        )

    if not feasible:
        return {
            "feasible": False,
            "reason": "no_candidate_meets_constraints",
            "selected": None,
            "nondominated_frontier": [],
            "rejected": rejected,
        }

    obj_keys = (*prot_keys, world_tier_key)
    vecs = [
        (float(c["bytes"]), *(float(c["candidate"]["distortion_u"].get(k, 0.0)) for k in obj_keys)) for c in feasible
    ]
    nondom = [
        ci
        for i, (ci, vi) in enumerate(zip(feasible, vecs, strict=True))
        if not any(
            i != j
            and all(b <= a for a, b in zip(vi, vj, strict=True))
            and any(b < a for a, b in zip(vi, vj, strict=True))
            for j, vj in enumerate(vecs)
        )
    ]

    def _q(val: float) -> float:
        return math.floor(val / tol + 0.5) * tol if tol > 0.0 else val

    def _rank_key(item: dict[str, Any]) -> tuple[float, ...]:
        return (
            _q(item["max_eps_ratio"]),
            *(_q(item["ratios"][pk]) for pk in prot_keys),
            _q(item["world_distortion_u"]),
            float(item["bytes"]),
        )

    nondom_sorted = sorted(nondom, key=_rank_key)
    winner = nondom_sorted[0]
    return {
        "feasible": True,
        "selected": winner["name"],
        "selected_max_eps_ratio": winner["max_eps_ratio"],
        "selected_bytes": winner["bytes"],
        "selected_world_distortion_u": winner["world_distortion_u"],
        "nondominated_frontier": [x["name"] for x in nondom_sorted],
        "rejected": rejected,
    }
