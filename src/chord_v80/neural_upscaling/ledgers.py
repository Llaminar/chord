# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact integer BF16 budget ledgers, 3-way matched inference schedules & L4/A100 admission gates.

Implements the exact canonical inference-export accounting from Section 2 and Section 8 of the
Astra 6.3 (`xhigh`) Neural Upscaling Design Audit (omitting unused ``int64`` ``kept_indices`` on
both competing arms so parameter bytes, metadata bytes, matrix FLOPs, and off-chip HBM stream
bytes match with zero hidden padding).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "A100_40GB_BW_GBPS",
    "A100_40GB_PEAK_BF16_TFLOPS",
    "A100_40GB_TOTAL_BYTES",
    "L4_24GB_BW_GBPS",
    "L4_24GB_PEAK_BF16_TFLOPS",
    "L4_24GB_TOTAL_BYTES",
    "L4_CONDITIONAL_ARENA_CAP_BYTES",
    "QWEN25_7B_BF16_BYTES",
    "QWEN25_7B_D_FF",
    "QWEN25_7B_D_MODEL",
    "QWEN25_7B_EMBED_BYTES",
    "QWEN25_7B_H_KV",
    "QWEN25_7B_H_Q",
    "QWEN25_7B_HEAD_DIM",
    "QWEN25_7B_KV_DIM",
    "QWEN25_7B_N_LAYERS",
    "QWEN25_7B_NORM_BIAS_BYTES",
    "QWEN25_7B_OTHER_BYTES",
    "QWEN25_7B_SWIGLU_BYTES",
    "QWEN25_7B_VOCAB",
    "AlignedWidthPlanV80",
    "InferenceScheduleLedgerV80",
    "build_c1_shared_dict_ledger_v80",
    "build_c2_temporal_lag_ledger_v80",
    "build_d10_repeated_mlp_ledger_v80",
    "build_instantiated_width_plan_v80",
    "build_width_schedule_ledger_v80",
    "compute_aligned_width_plan_v80",
]

# Exact verified Qwen/Qwen2.5-7B-Instruct BF16 integer ledger (Astra audit §2 & §8)
QWEN25_7B_N_LAYERS: int = 28
QWEN25_7B_D_MODEL: int = 3584
QWEN25_7B_D_FF: int = 18944
QWEN25_7B_H_Q: int = 28
QWEN25_7B_H_KV: int = 4
QWEN25_7B_HEAD_DIM: int = 128
QWEN25_7B_KV_DIM: int = QWEN25_7B_H_KV * QWEN25_7B_HEAD_DIM  # 512
QWEN25_7B_VOCAB: int = 152064
QWEN25_7B_EMBED_BYTES: int = 2 * QWEN25_7B_VOCAB * QWEN25_7B_D_MODEL  # 1,089,994,752
QWEN25_7B_NORM_BIAS_BYTES: int = 2 * (
    QWEN25_7B_N_LAYERS * (QWEN25_7B_D_MODEL + 2 * QWEN25_7B_KV_DIM) + (2 * QWEN25_7B_N_LAYERS + 1) * QWEN25_7B_D_MODEL
)  # 666,624
QWEN25_7B_ATTN_BYTES: int = 2 * QWEN25_7B_N_LAYERS * 2 * QWEN25_7B_D_MODEL * (QWEN25_7B_D_MODEL + QWEN25_7B_KV_DIM)
QWEN25_7B_SWIGLU_BYTES: int = 6 * QWEN25_7B_N_LAYERS * QWEN25_7B_D_MODEL * QWEN25_7B_D_FF  # 11,406,409,728
QWEN25_7B_OTHER_BYTES: int = 2 * QWEN25_7B_EMBED_BYTES + QWEN25_7B_ATTN_BYTES + QWEN25_7B_NORM_BIAS_BYTES
QWEN25_7B_BF16_BYTES: int = QWEN25_7B_OTHER_BYTES + QWEN25_7B_SWIGLU_BYTES  # 15,231,233,024

# Hardware constants (decimal GB/s & TFLOP/s per Astra §8)
L4_24GB_TOTAL_BYTES: int = 23_659_151_360
L4_CONDITIONAL_ARENA_CAP_BYTES: int = 21_951_556_608
L4_24GB_BW_GBPS: float = 300.0
L4_24GB_PEAK_BF16_TFLOPS: float = 121.0
A100_40GB_TOTAL_BYTES: int = 40_000_000_000
A100_40GB_BW_GBPS: float = 1555.0
A100_40GB_PEAK_BF16_TFLOPS: float = 312.0


def _req_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    """Enforce strict Python integer (rejecting ``bool`` and ``float``) within optional bounds."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be a strict int, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


@dataclass(frozen=True)
class AlignedWidthPlanV80:
    """Exact tile-aligned BF16 SwiGLU width plan with zero hidden padding."""

    arm_name: str
    budget_mode: str
    cut_pct: int
    eps_pct: int
    n_layers: int
    d_model: int
    d_ff_full: int
    align: int
    cap_bytes: int
    other_bytes: int
    width_sum: int
    base_width: int
    n_extra_layers: int
    layer_widths: tuple[int, ...]
    tensor_bytes: int
    base_tensor_bytes: int
    increment_bytes: int
    increment_width: int
    metadata_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_widths"] = list(self.layer_widths)
        return d


@dataclass(frozen=True)
class InferenceScheduleLedgerV80:
    """Exact 1-token decode resource ledger for strict 3-way matched comparisons (§8)."""

    arm_name: str
    context_len: int
    resident_bytes: int
    metadata_bytes: int
    active_weight_bytes: int
    h0_stream_bytes: int
    matrix_flops: int
    all_basic_flops: int
    special_ops: int
    state_bytes_per_seq: int = 0
    state_rw_bytes_per_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _distribute_aligned_widths(
    width_sum: int, n_layers: int, align: int, d_ff_full: int
) -> tuple[int, int, tuple[int, ...]]:
    """Split aligned positive ``width_sum`` across ``n_layers`` ensuring every layer has width > 0."""
    _req_int(n_layers, "n_layers", min_val=1)
    _req_int(align, "align", min_val=1)
    _req_int(d_ff_full, "d_ff_full", min_val=1)
    _req_int(width_sum, "width_sum", min_val=1)
    if width_sum % align != 0:
        raise ValueError(f"width_sum ({width_sum}) must be a positive multiple of align={align}")
    blocks_total = width_sum // align
    base_blocks, extra_layers = divmod(blocks_total, n_layers)
    base_w = base_blocks * align
    if base_w <= 0:
        raise ValueError(
            f"width_sum={width_sum} cannot give every layer a positive aligned width "
            f"(n_layers={n_layers}, align={align})"
        )
    if base_w + (align if extra_layers > 0 else 0) > d_ff_full:
        raise ValueError(f"width_sum={width_sum} exceeds n_layers*d_ff_full={n_layers * d_ff_full}")
    widths = tuple(base_w + (align if idx >= (n_layers - extra_layers) else 0) for idx in range(n_layers))
    return base_w, extra_layers, widths


def build_instantiated_width_plan_v80(
    layer_widths: Sequence[int],
    *,
    d_model: int,
    d_ff_full: int,
    other_bytes: int,
    base_layer_widths: Sequence[int] | None = None,
    elem_bytes: int = 2,
    align: int = 1,
    arm_name: str = "instantiated",
    budget_mode: str = "instantiated",
    cut_pct: int = 0,
    eps_pct: int = 0,
) -> AlignedWidthPlanV80:
    """Build exact width plan directly from instantiated per-layer MLP widths (0 ledger/model drift!)."""
    _req_int(d_model, "d_model", min_val=1)
    _req_int(d_ff_full, "d_ff_full", min_val=1)
    _req_int(other_bytes, "other_bytes", min_val=0)
    _req_int(elem_bytes, "elem_bytes", min_val=1)
    _req_int(align, "align", min_val=1)
    n_layers = len(layer_widths)
    if n_layers == 0:
        raise ValueError("layer_widths must be non-empty")
    widths = tuple(_req_int(w, f"layer_widths[{i}]", min_val=1, max_val=d_ff_full) for i, w in enumerate(layer_widths))
    if base_layer_widths is None:
        base_widths = widths
    else:
        if len(base_layer_widths) != n_layers:
            raise ValueError(f"base_layer_widths length {len(base_layer_widths)} != n_layers {n_layers}")
        base_widths = tuple(
            _req_int(w, f"base_layer_widths[{i}]", min_val=1, max_val=d_ff_full)
            for i, w in enumerate(base_layer_widths)
        )
    unit_neuron = 3 * d_model * elem_bytes
    w_sum = sum(widths)
    w_base = sum(base_widths)
    tensor_b = other_bytes + unit_neuron * w_sum
    base_b = other_bytes + unit_neuron * w_base
    min_w = min(widths)
    n_extra = sum(1 for w in widths if w > min_w)
    return AlignedWidthPlanV80(
        arm_name=arm_name,
        budget_mode=budget_mode,
        cut_pct=_req_int(cut_pct, "cut_pct", min_val=0),
        eps_pct=_req_int(eps_pct, "eps_pct", min_val=0),
        n_layers=n_layers,
        d_model=d_model,
        d_ff_full=d_ff_full,
        align=align,
        cap_bytes=tensor_b,
        other_bytes=other_bytes,
        width_sum=w_sum,
        base_width=min_w,
        n_extra_layers=n_extra,
        layer_widths=widths,
        tensor_bytes=tensor_b,
        base_tensor_bytes=base_b,
        increment_bytes=tensor_b - base_b,
        increment_width=w_sum - w_base,
        metadata_bytes=0,
    )


def compute_aligned_width_plan_v80(
    *,
    cut_pct: int = 20,
    eps_pct: int = 2,
    budget_mode: str = "total",
    n_layers: int = QWEN25_7B_N_LAYERS,
    d_model: int = QWEN25_7B_D_MODEL,
    d_ff_full: int = QWEN25_7B_D_FF,
    other_bytes: int = QWEN25_7B_OTHER_BYTES,
    align: int = 16,
    elem_bytes: int = 2,
    arm_name: str | None = None,
) -> AlignedWidthPlanV80:
    """Compute exact aligned BF16 width plan matching Astra §2 (``T0..T3``, ``S0..S3``, ``S+T1..S+T3``)."""
    _req_int(cut_pct, "cut_pct", min_val=0, max_val=99)
    _req_int(eps_pct, "eps_pct", min_val=0, max_val=cut_pct)
    if budget_mode not in ("total", "mlp", "mlp_total_inc"):
        raise ValueError(f"Unsupported budget_mode={budget_mode!r}; expected 'total'|'mlp'|'mlp_total_inc'")
    _req_int(n_layers, "n_layers", min_val=1)
    _req_int(d_model, "d_model", min_val=1)
    _req_int(d_ff_full, "d_ff_full", min_val=1)
    _req_int(other_bytes, "other_bytes", min_val=0)
    _req_int(align, "align", min_val=1)
    _req_int(elem_bytes, "elem_bytes", min_val=1)

    unit_neuron = 3 * d_model * elem_bytes
    unit_block = align * unit_neuron
    mlp_full = n_layers * d_ff_full * unit_neuron
    total_full = other_bytes + mlp_full

    x_ref = total_full if budget_mode == "total" else mlp_full
    y_ref = mlp_full if budget_mode == "mlp" else total_full

    cap_base = (100 * total_full - cut_pct * x_ref) // 100
    cap_arm = (100 * total_full - cut_pct * x_ref + eps_pct * y_ref) // 100
    if cap_base < other_bytes:
        raise ValueError(f"Base cap {cap_base} B is smaller than unchanged non-MLP bytes {other_bytes} B")

    w_base = min(align * ((cap_base - other_bytes) // unit_block), n_layers * d_ff_full)
    w_arm = min(align * ((cap_arm - other_bytes) // unit_block), n_layers * d_ff_full)

    base_w, extra_l, widths = _distribute_aligned_widths(w_arm, n_layers, align, d_ff_full)
    base_tensor_b = other_bytes + unit_neuron * w_base
    arm_tensor_b = other_bytes + unit_neuron * w_arm
    prefix = {"total": "T", "mlp": "S", "mlp_total_inc": "S+T"}[budget_mode]
    label = arm_name if arm_name is not None else f"{prefix}{eps_pct}"

    return AlignedWidthPlanV80(
        arm_name=label,
        budget_mode=budget_mode,
        cut_pct=cut_pct,
        eps_pct=eps_pct,
        n_layers=n_layers,
        d_model=d_model,
        d_ff_full=d_ff_full,
        align=align,
        cap_bytes=cap_arm,
        other_bytes=other_bytes,
        width_sum=w_arm,
        base_width=base_w,
        n_extra_layers=extra_l,
        layer_widths=widths,
        tensor_bytes=arm_tensor_b,
        base_tensor_bytes=base_tensor_b,
        increment_bytes=arm_tensor_b - base_tensor_b,
        increment_width=w_arm - w_base,
        metadata_bytes=0,
    )


def build_width_schedule_ledger_v80(
    plan: AlignedWidthPlanV80,
    *,
    context_len: int = 4096,
    vocab_size: int = QWEN25_7B_VOCAB,
    kv_dim: int = QWEN25_7B_KV_DIM,
    h_q: int = QWEN25_7B_H_Q,
    norm_bias_bytes: int = QWEN25_7B_NORM_BIAS_BYTES,
    elem_bytes: int = 2,
    tied_embeddings: bool = False,
    arm_name: str | None = None,
) -> InferenceScheduleLedgerV80:
    """Compute exact 1-token decode ledger matching Astra §8 for any ``elem_bytes`` & tied/untied head."""
    _req_int(context_len, "context_len", min_val=1)
    _req_int(vocab_size, "vocab_size", min_val=1)
    _req_int(kv_dim, "kv_dim", min_val=1)
    _req_int(h_q, "h_q", min_val=1)
    _req_int(norm_bias_bytes, "norm_bias_bytes", min_val=0)
    _req_int(elem_bytes, "elem_bytes", min_val=1)
    if not isinstance(tied_embeddings, bool):
        raise ValueError(f"tied_embeddings must be a strict bool, got {type(tied_embeddings).__name__}")

    d = plan.d_model
    n_l = plan.n_layers
    w_sum = plan.width_sum
    embed_bytes = elem_bytes * vocab_size * d
    one_embed_row = elem_bytes * d
    active_w = (
        (plan.tensor_bytes + one_embed_row) if tied_embeddings else (plan.tensor_bytes - embed_bytes + one_embed_row)
    )
    active_mat_bytes = active_w - (one_embed_row + norm_bias_bytes)
    if active_w < 0 or active_mat_bytes < 0 or active_mat_bytes % elem_bytes != 0:
        raise ValueError(
            f"Inconsistent ledger geometry: active_w={active_w}, active_mat_bytes={active_mat_bytes}, eb={elem_bytes}"
        )
    kv_per_tok = 2 * n_l * kv_dim * elem_bytes  # 57,344 B for Qwen2.5-7B BF16
    h0 = active_w + kv_per_tok * context_len
    # Exact FLOPs (2 FLOPs per matrix weight param, independent of elem_bytes!) + 4*L*d*t attention FLOPs
    mat_flops = 2 * (active_mat_bytes // elem_bytes) + 4 * n_l * d * context_len
    rms_count = 2 * n_l + 1
    non_mat_basic = (
        4 * w_sum
        + n_l * (d + 2 * kv_dim)
        + n_l * 3 * (d + kv_dim)
        + n_l * 2 * d
        + n_l * h_q * (3 * context_len - 1)
        + rms_count * (4 * d + 1)
        + (3 * vocab_size - 1)
    )
    special_ops = 2 * w_sum + rms_count + n_l * h_q * (context_len + 1) + vocab_size + 1
    return InferenceScheduleLedgerV80(
        arm_name=arm_name or plan.arm_name,
        context_len=context_len,
        resident_bytes=plan.tensor_bytes,
        metadata_bytes=plan.metadata_bytes,
        active_weight_bytes=active_w,
        h0_stream_bytes=h0,
        matrix_flops=mat_flops,
        all_basic_flops=mat_flops + non_mat_basic,
        special_ops=special_ops,
    )


def build_c1_shared_dict_ledger_v80(
    base_ledger: InferenceScheduleLedgerV80,
    *,
    d_model: int,
    n_layers: int,
    rank: int,
    feature_width: int,
    sequential: bool = True,
    elem_bytes: int = 2,
    arm_name: str = "C1_shared_dict",
) -> InferenceScheduleLedgerV80:
    """Charge C1 shared output dictionary ``U_global [d, r]`` + per-layer ``B_l [r, p]`` honestly (§8)."""
    _req_int(d_model, "d_model", min_val=1)
    _req_int(n_layers, "n_layers", min_val=1)
    _req_int(rank, "rank", min_val=1, max_val=d_model)
    _req_int(feature_width, "feature_width", min_val=1)
    _req_int(elem_bytes, "elem_bytes", min_val=1)
    resident_add = elem_bytes * rank * (d_model + n_layers * feature_width)
    if sequential:
        stream_add = elem_bytes * n_layers * rank * (d_model + feature_width)
        flops_add = 2 * n_layers * rank * (d_model + feature_width)
    else:
        stream_add = resident_add + (2 * elem_bytes * rank * max(0, n_layers - 1))
        flops_add = 2 * rank * (d_model + n_layers * feature_width)
    return InferenceScheduleLedgerV80(
        arm_name=arm_name,
        context_len=base_ledger.context_len,
        resident_bytes=base_ledger.resident_bytes + resident_add,
        metadata_bytes=base_ledger.metadata_bytes,
        active_weight_bytes=base_ledger.active_weight_bytes + stream_add,
        h0_stream_bytes=base_ledger.h0_stream_bytes + stream_add,
        matrix_flops=base_ledger.matrix_flops + flops_add,
        all_basic_flops=base_ledger.all_basic_flops + flops_add + n_layers * d_model,
        special_ops=base_ledger.special_ops,
    )


def build_c2_temporal_lag_ledger_v80(
    base_ledger: InferenceScheduleLedgerV80,
    *,
    d_model: int,
    n_layers: int,
    lag_width: int,
    current_width: int = 0,
    elem_bytes: int = 2,
    arm_name: str = "C2_temporal_lag",
) -> InferenceScheduleLedgerV80:
    """Charge C2 1-step causal lag (+ optional current readout) & per-seq state R/W (§8)."""
    _req_int(d_model, "d_model", min_val=1)
    _req_int(n_layers, "n_layers", min_val=1)
    _req_int(lag_width, "lag_width", min_val=1, max_val=d_model)
    _req_int(current_width, "current_width", min_val=0, max_val=d_model)
    _req_int(elem_bytes, "elem_bytes", min_val=1)
    total_w = lag_width + current_width
    weight_add = elem_bytes * n_layers * total_w * d_model
    state_per_seq = elem_bytes * n_layers * lag_width  # 200,704 B for lag_width=3584, 7,168 B for 128
    state_rw = 2 * state_per_seq
    flops_add = 2 * n_layers * total_w * d_model
    # Charge both residual additions (lag+cur and +base_mlp) when current projection is enabled (R7-12!)
    add_ops = (2 if current_width > 0 else 1) * n_layers * d_model
    return InferenceScheduleLedgerV80(
        arm_name=arm_name,
        context_len=base_ledger.context_len,
        resident_bytes=base_ledger.resident_bytes + weight_add,
        metadata_bytes=base_ledger.metadata_bytes,
        active_weight_bytes=base_ledger.active_weight_bytes + weight_add,
        h0_stream_bytes=base_ledger.h0_stream_bytes + weight_add + state_rw,
        matrix_flops=base_ledger.matrix_flops + flops_add,
        all_basic_flops=base_ledger.all_basic_flops + flops_add + add_ops,
        special_ops=base_ledger.special_ops,
        state_bytes_per_seq=state_per_seq,
        state_rw_bytes_per_step=state_rw,
    )


def build_d10_repeated_mlp_ledger_v80(
    base_ledger: InferenceScheduleLedgerV80,
    *,
    d_model: int,
    repeat_widths: tuple[int, ...],
    elem_bytes: int = 2,
    arm_name: str = "D10_repeated_mlp",
) -> InferenceScheduleLedgerV80:
    """Charge Regime D repeated normalized MLP passes reusing frozen base weights (§8 & §9)."""
    _req_int(d_model, "d_model", min_val=1)
    _req_int(elem_bytes, "elem_bytes", min_val=1)
    if not repeat_widths:
        raise ValueError("repeat_widths must be non-empty")
    w_rep = sum(_req_int(w, f"repeat_widths[{i}]", min_val=1) for i, w in enumerate(repeat_widths))
    n_rep = len(repeat_widths)
    mlp_stream = 3 * elem_bytes * d_model * w_rep
    norm_stream = elem_bytes * d_model * n_rep
    flops_add = 6 * d_model * w_rep
    basic_add = flops_add + 4 * w_rep + n_rep * (5 * d_model + 1)
    special_add = 2 * w_rep + n_rep
    return InferenceScheduleLedgerV80(
        arm_name=arm_name,
        context_len=base_ledger.context_len,
        resident_bytes=base_ledger.resident_bytes,
        metadata_bytes=base_ledger.metadata_bytes,
        active_weight_bytes=base_ledger.active_weight_bytes + mlp_stream + norm_stream,
        h0_stream_bytes=base_ledger.h0_stream_bytes + mlp_stream + norm_stream,
        matrix_flops=base_ledger.matrix_flops + flops_add,
        all_basic_flops=base_ledger.all_basic_flops + basic_add,
        special_ops=base_ledger.special_ops + special_add,
    )
