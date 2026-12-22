# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration & exact analytical state-memory accounting for incremental Minimax Dyadic Bridge decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from chord_v80.dense_bridge.arms import BucketCalibrationTableV80, default_anchor_layers_v80

__all__ = [
    "SUPPORTED_DECODE_ARMS_V80",
    "BridgeDecodeConfigV80",
    "compact_dyadic_layout_v80",
    "estimate_state_memory_bytes_v80",
]


def compact_dyadic_layout_v80(
    max_seq_len: int,
    sink_len: int,
    page_size: int,
) -> tuple[int, tuple[int, ...], tuple[int, ...], int]:
    """Exact non-power-of-2 compact dyadic tree layout ``level_sizes[l] = max_leaves >> l`` (no 2x overshoot!)."""
    max_leaves = max(0, int(max_seq_len) - int(sink_len)) // int(page_size)
    if max_leaves == 0:
        return 1, (1,), (0,), 1
    num_levels = int(max_leaves.bit_length())
    level_sizes = tuple(max_leaves >> lvl for lvl in range(num_levels))
    offsets: list[int] = []
    cur = 0
    for sz in level_sizes:
        offsets.append(cur)
        cur += sz
    return max_leaves, level_sizes, tuple(offsets), cur

def resolve_default_cross_dtype_v80(
    kv_dtype: torch.dtype,
    cross_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Default ``cross_dtype``: promote FP16 -> FP32 to prevent ``C_centered`` > 65504 overflow; preserve BF16."""
    if cross_dtype is not None:
        return cross_dtype
    return torch.float32 if kv_dtype == torch.float16 else kv_dtype


def validate_dtype_hierarchy_v80(kv_dtype: torch.dtype | None, acc_dtype: torch.dtype | None) -> None:
    """Fail closed when ``acc_dtype`` narrows or cross-converts precision below ``kv_dtype`` (incl. FP16<->BF16)."""
    if kv_dtype is None or acc_dtype is None or acc_dtype == kv_dtype:
        return
    if kv_dtype == torch.float64:
        raise ValueError(f"acc_dtype={acc_dtype} cannot narrow precision below kv_dtype={kv_dtype}")
    if kv_dtype == torch.float32 and acc_dtype != torch.float64:
        raise ValueError(f"acc_dtype={acc_dtype} cannot narrow precision below kv_dtype={kv_dtype}")
    if kv_dtype in (torch.float16, torch.bfloat16) and acc_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"acc_dtype={acc_dtype} cannot narrow or cross-convert kv_dtype={kv_dtype}")


SUPPORTED_DECODE_ARMS_V80: tuple[str, ...] = ("A5", "A7", "A8")


@dataclass(frozen=True)
class BridgeDecodeConfigV80:
    """Configuration for stateful ``O(log T)`` Minimax Dyadic Bridge prefill & decode (Lean Module #48)."""

    arm: str = "A7"
    max_seq_len: int = 32768
    sink_len: int = 4
    local_window: int = 64
    page_size: int = 16
    min_cross_level: int = 4
    middle_b_open: int = 32
    anchor_b_open: int = 64
    anchor_layers: tuple[int, ...] | None = None
    beam_width: int = 2
    tau_wake: float = 0.20
    gate_by_alarm: bool | None = None
    width_escalate_thresh: float | None = 2.0
    use_cross_moment: bool = True
    calib_table: BucketCalibrationTableV80 | None = None
    prefill_q_chunk: int = 128
    prefill_chunk_size: int = 2048
    use_cuda_graph: bool = True
    kv_dtype: torch.dtype | None = None
    acc_dtype: torch.dtype | None = None
    cross_dtype: torch.dtype | None = None

    def validate(self) -> None:
        """Fail-closed validation of all structural and numerical hyperparameters."""
        if self.arm not in SUPPORTED_DECODE_ARMS_V80:
            raise ValueError(f"Unsupported decode arm {self.arm!r}; expected one of {SUPPORTED_DECODE_ARMS_V80}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.sink_len < 0:
            raise ValueError(f"sink_len must be >= 0, got {self.sink_len}")
        if self.local_window < 1:
            raise ValueError(f"local_window must be >= 1, got {self.local_window}")
        if self.page_size < 1 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a positive power of 2, got {self.page_size}")
        if self.min_cross_level < 0:
            raise ValueError(f"min_cross_level must be >= 0, got {self.min_cross_level}")
        if self.middle_b_open < 0 or self.anchor_b_open < 0:
            raise ValueError(f"b_open budgets must be >= 0, got {(self.middle_b_open, self.anchor_b_open)}")
        if self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if not (0.0 < float(self.tau_wake) < 1.0):
            raise ValueError(f"tau_wake must be in (0, 1), got {self.tau_wake}")
        if self.prefill_q_chunk < 1:
            raise ValueError(f"prefill_q_chunk must be >= 1, got {self.prefill_q_chunk}")
        if self.prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {self.prefill_chunk_size}")
        if self.width_escalate_thresh is not None and float(self.width_escalate_thresh) < 0.0:
            raise ValueError(f"width_escalate_thresh must be >= 0, got {self.width_escalate_thresh}")
        validate_dtype_hierarchy_v80(self.kv_dtype, self.acc_dtype)

    def effective_anchor_layers(self, n_layers: int) -> tuple[int, ...]:
        """Return explicit or preregistered anchor layer indices for ``n_layers``."""
        if self.anchor_layers is not None:
            return tuple(int(i) for i in self.anchor_layers if 0 <= int(i) < int(n_layers))
        return default_anchor_layers_v80(n_layers)

    def layer_b_open(self, layer_idx: int, n_layers: int) -> int:
        """Return page-opening budget ``B_open`` for ``layer_idx`` (exact ``dense_bridge/arms.py`` semantics)."""
        if self.arm in ("A7", "A8") and int(layer_idx) in self.effective_anchor_layers(n_layers):
            return int(self.anchor_b_open)
        return int(self.middle_b_open)

    def effective_arm_flags(self, layer_idx: int, n_layers: int) -> tuple[bool, float | None]:
        """Return ``(gate_by_alarm, width_escalate_thresh)`` matching ``dense_bridge/arms.py``."""
        use_gate = (self.arm in ("A7", "A8")) if self.gate_by_alarm is None else bool(self.gate_by_alarm)
        if not use_gate or self.width_escalate_thresh is None:
            return use_gate, None
        is_anchor = int(layer_idx) in self.effective_anchor_layers(n_layers)
        thresh = 0.5 * float(self.width_escalate_thresh) if is_anchor else float(self.width_escalate_thresh)
        return use_gate, thresh

    def to_gate11_binding(self, seq_len: int) -> dict[str, Any]:
        """Emit exact Gate-11 experiment-binding dictionary matching ``dense_bridge/diagnostics.py``."""
        return {
            "evaluated_arm": str(self.arm),
            "seq_len": int(seq_len),
            "sink_len": int(self.sink_len),
            "local_window": int(self.local_window),
            "page_size": int(self.page_size),
            "middle_b_open": int(self.middle_b_open),
            "anchor_b_open": int(self.anchor_b_open),
            "min_cross_level": int(self.min_cross_level),
        }


def estimate_state_memory_bytes_v80(
    n_layers: int,
    batch_size: int,
    n_kv_heads: int,
    head_dim: int,
    max_seq_len: int,
    *,
    sink_len: int = 4,
    page_size: int = 16,
    min_cross_level: int = 4,
    kv_dtype: torch.dtype = torch.bfloat16,
    acc_dtype: torch.dtype = torch.float32,
    cross_dtype: torch.dtype | None = None,
) -> dict[str, int]:
    """Exact byte breakdown of ``IncrementalDyadicBridgeCacheV80`` across all ``n_layers``."""
    nl, bs, hkv, dh, t_max = int(n_layers), int(batch_size), int(n_kv_heads), int(head_dim), int(max_seq_len)
    kv_el = int(torch.empty((), dtype=kv_dtype).element_size())
    acc_el = int(torch.empty((), dtype=acc_dtype).element_size())
    c_dt = resolve_default_cross_dtype_v80(kv_dtype, cross_dtype)
    c_el = int(torch.empty((), dtype=c_dt).element_size())

    _, level_sizes, _, n_nodes = compact_dyadic_layout_v80(t_max, int(sink_len), int(page_size))
    num_levels = len(level_sizes)

    # Nodes with level >= min_cross_level
    n_cross = sum(level_sizes[int(min_cross_level) :]) if int(min_cross_level) < num_levels else 0

    # Raw KV buffers: K + V [B, H_kv, max_seq_len, D] in kv_dtype
    kv_bytes = nl * 2 * bs * hkv * t_max * dh * kv_el
    # Metadata: k_min, k_max (kv_dtype); k_mean, v_sum (acc_dtype); counts, radius (acc_dtype); is_exact_const (bool)
    meta_per_node = (2 * dh * kv_el) + (2 * dh * acc_el) + (2 * acc_el) + 1
    meta_bytes = nl * bs * hkv * n_nodes * meta_per_node
    # High-level C_centered: [B, H_kv, n_cross, D, D] in cross_dtype
    cross_bytes = nl * bs * hkv * n_cross * dh * dh * c_el
    # Topology & auxiliary index buffers: 5x [n_nodes] i64 + [num_levels] i64 + 2x [B] i64 + 1-elem dummy_cross
    topo_bytes = nl * (((5 * n_nodes) + num_levels + (2 * bs)) * 8 + c_el)
    return {
        "n_nodes": n_nodes,
        "n_cross_nodes": n_cross,
        "kv_bytes": kv_bytes,
        "meta_bytes": meta_bytes,
        "cross_bytes": cross_bytes,
        "topo_bytes": topo_bytes,
        "total_bytes": kv_bytes + meta_bytes + cross_bytes + topo_bytes,
    }
