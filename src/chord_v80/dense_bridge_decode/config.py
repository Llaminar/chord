# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration & exact analytical state-memory accounting for incremental Minimax Dyadic Bridge decode."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from chord_v80.dense_bridge.arms import BucketCalibrationTableV80, default_anchor_layers_v80
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_UNIFORM_V80,
    validate_budget_policy_v80,
)

__all__ = [
    "RETRIEVAL_MODE_M66_V80",
    "RETRIEVAL_MODE_M67_M68_V80",
    "SUPPORTED_DECODE_ARMS_V80",
    "SUPPORTED_RETRIEVAL_MODES_V80",
    "BridgeDecodeConfigV80",
    "build_rope_slow_masks_v80",
    "compact_dyadic_layout_v80",
    "compute_rope_slow_jcut_v80",
    "estimate_state_memory_bytes_v80",
]


def compute_rope_slow_jcut_v80(
    head_dim: int,
    page_size: int,
    level: int,
    rope_theta: float = 1_000_000.0,
) -> int:
    """Lean #64 unspun slow-band cutoff ``j_cut(lvl)`` in ``[0, D/2)`` across ``0 -> 1M`` (0 if unspun/all-spun)."""
    half_d = int(head_dim) >> 1
    if int(level) < 0 or half_d <= 1 or not math.isfinite(float(rope_theta)) or float(rope_theta) <= 1.0:
        return 0
    span = int(page_size) << int(level)
    ratio = float(span) * (2.0 / math.pi)
    if ratio <= 1.0:
        return 0
    jc = int(math.floor((float(half_d) / math.log(float(rope_theta))) * math.log(ratio))) + 1
    return jc if 0 < jc < half_d else 0


@torch.no_grad()
def build_rope_slow_masks_v80(
    head_dim: int,
    page_size: int,
    num_levels: int,
    *,
    device: torch.device,
    rope_theta: float = 1_000_000.0,
    rope_inv_freq: torch.Tensor | tuple[float, ...] | list[float] | None = None,
    partial_rotary_factor: float = 1.0,
    rope_interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Universal per-level unspun slow-band masks ``(mask_bool[L, D], active_bool[L])`` (0 sync, FakeCUDA-safe).

    Supports arbitrary per-plane spectra ``omega_j`` from loaded ``rotary_emb.inv_freq`` (YaRN/NTK/Llama3),
    any ``rope_theta``, partial RoPE (non-rotary tail has ``omega=0``, always unspun 0->1M+), interleaved RoPE,
    and NoPE (all ``omega=0`` -> ``active=False`` cleanly). Never pulls in spun planes when all planes have spun!
    """
    d_h, n_lv = int(head_dim), max(1, int(num_levels))
    omega = torch.zeros((d_h,), device=device, dtype=torch.float64)
    if rope_inv_freq is not None:
        if isinstance(rope_inv_freq, torch.Tensor):
            inv_f = rope_inv_freq.detach().to(device=device, dtype=torch.float64).reshape(-1)
        else:
            inv_f = (
                torch.cat([torch.full((1,), float(v), device=device, dtype=torch.float64) for v in rope_inv_freq])
                if len(rope_inv_freq) > 0
                else torch.zeros((0,), device=device, dtype=torch.float64)
            )
        n_pl = min(d_h >> 1, int(inv_f.numel()))
        if n_pl > 0:
            inv_c = inv_f[:n_pl].abs()
            if rope_interleaved:
                omega[0 : 2 * n_pl : 2] = inv_c
                omega[1 : 2 * n_pl : 2] = inv_c
            else:
                omega[:n_pl] = inv_c
                omega[n_pl : 2 * n_pl] = inv_c
    else:
        prf = max(0.0, min(1.0, float(partial_rotary_factor)))
        rot_d = max(0, min(d_h, int(round(d_h * prf)) & ~1))
        n_pl = rot_d >> 1
        if n_pl > 0 and math.isfinite(float(rope_theta)) and float(rope_theta) > 1.0:
            idx = torch.arange(n_pl, device=device, dtype=torch.float64)
            inv_c = torch.exp((-2.0 * idx / float(rot_d)) * math.log(float(rope_theta)))
            if rope_interleaved:
                omega[0:rot_d:2] = inv_c
                omega[1:rot_d:2] = inv_c
            else:
                omega[:n_pl] = inv_c
                omega[n_pl:rot_d] = inv_c
    spans = float(int(page_size)) * torch.exp2(torch.arange(n_lv, device=device, dtype=torch.float64))
    mask_bool = (omega.unsqueeze(0) * spans.unsqueeze(1)) < (0.5 * math.pi)
    n_slow = mask_bool.to(torch.int64).sum(dim=-1)
    active_bool = (n_slow > 0) & (n_slow < d_h)
    return mask_bool.contiguous(), active_bool.contiguous()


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
RETRIEVAL_MODE_M66_V80: str = "m66"
RETRIEVAL_MODE_M67_M68_V80: str = "m67_m68"
SUPPORTED_RETRIEVAL_MODES_V80: tuple[str, ...] = (RETRIEVAL_MODE_M66_V80, RETRIEVAL_MODE_M67_M68_V80)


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
    beam_width: int = 4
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
    budget_policy: str = BUDGET_POLICY_UNIFORM_V80
    head_budgets: torch.Tensor | None = None
    head_b_open_cap: int | None = None
    use_resident_k2: bool = True
    rope_theta: float | None = None
    partial_rotary_factor: float | None = None
    rope_interleaved: bool = False
    retrieval_mode: str = RETRIEVAL_MODE_M66_V80
    m67_slow_cut_rad: float = 0.5 * math.pi
    m67_fast_cut_rad: float = math.pi
    m68_tail_eps: float = 0.05
    m68_bennett_closed: bool = True

    def validate(self) -> None:
        """Fail-closed validation of all structural and numerical hyperparameters."""
        if self.arm not in SUPPORTED_DECODE_ARMS_V80:
            raise ValueError(f"Unsupported decode arm {self.arm!r}; expected one of {SUPPORTED_DECODE_ARMS_V80}")
        if self.retrieval_mode not in SUPPORTED_RETRIEVAL_MODES_V80:
            raise ValueError(
                f"Unsupported retrieval_mode {self.retrieval_mode!r}; expected one of {SUPPORTED_RETRIEVAL_MODES_V80}"
            )
        sc_rad, fc_rad = float(self.m67_slow_cut_rad), float(self.m67_fast_cut_rad)
        if not (math.isfinite(sc_rad) and math.isfinite(fc_rad) and 0.0 < sc_rad <= fc_rad <= math.pi):
            raise ValueError(
                f"Lean #67 Cuts67 require 0 < m67_slow_cut_rad <= m67_fast_cut_rad <= pi, got {(sc_rad, fc_rad)}"
            )
        if not (math.isfinite(float(self.m68_tail_eps)) and float(self.m68_tail_eps) > 0.0):
            raise ValueError(f"m68_tail_eps must be finite > 0, got {self.m68_tail_eps}")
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
        if self.rope_theta is not None and (not math.isfinite(float(self.rope_theta)) or float(self.rope_theta) <= 1.0):
            raise ValueError(f"rope_theta must be finite > 1.0, got {self.rope_theta}")
        if self.partial_rotary_factor is not None and (
            not math.isfinite(float(self.partial_rotary_factor))
            or not (0.0 <= float(self.partial_rotary_factor) <= 1.0)
        ):
            raise ValueError(f"partial_rotary_factor must be in [0, 1], got {self.partial_rotary_factor}")
        if self.head_b_open_cap is not None:
            if isinstance(self.head_b_open_cap, bool) or not isinstance(self.head_b_open_cap, int):
                raise ValueError(f"head_b_open_cap must be an int, got {self.head_b_open_cap!r}")
            if not (0 <= self.head_b_open_cap <= 2147483647):
                raise ValueError(f"head_b_open_cap must be in [0, 2147483647], got {self.head_b_open_cap}")
        validate_dtype_hierarchy_v80(self.kv_dtype, self.acc_dtype)
        eff_cap = (
            self.head_b_open_cap
            if self.head_b_open_cap is not None
            else max(int(self.middle_b_open), int(self.anchor_b_open))
        )
        validate_budget_policy_v80(
            self.budget_policy, self.head_budgets, max_open_cap=eff_cap
        )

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

    def layer_head_b_open(
        self,
        layer_idx: int,
        n_layers: int,
        num_heads: int,
        *,
        device: torch.device,
    ) -> tuple[int, torch.Tensor]:
        """Return ``(b_open_cap, head_b_open_i32[H])`` for mandatory Rule 6 GPU-resident K1 ABI (0 GPU sync!)."""
        h_q = int(num_heads)
        if self.head_budgets is None:
            b_op = self.layer_b_open(layer_idx, n_layers)
            return b_op, torch.full((h_q,), b_op, device=device, dtype=torch.int32)
        hb = self.head_budgets
        if hb.ndim == 2:
            if int(hb.size(0)) != int(n_layers) or int(hb.size(1)) != h_q:
                raise ValueError(
                    f"head_budgets shape {tuple(hb.shape)} != (n_layers={n_layers}, num_heads={h_q})"
                )
            row = hb[int(layer_idx)]
        elif hb.ndim == 1:
            if int(hb.size(0)) != h_q:
                raise ValueError(f"head_budgets shape {tuple(hb.shape)} != (num_heads={h_q},)")
            row = hb
        else:
            raise ValueError(f"head_budgets must be 1D [H] or 2D [L, H], got {hb.ndim}D")
        cap = min(
            2147483647,
            self.head_b_open_cap
            if self.head_b_open_cap is not None
            else max(int(self.middle_b_open), int(self.anchor_b_open)),
        )
        return cap, row.to(device=device, dtype=torch.int64).clamp(0, cap).to(torch.int32).contiguous()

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

    def to_rule6_binding(self, seq_len: int) -> dict[str, Any]:
        """Emit Gate-11 binding plus mandatory Rule 6 ``budget_policy`` provenance stamp."""
        return {
            **self.to_gate11_binding(seq_len),
            "budget_policy": str(self.budget_policy),
            "has_head_budgets": self.head_budgets is not None,
            "retrieval_mode": str(self.retrieval_mode),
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
    # Topology & auxiliary buffers: 5x [n_nodes] i64 + [num_levels] i64 + 2x [B] i64 + 1-elem dummy + 2x slow masks
    topo_bytes = nl * (((5 * n_nodes) + num_levels + (2 * bs)) * 8 + c_el + (2 * num_levels * (dh + 1)))
    return {
        "n_nodes": n_nodes,
        "n_cross_nodes": n_cross,
        "kv_bytes": kv_bytes,
        "meta_bytes": meta_bytes,
        "cross_bytes": cross_bytes,
        "topo_bytes": topo_bytes,
        "total_bytes": kv_bytes + meta_bytes + cross_bytes + topo_bytes,
    }
