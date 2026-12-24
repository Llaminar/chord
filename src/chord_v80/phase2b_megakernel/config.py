# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration, 24 GB L4 VRAM budgeting, and roofline accounting for Phase 2B <= 2-launch megakernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.config import compact_dyadic_layout_v80
from chord_v80.dense_bridge_decode.config import compute_rope_slow_jcut_v80 as _m64_slow_jcut_v80

__all__ = [
    "L4_BF16_TFLOPS_V80",
    "L4_DRAM_GBPS_V80",
    "L4_SM_COUNT_V80",
    "L4_VRAM_BYTES_V80",
    "Phase2BLayerWeightsV80",
    "Phase2BMegakernelConfigV80",
    "Phase2BRooflineReportV80",
    "compute_rope_cos_sin_half_v80",
    "compute_rope_slow_jcut_v80",
    "estimate_phase2b_memory_and_roofline_v80",
    "extract_qwen2_layer_weights_v80",
    "resolve_head_b_open_list_v80",
    "resolve_head_b_open_v80",
]

L4_SM_COUNT_V80: int = 58
L4_DRAM_GBPS_V80: float = 300.0
L4_BF16_TFLOPS_V80: float = 121.0
L4_VRAM_BYTES_V80: int = 24 * (1024**3)


@dataclass(frozen=True)
class Phase2BMegakernelConfigV80:
    """Configuration for Phase 2B <= 2-launch per-layer graph-captured cooperative megakernels (#2350)."""

    max_seq_len: int = 32768
    sink_len: int = 4
    local_window: int = 64
    page_size: int = 16
    min_cross_level: int = 4
    b_open: int = 32
    beam_width: int = 4
    rank_r: int = 8
    key_rank_r: int = 8
    max_splits: int = 112
    t_cross: int = 2048
    force_sparse: bool = False
    kv_quant: str = "bf16"
    proj_err_thresh: float = 0.25
    rms_eps: float = 1.0e-6
    rope_theta: float = 1_000_000.0
    partial_rotary_factor: float = 1.0
    rope_scaling_factor: float = 1.0
    rope_interleaved: bool = False
    envelope_mode: str = "m66"
    tail_eps: float = 0.05
    bennett_closed_cells: bool = True
    m67_hybrid_routing: bool = False
    exact_prefill_backend: str = "megakernel_2launch"
    max_regs: int = 80
    threads_per_block: int = 256
    use_cuda_graph: bool = True
    use_cuda_megakernel: bool = True
    acc_dtype: torch.dtype = torch.float32
    proj_dtype: torch.dtype = torch.float32

    def validate(self) -> None:
        """Fail-closed validation of all structural, numerical, and hardware hyperparameters."""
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
        if self.b_open < 0:
            raise ValueError(f"b_open must be >= 0, got {self.b_open}")
        if self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.rank_r < 1:
            raise ValueError(f"rank_r must be >= 1, got {self.rank_r}")
        if self.key_rank_r < 1 or self.key_rank_r > 16:
            raise ValueError(f"key_rank_r must be in [1, 16], got {self.key_rank_r}")
        if self.max_splits < 0 or self.max_splits > 112:
            raise ValueError(f"max_splits must be in [0, 112], got {self.max_splits}")
        if self.t_cross < 0:
            raise ValueError(f"t_cross must be >= 0, got {self.t_cross}")
        if self.kv_quant not in ("bf16", "int8"):
            raise ValueError(f"kv_quant must be 'bf16' or 'int8', got {self.kv_quant!r}")
        if not math.isfinite(self.proj_err_thresh) or self.proj_err_thresh < 0.0:
            raise ValueError(f"proj_err_thresh must be finite and >= 0, got {self.proj_err_thresh}")
        if not math.isfinite(self.rms_eps) or self.rms_eps <= 0.0:
            raise ValueError(f"rms_eps must be finite and > 0, got {self.rms_eps}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 1.0:
            raise ValueError(f"rope_theta must be finite and > 1, got {self.rope_theta}")
        if not math.isfinite(self.partial_rotary_factor) or not (0.0 <= self.partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be in [0, 1], got {self.partial_rotary_factor}")
        if not math.isfinite(self.rope_scaling_factor) or self.rope_scaling_factor <= 0.0:
            raise ValueError(f"rope_scaling_factor must be finite and > 0, got {self.rope_scaling_factor}")
        if self.envelope_mode not in ("m66", "m67_m68"):
            raise ValueError(f"envelope_mode must be 'm66' or 'm67_m68', got {self.envelope_mode!r}")
        if self.exact_prefill_backend not in ("megakernel_2launch", "sdpa_exact_kv"):
            raise ValueError(
                f"exact_prefill_backend must be 'megakernel_2launch' or 'sdpa_exact_kv', "
                f"got {self.exact_prefill_backend!r}"
            )
        if not math.isfinite(self.tail_eps) or self.tail_eps < 0.0:
            raise ValueError(f"tail_eps must be finite and >= 0, got {self.tail_eps}")
        if self.max_regs < 32 or self.max_regs > 255:
            raise ValueError(f"max_regs must be in [32, 255], got {self.max_regs}")
        if self.threads_per_block not in (128, 256, 512):
            raise ValueError(f"threads_per_block must be in {{128, 256, 512}}, got {self.threads_per_block}")
        if self.acc_dtype not in (torch.float32, torch.float64):
            raise ValueError(f"acc_dtype must be float32 or float64, got {self.acc_dtype}")
        if self.proj_dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            raise ValueError(f"proj_dtype must be floating dtype, got {self.proj_dtype}")


@dataclass(frozen=True)
class Phase2BRooflineReportV80:
    """Exact analytical memory, per-node reduction, and L4 bandwidth-roofline report."""

    model_weight_bytes: int
    kv_cache_bytes: int
    tree_meta_bytes: int
    proj_moment_bytes: int
    full_moment_bytes: int
    total_cache_bytes: int
    total_resident_bytes: int
    fits_24gb_l4: bool
    moment_compression_ratio: float
    layer_weight_bytes: int
    launch_a_weight_bytes: int
    launch_b_weight_bytes: int
    cold_dram_floor_ms_per_layer: float
    predicted_decode_tok_s_b1: float
    launches_per_layer: int
    total_graph_nodes: int


def estimate_phase2b_memory_and_roofline_v80(
    *,
    n_layers: int = 28,
    d_model: int = 3584,
    d_ff: int = 18944,
    num_q_heads: int = 28,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    vocab_size: int = 152064,
    batch_size: int = 1,
    config: Phase2BMegakernelConfigV80 | None = None,
    weight_bytes_per_elem: int = 2,
    dram_gbps: float = L4_DRAM_GBPS_V80,
) -> Phase2BRooflineReportV80:
    """Compute exact integer byte budgets and Ada L4 B=1 decode roofline for Phase 2B."""
    cfg = Phase2BMegakernelConfigV80() if config is None else config
    cfg.validate()
    if n_layers < 1 or d_model < 1 or d_ff < 1 or num_q_heads < 1 or num_kv_heads < 1 or head_dim < 1:
        raise ValueError("All model dimensions must be >= 1")
    if batch_size < 1 or weight_bytes_per_elem < 1 or dram_gbps <= 0.0:
        raise ValueError("batch_size, weight_bytes_per_elem must be >= 1 and dram_gbps > 0")

    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    launch_a_elems = (q_dim + 2 * kv_dim) * d_model + (q_dim + 2 * kv_dim) + d_model * q_dim + d_model
    launch_b_elems = 2 * d_ff * d_model + d_model * d_ff + d_model
    layer_w_bytes = (launch_a_elems + launch_b_elems) * weight_bytes_per_elem
    embed_lm_bytes = 2 * vocab_size * d_model * weight_bytes_per_elem
    model_w_bytes = n_layers * layer_w_bytes + embed_lm_bytes

    _, level_sizes, _, n_nodes = compact_dyadic_layout_v80(cfg.max_seq_len, cfg.sink_len, cfg.page_size)
    n_hi = sum(level_sizes[lvl] for lvl in range(cfg.min_cross_level, len(level_sizes)))

    # KV cache: BF16 (2 B/elem) OR per-token symmetric INT8 (1 B/elem + 4 B FP32 scale per token-head)
    kv_elem_b = 1 if cfg.kv_quant == "int8" else 2
    kv_scale_b = (2 * 4) if cfg.kv_quant == "int8" else 0
    kv_per_layer = batch_size * num_kv_heads * cfg.max_seq_len * (2 * head_dim * kv_elem_b + kv_scale_b)
    kv_cache_bytes = n_layers * kv_per_layer

    # Tree metadata/node: base + Lean #66 44 B/node coupled projected-key-ball envelope (kp_min/max + 3 radii)
    key_env_node_b = 2 * 2 * cfg.key_rank_r + 3 * 4
    node_meta_b = 4 + 2 * head_dim + 2 * head_dim + 4 * head_dim + 4 * head_dim + 4 + 4 + 4 + 1 + key_env_node_b
    w_k_basis_bytes = n_layers * num_kv_heads * (head_dim * cfg.key_rank_r + head_dim) * 4
    tree_meta_bytes = n_layers * batch_size * num_kv_heads * n_nodes * node_meta_b + w_k_basis_bytes

    # Projected rank-r moment R_g = C_g U ([D, r]) + shared U ([D, r]) vs full D x D FP32 C_g
    proj_elem_b = int(torch.empty((), dtype=cfg.proj_dtype).element_size())
    u_basis_bytes = n_layers * num_kv_heads * head_dim * cfg.rank_r * proj_elem_b
    hi_bytes = n_layers * batch_size * num_kv_heads * n_hi * head_dim * cfg.rank_r * proj_elem_b
    proj_moment_bytes = hi_bytes + u_basis_bytes
    full_moment_bytes = n_layers * batch_size * num_kv_heads * n_hi * head_dim * head_dim * 4

    total_cache_bytes = kv_cache_bytes + tree_meta_bytes + proj_moment_bytes
    total_resident_bytes = model_w_bytes + total_cache_bytes
    comp_ratio = float(full_moment_bytes) / float(max(1, proj_moment_bytes))

    cold_ms_layer = (float(layer_w_bytes) / (dram_gbps * 1.0e9)) * 1.0e3
    # Include ~12% decode kernel + KV/tree streaming overhead at 88% effective L4 DRAM efficiency
    est_step_ms = (float(n_layers) * cold_ms_layer) / 0.88
    pred_tok_s = 1000.0 / est_step_ms if est_step_ms > 0.0 else 0.0

    return Phase2BRooflineReportV80(
        model_weight_bytes=model_w_bytes,
        kv_cache_bytes=kv_cache_bytes,
        tree_meta_bytes=tree_meta_bytes,
        proj_moment_bytes=proj_moment_bytes,
        full_moment_bytes=full_moment_bytes,
        total_cache_bytes=total_cache_bytes,
        total_resident_bytes=total_resident_bytes,
        fits_24gb_l4=(total_resident_bytes < L4_VRAM_BYTES_V80),
        moment_compression_ratio=comp_ratio,
        layer_weight_bytes=layer_w_bytes,
        launch_a_weight_bytes=launch_a_elems * weight_bytes_per_elem,
        launch_b_weight_bytes=launch_b_elems * weight_bytes_per_elem,
        cold_dram_floor_ms_per_layer=cold_ms_layer,
        predicted_decode_tok_s_b1=pred_tok_s,
        launches_per_layer=2,
        total_graph_nodes=2 * n_layers,
    )


def resolve_head_b_open_v80(
    num_q_heads: int,
    default_b_open: int,
    head_b_open: torch.Tensor | tuple[int, ...] | list[int] | None = None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Validate and materialize a GPU-resident ``int32[H_q]`` Rule 6 per-head budget vector (0 FakeCUDA traps)."""
    hq = int(num_q_heads)
    if hq < 1:
        raise ValueError(f"num_q_heads must be >= 1, got {hq}")
    if int(default_b_open) < 0:
        raise ValueError(f"default_b_open must be >= 0, got {default_b_open}")
    if head_b_open is None:
        return torch.full((hq,), int(default_b_open), device=device, dtype=torch.int32)
    if isinstance(head_b_open, torch.Tensor):
        if head_b_open.ndim != 1 or int(head_b_open.size(0)) != hq:
            raise ValueError(f"head_b_open shape {tuple(head_b_open.shape)} != ({hq},)")
        if head_b_open.is_floating_point() or head_b_open.dtype == torch.bool:
            raise ValueError(f"head_b_open must be integer tensor, got {head_b_open.dtype}")
        return head_b_open.to(device=device, dtype=torch.int32).clamp_min(0).contiguous()
    vals = [int(v) for v in head_b_open]
    if len(vals) != hq:
        raise ValueError(f"head_b_open length {len(vals)} != num_q_heads={hq}")
    if any(v < 0 for v in vals):
        raise ValueError(f"head_b_open entries must be >= 0, got {vals}")
    return torch.tensor(vals, device=device, dtype=torch.int32).contiguous()


def resolve_head_b_open_list_v80(
    num_q_heads_per_layer: list[int],
    devices_per_layer: list[torch.device],
    default_b_open: int,
    head_b_open: list[torch.Tensor] | list[list[int]] | torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Build one independent GPU-resident ``int32[H_q]`` budget buffer per layer (for CUDAGraph in-place updates)."""
    n_l = len(num_q_heads_per_layer)
    if head_b_open is None:
        return [
            resolve_head_b_open_v80(hq, default_b_open, None, device=dev)
            for hq, dev in zip(num_q_heads_per_layer, devices_per_layer, strict=True)
        ]
    if isinstance(head_b_open, torch.Tensor):
        if head_b_open.ndim == 1:
            return [
                resolve_head_b_open_v80(hq, default_b_open, head_b_open, device=dev).clone()
                for hq, dev in zip(num_q_heads_per_layer, devices_per_layer, strict=True)
            ]
        if head_b_open.ndim == 2 and int(head_b_open.size(0)) == n_l:
            return [
                resolve_head_b_open_v80(hq, default_b_open, head_b_open[i], device=dev).clone()
                for i, (hq, dev) in enumerate(zip(num_q_heads_per_layer, devices_per_layer, strict=True))
            ]
        raise ValueError(f"head_b_open tensor must be 1D [H_q] or 2D [{n_l}, H_q], got {tuple(head_b_open.shape)}")
    if len(head_b_open) != n_l:
        raise ValueError(f"head_b_open list length {len(head_b_open)} != n_layers={n_l}")
    return [
        resolve_head_b_open_v80(hq, default_b_open, hb, device=dev).clone()
        for hq, dev, hb in zip(num_q_heads_per_layer, devices_per_layer, head_b_open, strict=True)
    ]


@dataclass(frozen=True)
class Phase2BLayerWeightsV80:
    """Packed contiguous weights for one Transformer layer (Launch A Attention + Launch B SwiGLU MLP)."""

    rms_attn_w: Tensor    # [D_model]
    w_qkv: Tensor         # [Q_dim + 2*KV_dim, D_model]
    b_qkv: Tensor | None  # [Q_dim + 2*KV_dim] or None
    w_o: Tensor           # [D_model, Q_dim]
    rms_mlp_w: Tensor     # [D_model]
    w_gate: Tensor        # [D_ff, D_model]
    w_up: Tensor          # [D_ff, D_model]
    w_down: Tensor        # [D_model, D_ff]
    num_q_heads: int
    num_kv_heads: int
    head_dim: int

    @property
    def d_model(self) -> int:
        return int(self.rms_attn_w.size(0))

    @property
    def d_ff(self) -> int:
        return int(self.w_gate.size(0))

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim


def extract_qwen2_layer_weights_v80(
    decoder_layer: Any, *, num_q_heads: int, num_kv_heads: int, head_dim: int
) -> Phase2BLayerWeightsV80:
    """Pack a HuggingFace ``Qwen2DecoderLayer`` into contiguous Launch A + Launch B megakernel weights."""
    attn = decoder_layer.self_attn
    mlp = decoder_layer.mlp
    w_qkv = torch.cat(
        (attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()), dim=0
    ).contiguous()
    if attn.q_proj.bias is not None and attn.k_proj.bias is not None and attn.v_proj.bias is not None:
        b_qkv: Tensor | None = torch.cat(
            (attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()), dim=0
        ).contiguous()
    else:
        b_qkv = None
    return Phase2BLayerWeightsV80(
        rms_attn_w=decoder_layer.input_layernorm.weight.detach().contiguous(),
        w_qkv=w_qkv,
        b_qkv=b_qkv,
        w_o=attn.o_proj.weight.detach().contiguous(),
        rms_mlp_w=decoder_layer.post_attention_layernorm.weight.detach().contiguous(),
        w_gate=mlp.gate_proj.weight.detach().contiguous(),
        w_up=mlp.up_proj.weight.detach().contiguous(),
        w_down=mlp.down_proj.weight.detach().contiguous(),
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
    )


@torch.no_grad()
def compute_rope_cos_sin_half_v80(
    pos_ids: Tensor,
    head_dim: int,
    *,
    rope_theta: float = 1_000_000.0,
    rope_inv_freq: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute FP32 half-split RoPE ``(cos, sin)`` with shape ``[M, D_head // 2]`` on ``pos_ids.device``."""
    half_d = int(head_dim) // 2
    if rope_inv_freq is not None and 0 < int(rope_inv_freq.numel()) <= half_d:
        inv_freq = rope_inv_freq.detach().to(device=pos_ids.device, dtype=torch.float32).reshape(-1)
    else:
        idx = torch.arange(half_d, device=pos_ids.device, dtype=torch.float32)
        inv_freq = 1.0 / (float(rope_theta) ** (2.0 * idx / float(head_dim)))
    freqs = pos_ids.reshape(-1).to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def compute_rope_slow_jcut_v80(
    head_dim: int,
    page_size: int,
    lvl: int,
    *,
    rope_theta: float = 1_000_000.0,
) -> int:
    """Lean #64 Rule 7 (0 -> 1M) unspun slow-band cutoff ``j_cut(lvl)`` in ``[0, D/2)``."""
    return _m64_slow_jcut_v80(head_dim, page_size, lvl, rope_theta=rope_theta)
