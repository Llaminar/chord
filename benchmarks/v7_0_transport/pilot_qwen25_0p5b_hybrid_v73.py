# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Architectural Generality Pilot: Pure All-Attention (`Qwen2.5-0.5B`) -> Hybrid
(`18` Design-D `GatedDeltaNet` + `6` Dyadic `grouped_paged`) Zero-Backprop Conversion & Controlled
Pruning-Only Baseline Harness (`Technical Review §8.3`).

Clean, standalone, modular orchestration composing our cleared Chord v7.3 libraries (zero duplicated
solver math, zero edits to any cleared sibling):
  - `attn_to_delta_transport_v73.py`: `DesignDConfig`, `DesignDAttnToDeltaMixerV73`,
    `compile_attn_to_delta_layer_v73`, `apply_rope_rotate_half`, `exact_causal_attention_tiled`,
    `solve_layer_conversion_dp_v73`, `verify_layer_conversion_dp_cert_v73`,
    `compute_layer_conversion_pareto_v73`, `streaming_cache_bytes`, `Qwen25HybridSpec`,
    `qwen25_0p5b_hybrid_accounting`.
  - `subquadratic_grouped_paged_v73.py`: `SubquadraticDyadicConfig`,
    `SubquadraticDyadicGroupedPagedAttention` (full-RoPE `K=9`: `1` centered outlier + `0` inv +
    `8` full directional promoted tokens per node, `S=4, W=256, P=16`).
  - `atg_transport_v70.py`: `compress_swiglu_obs_gpu`, `solve_nonuniform_ffn_widths_dp_gpu`.
  - `eval_suite_v73.py`: `DatasetProvenanceV73`, `EvalBatchV73`, `NIAHProbeV73`,
    `build_provenance_metadata`, `evaluate_multidomain_kl_ppl_v73`, `generate_niah_probes_v73`,
    `evaluate_niah_suite_v73`, `assert_strict_rfc8259_json`, `save_json_atomic`.
  - `optim_chord_v67.py` (optional `--heal-steps > 0`): AdamW-free `ChordATGOptim(mode="O6")`.

Controlled 4-Arm Experimental Matrix (§8.3):
  1. `teacher`: Frozen original all-attention `Qwen2ForCausalLM` (`494,032,768` params on Qwen2.5-0.5B).
  2. `control_a_pruned_attn`: All-attention `Qwen2` pruned to the EXACT same `411,457,408` params
     (`0` Delta layers; exact-budget Group-OBS + DP FFN compression, `ffn_sum = 86,016`).
  3. `hybrid_d18_compiled`: `18` DP-selected compiled Design-D Delta layers + `6` calibrated Dyadic
     `grouped_paged` layers + identical exact-budget compressed FFN (`411,457,408` params, exact
     integer parameter parity with Control A, **`35.47x`** active cache reduction at `T = 8192`).
  4. `ablation_u18_uncompiled`: Same `18` Design-D + `6` Dyadic layer partition & FFN widths
     (`411,457,408` params) WITHOUT zero-backprop Design-D compilation or Dyadic calibration.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure sibling modules under benchmarks/v7_0_transport/ and benchmarks/v6_7_colab/ resolve cleanly
_THIS_FILE = Path(__file__).resolve()
_V70_DIR = _THIS_FILE.parent
_REPO_ROOT = _THIS_FILE.parents[2]
_V67_DIR = _REPO_ROOT / "benchmarks" / "v6_7_colab"
for _p in (str(_REPO_ROOT), str(_V70_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import atg_transport_v70 as atg70  # noqa: E402
import attn_to_delta_transport_v73 as a2d73  # noqa: E402
import eval_suite_v73 as eval73  # noqa: E402
import subquadratic_grouped_paged_v73 as dyad73  # noqa: E402


# ============================================================================
# SECTION 1: Configuration & Validation Helpers
# ============================================================================


def _validate_pos_int(val: Any, name: str, *, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")
    return int(val)


def _validate_nonneg_int(val: Any, name: str) -> int:
    return _validate_pos_int(val, name, min_val=0)


def _validate_finite_float(val: Any, name: str, *, min_val: float | None = None, strict_min: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f!r}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f!r}")
    return f


def _parse_dtype(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    mapping = {
        "fp64": torch.float64,
        "float64": torch.float64,
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(mapping.keys())}")
    return mapping[key]


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {dev!r}, but CUDA is unavailable on this host")
    return dev


def _seed_everything(seed: int) -> None:
    s = _validate_nonneg_int(seed, "seed")
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    stack = contextlib.ExitStack()
    stack.enter_context(torch.autocast(device_type="cpu", enabled=False))
    if torch.cuda.is_available():
        stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
    return stack


@dataclass(frozen=True)
class Qwen2ModelConfigV73:
    """Architecture specification for any standard Qwen2 / Qwen2.5-0.5B all-attention teacher."""

    num_layers: int = 24
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_q_heads: int = 14
    num_kv_heads: int = 2
    head_dim: int = 64
    vocab_size: int = 151936
    rms_norm_eps: float = 1.0e-6
    rope_theta: float = 1_000_000.0
    rotary_dim: int = 64
    qkv_bias: bool = True
    o_bias: bool = False
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        _validate_pos_int(self.num_layers, "num_layers")
        _validate_pos_int(self.hidden_size, "hidden_size")
        _validate_pos_int(self.intermediate_size, "intermediate_size")
        _validate_pos_int(self.num_q_heads, "num_q_heads")
        _validate_pos_int(self.num_kv_heads, "num_kv_heads")
        _validate_pos_int(self.head_dim, "head_dim")
        _validate_pos_int(self.vocab_size, "vocab_size")
        _validate_finite_float(self.rms_norm_eps, "rms_norm_eps", min_val=0.0, strict_min=True)
        _validate_finite_float(self.rope_theta, "rope_theta", min_val=1.0, strict_min=True)
        _validate_pos_int(self.rotary_dim, "rotary_dim", min_val=2)
        if (self.num_q_heads % self.num_kv_heads) != 0:
            raise ValueError(f"num_kv_heads={self.num_kv_heads} must divide num_q_heads={self.num_q_heads}")
        if self.rotary_dim > self.head_dim or (self.rotary_dim % 2) != 0:
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even and <= head_dim={self.head_dim}")

    def matches_qwen25_0p5b_spec(self, spec: a2d73.Qwen25HybridSpec | None = None) -> bool:
        sp = spec if spec is not None else a2d73.Qwen25HybridSpec()
        return (
            self.num_layers == sp.num_layers
            and self.hidden_size == sp.hidden_size
            and self.intermediate_size == sp.teacher_ffn_dim
            and self.num_q_heads == sp.num_q_heads
            and self.num_kv_heads == sp.num_kv_heads
            and self.head_dim == sp.head_dim
            and self.vocab_size == sp.vocab_size
            and self.tie_word_embeddings == sp.tie_word_embeddings
            and self.qkv_bias
            and (not self.o_bias)
        )


@dataclass(frozen=True)
class HybridConversionConfigV73:
    """Conversion, DP, Group-OBS FFN, and Dyadic `grouped_paged` configuration."""

    num_delta_layers: int = 18
    target_ffn_dim: int = 3584
    ffn_mode: Literal["dp_nonuniform", "uniform"] = "dp_nonuniform"
    ffn_quantum: int = 128
    ffn_min_width: int = 2560
    ffn_max_width: int = 4608
    max_consecutive_delta: int | None = None
    delta_sink_tokens: int = 4
    delta_windows: tuple[int, ...] | None = (26,) * 3 + (32,) * 15
    delta_default_window: int = 32
    delta_chunk_size: int = 16
    delta_query_chunk_size: int = 64
    delta_key_chunk_size: int = 128
    dyadic_sink_tokens: int = 4
    dyadic_window_size: int = 256
    dyadic_page_size: int = 16
    dyadic_num_dir_inv: int = 0
    dyadic_num_dir_full: int = 8
    dyadic_use_centered_outlier: bool = True
    dyadic_max_levels: int = 16
    dyadic_query_chunk_size: int = 64
    compile_fit_wv_wo: bool = True
    obs_damping_alpha: float = 0.03
    obs_block_rounds: int = 1
    cache_eval_seqlens: tuple[int, ...] = (1024, 4096, 8192)
    heal_steps: int = 0
    heal_lr: float = 2.0e-4
    heal_vocab_chunk_size: int = 16384
    seed: int = 42

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.num_delta_layers, "num_delta_layers")
        _validate_pos_int(self.target_ffn_dim, "target_ffn_dim")
        if self.ffn_mode not in ("dp_nonuniform", "uniform"):
            raise ValueError(f"ffn_mode must be 'dp_nonuniform' or 'uniform', got {self.ffn_mode!r}")
        _validate_pos_int(self.ffn_quantum, "ffn_quantum")
        _validate_pos_int(self.ffn_min_width, "ffn_min_width")
        _validate_pos_int(self.ffn_max_width, "ffn_max_width")
        if self.max_consecutive_delta is not None:
            _validate_pos_int(self.max_consecutive_delta, "max_consecutive_delta")
        _validate_nonneg_int(self.delta_sink_tokens, "delta_sink_tokens")
        _validate_pos_int(self.delta_default_window, "delta_default_window")
        _validate_pos_int(self.delta_chunk_size, "delta_chunk_size")
        _validate_pos_int(self.delta_query_chunk_size, "delta_query_chunk_size")
        _validate_pos_int(self.delta_key_chunk_size, "delta_key_chunk_size")
        _validate_nonneg_int(self.dyadic_sink_tokens, "dyadic_sink_tokens")
        _validate_pos_int(self.dyadic_window_size, "dyadic_window_size")
        _validate_pos_int(self.dyadic_page_size, "dyadic_page_size", min_val=2)
        _validate_nonneg_int(self.dyadic_num_dir_inv, "dyadic_num_dir_inv")
        _validate_nonneg_int(self.dyadic_num_dir_full, "dyadic_num_dir_full")
        _validate_pos_int(self.dyadic_max_levels, "dyadic_max_levels")
        _validate_pos_int(self.dyadic_query_chunk_size, "dyadic_query_chunk_size")
        _validate_finite_float(self.obs_damping_alpha, "obs_damping_alpha", min_val=0.0, strict_min=True)
        _validate_pos_int(self.obs_block_rounds, "obs_block_rounds")
        if len(self.cache_eval_seqlens) == 0:
            raise ValueError("cache_eval_seqlens must be non-empty")
        for idx, sq in enumerate(self.cache_eval_seqlens):
            _validate_pos_int(sq, f"cache_eval_seqlens[{idx}]")
        _validate_nonneg_int(self.heal_steps, "heal_steps")
        _validate_finite_float(self.heal_lr, "heal_lr", min_val=0.0, strict_min=True)
        _validate_pos_int(self.heal_vocab_chunk_size, "heal_vocab_chunk_size")
        _validate_nonneg_int(self.seed, "seed")

    def resolve_delta_window_schedule(self, num_layers: int) -> tuple[int, ...]:
        _validate_nonneg_int(self.num_delta_layers, "num_delta_layers")
        if self.num_delta_layers > num_layers:
            raise ValueError(f"num_delta_layers={self.num_delta_layers} > num_layers={num_layers}")
        if self.num_delta_layers == 0:
            # N8: Accept default Monograph tuple or None cleanly when 0 Delta layers are requested
            if self.delta_windows is not None and len(self.delta_windows) > 0 and self.delta_windows != ((26,) * 3 + (32,) * 15):
                raise ValueError(
                    f"len(delta_windows)={len(self.delta_windows)} != num_delta_layers=0"
                )
            return ()
        if self.delta_windows is not None:
            if len(self.delta_windows) != self.num_delta_layers:
                raise ValueError(
                    f"len(delta_windows)={len(self.delta_windows)} != num_delta_layers={self.num_delta_layers}"
                )
            for idx, w in enumerate(self.delta_windows):
                _validate_pos_int(w, f"delta_windows[{idx}]")
            return tuple(int(w) for w in self.delta_windows)
        _validate_pos_int(self.delta_default_window, "delta_default_window")
        return (int(self.delta_default_window),) * self.num_delta_layers

    def make_design_d_config(self, window_size: int) -> a2d73.DesignDConfig:
        return a2d73.DesignDConfig(
            sink_tokens=int(self.delta_sink_tokens),
            window_size=int(window_size),
            chunk_size=int(self.delta_chunk_size),
            query_chunk_size=int(self.delta_query_chunk_size),
            key_chunk_size=int(self.delta_key_chunk_size),
        )

    def make_dyadic_config(self, rotary_dim: int) -> dyad73.SubquadraticDyadicConfig:
        return dyad73.SubquadraticDyadicConfig(
            sink_tokens=int(self.dyadic_sink_tokens),
            window_size=int(self.dyadic_window_size),
            page_size=int(self.dyadic_page_size),
            num_dir_inv=int(self.dyadic_num_dir_inv),
            num_dir_full=int(self.dyadic_num_dir_full),
            use_centered_outlier=bool(self.dyadic_use_centered_outlier),
            rotary_dim=int(rotary_dim),
            max_levels=int(self.dyadic_max_levels),
            query_chunk_size=int(self.dyadic_query_chunk_size),
            routing_mode="static_dyadic",
        )


def make_smoke_configs() -> tuple[Qwen2ModelConfigV73, HybridConversionConfigV73]:
    """Fast CPU/GPU `--smoke` synthetic all-attention teacher & `3 Design-D + 1 Dyadic` hybrid config."""
    m_cfg = Qwen2ModelConfigV73(
        num_layers=4,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=256,
        rms_norm_eps=1.0e-6,
        rope_theta=10_000.0,
        rotary_dim=16,
        qkv_bias=True,
        o_bias=False,
        tie_word_embeddings=True,
    )
    h_cfg = HybridConversionConfigV73(
        num_delta_layers=3,
        target_ffn_dim=96,
        ffn_mode="dp_nonuniform",
        ffn_quantum=16,
        ffn_min_width=64,
        ffn_max_width=128,
        max_consecutive_delta=None,
        delta_sink_tokens=2,
        delta_windows=(4, 6, 6),
        delta_default_window=6,
        delta_chunk_size=4,
        delta_query_chunk_size=16,
        delta_key_chunk_size=16,
        dyadic_sink_tokens=2,
        dyadic_window_size=8,
        dyadic_page_size=4,
        dyadic_num_dir_inv=0,
        dyadic_num_dir_full=2,
        dyadic_use_centered_outlier=True,
        dyadic_max_levels=8,
        dyadic_query_chunk_size=16,
        compile_fit_wv_wo=True,
        obs_damping_alpha=0.03,
        obs_block_rounds=1,
        cache_eval_seqlens=(64, 256, 1024),
        heal_steps=0,
        heal_vocab_chunk_size=64,
        seed=42,
    )
    return m_cfg, h_cfg


# ============================================================================
# SECTION 2: Exact Qwen2 Modules, Streaming Decode Cache & HF Adapter
# ============================================================================


class Qwen2RMSNormV73(nn.Module):
    """Exact HuggingFace `Qwen2RMSNorm` (FP32 variance accumulation, cast back to input dtype)."""

    def __init__(self, hidden_size: int, eps: float = 1.0e-6, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.hidden_size = _validate_pos_int(hidden_size, "hidden_size")
        self.eps = _validate_finite_float(eps, "eps", min_val=0.0, strict_min=True)
        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype
        self.weight = nn.Parameter(torch.ones((self.hidden_size,), **factory_kw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        xf = x.to(dtype=work_dtype)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return normed.to(dtype=orig_dtype) * self.weight


class Qwen2SwiGLUMLPV73(nn.Module):
    """Exact HuggingFace `Qwen2MLP` (`down_proj(silu(gate_proj(x)) * up_proj(x))`, bias-free)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = _validate_pos_int(hidden_size, "hidden_size")
        self.intermediate_size = _validate_pos_int(intermediate_size, "intermediate_size")
        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, **factory_kw)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, **factory_kw)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False, **factory_kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2ExactAttentionMixerV73(nn.Module):
    """Exact Qwen2 biased-QKV GQA causal attention mixer (0 extra parameters, exact full RoPE)."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        qkv_bias: bool = True,
        o_bias: bool = False,
        rope_theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
        query_chunk_size: int = 64,
        key_chunk_size: int = 128,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = _validate_pos_int(hidden_size, "hidden_size")
        self.num_q_heads = _validate_pos_int(num_q_heads, "num_q_heads")
        self.num_kv_heads = _validate_pos_int(num_kv_heads, "num_kv_heads")
        self.head_dim = _validate_pos_int(head_dim, "head_dim")
        if (self.num_q_heads % self.num_kv_heads) != 0:
            raise ValueError(f"num_kv_heads={self.num_kv_heads} must divide num_q_heads={self.num_q_heads}")
        self.rope_theta = _validate_finite_float(rope_theta, "rope_theta", min_val=1.0, strict_min=True)
        self.rotary_dim = self.head_dim if rotary_dim is None else _validate_pos_int(rotary_dim, "rotary_dim")
        self.query_chunk_size = _validate_pos_int(query_chunk_size, "query_chunk_size")
        self.key_chunk_size = _validate_pos_int(key_chunk_size, "key_chunk_size")
        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype
        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, self.hidden_size, bias=bool(o_bias), **factory_kw)

    def project_qkv_rope(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, t_len, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        q, k = a2d73.apply_rope_rotate_half(
            q, k, position_ids=position_ids, rope_theta=self.rope_theta, rotary_dim=self.rotary_dim
        )
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        q, k, v = self.project_qkv_rope(x, position_ids=position_ids)
        if bsz == 0 or t_len == 0:
            y = torch.zeros((bsz, t_len, self.num_q_heads, self.head_dim), device=x.device, dtype=x.dtype)
            return self.o_proj(y.reshape(bsz, t_len, self.num_q_heads * self.head_dim))
        if use_sdpa and doc_ids is None and x.dtype != torch.float64:
            q_h = q.transpose(1, 2)
            k_h = k.transpose(1, 2)
            v_h = v.transpose(1, 2)
            if self.num_q_heads != self.num_kv_heads:
                rep = self.num_q_heads // self.num_kv_heads
                k_h = k_h.repeat_interleave(rep, dim=1)
                v_h = v_h.repeat_interleave(rep, dim=1)
            y_h = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
            y = y_h.transpose(1, 2).reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype)
            return self.o_proj(y)
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        y = a2d73.exact_causal_attention_tiled(
            q,
            k,
            v,
            doc_ids=doc_ids,
            query_chunk_size=self.query_chunk_size,
            key_chunk_size=self.key_chunk_size,
            work_dtype=work_dt,
        )
        return self.o_proj(y.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))


class Qwen2DyadicPagedMixerV73(nn.Module):
    """Exact Qwen2 projections paired with cleared `SubquadraticDyadicGroupedPagedAttention`
    (`0` extra trainable parameters vs exact Qwen2 GQA)."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        qkv_bias: bool = True,
        o_bias: bool = False,
        rope_theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
        dyadic_cfg: dyad73.SubquadraticDyadicConfig | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = _validate_pos_int(hidden_size, "hidden_size")
        self.num_q_heads = _validate_pos_int(num_q_heads, "num_q_heads")
        self.num_kv_heads = _validate_pos_int(num_kv_heads, "num_kv_heads")
        self.head_dim = _validate_pos_int(head_dim, "head_dim")
        if (self.num_q_heads % self.num_kv_heads) != 0:
            raise ValueError(f"num_kv_heads={self.num_kv_heads} must divide num_q_heads={self.num_q_heads}")
        self.rope_theta = _validate_finite_float(rope_theta, "rope_theta", min_val=1.0, strict_min=True)
        self.rotary_dim = self.head_dim if rotary_dim is None else _validate_pos_int(rotary_dim, "rotary_dim")
        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype
        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), **factory_kw)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, self.hidden_size, bias=bool(o_bias), **factory_kw)
        d_cfg = dyadic_cfg if dyadic_cfg is not None else dyad73.SubquadraticDyadicConfig(
            num_dir_inv=0, num_dir_full=8, rotary_dim=self.rotary_dim
        )
        self.dyadic_attn = dyad73.SubquadraticDyadicGroupedPagedAttention(
            self.num_q_heads, self.num_kv_heads, self.head_dim, cfg=d_cfg, device=device
        )

    @classmethod
    @torch.no_grad()
    def from_exact_mixer(
        cls,
        src: Qwen2ExactAttentionMixerV73,
        dyadic_cfg: dyad73.SubquadraticDyadicConfig,
    ) -> Qwen2DyadicPagedMixerV73:
        dev = src.q_proj.weight.device
        dt = src.q_proj.weight.dtype
        out = cls(
            src.hidden_size,
            src.num_q_heads,
            src.num_kv_heads,
            src.head_dim,
            qkv_bias=(src.q_proj.bias is not None),
            o_bias=(src.o_proj.bias is not None),
            rope_theta=src.rope_theta,
            rotary_dim=src.rotary_dim,
            dyadic_cfg=dyadic_cfg,
            device=dev,
            dtype=dt,
        )
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            s_lin = getattr(src, name)
            d_lin = getattr(out, name)
            d_lin.weight.copy_(s_lin.weight)
            if s_lin.bias is not None and d_lin.bias is not None:
                d_lin.bias.copy_(s_lin.bias)
        return out

    def project_qkv_rope(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, t_len, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        q, k = a2d73.apply_rope_rotate_half(
            q, k, position_ids=position_ids, rope_theta=self.rope_theta, rotary_dim=self.rotary_dim
        )
        return q, k, v

    @torch.no_grad()
    def calibrate_from_teacher(
        self,
        x_train: torch.Tensor,
        x_val: torch.Tensor,
        *,
        doc_ids_train: torch.Tensor | None = None,
        doc_ids_val: torch.Tensor | None = None,
        position_ids_train: torch.Tensor | None = None,
        position_ids_val: torch.Tensor | None = None,
        y_val_teacher: torch.Tensor | None = None,
        sync_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run 100%-GPU zero-backprop directional basis selection + held-out MSE level calibration
        with device-native monotone non-regression rollback (0 host syncs when `sync_diagnostics=False`)."""
        q_tr, k_tr, v_tr = self.project_qkv_rope(x_train, position_ids=position_ids_train)
        q_va, k_va, v_va = self.project_qkv_rope(x_val, position_ids=position_ids_val)

        if y_val_teacher is None:
            work_dt = torch.float64 if x_val.dtype == torch.float64 else torch.float32
            y_t_head = a2d73.exact_causal_attention_tiled(
                q_va, k_va, v_va, doc_ids=doc_ids_val, work_dtype=work_dt
            )
            y_val_ref = self.o_proj(
                y_t_head.reshape(x_val.size(0), x_val.size(1), self.num_q_heads * self.head_dim).to(dtype=x_val.dtype)
            )
        else:
            y_val_ref = y_val_teacher

        if y_val_ref.numel() == 0:
            z0 = torch.zeros((), device=x_val.device, dtype=torch.float64)
            f0 = torch.zeros((), device=x_val.device, dtype=torch.bool)
            if sync_diagnostics:
                return {
                    "direction_bank": {},
                    "level_calibration": {},
                    "val_mse_before": 0.0,
                    "val_mse_after": 0.0,
                    "dyadic_accepted": False,
                }
            return {
                "direction_bank": {},
                "level_calibration": {},
                "val_mse_before_t": z0,
                "val_mse_after_t": z0,
                "dyadic_accepted_t": f0,
            }

        pre_bank = self.dyadic_attn.dir_bank.detach().clone()
        pre_beta = self.dyadic_attn.dyadic_beta.detach().clone()
        pre_bias = self.dyadic_attn.dyadic_bias.detach().clone()

        y_pre = self(x_val, doc_ids=doc_ids_val, position_ids=position_ids_val)
        mse_pre_t = ((y_pre.to(torch.float64) - y_val_ref.to(torch.float64)) ** 2).mean()

        n_cand = max(int(self.dyadic_attn.cfg.num_dir_full) + 2, int(self.dyadic_attn.cfg.num_dir_inv) + 2, 8)
        dir_diag = self.dyadic_attn.fit_direction_bank(
            q_tr, k_tr, doc_ids=doc_ids_train, n_cand_per_band=n_cand, kmeans_iters=12, max_events=128
        )
        cal_diag = self.dyadic_attn.fit_calibration(
            q_tr,
            k_tr,
            v_tr,
            q_val=q_va,
            k_val=k_va,
            v_val=v_va,
            doc_ids_train=doc_ids_train,
            doc_ids_val=doc_ids_val,
            max_train_queries=128,
            incumbent_oob_policy="reject",
        )
        y_post = self(x_val, doc_ids=doc_ids_val, position_ids=position_ids_val)
        mse_post_t = ((y_post.to(torch.float64) - y_val_ref.to(torch.float64)) ** 2).mean()

        # Pure device-native monotone accept/reject (ZERO .item() / host syncs!)
        acc_t = torch.isfinite(mse_post_t) & (mse_post_t <= mse_pre_t)
        chosen_bank = torch.where(acc_t, self.dyadic_attn.dir_bank.detach(), pre_bank)
        chosen_beta = torch.where(acc_t, self.dyadic_attn.dyadic_beta.detach(), pre_beta)
        chosen_bias = torch.where(acc_t, self.dyadic_attn.dyadic_bias.detach(), pre_bias)
        self.dyadic_attn.set_direction_bank(chosen_bank, check_finite_host=False)
        self.dyadic_attn.set_calibration_buffers(chosen_beta, chosen_bias, check_finite_host=False)
        mse_final_t = torch.where(acc_t, mse_post_t, mse_pre_t)

        if sync_diagnostics:
            return {
                "direction_bank": dir_diag,
                "level_calibration": cal_diag,
                "val_mse_before": float(mse_pre_t.item()),
                "val_mse_after": float(mse_final_t.item()),
                "dyadic_accepted": bool(acc_t.item()),
            }
        return {
            "direction_bank": dir_diag,
            "level_calibration": cal_diag,
            "val_mse_before_t": mse_pre_t,
            "val_mse_after_t": mse_final_t,
            "dyadic_accepted_t": acc_t,
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        q, k, v = self.project_qkv_rope(x, position_ids=position_ids)
        if bsz == 0 or t_len == 0:
            y = torch.zeros((bsz, t_len, self.num_q_heads, self.head_dim), device=x.device, dtype=x.dtype)
            return self.o_proj(y.reshape(bsz, t_len, self.num_q_heads * self.head_dim))
        y, _ = self.dyadic_attn(q, k, v, doc_ids=doc_ids, need_cert=False, sync_diagnostics=False)
        return self.o_proj(y.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))


@dataclass
class _DyadicStreamNodeV73:
    """Single active dyadic pyramid node held in `O(log T)` streaming decode memory."""

    prom_k: torch.Tensor  # [B, H_k, K, d]
    prom_v: torch.Tensor  # [B, H_k, K, d]
    prom_prio: torch.Tensor  # [B, H_k, K, K] (FP64)
    res_k_sum: torch.Tensor  # [B, H_k, d]
    res_v_sum: torch.Tensor  # [B, H_k, d]
    width: int


class _LayerDecodeCacheV73:
    """Exact single-document streaming decode state for one decoder layer (`exact_attn`,
    `design_d_delta`, or `dyadic_grouped_paged`).

    - `exact_attn`: exact `O(T)` dense KV cache.
    - `design_d_delta`: strictly `O(1)` recurrent state `(U, J, B_st)` + `S` sinks + `W`-token ring buffer.
    - `dyadic_grouped_paged`: strictly `O(log T)` redundant-binary-counter dyadic node stack
      (`<= 3` nodes/level) + `S` sinks + `(W + P)`-token ring buffer — ZERO growing dense KV cache!
    """

    def __init__(
        self,
        mode: Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"],
        *,
        bsz: int,
        num_kv_heads: int,
        head_dim: int,
        max_seqlen: int,
        device: torch.device,
        kv_dtype: torch.dtype,
        state_dtype: torch.dtype,
        window_size: int = 0,
        sink_tokens: int = 0,
        page_size: int = 0,
    ) -> None:
        self.mode = mode
        self.bsz = bsz
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seqlen = max_seqlen
        self.pos: int = 0
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self.page_size = page_size
        self.kv_dtype = kv_dtype
        self.state_dtype = state_dtype
        self.dyadic_levels: list[list[_DyadicStreamNodeV73]] = []
        self.n_pages_built: int = 0

        if mode == "design_d_delta":
            self.sinks_k: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, sink_tokens, head_dim), device=device, dtype=kv_dtype
            )
            self.sinks_v: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, sink_tokens, head_dim), device=device, dtype=kv_dtype
            )
            self.win_k: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, window_size, head_dim), device=device, dtype=kv_dtype
            )
            self.win_v: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, window_size, head_dim), device=device, dtype=kv_dtype
            )
            self.u_st: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, head_dim + 1), device=device, dtype=state_dtype
            )
            self.j_st: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, head_dim + 1), device=device, dtype=state_dtype
            )
            self.b_st: torch.Tensor | None = torch.zeros(
                (bsz, num_kv_heads, head_dim + 1, head_dim), device=device, dtype=state_dtype
            )
            self.k_cache: torch.Tensor | None = None
            self.v_cache: torch.Tensor | None = None
        elif mode == "dyadic_grouped_paged":
            ring_len = window_size + page_size
            self.sinks_k = torch.zeros((bsz, num_kv_heads, sink_tokens, head_dim), device=device, dtype=kv_dtype)
            self.sinks_v = torch.zeros((bsz, num_kv_heads, sink_tokens, head_dim), device=device, dtype=kv_dtype)
            self.win_k = torch.zeros((bsz, num_kv_heads, ring_len, head_dim), device=device, dtype=kv_dtype)
            self.win_v = torch.zeros((bsz, num_kv_heads, ring_len, head_dim), device=device, dtype=kv_dtype)
            self.u_st = None
            self.j_st = None
            self.b_st = None
            self.k_cache = None
            self.v_cache = None
        else:
            self.k_cache = torch.zeros((bsz, num_kv_heads, max_seqlen, head_dim), device=device, dtype=kv_dtype)
            self.v_cache = torch.zeros((bsz, num_kv_heads, max_seqlen, head_dim), device=device, dtype=kv_dtype)
            self.sinks_k = None
            self.sinks_v = None
            self.win_k = None
            self.win_v = None
            self.u_st = None
            self.j_st = None
            self.b_st = None

    def active_storage_bytes(self) -> int:
        """Exact deduplicated byte count of ALL live tensors retained in this layer cache."""
        seen: set[tuple[int, int]] = set()
        total = 0

        def _add(t: torch.Tensor | None) -> None:
            nonlocal total
            if t is None:
                return
            if t.device.type == "meta":
                key = (id(t), 0)
            else:
                st = t.untyped_storage()
                key = (int(st.data_ptr()), int(st.nbytes()))
            if key not in seen:
                seen.add(key)
                total += int(t.numel()) * int(t.element_size())

        for attr in ("sinks_k", "sinks_v", "win_k", "win_v", "u_st", "j_st", "b_st", "k_cache", "v_cache"):
            _add(getattr(self, attr, None))
        for nodes_l in self.dyadic_levels:
            for nd in nodes_l:
                _add(nd.prom_k)
                _add(nd.prom_v)
                _add(nd.prom_prio)
                _add(nd.res_k_sum)
                _add(nd.res_v_sum)
        return total


def measure_decode_cache_storage_bytes(caches: Sequence[_LayerDecodeCacheV73]) -> int:
    """Exact live retained byte footprint across all layers in a streaming decode cache."""
    return sum(c.active_storage_bytes() for c in caches)


def _count_active_streaming_dyadic_nodes(seqlen: int, *, sink_tokens: int, window_size: int, page_size: int) -> int:
    """Exact number of live nodes in the redundant-binary-counter dyadic stack at sequence length `T`."""
    n_pages = max(0, seqlen - (window_size + sink_tokens)) // page_size
    n_nodes = 0
    n_cur = n_pages
    while n_cur > 0:
        older = max(0, n_cur - 2) // 2
        n_nodes += n_cur - 2 * older
        n_cur = older
    return n_nodes


@torch.no_grad()
def _design_d_streaming_step(
    mixer: a2d73.DesignDAttnToDeltaMixerV73,
    x_t: torch.Tensor,
    cache: _LayerDecodeCacheV73,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact `O(1)` streaming single-token decode step algebraically identical to full-sequence
    `DesignDAttnToDeltaMixerV73.forward` (verified `< 1e-12` in FP64)."""
    t = cache.pos
    bsz = int(x_t.size(0))
    dev = x_t.device
    h_q = mixer.num_q_heads
    h_k = mixer.num_kv_heads
    d = mixer.head_dim
    rep = h_q // h_k
    wd = torch.float64 if x_t.dtype == torch.float64 else torch.float32
    pos_t = (
        torch.full((bsz, 1), t, device=dev, dtype=torch.long)
        if position_ids is None
        else position_ids.to(device=dev, dtype=torch.long)
    )

    q_t, k_t, v_t = mixer._project_qkv_rope(x_t, position_ids=pos_t)  # [B, 1, H, d]
    q_h = q_t[:, 0].to(dtype=wd)  # [B, H_q, d]
    k_h = k_t[:, 0]  # [B, H_k, d]
    v_h = v_t[:, 0]  # [B, H_k, d]

    s_cnt = mixer.cfg.sink_tokens
    w_len = mixer.cfg.window_size
    assert cache.sinks_k is not None and cache.sinks_v is not None
    assert cache.win_k is not None and cache.win_v is not None
    assert cache.u_st is not None and cache.j_st is not None and cache.b_st is not None

    # 1. Delayed eviction: if t >= S + W, evict token j = t - W (currently in ring slot t % W) into O(1) state!
    has_rem = t >= (s_cnt + w_len)
    if has_rem:
        ev_slot = t % w_len
        k_ev = cache.win_k[:, :, ev_slot, :].to(dtype=wd)  # [B, H_k, d]
        v_ev = cache.win_v[:, :, ev_slot, :].to(dtype=wd)  # [B, H_k, d]
        ones_ev = torch.ones((bsz, h_k, 1), device=dev, dtype=wd)
        v_bar = torch.cat((v_ev, ones_ev), dim=-1)  # [B, H_k, d+1]

        lam = mixer.decay_lambda.to(device=dev, dtype=wd)  # [H_k]
        a = torch.exp(-lam).view(1, h_k, 1)  # [1, H_k, 1]
        beta = mixer.write_beta.to(device=dev, dtype=wd).view(1, h_k, 1, 1)  # [1, H_k, 1, 1]
        d_norm = torch.sqrt((k_ev * k_ev).sum(dim=-1, keepdim=True) + float(mixer.cfg.key_norm_eps))  # [B, H_k, 1]
        u_ev = k_ev / d_norm  # [B, H_k, d]

        u_prev = cache.u_st
        cache.u_st = a * u_prev + v_bar
        cache.j_st = a * (cache.j_st + u_prev)
        # Rescaled Householder step: B_t = a * B_{t-1} * (I - beta u u^T) + D_j v_bar u^T
        b_u = torch.einsum("bhmd,bhd->bhm", cache.b_st, u_ev)  # [B, H_k, d+1]
        b_dec = a.unsqueeze(-1) * (cache.b_st - beta * b_u.unsqueeze(-1) * u_ev.unsqueeze(-2))
        cache.b_st = b_dec + (d_norm.unsqueeze(-1) * v_bar.unsqueeze(-1)) * u_ev.unsqueeze(-2)

    # 2. Write current token into sinks (if t < S) and ring slot t % W
    if t < s_cnt:
        cache.sinks_k[:, :, t, :].copy_(k_h)
        cache.sinks_v[:, :, t, :].copy_(v_h)
    cache.win_k[:, :, t % w_len, :].copy_(k_h)
    cache.win_v[:, :, t % w_len, :].copy_(v_h)
    cache.pos = t + 1

    # 3. Exact local + disjoint sink attention
    n_loc = min(t + 1, w_len)
    k_loc = cache.win_k[:, :, :n_loc, :].to(dtype=wd)
    v_loc = cache.win_v[:, :, :n_loc, :].to(dtype=wd)
    n_sink_disj = min(max(0, t + 1 - w_len), s_cnt)
    if n_sink_disj > 0:
        k_e = torch.cat((k_loc, cache.sinks_k[:, :, :n_sink_disj, :].to(dtype=wd)), dim=2)
        v_e_tok = torch.cat((v_loc, cache.sinks_v[:, :, :n_sink_disj, :].to(dtype=wd)), dim=2)
    else:
        k_e = k_loc
        v_e_tok = v_loc

    scale = 1.0 / math.sqrt(float(d))
    if rep > 1:
        k_e_hq = k_e.repeat_interleave(rep, dim=1)
        v_e_hq = v_e_tok.repeat_interleave(rep, dim=1)
    else:
        k_e_hq = k_e
        v_e_hq = v_e_tok
    sc = torch.einsum("bhd,bhnd->bhn", q_h, k_e_hq) * scale  # [B, H_q, N_e]
    m_e = sc.amax(dim=-1)  # [B, H_q]
    exp_e = torch.exp(sc - m_e.unsqueeze(-1))
    z_e = exp_e.sum(dim=-1)  # [B, H_q]
    log_z_e_c = torch.log(z_e)
    w_e = exp_e / z_e.unsqueeze(-1)
    y_e = torch.einsum("bhn,bhnd->bhd", w_e, v_e_hq)  # [B, H_q, d]

    if has_rem:
        u_hq = cache.u_st.repeat_interleave(rep, dim=1) if rep > 1 else cache.u_st
        j_hq = cache.j_st.repeat_interleave(rep, dim=1) if rep > 1 else cache.j_st
        b_hq = cache.b_st.repeat_interleave(rep, dim=1) if rep > 1 else cache.b_st
        lam_hq = mixer.decay_lambda.to(device=dev, dtype=wd).repeat_interleave(rep).view(1, h_q, 1)
        c_val = u_hq[..., -1]  # [B, H_q]
        mu_v = u_hq[..., :d] / c_val.unsqueeze(-1)
        bq = torch.einsum("bhmd,bhd->bhm", b_hq, q_h) * scale
        g_full = (bq + lam_hq * j_hq) / c_val.unsqueeze(-1)
        g_v, g_1 = g_full[..., :d], g_full[..., -1]
        log_c = torch.log(c_val)

        sy = mixer.slope_y.to(device=dev, dtype=wd).view(1, h_q, 1)
        sz = mixer.slope_z.to(device=dev, dtype=wd).view(1, h_q)
        bz = mixer.bias_z.to(device=dev, dtype=wd).view(1, h_q)
        r_hat = mu_v + sy * (g_v - mu_v * g_1.unsqueeze(-1))
        delta_l = (sz * g_1 - m_e) + (log_c + bz - log_z_e_c)
        rho, omr = a2d73._stable_two_sided_sigmoid_pair(delta_l)
        y_out = omr.unsqueeze(-1) * y_e + rho.unsqueeze(-1) * r_hat
    else:
        y_out = y_e

    return mixer.o_proj(y_out.reshape(bsz, 1, h_q * d).to(dtype=x_t.dtype))


@torch.no_grad()
def _exact_attn_streaming_step(
    mixer: Qwen2ExactAttentionMixerV73,
    x_t: torch.Tensor,
    cache: _LayerDecodeCacheV73,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact single-token KV-cached decode step for dense attention layers."""
    t = cache.pos
    if t >= cache.max_seqlen:
        raise ValueError(f"Decode cache overflow: pos={t} >= max_seqlen={cache.max_seqlen}")
    bsz = int(x_t.size(0))
    dev = x_t.device
    h_q = mixer.num_q_heads
    h_k = mixer.num_kv_heads
    d = mixer.head_dim
    rep = h_q // h_k
    wd = torch.float64 if x_t.dtype == torch.float64 else torch.float32
    pos_t = (
        torch.full((bsz, 1), t, device=dev, dtype=torch.long)
        if position_ids is None
        else position_ids.to(device=dev, dtype=torch.long)
    )

    q_t, k_t, v_t = mixer.project_qkv_rope(x_t, position_ids=pos_t)  # [B, 1, H, d]
    assert cache.k_cache is not None and cache.v_cache is not None
    cache.k_cache[:, :, t, :].copy_(k_t[:, 0])
    cache.v_cache[:, :, t, :].copy_(v_t[:, 0])
    cache.pos = t + 1

    q_h = q_t[:, 0].to(dtype=wd)  # [B, H_q, d]
    k_all = cache.k_cache[:, :, : t + 1, :].to(dtype=wd)  # [B, H_k, t+1, d]
    v_all = cache.v_cache[:, :, : t + 1, :].to(dtype=wd)
    if rep > 1:
        k_all = k_all.repeat_interleave(rep, dim=1)
        v_all = v_all.repeat_interleave(rep, dim=1)
    scale = 1.0 / math.sqrt(float(d))
    sc = torch.einsum("bhd,bhnd->bhn", q_h, k_all) * scale
    w = torch.softmax(sc, dim=-1)
    y = torch.einsum("bhn,bhnd->bhd", w, v_all)
    return mixer.o_proj(y.reshape(bsz, 1, h_q * d).to(dtype=x_t.dtype))


@torch.no_grad()
def _build_dyadic_leaf_node_stream(
    k_page: torch.Tensor,
    v_page: torch.Tensor,
    dir_bank: torch.Tensor,
    cfg: dyad73.SubquadraticDyadicConfig,
    work_dt: torch.dtype,
) -> _DyadicStreamNodeV73:
    """Build one exact streaming dyadic leaf node from `[B, H_k, P, d]` (matching `build_dyadic_tree`).

    Stores promoted singleton keys/values losslessly in `k_page.dtype` (`BF16`/`FP32`/`FP64`, cutting
    promoted BF16 node storage in half with `0.0` numerical change!) and residual sums in `work_dt`."""
    bsz, h_k, p_sz, d = k_page.shape
    dev = k_page.device
    kv_dt = k_page.dtype
    k_tot = cfg.k_total
    k_dir = cfg.k_dir
    k_w = k_page.to(dtype=work_dt)
    v_w = v_page.to(dtype=work_dt)
    if k_tot == 0:
        emp_k = torch.empty((bsz, h_k, 0, d), device=dev, dtype=kv_dt)
        emp_v = torch.empty((bsz, h_k, 0, d), device=dev, dtype=kv_dt)
        emp_p = torch.empty((bsz, h_k, 0, 0), device=dev, dtype=torch.float64)
        return _DyadicStreamNodeV73(emp_k, emp_v, emp_p, k_w.sum(dim=2), v_w.sum(dim=2), p_sz)

    k64 = k_page.to(dtype=torch.float64)
    prio_parts: list[torch.Tensor] = []
    if cfg.use_centered_outlier:
        k_ref = k64[:, :, :1, :]
        d_ref = k64 - k_ref
        d_ref_mean = dyad73._fixed_tree_sum_last(d_ref.transpose(-2, -1)).unsqueeze(-2) / float(p_sz)
        d_cent = d_ref - d_ref_mean
        f0 = dyad73._fixed_tree_sum_last(d_cent * d_cent).unsqueeze(-1)  # [B, H_k, P, 1]
        prio_parts.append(f0)
    if k_dir > 0:
        dir64 = dir_bank.detach().to(device=dev, dtype=torch.float64)
        f_dir = dyad73._fixed_tree_sum_last(k64.unsqueeze(-2) * dir64.view(1, h_k, 1, k_dir, d))
        prio_parts.append(f_dir)
    prio = torch.cat(prio_parts, dim=-1)  # [B, H_k, P, K]
    prio = torch.where(torch.isfinite(prio), prio, torch.full_like(prio, -1.0e300))

    chosen_loc4, is_prom4 = dyad73._select_k_promoted_deterministic(prio.unsqueeze(2), k_tot)
    chosen_loc = chosen_loc4.squeeze(2)  # [B, H_k, K]
    is_res = (~is_prom4.squeeze(2)).unsqueeze(-1).to(dtype=work_dt)  # [B, H_k, P, 1]

    prom_k = k_page.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, d))
    prom_v = v_page.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, d))
    prom_prio = prio.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, k_tot))
    res_k_sum = (k_w * is_res).sum(dim=2)
    res_v_sum = (v_w * is_res).sum(dim=2)
    return _DyadicStreamNodeV73(prom_k, prom_v, prom_prio, res_k_sum, res_v_sum, p_sz)


@torch.no_grad()
def _merge_dyadic_nodes_stream(
    left: _DyadicStreamNodeV73,
    right: _DyadicStreamNodeV73,
    k_tot: int,
    work_dt: torch.dtype,
) -> _DyadicStreamNodeV73:
    """Exact `O(1)` hierarchical merge of two adjacent streaming dyadic nodes (`residual_merge`)."""
    w_new = left.width + right.width
    if k_tot == 0:
        return _DyadicStreamNodeV73(
            left.prom_k,
            left.prom_v,
            left.prom_prio,
            left.res_k_sum + right.res_k_sum,
            left.res_v_sum + right.res_v_sum,
            w_new,
        )
    cand_k = torch.cat((left.prom_k, right.prom_k), dim=2)  # [B, H_k, 2K, d] in kv_dt
    cand_v = torch.cat((left.prom_v, right.prom_v), dim=2)
    cand_prio = torch.cat((left.prom_prio, right.prom_prio), dim=2)  # [B, H_k, 2K, K]
    bsz, h_k, _two_k, d = cand_k.shape
    chosen_loc4, is_prom4 = dyad73._select_k_promoted_deterministic(cand_prio.unsqueeze(2), k_tot)
    chosen_loc = chosen_loc4.squeeze(2)
    is_dem = (~is_prom4.squeeze(2)).unsqueeze(-1).to(dtype=work_dt)

    prom_k = cand_k.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, d))
    prom_v = cand_v.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, d))
    prom_prio = cand_prio.gather(2, chosen_loc.unsqueeze(-1).expand(bsz, h_k, k_tot, k_tot))
    res_k_sum = left.res_k_sum + right.res_k_sum + (cand_k.to(dtype=work_dt) * is_dem).sum(dim=2)
    res_v_sum = left.res_v_sum + right.res_v_sum + (cand_v.to(dtype=work_dt) * is_dem).sum(dim=2)
    return _DyadicStreamNodeV73(prom_k, prom_v, prom_prio, res_k_sum, res_v_sum, w_new)


@torch.no_grad()
def _dyadic_paged_streaming_step(
    mixer: Qwen2DyadicPagedMixerV73,
    x_t: torch.Tensor,
    cache: _LayerDecodeCacheV73,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact `O(log T)` streaming single-token decode step algebraically identical to full-sequence
    `Qwen2DyadicPagedMixerV73.forward` (verified `< 1e-12` FP64 across multi-level dyadic merges)."""
    cfg = mixer.dyadic_attn.cfg
    if cfg.routing_mode != "static_dyadic":
        raise ValueError(f"Streaming dyadic cache supports routing_mode='static_dyadic', got {cfg.routing_mode!r}")
    t = cache.pos
    bsz = int(x_t.size(0))
    dev = x_t.device
    h_q = mixer.num_q_heads
    h_k = mixer.num_kv_heads
    d = mixer.head_dim
    rep = h_q // h_k
    wd = torch.float64 if x_t.dtype == torch.float64 else torch.float32
    pos_t = (
        torch.full((bsz, 1), t, device=dev, dtype=torch.long)
        if position_ids is None
        else position_ids.to(device=dev, dtype=torch.long)
    )

    q_t, k_t, v_t = mixer.project_qkv_rope(x_t, position_ids=pos_t)  # [B, 1, H, d]
    q_h = q_t[:, 0].to(dtype=wd) * (1.0 / math.sqrt(float(d)))  # [B, H_q, d]
    k_h = k_t[:, 0]  # [B, H_k, d]
    v_h = v_t[:, 0]  # [B, H_k, d]

    s_cnt = cfg.sink_tokens
    w_len = cfg.window_size
    p_sz = cfg.page_size
    k_tot = cfg.k_total
    ring_len = w_len + p_sz
    assert cache.sinks_k is not None and cache.sinks_v is not None
    assert cache.win_k is not None and cache.win_v is not None

    # 1. Write current token to sinks (if t < S) and (W + P)-token ring buffer
    if t < s_cnt:
        cache.sinks_k[:, :, t, :].copy_(k_h)
        cache.sinks_v[:, :, t, :].copy_(v_h)
    cache.win_k[:, :, t % ring_len, :].copy_(k_h)
    cache.win_v[:, :, t % ring_len, :].copy_(v_h)
    cache.pos = t + 1
    doc_len = t + 1

    # 2. If a new P-token remote leaf page just completed, build & carry-merge into O(log T) dyadic stack!
    n_pages = max(0, doc_len - (w_len + s_cnt)) // p_sz
    while cache.n_pages_built < n_pages:
        p_start = s_cnt + cache.n_pages_built * p_sz
        p_slots = (torch.arange(p_sz, device=dev, dtype=torch.long) + p_start) % ring_len
        k_pg = cache.win_k.index_select(2, p_slots)
        v_pg = cache.win_v.index_select(2, p_slots)
        leaf = _build_dyadic_leaf_node_stream(k_pg, v_pg, mixer.dyadic_attn.dir_bank, cfg, wd)
        if not cache.dyadic_levels:
            cache.dyadic_levels.append([])
        cache.dyadic_levels[0].append(leaf)
        lvl = 0
        while len(cache.dyadic_levels[lvl]) == 4:
            if lvl + 1 >= cfg.max_levels:
                raise ValueError(
                    f"Streaming dyadic depth exceeded cfg.max_levels={cfg.max_levels} at pos={t}"
                )
            left_n = cache.dyadic_levels[lvl].pop(0)
            right_n = cache.dyadic_levels[lvl].pop(0)
            parent_n = _merge_dyadic_nodes_stream(left_n, right_n, k_tot, wd)
            if lvl + 1 >= len(cache.dyadic_levels):
                cache.dyadic_levels.append([])
            cache.dyadic_levels[lvl + 1].append(parent_n)
            lvl += 1
        cache.n_pages_built += 1

    # 3. Assemble exact sinks + exact local/partial tokens (100% pure device-native arange!)
    n_sinks = min(max(0, doc_len - w_len), s_cnt)
    rem_end = (s_cnt + n_pages * p_sz) if n_pages > 0 else n_sinks
    loc_slots = torch.arange(rem_end, doc_len, device=dev, dtype=torch.long) % ring_len
    k_loc = cache.win_k.index_select(2, loc_slots).to(dtype=wd)
    v_loc = cache.win_v.index_select(2, loc_slots).to(dtype=wd)
    if n_sinks > 0:
        k_ex = torch.cat((cache.sinks_k[:, :, :n_sinks, :].to(dtype=wd), k_loc), dim=2)
        v_ex = torch.cat((cache.sinks_v[:, :, :n_sinks, :].to(dtype=wd), v_loc), dim=2)
    else:
        k_ex = k_loc
        v_ex = v_loc

    k_ex_hq = k_ex.repeat_interleave(rep, dim=1) if rep > 1 else k_ex
    v_ex_hq = v_ex.repeat_interleave(rep, dim=1) if rep > 1 else v_ex
    sc_parts: list[torch.Tensor] = [torch.einsum("bhd,bhnd->bhn", q_h, k_ex_hq)]
    mult_parts: list[torch.Tensor] = [torch.ones((1, 1, k_ex_hq.size(2)), device=dev, dtype=wd)]
    v_parts: list[torch.Tensor] = [v_ex_hq]

    # 4. Append all active O(log T) dyadic nodes with exact calibrated residual scores & multiplicities
    beta_buf = mixer.dyadic_attn.dyadic_beta.to(device=dev, dtype=wd)
    bias_buf = mixer.dyadic_attn.dyadic_bias.to(device=dev, dtype=wd)
    for lvl, nodes_l in enumerate(cache.dyadic_levels):
        if not nodes_l:
            continue
        lvl_c = min(lvl, cfg.max_levels - 1)
        b_l = beta_buf[:, lvl_c].view(1, h_q, 1)
        o_l = bias_buf[:, lvl_c].view(1, h_q, 1)
        for nd in nodes_l:
            n_res = nd.width - k_tot
            res_km = (nd.res_k_sum / float(n_res)).unsqueeze(2)  # [B, H_k, 1, d]
            res_vm = (nd.res_v_sum / float(n_res)).unsqueeze(2)
            nk = torch.cat((nd.prom_k.to(dtype=wd), res_km), dim=2) if k_tot > 0 else res_km  # [B, H_k, K+1, d]
            nv = torch.cat((nd.prom_v.to(dtype=wd), res_vm), dim=2) if k_tot > 0 else res_vm
            nk_hq = nk.repeat_interleave(rep, dim=1) if rep > 1 else nk
            nv_hq = nv.repeat_interleave(rep, dim=1) if rep > 1 else nv
            raw_sc = torch.einsum("bhd,bhnd->bhn", q_h, nk_hq)  # [B, H_q, K+1]
            if n_res > 1:
                a_res = b_l * raw_sc[:, :, -1:] + o_l
                sc_nd = torch.cat((raw_sc[:, :, :-1], a_res), dim=-1) if k_tot > 0 else a_res
            else:
                sc_nd = raw_sc
            if k_tot > 0:
                m_vec = torch.cat(
                    (
                        torch.ones((1, 1, k_tot), device=dev, dtype=wd),
                        torch.full((1, 1, 1), float(n_res), device=dev, dtype=wd),
                    ),
                    dim=-1,
                )
            else:
                m_vec = torch.full((1, 1, 1), float(n_res), device=dev, dtype=wd)
            sc_parts.append(sc_nd)
            mult_parts.append(m_vec)
            v_parts.append(nv_hq)

    sc_all = torch.cat(sc_parts, dim=-1)  # [B, H_q, N_g]
    mult_all = torch.cat(mult_parts, dim=-1)  # [1, 1, N_g]
    v_all = torch.cat(v_parts, dim=2)  # [B, H_q, N_g, d]
    m_max = sc_all.amax(dim=-1, keepdim=True)
    w_raw = mult_all * torch.exp(sc_all - m_max)
    w_norm = w_raw / w_raw.sum(dim=-1, keepdim=True)
    y_out = torch.einsum("bhn,bhnd->bhd", w_norm, v_all)
    return mixer.o_proj(y_out.reshape(bsz, 1, h_q * d).to(dtype=x_t.dtype))


class Qwen2HybridDecoderLayerV73(nn.Module):
    """Single Qwen2 / Chord v7.3 Hybrid Decoder Layer supporting `exact_attn`, `design_d_delta`,
    or `dyadic_grouped_paged` mixers with exact residual pre-RMSNorm + SwiGLU MLP."""

    def __init__(
        self,
        cfg: Qwen2ModelConfigV73,
        *,
        intermediate_size: int | None = None,
        mixer_mode: Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"] = "exact_attn",
        design_d_cfg: a2d73.DesignDConfig | None = None,
        dyadic_cfg: dyad73.SubquadraticDyadicConfig | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        ffn_dim = cfg.intermediate_size if intermediate_size is None else _validate_pos_int(intermediate_size, "intermediate_size")
        self.mixer_mode: Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"] = mixer_mode
        self.input_layernorm = Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=device, dtype=dtype)
        if mixer_mode == "exact_attn":
            self.self_attn: nn.Module = Qwen2ExactAttentionMixerV73(
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                qkv_bias=cfg.qkv_bias,
                o_bias=cfg.o_bias,
                rope_theta=cfg.rope_theta,
                rotary_dim=cfg.rotary_dim,
                device=device,
                dtype=dtype,
            )
        elif mixer_mode == "design_d_delta":
            self.self_attn = a2d73.DesignDAttnToDeltaMixerV73(
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                qkv_bias=cfg.qkv_bias,
                o_bias=cfg.o_bias,
                rope_theta=cfg.rope_theta,
                rotary_dim=cfg.rotary_dim,
                cfg=design_d_cfg,
                device=device,
                dtype=dtype,
            )
        elif mixer_mode == "dyadic_grouped_paged":
            self.self_attn = Qwen2DyadicPagedMixerV73(
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                qkv_bias=cfg.qkv_bias,
                o_bias=cfg.o_bias,
                rope_theta=cfg.rope_theta,
                rotary_dim=cfg.rotary_dim,
                dyadic_cfg=dyadic_cfg,
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"Unsupported mixer_mode={mixer_mode!r}")
        self.post_attention_layernorm = Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=device, dtype=dtype)
        self.mlp = Qwen2SwiGLUMLPV73(cfg.hidden_size, ffn_dim, device=device, dtype=dtype)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        x_a = self.input_layernorm(h)
        if isinstance(self.self_attn, Qwen2ExactAttentionMixerV73):
            a_out = self.self_attn(x_a, doc_ids=doc_ids, position_ids=position_ids, use_sdpa=use_sdpa)
        else:
            a_out = self.self_attn(x_a, doc_ids=doc_ids, position_ids=position_ids)
        h_mid = h + a_out
        return h_mid + self.mlp(self.post_attention_layernorm(h_mid))

    @torch.no_grad()
    def decode_step(
        self,
        h_t: torch.Tensor,
        cache: _LayerDecodeCacheV73,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_a = self.input_layernorm(h_t)
        if isinstance(self.self_attn, a2d73.DesignDAttnToDeltaMixerV73):
            a_out = _design_d_streaming_step(self.self_attn, x_a, cache, position_ids=position_ids)
        elif isinstance(self.self_attn, Qwen2DyadicPagedMixerV73):
            a_out = _dyadic_paged_streaming_step(self.self_attn, x_a, cache, position_ids=position_ids)
        elif isinstance(self.self_attn, Qwen2ExactAttentionMixerV73):
            a_out = _exact_attn_streaming_step(self.self_attn, x_a, cache, position_ids=position_ids)
        else:
            raise TypeError(f"Unsupported mixer type: {type(self.self_attn).__name__}")
        h_mid = h_t + a_out
        return h_mid + self.mlp(self.post_attention_layernorm(h_mid))


def _prepare_doc_and_position_ids(
    bsz: int,
    t_len: int,
    device: torch.device,
    *,
    doc_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Build pure-device `(eff_doc_ids, position_ids, valid_mask_bool)` with ZERO host syncs.

    B4: Resets RoPE `position_ids` to `0 .. L_doc - 1` at every document/segment boundary so
    packed multi-document sequences match standalone single-document streaming decode bit-for-bit
    even under full-RoPE Dyadic directional promotion! Supports contiguous left- and right-padding.
    """
    mask_b: torch.Tensor | None = None
    if attention_mask is not None:
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (bsz, t_len):
            raise ValueError(
                f"attention_mask must have shape ({bsz}, {t_len}), got {tuple(attention_mask.shape)}"
            )
        mask_b = attention_mask.to(device=device).ne(0)

    if doc_ids is not None:
        if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, t_len):
            raise ValueError(f"doc_ids must have shape ({bsz}, {t_len}), got {tuple(doc_ids.shape)}")
        doc_l = doc_ids.to(device=device, dtype=torch.long)
    else:
        doc_l = None

    if mask_b is None and doc_l is None:
        return None, None, None

    if t_len == 0:
        emp_l = torch.empty((bsz, 0), device=device, dtype=torch.long)
        return emp_l, emp_l, mask_b

    # Segment boundary whenever either doc_ids or attention_mask changes
    if t_len > 1:
        chg_b = torch.zeros((bsz, t_len - 1), device=device, dtype=torch.bool)
        if mask_b is not None:
            chg_b = chg_b | (mask_b[:, 1:] != mask_b[:, :-1])
        if doc_l is not None:
            chg_b = chg_b | (doc_l[:, 1:] != doc_l[:, :-1])
        eff_doc = torch.cat(
            (torch.zeros((bsz, 1), device=device, dtype=torch.long), chg_b.to(dtype=torch.long).cumsum(dim=1)),
            dim=1,
        )
    else:
        eff_doc = torch.zeros((bsz, 1), device=device, dtype=torch.long)

    # Exact document-local RoPE positions: 0 .. L_seg - 1 inside every packed doc / unpadded span!
    seg_s, _, _ = a2d73.compute_segment_bounds(eff_doc, bsz, t_len, device)
    pos_ids = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0) - seg_s
    return eff_doc, pos_ids, mask_b


class Qwen2HybridModelV73(nn.Module):
    """Standalone Qwen2 / Chord v7.3 All-Attention or Hybrid (`Design-D` + `Dyadic`) Causal LM."""

    def __init__(
        self,
        cfg: Qwen2ModelConfigV73,
        *,
        ffn_widths: Sequence[int] | None = None,
        layer_modes: Sequence[Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"]] | None = None,
        design_d_cfgs: Sequence[a2d73.DesignDConfig | None] | None = None,
        dyadic_cfg: dyad73.SubquadraticDyadicConfig | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        l_cnt = cfg.num_layers
        if ffn_widths is None:
            widths = [cfg.intermediate_size] * l_cnt
        else:
            if len(ffn_widths) != l_cnt:
                raise ValueError(f"len(ffn_widths)={len(ffn_widths)} != num_layers={l_cnt}")
            widths = [_validate_pos_int(w, f"ffn_widths[{i}]") for i, w in enumerate(ffn_widths)]
        if layer_modes is None:
            modes: list[Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"]] = ["exact_attn"] * l_cnt
        else:
            if len(layer_modes) != l_cnt:
                raise ValueError(f"len(layer_modes)={len(layer_modes)} != num_layers={l_cnt}")
            modes = list(layer_modes)
        dd_cfgs = [None] * l_cnt if design_d_cfgs is None else list(design_d_cfgs)
        if len(dd_cfgs) != l_cnt:
            raise ValueError(f"len(design_d_cfgs)={len(dd_cfgs)} != num_layers={l_cnt}")

        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, **factory_kw)
        self.layers = nn.ModuleList(
            [
                Qwen2HybridDecoderLayerV73(
                    cfg,
                    intermediate_size=widths[i],
                    mixer_mode=modes[i],
                    design_d_cfg=dd_cfgs[i],
                    dyadic_cfg=dyadic_cfg,
                    device=device,
                    dtype=dtype,
                )
                for i in range(l_cnt)
            ]
        )
        self.norm = Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=device, dtype=dtype)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, **factory_kw)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.use_sdpa: bool = False

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got {tuple(input_ids.shape)}")
        bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
        dev = self.embed_tokens.weight.device
        ids_d = input_ids.to(device=dev, dtype=torch.long)
        eff_doc, pos_ids, mask_b = _prepare_doc_and_position_ids(
            bsz, t_len, dev, doc_ids=doc_ids, attention_mask=attention_mask
        )
        h = self.embed_tokens(ids_d)
        if mask_b is not None:
            h = torch.where(mask_b.unsqueeze(-1), h, torch.zeros_like(h))
        for layer in self.layers:
            h = layer(h, doc_ids=eff_doc, position_ids=pos_ids, use_sdpa=self.use_sdpa)
        return self.norm(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids, doc_ids=doc_ids, attention_mask=attention_mask))

    def init_decode_caches(self, bsz: int, max_seqlen: int) -> list[_LayerDecodeCacheV73]:
        dev = self.embed_tokens.weight.device
        kv_dt = self.embed_tokens.weight.dtype
        st_dt = torch.float64 if kv_dt == torch.float64 else torch.float32
        caches: list[_LayerDecodeCacheV73] = []
        for layer in self.layers:
            assert isinstance(layer, Qwen2HybridDecoderLayerV73)
            if isinstance(layer.self_attn, a2d73.DesignDAttnToDeltaMixerV73):
                caches.append(
                    _LayerDecodeCacheV73(
                        "design_d_delta",
                        bsz=bsz,
                        num_kv_heads=self.cfg.num_kv_heads,
                        head_dim=self.cfg.head_dim,
                        max_seqlen=max_seqlen,
                        device=dev,
                        kv_dtype=kv_dt,
                        state_dtype=st_dt,
                        window_size=layer.self_attn.cfg.window_size,
                        sink_tokens=layer.self_attn.cfg.sink_tokens,
                    )
                )
            elif isinstance(layer.self_attn, Qwen2DyadicPagedMixerV73):
                dcfg = layer.self_attn.dyadic_attn.cfg
                caches.append(
                    _LayerDecodeCacheV73(
                        "dyadic_grouped_paged",
                        bsz=bsz,
                        num_kv_heads=self.cfg.num_kv_heads,
                        head_dim=self.cfg.head_dim,
                        max_seqlen=max_seqlen,
                        device=dev,
                        kv_dtype=kv_dt,
                        state_dtype=st_dt,
                        window_size=dcfg.window_size,
                        sink_tokens=dcfg.sink_tokens,
                        page_size=dcfg.page_size,
                    )
                )
            else:
                caches.append(
                    _LayerDecodeCacheV73(
                        "exact_attn",
                        bsz=bsz,
                        num_kv_heads=self.cfg.num_kv_heads,
                        head_dim=self.cfg.head_dim,
                        max_seqlen=max_seqlen,
                        device=dev,
                        kv_dtype=kv_dt,
                        state_dtype=st_dt,
                    )
                )
        return caches

    @torch.no_grad()
    def decode_step_hidden(
        self,
        token_ids: torch.Tensor,
        caches: Sequence[_LayerDecodeCacheV73],
        *,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids.ndim != 2 or int(token_ids.size(1)) != 1:
            raise ValueError(f"token_ids must have shape [B, 1], got {tuple(token_ids.shape)}")
        if len(caches) != len(self.layers):
            raise ValueError(f"len(caches)={len(caches)} != num_layers={len(self.layers)}")
        if position_ids is not None and tuple(position_ids.shape) != tuple(token_ids.shape):
            raise ValueError(f"position_ids shape {tuple(position_ids.shape)} != token_ids shape {tuple(token_ids.shape)}")
        dev = self.embed_tokens.weight.device
        h = self.embed_tokens(token_ids.to(device=dev, dtype=torch.long))
        for layer, lc in zip(self.layers, caches):
            assert isinstance(layer, Qwen2HybridDecoderLayerV73)
            h = layer.decode_step(h, lc, position_ids=position_ids)
        return self.norm(h)

    @classmethod
    @torch.no_grad()
    def from_hf_qwen2(
        cls,
        hf_model: nn.Module,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Qwen2HybridModelV73:
        """Exact weight-preserving adapter from any HuggingFace `Qwen2ForCausalLM` (or compatible
        duck-typed Qwen2 model) into `Qwen2HybridModelV73`."""
        hf_cfg = getattr(hf_model, "config", None)
        if hf_cfg is None:
            raise ValueError("hf_model must expose a .config attribute")
        inner = getattr(hf_model, "model", None)
        if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
            raise ValueError("hf_model.model must expose embed_tokens, layers, and norm")
        hf_lm_head = getattr(hf_model, "lm_head", None)
        if hf_lm_head is None:
            raise ValueError("hf_model must expose lm_head")

        hidden_size = int(hf_cfg.hidden_size)
        num_q_heads = int(hf_cfg.num_attention_heads)
        num_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", num_q_heads))
        head_dim = int(getattr(hf_cfg, "head_dim", hidden_size // num_q_heads))
        num_layers = int(hf_cfg.num_hidden_layers)
        if len(inner.layers) != num_layers:
            raise ValueError(f"len(hf_model.model.layers)={len(inner.layers)} != num_hidden_layers={num_layers}")

        # B1: Fail closed on unsupported HF architecture features (never silently drop masks/activations/biases!)
        hidden_act = str(getattr(hf_cfg, "hidden_act", "silu")).strip().lower()
        if hidden_act != "silu":
            raise ValueError(f"Qwen2HybridModelV73 supports hidden_act='silu', got {hidden_act!r}")
        if bool(getattr(hf_cfg, "use_sliding_window", False)):
            max_win_layers = int(getattr(hf_cfg, "max_window_layers", num_layers))
            if max_win_layers < num_layers:
                raise ValueError(
                    f"Unsupported active sliding-window attention (use_sliding_window=True, "
                    f"max_window_layers={max_win_layers} < num_layers={num_layers})"
                )
        hf_layer_types = getattr(hf_cfg, "layer_types", None)
        if hf_layer_types is not None:
            lt_list = list(hf_layer_types)
            if len(lt_list) != num_layers:
                raise ValueError(f"len(hf_cfg.layer_types)={len(lt_list)} != num_hidden_layers={num_layers}")
            for l_i, l_t in enumerate(lt_list):
                if str(l_t) != "full_attention":
                    raise ValueError(
                        f"Unsupported non-full attention layer_types[{l_i}]={l_t!r}; only 'full_attention' is supported"
                    )
        rope_scaling = getattr(hf_cfg, "rope_scaling", None)
        if isinstance(rope_scaling, Mapping):
            rs_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            if rs_type not in (None, "default"):
                raise ValueError(f"Unsupported non-default rope_scaling: {dict(rope_scaling)!r}")
        if getattr(hf_lm_head, "bias", None) is not None:
            raise ValueError("Unsupported non-None lm_head.bias on HuggingFace Qwen2 model")

        first_attn = inner.layers[0].self_attn
        qkv_bias = getattr(first_attn.q_proj, "bias", None) is not None
        o_bias = getattr(first_attn.o_proj, "bias", None) is not None
        for l_chk in range(num_layers):
            lay_obj = inner.layers[l_chk]
            lay_attn_type = getattr(lay_obj, "attention_type", None)
            if lay_attn_type is not None and str(lay_attn_type) != "full_attention":
                raise ValueError(
                    f"Unsupported layer {l_chk} attention_type={lay_attn_type!r}; only 'full_attention' is supported"
                )
            la = lay_obj.self_attn
            lm = lay_obj.mlp
            for pname in ("q_proj", "k_proj", "v_proj"):
                if (getattr(getattr(la, pname), "bias", None) is not None) != qkv_bias:
                    raise ValueError(f"Inconsistent QKV bias presence at layer {l_chk}.{pname}")
            if (getattr(la.o_proj, "bias", None) is not None) != o_bias:
                raise ValueError(f"Inconsistent o_proj bias presence at layer {l_chk}")
            for mname in ("gate_proj", "up_proj", "down_proj"):
                if getattr(getattr(lm, mname), "bias", None) is not None:
                    raise ValueError(f"Unsupported non-None MLP bias at layer {l_chk}.{mname}")

        cfg_tie = bool(getattr(hf_cfg, "tie_word_embeddings", True))
        # Detect actual live weight tying without false-positive on meta tensors (data_ptr()==0!) or
        # differently-strided / offset views sharing underlying storage (`B1`)!
        ew_t = inner.embed_tokens.weight
        lw_t = hf_lm_head.weight
        actually_tied = (lw_t is ew_t) or (
            ew_t.device.type != "meta"
            and lw_t.device.type != "meta"
            and lw_t.data_ptr() == ew_t.data_ptr()
            and lw_t.shape == ew_t.shape
            and lw_t.stride() == ew_t.stride()
            and lw_t.storage_offset() == ew_t.storage_offset()
            and lw_t.dtype == ew_t.dtype
        )
        if cfg_tie and (not actually_tied):
            if inner.embed_tokens.weight.device.type == "meta" or hf_lm_head.weight.device.type == "meta":
                raise ValueError(
                    "hf_cfg.tie_word_embeddings=True on meta device, but lm_head.weight is not embed_tokens.weight"
                )
            if not bool(torch.equal(hf_lm_head.weight.detach(), inner.embed_tokens.weight.detach())):
                raise ValueError(
                    "hf_cfg.tie_word_embeddings=True, but live lm_head.weight and embed_tokens.weight differ; "
                    "set tie_word_embeddings=False or re-tie weights before conversion."
                )
        tie_emb = cfg_tie or actually_tied

        src_dev = inner.embed_tokens.weight.device
        src_dt = inner.embed_tokens.weight.dtype
        dst_dev = src_dev if device is None else device
        dst_dt = src_dt if dtype is None else dtype

        rope_theta = float(getattr(hf_cfg, "rope_theta", 1_000_000.0))
        rope_params = getattr(hf_cfg, "rope_parameters", None)
        if isinstance(rope_params, Mapping) and "rope_theta" in rope_params:
            rope_theta = float(rope_params["rope_theta"])
        partial_rotary = float(getattr(hf_cfg, "partial_rotary_factor", 1.0))
        rotary_dim = int(round(head_dim * partial_rotary))

        m_cfg = Qwen2ModelConfigV73(
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=int(hf_cfg.intermediate_size),
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=int(hf_cfg.vocab_size),
            rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1.0e-6)),
            rope_theta=rope_theta,
            rotary_dim=rotary_dim,
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            tie_word_embeddings=tie_emb,
        )
        out = cls(m_cfg, device=dst_dev, dtype=dst_dt)
        out.embed_tokens.weight.copy_(inner.embed_tokens.weight.detach().to(device=dst_dev, dtype=dst_dt))
        out.norm.weight.copy_(inner.norm.weight.detach().to(device=dst_dev, dtype=dst_dt))
        if not tie_emb:
            out.lm_head.weight.copy_(hf_lm_head.weight.detach().to(device=dst_dev, dtype=dst_dt))

        for l_idx in range(num_layers):
            s_lay = inner.layers[l_idx]
            d_lay = out.layers[l_idx]
            assert isinstance(d_lay, Qwen2HybridDecoderLayerV73)
            assert isinstance(d_lay.self_attn, Qwen2ExactAttentionMixerV73)
            d_lay.input_layernorm.weight.copy_(s_lay.input_layernorm.weight.detach().to(device=dst_dev, dtype=dst_dt))
            d_lay.post_attention_layernorm.weight.copy_(
                s_lay.post_attention_layernorm.weight.detach().to(device=dst_dev, dtype=dst_dt)
            )
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sl = getattr(s_lay.self_attn, pname)
                dl = getattr(d_lay.self_attn, pname)
                dl.weight.copy_(sl.weight.detach().to(device=dst_dev, dtype=dst_dt))
                if dl.bias is not None:
                    if sl.bias is None:
                        raise ValueError(f"Layer {l_idx} {pname} expected bias but HF source has bias=None")
                    dl.bias.copy_(sl.bias.detach().to(device=dst_dev, dtype=dst_dt))
            for mname in ("gate_proj", "up_proj", "down_proj"):
                sl = getattr(s_lay.mlp, mname)
                dl = getattr(d_lay.mlp, mname)
                dl.weight.copy_(sl.weight.detach().to(device=dst_dev, dtype=dst_dt))
        return out


def build_synthetic_qwen2_teacher(
    cfg: Qwen2ModelConfigV73,
    *,
    seed: int = 42,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Qwen2HybridModelV73:
    """Build a deterministic, well-conditioned all-attention Qwen2 teacher for `--smoke`/`--self-test`."""
    _seed_everything(seed)
    dev = _resolve_device(device)
    model = Qwen2HybridModelV73(cfg, device=dev, dtype=dtype)
    with torch.no_grad():
        nn.init.normal_(model.embed_tokens.weight, mean=0.0, std=0.04)
        inv_d = 1.0 / math.sqrt(float(cfg.hidden_size))
        for l_idx, layer in enumerate(model.layers):
            assert isinstance(layer, Qwen2HybridDecoderLayerV73)
            assert isinstance(layer.self_attn, Qwen2ExactAttentionMixerV73)
            # Introduce realistic heterogeneous layer sensitivity across depth so DP layer selection is nontrivial!
            depth_scale = 0.5 + 0.15 * float(l_idx)
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=inv_d * depth_scale)
                if proj.bias is not None:
                    nn.init.normal_(proj.bias, mean=0.0, std=0.02)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=inv_d * 0.5)
            nn.init.normal_(layer.mlp.gate_proj.weight, mean=0.0, std=inv_d)
            nn.init.normal_(layer.mlp.up_proj.weight, mean=0.0, std=inv_d)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=inv_d * 0.5)
    return model


def count_model_parameters(model: Qwen2HybridModelV73) -> dict[str, Any]:
    """Exact deduplicated parameter & buffer breakdown (honoring tied `embed_tokens`/`lm_head`)."""
    seen_ids: set[int] = set()
    total_trainable = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen_ids:
            seen_ids.add(pid)
            total_trainable += int(p.numel())

    total_buffers = sum(int(b.numel()) for b in model.buffers())
    embed_p = int(model.embed_tokens.weight.numel())
    if not model.cfg.tie_word_embeddings:
        embed_p += int(model.lm_head.weight.numel())
    rmsnorm_p = int(model.norm.weight.numel())
    mixer_p = 0
    mlp_p = 0
    ffn_widths: list[int] = []
    modes: list[str] = []
    for layer in model.layers:
        assert isinstance(layer, Qwen2HybridDecoderLayerV73)
        rmsnorm_p += int(layer.input_layernorm.weight.numel()) + int(layer.post_attention_layernorm.weight.numel())
        mixer_p += sum(int(p.numel()) for p in layer.self_attn.parameters())
        mlp_p += sum(int(p.numel()) for p in layer.mlp.parameters())
        ffn_widths.append(int(layer.mlp.intermediate_size))
        modes.append(str(layer.mixer_mode))

    return {
        "total_trainable_params": total_trainable,
        "total_non_trainable_buffers": total_buffers,
        "embedding_params": embed_p,
        "rmsnorm_params": rmsnorm_p,
        "mixer_params": mixer_p,
        "mlp_params": mlp_p,
        "o6_optimizer_state_bytes": 4 * total_trainable,
        "ffn_widths": ffn_widths,
        "ffn_width_sum": sum(ffn_widths),
        "layer_modes": modes,
        "num_exact_attn_layers": sum(1 for m in modes if m == "exact_attn"),
        "num_design_d_layers": sum(1 for m in modes if m == "design_d_delta"),
        "num_dyadic_layers": sum(1 for m in modes if m == "dyadic_grouped_paged"),
    }


def compute_model_streaming_cache_report(
    model: Qwen2HybridModelV73,
    seqlens: Sequence[int] = (1024, 4096, 8192),
    *,
    kv_elem_bytes: int | None = None,
    state_elem_bytes: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-context active streaming cache report summed across all layers, reporting BOTH:
      1. `model_active_cache_bytes` / `reduction_vs_teacher`: exact Monograph §12.5 analytical bound
         via cleared `attn_to_delta_transport_v73.streaming_cache_bytes`, AND
      2. `exact_runtime_cache_bytes` / `exact_runtime_reduction_vs_teacher`: exact live byte count
         of `_LayerDecodeCacheV73` (including `W+P` dyadic ring, `kv_dtype` promoted K/V, `state_dtype`
         residual accumulators, and FP64 merge priority metadata — verified to the single byte!).

    When `kv_elem_bytes` / `state_elem_bytes` are omitted (`None`), infers the exact live deployment
    widths from `model.embed_tokens.weight` (matching `init_decode_caches`: BF16->2/4, FP32->4/4,
    FP64->8/8)."""
    kv_b = (
        int(model.embed_tokens.weight.element_size())
        if kv_elem_bytes is None
        else _validate_pos_int(kv_elem_bytes, "kv_elem_bytes")
    )
    st_b = (
        (8 if model.embed_tokens.weight.dtype == torch.float64 else 4)
        if state_elem_bytes is None
        else _validate_pos_int(state_elem_bytes, "state_elem_bytes")
    )
    out: dict[str, dict[str, Any]] = {}
    h_k = model.cfg.num_kv_heads
    d = model.cfg.head_dim
    for t_val in seqlens:
        t_len = _validate_pos_int(t_val, "seqlen")
        tot_model = 0
        tot_runtime = 0
        tot_dense_teacher = 0
        tot_kv = 0
        tot_rec = 0
        tot_dyad = 0
        for layer in model.layers:
            assert isinstance(layer, Qwen2HybridDecoderLayerV73)
            dense_info = a2d73.streaming_cache_bytes(
                t_len,
                mode="dense",
                num_kv_heads=h_k,
                head_dim=d,
                kv_elem_bytes=kv_b,
                state_elem_bytes=st_b,
            )
            tot_dense_teacher += int(dense_info["total_bytes"])
            if isinstance(layer.self_attn, a2d73.DesignDAttnToDeltaMixerV73):
                dd_c = layer.self_attn.cfg
                info = a2d73.streaming_cache_bytes(
                    t_len,
                    mode="delta",
                    num_kv_heads=h_k,
                    head_dim=d,
                    window_size=dd_c.window_size,
                    sink_tokens=dd_c.sink_tokens,
                    kv_elem_bytes=kv_b,
                    state_elem_bytes=st_b,
                )
                rt_bytes = int(info["total_bytes"])
            elif isinstance(layer.self_attn, Qwen2DyadicPagedMixerV73):
                dcfg = layer.self_attn.dyadic_attn.cfg
                info = a2d73.streaming_cache_bytes(
                    t_len,
                    mode="dyadic",
                    num_kv_heads=h_k,
                    head_dim=d,
                    window_size=dcfg.window_size,
                    sink_tokens=dcfg.sink_tokens,
                    page_size=dcfg.page_size,
                    dyadic_k_total=dcfg.k_total,
                    kv_elem_bytes=kv_b,
                    state_elem_bytes=st_b,
                )
                n_nodes = _count_active_streaming_dyadic_nodes(
                    t_len, sink_tokens=dcfg.sink_tokens, window_size=dcfg.window_size, page_size=dcfg.page_size
                )
                k_tot = dcfg.k_total
                rt_sinks = 2 * h_k * dcfg.sink_tokens * d * kv_b
                rt_ring = 2 * h_k * (dcfg.window_size + dcfg.page_size) * d * kv_b
                rt_prom = n_nodes * (2 * h_k * k_tot * d * kv_b)
                rt_res = n_nodes * (2 * h_k * d * st_b)
                rt_prio = n_nodes * (h_k * k_tot * k_tot * 8)
                rt_bytes = rt_sinks + rt_ring + rt_prom + rt_res + rt_prio
            else:
                info = dense_info
                rt_bytes = int(dense_info["total_bytes"])
            tot_model += int(info["total_bytes"])
            tot_runtime += int(rt_bytes)
            tot_kv += int(info["kv_cache_bytes"])
            tot_rec += int(info["recurrent_state_bytes"])
            tot_dyad += int(info["dyadic_node_bytes"])
        red = float(tot_dense_teacher) / float(max(1, tot_model))
        rt_red = float(tot_dense_teacher) / float(max(1, tot_runtime))
        out[str(t_len)] = {
            "seqlen": t_len,
            "kv_elem_bytes": kv_b,
            "state_elem_bytes": st_b,
            "model_active_cache_bytes": tot_model,
            "exact_runtime_cache_bytes": tot_runtime,
            "dense_teacher_cache_bytes": tot_dense_teacher,
            "kv_cache_bytes": tot_kv,
            "recurrent_state_bytes": tot_rec,
            "dyadic_node_bytes": tot_dyad,
            "reduction_vs_teacher": round(red, 4),
            "exact_runtime_reduction_vs_teacher": round(rt_red, 4),
        }
    return out


# ============================================================================
# SECTION 3: Zero-Backprop Conversion Pipeline (DP Layer Selection +
#            Design-D Compilation + Dyadic Calibration + Group-OBS/DP FFN)
# ============================================================================


def _build_ffn_candidate_widths(
    teacher_ffn: int,
    target_ffn: int,
    *,
    quantum: int,
    min_width: int,
    max_width: int,
) -> list[int]:
    """Build sorted valid FFN width grid divisible by `quantum` and guaranteed to contain `target_ffn`."""
    q = _validate_pos_int(quantum, "ffn_quantum")
    if (target_ffn % q) != 0:
        raise ValueError(f"target_ffn_dim={target_ffn} must be divisible by ffn_quantum={q}")
    lo = max(q, (min_width // q) * q)
    hi = min(teacher_ffn, (max_width // q) * q)
    if lo > target_ffn:
        lo = target_ffn
    if hi < target_ffn:
        hi = target_ffn
    cands = sorted({w for w in range(lo, hi + 1, q)} | {target_ffn})
    return cands


@torch.no_grad()
def _swiglu_width_distortions_gpu(
    mlp: Qwen2SwiGLUMLPV73,
    x_mlp_flat: torch.Tensor,
    candidate_widths: Sequence[int],
    *,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Compute exact uncompensated SwiGLU activation-energy tail distortion `[K]` per candidate width
    in 100%-vectorized FP64 ops on device (ZERO `.cpu()`, ZERO `nonzero`)."""
    dev = mlp.gate_proj.weight.device
    d_ff = int(mlp.intermediate_size)
    n_tok = int(x_mlp_flat.size(0))
    act_e = torch.zeros((d_ff,), device=dev, dtype=torch.float64)
    wg = mlp.gate_proj.weight.detach()
    wu = mlp.up_proj.weight.detach()
    wd = mlp.down_proj.weight.detach().to(dtype=torch.float64)
    if n_tok > 0:
        for i0 in range(0, n_tok, chunk_tokens):
            xc = x_mlp_flat[i0 : i0 + chunk_tokens]
            a_c = (F.silu(F.linear(xc, wg)) * F.linear(xc, wu)).to(dtype=torch.float64)
            act_e = act_e + (a_c * a_c).sum(dim=0)
        act_e = act_e / float(n_tok)
    d_col_sq = (wd * wd).sum(dim=0)  # [d_ff]
    scores = (act_e * d_col_sq).clamp(min=0.0)
    scores_sorted = torch.sort(scores).values  # ascending
    csum = torch.cumsum(scores_sorted, dim=0)
    out = torch.zeros((len(candidate_widths),), device=dev, dtype=torch.float64)
    for idx, w in enumerate(candidate_widths):
        n_drop = d_ff - int(w)
        if n_drop > 0:
            out[idx] = csum[min(n_drop, d_ff) - 1]
    return out


@torch.no_grad()
def compile_qwen2_hybrid_arms_v73(
    teacher: Qwen2HybridModelV73,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    h_cfg: HybridConversionConfigV73,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    offload_survey_states_to_cpu: bool = False,
) -> dict[str, Any]:
    """Zero-backprop (`0` gradient steps) construction of all 3 student arms against frozen `teacher`:
      1. `control_a_pruned_attn`: exact-attention + exact-budget Group-OBS/DP compressed FFN,
      2. `hybrid_d18_compiled`: DP-selected compiled Design-D + calibrated Dyadic + identical FFN,
      3. `ablation_u18_uncompiled`: same DP layer partition & FFN WITHOUT Design-D/Dyadic calibration.

    Streams teacher hidden states layer-by-layer (`O(1)` layers resident simultaneously) to keep GPU
    VRAM well within 24 GB NVIDIA L4 budgets even on full `24L` `Qwen/Qwen2.5-0.5B`.
    """
    t0_all = time.perf_counter()
    dev = teacher.embed_tokens.weight.device
    model_dtype = teacher.embed_tokens.weight.dtype
    m_cfg = teacher.cfg
    l_cnt = m_cfg.num_layers
    delta_win_sched = h_cfg.resolve_delta_window_schedule(l_cnt)
    dyad_cfg = h_cfg.make_dyadic_config(m_cfg.rotary_dim)

    if cal_train_ids.ndim != 2 or cal_val_ids.ndim != 2:
        raise ValueError("cal_train_ids and cal_val_ids must be 2D [B, T]")
    if cal_train_ids.numel() == 0 or cal_val_ids.numel() == 0:
        raise ValueError("Calibration train/val token batches must be non-empty")
    if h_cfg.target_ffn_dim > m_cfg.intermediate_size:
        raise ValueError(
            f"target_ffn_dim={h_cfg.target_ffn_dim} exceeds teacher intermediate_size={m_cfg.intermediate_size}"
        )
    if cal_train_doc_ids is not None and tuple(cal_train_doc_ids.shape) != tuple(cal_train_ids.shape):
        raise ValueError(
            f"cal_train_doc_ids shape {tuple(cal_train_doc_ids.shape)} != cal_train_ids shape {tuple(cal_train_ids.shape)}"
        )
    if cal_val_doc_ids is not None and tuple(cal_val_doc_ids.shape) != tuple(cal_val_ids.shape):
        raise ValueError(
            f"cal_val_doc_ids shape {tuple(cal_val_doc_ids.shape)} != cal_val_ids shape {tuple(cal_val_ids.shape)}"
        )
    for l_chk, lay_chk in enumerate(teacher.layers):
        if (not isinstance(lay_chk, Qwen2HybridDecoderLayerV73)) or (
            not isinstance(lay_chk.self_attn, Qwen2ExactAttentionMixerV73)
        ):
            raise ValueError(
                f"teacher.layers[{l_chk}] must be an all-attention Qwen2ExactAttentionMixerV73 layer"
            )

    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    tr_doc_raw = None if cal_train_doc_ids is None else cal_train_doc_ids.to(device=dev, dtype=torch.long)
    va_doc_raw = None if cal_val_doc_ids is None else cal_val_doc_ids.to(device=dev, dtype=torch.long)
    # B4: Match deployed forward_hidden exact document-local RoPE positions during calibration!
    tr_doc, tr_pos, _ = _prepare_doc_and_position_ids(
        int(tr_ids.size(0)), int(tr_ids.size(1)), dev, doc_ids=tr_doc_raw
    )
    va_doc, va_pos, _ = _prepare_doc_and_position_ids(
        int(va_ids.size(0)), int(va_ids.size(1)), dev, doc_ids=va_doc_raw
    )

    # Candidate FFN widths
    if h_cfg.ffn_mode == "dp_nonuniform":
        ffn_cands = _build_ffn_candidate_widths(
            m_cfg.intermediate_size,
            h_cfg.target_ffn_dim,
            quantum=h_cfg.ffn_quantum,
            min_width=h_cfg.ffn_min_width,
            max_width=h_cfg.ffn_max_width,
        )
    else:
        ffn_cands = [int(h_cfg.target_ffn_dim)]

    # B3: Survey EVERY distinct window present in `delta_win_sched` so rank-dependent DP is 100% optimal!
    distinct_wins: list[int] = sorted(set(delta_win_sched)) if len(delta_win_sched) > 0 else [int(h_cfg.delta_default_window)]
    pareto_ref_win: int = int(delta_win_sched[-1]) if len(delta_win_sched) > 0 else int(h_cfg.delta_default_window)

    # Pass 1: Stream teacher layer-by-layer with ZERO inner-loop host syncs (`B8`), collecting
    # device-resident scalar costs for every distinct Delta window + Dyadic + FFN width curve!
    h_tr = teacher.embed_tokens(tr_ids)
    h_va = teacher.embed_tokens(va_ids)

    delta_mse_before_t: dict[int, list[torch.Tensor]] = {w: [] for w in distinct_wins}
    delta_mse_after_t: dict[int, list[torch.Tensor]] = {w: [] for w in distinct_wins}
    delta_acc_t: dict[int, list[torch.Tensor]] = {w: [] for w in distinct_wins}
    paged_mse_before_t: list[torch.Tensor] = []
    paged_mse_after_t: list[torch.Tensor] = []
    paged_acc_t: list[torch.Tensor] = []
    ffn_dist_rows: list[torch.Tensor] = []
    compiled_delta_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    compiled_dyadic_states: list[dict[str, torch.Tensor]] = []

    for l_idx in range(l_cnt):
        t_lay = teacher.layers[l_idx]
        assert isinstance(t_lay, Qwen2HybridDecoderLayerV73)
        assert isinstance(t_lay.self_attn, Qwen2ExactAttentionMixerV73)

        x_a_tr = t_lay.input_layernorm(h_tr)
        x_a_va = t_lay.input_layernorm(h_va)

        # Teacher exact layer validation output (matching deployed precision & document-local positions)
        y_va_teacher = t_lay.self_attn(x_a_va, doc_ids=va_doc, position_ids=va_pos, use_sdpa=False)

        # (a) Candidate Design-D compilation for EACH distinct scheduled window (zero inner syncs!)
        for w_cand in distinct_wins:
            dd_cand = a2d73.DesignDAttnToDeltaMixerV73.from_teacher_weights(
                t_lay.self_attn.q_proj.weight,
                t_lay.self_attn.k_proj.weight,
                t_lay.self_attn.v_proj.weight,
                t_lay.self_attn.o_proj.weight,
                b_q=t_lay.self_attn.q_proj.bias,
                b_k=t_lay.self_attn.k_proj.bias,
                b_v=t_lay.self_attn.v_proj.bias,
                b_o=t_lay.self_attn.o_proj.bias,
                num_q_heads=m_cfg.num_q_heads,
                num_kv_heads=m_cfg.num_kv_heads,
                head_dim=m_cfg.head_dim,
                rope_theta=m_cfg.rope_theta,
                rotary_dim=m_cfg.rotary_dim,
                cfg=h_cfg.make_design_d_config(w_cand),
            )
            comp_res = dd_cand.compile_from_teacher(
                x_a_tr,
                x_a_va,
                doc_ids_train=tr_doc,
                doc_ids_val=va_doc,
                position_ids_train=tr_pos,
                position_ids_val=va_pos,
                fit_wv_wo=h_cfg.compile_fit_wv_wo,
                incumbent_oob_policy="reject",
                sync_diagnostics=False,
            )
            delta_mse_before_t[w_cand].append(comp_res["orig_deployed_val_mse"])
            delta_mse_after_t[w_cand].append(comp_res["final_deployed_val_mse"])
            delta_acc_t[w_cand].append(comp_res["layer_accepted"])
            if offload_survey_states_to_cpu:
                compiled_delta_states[(l_idx, w_cand)] = {k: v.detach().cpu().clone() for k, v in dd_cand.state_dict().items()}
            else:
                compiled_delta_states[(l_idx, w_cand)] = {k: v.detach().clone() for k, v in dd_cand.state_dict().items()}

        # (b) Candidate Dyadic grouped_paged calibration (zero inner syncs, device-native rollback!)
        dy_cand = Qwen2DyadicPagedMixerV73.from_exact_mixer(t_lay.self_attn, dyad_cfg)
        dy_cal = dy_cand.calibrate_from_teacher(
            x_a_tr,
            x_a_va,
            doc_ids_train=tr_doc,
            doc_ids_val=va_doc,
            position_ids_train=tr_pos,
            position_ids_val=va_pos,
            y_val_teacher=y_va_teacher,
            sync_diagnostics=False,
        )
        paged_mse_before_t.append(dy_cal["val_mse_before_t"])
        paged_mse_after_t.append(dy_cal["val_mse_after_t"])
        paged_acc_t.append(dy_cal["dyadic_accepted_t"])
        if offload_survey_states_to_cpu:
            compiled_dyadic_states.append({k: v.detach().cpu().clone() for k, v in dy_cand.state_dict().items()})
        else:
            compiled_dyadic_states.append({k: v.detach().clone() for k, v in dy_cand.state_dict().items()})

        # Advance teacher hidden states through exact attention
        h_mid_tr = h_tr + t_lay.self_attn(x_a_tr, doc_ids=tr_doc, position_ids=tr_pos, use_sdpa=teacher.use_sdpa)
        h_mid_va = h_va + y_va_teacher
        x_m_tr = t_lay.post_attention_layernorm(h_mid_tr)
        x_m_va = t_lay.post_attention_layernorm(h_mid_va)

        # (c) SwiGLU candidate-width distortion curve on GPU
        x_m_flat = x_m_tr.reshape(-1, m_cfg.hidden_size)
        ffn_dist_rows.append(_swiglu_width_distortions_gpu(t_lay.mlp, x_m_flat, ffn_cands))

        # Advance teacher hidden states through exact MLP
        h_tr = h_mid_tr + t_lay.mlp(x_m_tr)
        h_va = h_mid_va + t_lay.mlp(x_m_va)

    # Single bounded end-of-survey host readout before certified exact Python DP
    delta_costs_by_win: dict[int, list[float]] = {}
    delta_before_by_win: dict[int, list[float]] = {}
    delta_acc_by_win: dict[int, list[bool]] = {}
    for w_cand in distinct_wins:
        b_vals = [float(v) for v in torch.stack(delta_mse_before_t[w_cand]).detach().cpu().tolist()]
        a_vals = [float(v) for v in torch.stack(delta_mse_after_t[w_cand]).detach().cpu().tolist()]
        ac_vals = [bool(v) for v in torch.stack(delta_acc_t[w_cand]).detach().cpu().tolist()]
        for l_i, mv in enumerate(a_vals):
            if not math.isfinite(mv):
                raise RuntimeError(f"Layer {l_i} Design-D (W={w_cand}) validation MSE is non-finite: {mv!r}")
        delta_before_by_win[w_cand] = b_vals
        delta_costs_by_win[w_cand] = a_vals
        delta_acc_by_win[w_cand] = ac_vals

    paged_before = [float(v) for v in torch.stack(paged_mse_before_t).detach().cpu().tolist()]
    paged_costs = [float(v) for v in torch.stack(paged_mse_after_t).detach().cpu().tolist()]
    paged_acc = [bool(v) for v in torch.stack(paged_acc_t).detach().cpu().tolist()]
    for l_i, pv in enumerate(paged_costs):
        if not math.isfinite(pv):
            raise RuntimeError(f"Layer {l_i} Dyadic validation MSE is non-finite: {pv!r}")

    per_layer_survey_diag: list[dict[str, Any]] = []
    for l_i in range(l_cnt):
        per_layer_survey_diag.append(
            {
                "layer": l_i,
                "delta_val_mse_before_by_window": {str(w): delta_before_by_win[w][l_i] for w in distinct_wins},
                "delta_val_mse_after_by_window": {str(w): delta_costs_by_win[w][l_i] for w in distinct_wins},
                "delta_layer_accepted_by_window": {str(w): delta_acc_by_win[w][l_i] for w in distinct_wins},
                "dyadic_val_mse_before": paged_before[l_i],
                "dyadic_val_mse_after": paged_costs[l_i],
                "dyadic_layer_accepted": paged_acc[l_i],
            }
        )

    # Step 2: Exact Rank-Dependent Certified Layer-Selection DP (B3: 0% suboptimality on heterogeneous schedules!)
    if len(distinct_wins) > 1 and h_cfg.num_delta_layers > 0:
        delta_costs_dp: Any = [
            [delta_costs_by_win[delta_win_sched[u]][l_i] for u in range(h_cfg.num_delta_layers)]
            for l_i in range(l_cnt)
        ]
    else:
        delta_costs_dp = list(delta_costs_by_win[pareto_ref_win])

    dp_sol = a2d73.solve_layer_conversion_dp_v73(
        delta_costs_dp,
        paged_costs,
        h_cfg.num_delta_layers,
        max_consecutive_delta=h_cfg.max_consecutive_delta,
    )
    dp_ver = a2d73.verify_layer_conversion_dp_cert_v73(dp_sol, delta_costs_dp, paged_costs)
    if not dp_ver["valid"]:
        raise RuntimeError(f"Layer-selection DP certificate failed verification: {dp_ver['reasons']}")

    cache_ref_t = int(h_cfg.cache_eval_seqlens[-1])
    delta_res_bytes = a2d73.streaming_cache_bytes(
        cache_ref_t,
        mode="delta",
        num_kv_heads=m_cfg.num_kv_heads,
        head_dim=m_cfg.head_dim,
        window_size=pareto_ref_win,
        sink_tokens=h_cfg.delta_sink_tokens,
    )["total_bytes"]
    dyadic_res_bytes = a2d73.streaming_cache_bytes(
        cache_ref_t,
        mode="dyadic",
        num_kv_heads=m_cfg.num_kv_heads,
        head_dim=m_cfg.head_dim,
        window_size=dyad_cfg.window_size,
        sink_tokens=dyad_cfg.sink_tokens,
        page_size=dyad_cfg.page_size,
        dyadic_k_total=dyad_cfg.k_total,
    )["total_bytes"]
    pareto_res = a2d73.compute_layer_conversion_pareto_v73(
        delta_costs_by_win[pareto_ref_win],
        paged_costs,
        delta_resources=[delta_res_bytes] * l_cnt,
        paged_resources=[dyadic_res_bytes] * l_cnt,
        max_consecutive_delta=h_cfg.max_consecutive_delta,
    )

    use_delta: list[bool] = list(dp_sol["use_delta"])
    delta_indices: list[int] = list(dp_sol["delta_indices"])
    paged_indices: list[int] = list(dp_sol["paged_indices"])

    # Assign exact per-layer Design-D window schedule (`delta_win_sched` across the selected Delta layers)
    layer_modes: list[Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"]] = []
    layer_dd_cfgs: list[a2d73.DesignDConfig | None] = []
    dd_rank = 0
    for l_idx in range(l_cnt):
        if use_delta[l_idx]:
            layer_modes.append("design_d_delta")
            layer_dd_cfgs.append(h_cfg.make_design_d_config(delta_win_sched[dd_rank]))
            dd_rank += 1
        else:
            layer_modes.append("dyadic_grouped_paged")
            layer_dd_cfgs.append(None)

    # Step 3: Exact-Budget Non-Uniform (or Uniform) FFN Width DP (`solve_nonuniform_ffn_widths_dp_gpu`)
    total_ffn_budget = l_cnt * int(h_cfg.target_ffn_dim)
    if h_cfg.ffn_mode == "dp_nonuniform" and len(ffn_cands) > 1:
        dist_mat = torch.stack(ffn_dist_rows, dim=0)  # [L, K]
        ffn_widths_t, ffn_dp_diag = atg70.solve_nonuniform_ffn_widths_dp_gpu(
            dist_mat,
            ffn_cands,
            total_ffn_budget,
            quantum=h_cfg.ffn_quantum,
        )
        ffn_widths = [int(w) for w in ffn_widths_t]
    else:
        ffn_widths = [int(h_cfg.target_ffn_dim)] * l_cnt
        ffn_dp_diag = {"mode": "uniform", "total_budget": total_ffn_budget}
    if sum(ffn_widths) != total_ffn_budget:
        raise RuntimeError(f"FFN width budget mismatch: sum={sum(ffn_widths)} != {total_ffn_budget}")

    # Step 4: Construct all 3 controlled student arms with EXACT shared Group-OBS compressed MLPs
    control_a = Qwen2HybridModelV73(m_cfg, ffn_widths=ffn_widths, layer_modes=["exact_attn"] * l_cnt, device=dev, dtype=model_dtype)
    control_a.use_sdpa = teacher.use_sdpa  # N2: Fair SDPA parity between Teacher and Control A!
    hybrid_d18 = Qwen2HybridModelV73(
        m_cfg,
        ffn_widths=ffn_widths,
        layer_modes=layer_modes,
        design_d_cfgs=layer_dd_cfgs,
        dyadic_cfg=dyad_cfg,
        device=dev,
        dtype=model_dtype,
    )
    ablation_u18 = Qwen2HybridModelV73(
        m_cfg,
        ffn_widths=ffn_widths,
        layer_modes=layer_modes,
        design_d_cfgs=layer_dd_cfgs,
        dyadic_cfg=dyad_cfg,
        device=dev,
        dtype=model_dtype,
    )

    # Copy embeddings, final norm, and (if untied) lm_head
    for arm in (control_a, hybrid_d18, ablation_u18):
        arm.embed_tokens.weight.copy_(teacher.embed_tokens.weight)
        arm.norm.weight.copy_(teacher.norm.weight)
        if not m_cfg.tie_word_embeddings:
            arm.lm_head.weight.copy_(teacher.lm_head.weight)

    # Pass 2: Install exact pre-surveyed Design-D / Dyadic mixers (0 recompilation needed!) & Group-OBS MLPs
    h_tr = teacher.embed_tokens(tr_ids)
    ffn_compress_summary: list[dict[str, Any]] = []
    bsz_tr, t_tr = int(tr_ids.size(0)), int(tr_ids.size(1))
    # B7: Preserve global article IDs across rows in `cal_train_doc_ids` so a multi-row article NEVER leaks
    # across Group-OBS train and validation folds!
    if tr_doc_raw is not None:
        x_m_docs: torch.Tensor | None = tr_doc_raw.reshape(-1)
    elif bsz_tr >= 2:
        x_m_docs = torch.arange(bsz_tr, device=dev, dtype=torch.long).unsqueeze(1).expand(bsz_tr, t_tr).reshape(-1)
    else:
        x_m_docs = None

    for l_idx in range(l_cnt):
        t_lay = teacher.layers[l_idx]
        ca_lay = control_a.layers[l_idx]
        hy_lay = hybrid_d18.layers[l_idx]
        ab_lay = ablation_u18.layers[l_idx]
        assert isinstance(t_lay, Qwen2HybridDecoderLayerV73)
        assert isinstance(t_lay.self_attn, Qwen2ExactAttentionMixerV73)
        assert isinstance(ca_lay, Qwen2HybridDecoderLayerV73)
        assert isinstance(hy_lay, Qwen2HybridDecoderLayerV73)
        assert isinstance(ab_lay, Qwen2HybridDecoderLayerV73)

        x_a_tr = t_lay.input_layernorm(h_tr)

        # Copy layer norms into all 3 student arms
        for s_lay in (ca_lay, hy_lay, ab_lay):
            s_lay.input_layernorm.weight.copy_(t_lay.input_layernorm.weight)
            s_lay.post_attention_layernorm.weight.copy_(t_lay.post_attention_layernorm.weight)

        # Install Control A exact attention weights
        assert isinstance(ca_lay.self_attn, Qwen2ExactAttentionMixerV73)
        ca_lay.self_attn.load_state_dict(t_lay.self_attn.state_dict(), strict=True)

        # Install Ablation U18 raw teacher projection weights (UNCOMPILED Design-D / UNCALIBRATED Dyadic!)
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            src_lin = getattr(t_lay.self_attn, pname)
            dst_lin = getattr(ab_lay.self_attn, pname)
            dst_lin.weight.copy_(src_lin.weight)
            if dst_lin.bias is not None and src_lin.bias is not None:
                dst_lin.bias.copy_(src_lin.bias)

        # Install Hybrid D18 exact compiled Design-D (at assigned schedule window!) or calibrated Dyadic layer
        if use_delta[l_idx]:
            assert isinstance(hy_lay.self_attn, a2d73.DesignDAttnToDeltaMixerV73)
            assigned_w = hy_lay.self_attn.cfg.window_size
            st_gpu = {k: v.to(device=dev) for k, v in compiled_delta_states[(l_idx, assigned_w)].items()}
            hy_lay.self_attn.load_state_dict(st_gpu, strict=True)
            per_layer_survey_diag[l_idx]["assigned_mode"] = "design_d_delta"
            per_layer_survey_diag[l_idx]["assigned_window"] = int(assigned_w)
        else:
            assert isinstance(hy_lay.self_attn, Qwen2DyadicPagedMixerV73)
            st_gpu = {k: v.to(device=dev) for k, v in compiled_dyadic_states[l_idx].items()}
            hy_lay.self_attn.load_state_dict(st_gpu, strict=True)
            per_layer_survey_diag[l_idx]["assigned_mode"] = "dyadic_grouped_paged"

        # Advance teacher through exact attention and compress SwiGLU MLP via cleared `compress_swiglu_obs_gpu`!
        h_mid_tr = h_tr + t_lay.self_attn(x_a_tr, doc_ids=tr_doc, position_ids=tr_pos, use_sdpa=teacher.use_sdpa)
        x_m_tr = t_lay.post_attention_layernorm(h_mid_tr)
        x_m_flat = x_m_tr.reshape(-1, m_cfg.hidden_size)

        target_w = ffn_widths[l_idx]
        if target_w == m_cfg.intermediate_size:
            wg_c = t_lay.mlp.gate_proj.weight.detach().clone()
            wu_c = t_lay.mlp.up_proj.weight.detach().clone()
            wd_c = t_lay.mlp.down_proj.weight.detach().clone()
            obs_mode = "identity"
        else:
            wg64, wu64, wd64, obs_diag = atg70.compress_swiglu_obs_gpu(
                t_lay.mlp.gate_proj.weight,
                t_lay.mlp.up_proj.weight,
                t_lay.mlp.down_proj.weight,
                target_w,
                x_samples_u=x_m_flat,
                doc_ids=x_m_docs,
                obs_damping_alpha=h_cfg.obs_damping_alpha,
                obs_block_rounds=h_cfg.obs_block_rounds,
                enable_hybrid_merge=False,
                compute_device=dev,
                deployed_dtype=model_dtype,
            )
            wg_c = wg64.to(device=dev, dtype=model_dtype)
            wu_c = wu64.to(device=dev, dtype=model_dtype)
            wd_c = wd64.to(device=dev, dtype=model_dtype)
            if not (bool(torch.isfinite(wg_c).all().item()) and bool(torch.isfinite(wu_c).all().item()) and bool(torch.isfinite(wd_c).all().item())):
                raise RuntimeError(f"Layer {l_idx} Group-OBS compressed MLP produced non-finite weights")
            obs_mode = str(obs_diag.get("compress_mode", "obs_prune"))

        for s_lay in (ca_lay, hy_lay, ab_lay):
            s_lay.mlp.gate_proj.weight.copy_(wg_c)
            s_lay.mlp.up_proj.weight.copy_(wu_c)
            s_lay.mlp.down_proj.weight.copy_(wd_c)

        ffn_compress_summary.append({"layer": l_idx, "target_ffn_dim": target_w, "mode": obs_mode})
        h_tr = h_mid_tr + t_lay.mlp(x_m_tr)

    # Assert exact integer parameter parity across all 3 student arms!
    p_teacher = count_model_parameters(teacher)
    p_ca = count_model_parameters(control_a)
    p_hy = count_model_parameters(hybrid_d18)
    p_ab = count_model_parameters(ablation_u18)
    if not (
        p_ca["total_trainable_params"] == p_hy["total_trainable_params"] == p_ab["total_trainable_params"]
    ):
        raise RuntimeError(
            f"Exact parameter parity violated: Control A={p_ca['total_trainable_params']}, "
            f"Hybrid={p_hy['total_trainable_params']}, Ablation={p_ab['total_trainable_params']}"
        )

    elapsed_compile = round(time.perf_counter() - t0_all, 3)
    return {
        "arms": {
            "control_a_pruned_attn": control_a,
            "hybrid_d18_compiled": hybrid_d18,
            "ablation_u18_uncompiled": ablation_u18,
        },
        "parameter_accounting": {
            "teacher": p_teacher,
            "control_a_pruned_attn": p_ca,
            "hybrid_d18_compiled": p_hy,
            "ablation_u18_uncompiled": p_ab,
            "exact_student_param_parity": True,
            "param_reduction_pct": round(
                100.0 * (1.0 - float(p_hy["total_trainable_params"]) / float(p_teacher["total_trainable_params"])), 4
            ),
        },
        "layer_selection_dp": {
            "num_layers": l_cnt,
            "num_delta_layers": h_cfg.num_delta_layers,
            "num_dyadic_layers": l_cnt - h_cfg.num_delta_layers,
            "surveyed_delta_windows": distinct_wins,
            "assigned_delta_windows": [int(w) for w in delta_win_sched],
            "rank_dependent_dp": (len(distinct_wins) > 1 and h_cfg.num_delta_layers > 0),
            "delta_indices": delta_indices,
            "paged_indices": paged_indices,
            "use_delta": use_delta,
            "delta_costs_by_window": {str(w): delta_costs_by_win[w] for w in distinct_wins},
            "paged_costs": paged_costs,
            "optimal_cost": float(dp_sol["optimal_cost"]),
            "total_optimality_gap": float(dp_sol["total_optimality_gap"]),
            "dp_cert_valid": bool(dp_ver["valid"]),
            "pareto_delta_resource_window": int(pareto_ref_win),
            "pareto_frontier_caps_bytes": pareto_res["frontier_caps"],
            "pareto_frontier_min_costs": pareto_res["frontier_min_costs"],
            "pareto_monotone": bool(pareto_res["frontier_monotone"]),
            "pareto_all_certs_valid": bool(pareto_res["all_certs_valid"]),
        },
        "ffn_allocation": {
            "mode": h_cfg.ffn_mode,
            "target_ffn_dim": int(h_cfg.target_ffn_dim),
            "total_ffn_budget": int(total_ffn_budget),
            "widths": ffn_widths,
            "candidate_widths": ffn_cands,
            "dp_summary": {k: v for k, v in ffn_dp_diag.items() if isinstance(v, (int, float, str, bool))},
            "layers": ffn_compress_summary,
        },
        "per_layer_survey": per_layer_survey_diag,
        "compile_elapsed_sec": elapsed_compile,
        "gradient_steps": 0,
    }


# ============================================================================
# SECTION 4: Optional Short AdamW-Free `O6` Healing Burst
# ============================================================================


class _ChunkedTeacherKLLossFn(torch.autograd.Function):
    """B5: True `O(tok_chunk * vocab_chunk)` analytical-backward Teacher->Student KL autograd function.

    Saves ZERO `[M, V]` intermediate logits or probabilities between forward and backward (saving only
    `[M]` `(max, log_sum)` scalars + existing `(h, W)` tensors!), with exact `0 * NaN` mask isolation
    and zero inner-loop host syncs."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_teacher: torch.Tensor,
        h_student: torch.Tensor,
        w_teacher: torch.Tensor,
        w_student: torch.Tensor,
        valid_mask: torch.Tensor | None,
        vocab_chunk_size: int,
        tok_chunk_size: int,
    ) -> torch.Tensor:
        if tuple(h_teacher.shape) != tuple(h_student.shape):
            raise ValueError(f"h_teacher shape {tuple(h_teacher.shape)} != h_student shape {tuple(h_student.shape)}")
        if w_teacher.ndim != 2 or tuple(w_teacher.shape) != tuple(w_student.shape):
            raise ValueError(f"w_teacher shape {tuple(w_teacher.shape)} != w_student shape {tuple(w_student.shape)}")
        ht = h_teacher.detach().reshape(-1, int(h_teacher.size(-1)))
        hs = h_student.detach().reshape(-1, int(h_student.size(-1)))
        wt = w_teacher.detach()
        ws = w_student.detach()
        if int(wt.size(0)) <= 0 or int(wt.size(1)) != int(ht.size(1)):
            raise ValueError(f"Incompatible head weight shape {tuple(wt.shape)} for hidden dim {int(ht.size(1))}")
        m_tok = int(ht.size(0))
        v_sz = int(wt.size(0))
        dev = hs.device
        v_chk = max(1, min(int(vocab_chunk_size), max(1, v_sz)))
        t_chk = max(1, int(tok_chunk_size))

        if m_tok == 0:
            ctx.save_for_backward(
                ht, hs, wt, ws,
                torch.empty((0,), device=dev, dtype=torch.bool),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.ones((), device=dev, dtype=torch.float32),
            )
            ctx.hs_shape = tuple(h_student.shape)
            ctx.hs_dtype = h_student.dtype
            ctx.ws_dtype = w_student.dtype
            ctx.v_chk = v_chk
            ctx.t_chk = t_chk
            return torch.zeros((), device=dev, dtype=torch.float32)

        if valid_mask is not None:
            val_1d = valid_mask.detach().reshape(-1).to(device=dev).ne(0)
            if int(val_1d.size(0)) != m_tok:
                raise ValueError(f"valid_mask numel={int(val_1d.size(0))} != tokens={m_tok}")
            ht = torch.where(val_1d.unsqueeze(-1), ht, torch.zeros_like(ht))
            hs = torch.where(val_1d.unsqueeze(-1), hs, torch.zeros_like(hs))
            denom = val_1d.to(dtype=torch.float32).sum().clamp(min=1.0)
        else:
            val_1d = torch.ones((m_tok,), device=dev, dtype=torch.bool)
            denom = torch.full((), float(m_tok), device=dev, dtype=torch.float32)

        max_t_all = torch.empty((m_tok,), device=dev, dtype=torch.float32)
        lse_t_all = torch.empty((m_tok,), device=dev, dtype=torch.float32)
        max_s_all = torch.empty((m_tok,), device=dev, dtype=torch.float32)
        lse_s_all = torch.empty((m_tok,), device=dev, dtype=torch.float32)
        kl_acc = torch.zeros((), device=dev, dtype=torch.float32)

        with _no_autocast_ctx():
            for t0 in range(0, m_tok, t_chk):
                t1 = min(m_tok, t0 + t_chk)
                m_c = t1 - t0
                ht_c = ht[t0:t1].to(dtype=torch.float32)
                hs_c = hs[t0:t1].to(dtype=torch.float32)
                val_c = val_1d[t0:t1]

                max_t = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float32)
                sum_t = torch.zeros((m_c,), device=dev, dtype=torch.float32)
                max_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float32)
                sum_s = torch.zeros((m_c,), device=dev, dtype=torch.float32)
                for v0 in range(0, v_sz, v_chk):
                    v1 = min(v_sz, v0 + v_chk)
                    zt = F.linear(ht_c, wt[v0:v1].to(dtype=torch.float32))
                    zs = F.linear(hs_c, ws[v0:v1].to(dtype=torch.float32))
                    mt = zt.amax(dim=-1)
                    nm_t = torch.maximum(max_t, mt)
                    sc_t = torch.where(torch.isfinite(max_t), torch.exp((max_t - nm_t).clamp(max=0.0)), torch.zeros_like(max_t))
                    sum_t = sum_t * sc_t + torch.exp((zt - nm_t.unsqueeze(-1)).clamp(max=0.0)).sum(dim=-1)
                    max_t = nm_t
                    ms = zs.amax(dim=-1)
                    nm_s = torch.maximum(max_s, ms)
                    sc_s = torch.where(torch.isfinite(max_s), torch.exp((max_s - nm_s).clamp(max=0.0)), torch.zeros_like(max_s))
                    sum_s = sum_s * sc_s + torch.exp((zs - nm_s.unsqueeze(-1)).clamp(max=0.0)).sum(dim=-1)
                    max_s = nm_s
                lse_t = torch.log(sum_t.clamp(min=1.0e-30))
                lse_s = torch.log(sum_s.clamp(min=1.0e-30))
                max_t_all[t0:t1] = max_t
                lse_t_all[t0:t1] = lse_t
                max_s_all[t0:t1] = max_s
                lse_s_all[t0:t1] = lse_s

                kl_row = torch.zeros((m_c,), device=dev, dtype=torch.float32)
                for v0 in range(0, v_sz, v_chk):
                    v1 = min(v_sz, v0 + v_chk)
                    zt = F.linear(ht_c, wt[v0:v1].to(dtype=torch.float32))
                    zs = F.linear(hs_c, ws[v0:v1].to(dtype=torch.float32))
                    log_pt = (zt - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                    log_ps = (zs - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                    pt = torch.exp(log_pt.clamp(max=0.0))
                    kl_row = kl_row + torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt)).sum(dim=-1)
                kl_acc = kl_acc + torch.where(val_c, kl_row, torch.zeros_like(kl_row)).sum()

        ctx.save_for_backward(ht, hs, wt, ws, val_1d, max_t_all, lse_t_all, max_s_all, lse_s_all, denom)
        ctx.hs_shape = tuple(h_student.shape)
        ctx.hs_dtype = h_student.dtype
        ctx.ws_dtype = w_student.dtype
        ctx.v_chk = v_chk
        ctx.t_chk = t_chk
        return kl_acc / denom

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        ht, hs, wt, ws, val_1d, max_t_all, lse_t_all, max_s_all, lse_s_all, denom = ctx.saved_tensors
        m_tok = int(ht.size(0))
        v_sz = int(wt.size(0))
        d_m = int(ht.size(1))
        dev = hs.device
        need_hs = bool(ctx.needs_input_grad[1])
        need_ws = bool(ctx.needs_input_grad[3])

        grad_hs = torch.zeros((m_tok, d_m), device=dev, dtype=torch.float32) if need_hs else None
        grad_ws = torch.zeros((v_sz, d_m), device=dev, dtype=torch.float32) if need_ws else None

        if m_tok > 0 and (need_hs or need_ws):
            g_scale = grad_output.to(device=dev, dtype=torch.float32) / denom
            v_chk = int(ctx.v_chk)
            t_chk = int(ctx.t_chk)
            with _no_autocast_ctx():
                for t0 in range(0, m_tok, t_chk):
                    t1 = min(m_tok, t0 + t_chk)
                    ht_c = ht[t0:t1].to(dtype=torch.float32)
                    hs_c = hs[t0:t1].to(dtype=torch.float32)
                    val_f = val_1d[t0:t1].to(dtype=torch.float32).unsqueeze(-1) * g_scale
                    max_t = max_t_all[t0:t1].unsqueeze(-1)
                    lse_t = lse_t_all[t0:t1].unsqueeze(-1)
                    max_s = max_s_all[t0:t1].unsqueeze(-1)
                    lse_s = lse_s_all[t0:t1].unsqueeze(-1)
                    for v0 in range(0, v_sz, v_chk):
                        v1 = min(v_sz, v0 + v_chk)
                        ws_c = ws[v0:v1].to(dtype=torch.float32)
                        zt = F.linear(ht_c, wt[v0:v1].to(dtype=torch.float32))
                        zs = F.linear(hs_c, ws_c)
                        pt = torch.exp(((zt - max_t) - lse_t).clamp(max=0.0))
                        ps = torch.exp(((zs - max_s) - lse_s).clamp(max=0.0))
                        dz = (ps - pt) * val_f  # [m_c, c]
                        if grad_hs is not None:
                            grad_hs[t0:t1] = grad_hs[t0:t1] + dz @ ws_c
                        if grad_ws is not None:
                            grad_ws[v0:v1] = grad_ws[v0:v1] + dz.transpose(0, 1) @ hs_c

        g_hs_out = None if grad_hs is None else grad_hs.reshape(ctx.hs_shape).to(dtype=ctx.hs_dtype)
        g_ws_out = None if grad_ws is None else grad_ws.to(dtype=ctx.ws_dtype)
        return None, g_hs_out, None, g_ws_out, None, None, None


def _chunked_teacher_kl_loss(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    w_teacher: torch.Tensor,
    w_student: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
) -> torch.Tensor:
    """True `O(tok_chunk * vocab_chunk)` Teacher->Student KL loss (ZERO `[M, V]` saved activations
    or GEMMs when `vocab_chunk_size < V`; exact value & analytical gradient with `0 * NaN` mask isolation)."""
    v_chk = _validate_pos_int(vocab_chunk_size, "vocab_chunk_size")
    t_chk = _validate_pos_int(tok_chunk_size, "tok_chunk_size")
    return _ChunkedTeacherKLLossFn.apply(
        h_teacher, h_student, w_teacher, w_student, valid_mask, v_chk, t_chk
    )


def heal_hybrid_with_o6_v73(
    teacher: Qwen2HybridModelV73,
    student: Qwen2HybridModelV73,
    train_batches: Sequence[torch.Tensor],
    *,
    train_doc_ids: Sequence[torch.Tensor | None] | None = None,
    train_attention_masks: Sequence[torch.Tensor | None] | None = None,
    steps: int,
    lr: float = 2.0e-4,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    allow_skipped_steps: bool = False,
) -> dict[str, Any]:
    """Optional short AdamW-free `O6` healing burst (`ChordATGOptim(mode="O6")`, `4.0 B/param`).

    B5/B6/N6: Rejects FP64 or biased `lm_head` up front, enforces chunked zero-`[M, V]` analytical
    backward, tracks accepted vs skipped updates from `opt.nonfinite_skips`, queries live
    `opt.persistent_state_bytes()`, and evaluates `final_kl_loss` AFTER the final optimizer step."""
    n_steps = _validate_pos_int(steps, "steps")
    if len(train_batches) == 0:
        raise ValueError("train_batches must be non-empty when heal_steps > 0")
    if train_doc_ids is not None and len(train_doc_ids) != len(train_batches):
        raise ValueError(f"len(train_doc_ids)={len(train_doc_ids)} != len(train_batches)={len(train_batches)}")
    if train_attention_masks is not None and len(train_attention_masks) != len(train_batches):
        raise ValueError(
            f"len(train_attention_masks)={len(train_attention_masks)} != len(train_batches)={len(train_batches)}"
        )
    if student.embed_tokens.weight.dtype == torch.float64 or teacher.embed_tokens.weight.dtype == torch.float64:
        raise ValueError("heal_hybrid_with_o6_v73 does not support float64 weights; use bf16, fp16, or fp32")
    if getattr(teacher.lm_head, "bias", None) is not None or getattr(student.lm_head, "bias", None) is not None:
        raise ValueError("heal_hybrid_with_o6_v73 requires bias-free lm_head weights")

    if str(_V67_DIR) not in sys.path:
        sys.path.insert(0, str(_V67_DIR))
    import optim_chord_v67 as opt67  # noqa: E402

    dev = student.embed_tokens.weight.device
    v_sz = int(student.lm_head.weight.size(0))
    eff_v_chunk = min(int(vocab_chunk_size), max(1, v_sz - 1)) if v_sz > 1 else 1
    teacher.eval()
    student.train()
    param_groups = opt67.build_atg_param_groups(student, base_lr=float(lr), base_wd=0.01)
    opt = opt67.ChordATGOptim(param_groups, lr=float(lr), mode="O6")
    pre_step_losses: list[float] = []
    accepted_steps = 0
    skipped_steps = 0
    t0 = time.perf_counter()

    last_tok = train_batches[0].to(device=dev, dtype=torch.long)
    last_doc: torch.Tensor | None = None
    last_msk: torch.Tensor | None = None
    for step in range(n_steps):
        b_idx = step % len(train_batches)
        tok = train_batches[b_idx].to(device=dev, dtype=torch.long)
        d_id = (
            None
            if (train_doc_ids is None or train_doc_ids[b_idx] is None)
            else train_doc_ids[b_idx].to(device=dev, dtype=torch.long)
        )
        a_msk = (
            None
            if (train_attention_masks is None or train_attention_masks[b_idx] is None)
            else train_attention_masks[b_idx].to(device=dev, dtype=torch.long)
        )
        last_tok, last_doc, last_msk = tok, d_id, a_msk
        with torch.no_grad():
            h_t = teacher.forward_hidden(tok, doc_ids=d_id, attention_mask=a_msk)
        opt.zero_grad(set_to_none=True)
        h_s = student.forward_hidden(tok, doc_ids=d_id, attention_mask=a_msk)
        loss = _chunked_teacher_kl_loss(
            h_t,
            h_s,
            teacher.lm_head.weight,
            student.lm_head.weight,
            valid_mask=a_msk,
            vocab_chunk_size=eff_v_chunk,
            tok_chunk_size=tok_chunk_size,
        )
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite O6 healing KL loss at step {step}: {loss_val!r}")
        loss.backward()
        skips_before = int(opt.nonfinite_skips)
        opt.step()
        skips_after = int(opt.nonfinite_skips)
        if skips_after > skips_before:
            skipped_steps += skips_after - skips_before
            if not allow_skipped_steps:
                raise RuntimeError(
                    f"ChordATGOptim skipped step {step} due to non-finite gradients (skips={skipped_steps})"
                )
        else:
            accepted_steps += 1
        pre_step_losses.append(loss_val)

    # B6: Evaluate post-update final KL loss AFTER the final optimizer step!
    student.eval()
    with torch.no_grad():
        h_t_fin = teacher.forward_hidden(last_tok, doc_ids=last_doc, attention_mask=last_msk)
        h_s_fin = student.forward_hidden(last_tok, doc_ids=last_doc, attention_mask=last_msk)
        final_kl_post = float(
            _chunked_teacher_kl_loss(
                h_t_fin,
                h_s_fin,
                teacher.lm_head.weight,
                student.lm_head.weight,
                valid_mask=last_msk,
                vocab_chunk_size=eff_v_chunk,
                tok_chunk_size=tok_chunk_size,
            ).item()
        )
    if not math.isfinite(final_kl_post):
        raise RuntimeError(f"Non-finite post-update O6 healing KL loss: {final_kl_post!r}")

    opt_state_info = opt.persistent_state_bytes()
    params_info = count_model_parameters(student)
    return {
        "optimizer": "ChordATGOptim(mode=O6)",
        "requested_steps": n_steps,
        "accepted_steps": accepted_steps,
        "skipped_steps": skipped_steps,
        "lr": float(lr),
        "vocab_chunk_size": eff_v_chunk,
        "initial_kl_loss": pre_step_losses[0],
        "final_kl_loss": final_kl_post,
        "pre_step_losses": pre_step_losses,
        "actual_o6_persistent_state_bytes": int(opt_state_info["total_persistent_bytes"]),
        "theoretical_o6_state_bytes": int(params_info["o6_optimizer_state_bytes"]),
        "adamw_groups": int(opt_state_info["adamw_groups"]),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ============================================================================
# SECTION 5: Unified §8.3 Evaluation, NIAH, Timing & Provenance Orchestrator
# ============================================================================


def generate_synthetic_disjoint_splits(
    vocab_size: int,
    *,
    cal_train_shape: tuple[int, int] = (2, 48),
    cal_val_shape: tuple[int, int] = (2, 48),
    eval_domains: Sequence[str] = ("prose", "code", "math"),
    eval_batches_per_domain: int = 2,
    eval_batch_shape: tuple[int, int] = (2, 48),
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic, strictly seed-disjoint calibration vs held-out multi-domain splits."""
    v_sz = _validate_pos_int(vocab_size, "vocab_size", min_val=16)
    g_tr = torch.Generator().manual_seed(int(seed) + 101)
    g_va = torch.Generator().manual_seed(int(seed) + 202)
    cal_train_ids = torch.randint(0, v_sz, cal_train_shape, generator=g_tr, dtype=torch.long)
    cal_val_ids = torch.randint(0, v_sz, cal_val_shape, generator=g_va, dtype=torch.long)

    domain_batches: dict[str, list[eval73.EvalBatchV73]] = {}
    dataset_descs: list[eval73.DatasetProvenanceV73] = []
    for d_idx, dom in enumerate(eval_domains):
        g_dom = torch.Generator().manual_seed(int(seed) + 1000 + 37 * d_idx)
        b_list: list[eval73.EvalBatchV73] = []
        tok_cnt = 0
        for _ in range(eval_batches_per_domain):
            ids = torch.randint(0, v_sz, eval_batch_shape, generator=g_dom, dtype=torch.long)
            b_list.append(eval73.EvalBatchV73(input_ids=ids, target_ids=ids))
            tok_cnt += int(ids.size(0) * max(0, ids.size(1) - 1))
        domain_batches[str(dom)] = b_list
        dataset_descs.append(
            eval73.DatasetProvenanceV73(
                name=f"synthetic_qwen2_eval_{dom}",
                split="heldout_eval",
                domain=str(dom),
                token_count=tok_cnt,
                n_docs=int(eval_batches_per_domain * eval_batch_shape[0]),
            )
        )
    return {
        "cal_train_ids": cal_train_ids,
        "cal_val_ids": cal_val_ids,
        "domain_batches": domain_batches,
        "dataset_provenance": dataset_descs,
    }


@torch.no_grad()
def benchmark_model_ttft_and_decode(
    model: Qwen2HybridModelV73,
    *,
    prefill_seqlens: Sequence[int] = (1024, 4096),
    decode_steps: int = 32,
    decode_context_len: int = 0,
    warmup_iters: int = 2,
    timed_iters: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Whole-model prefill TTFT (`ms` & `tok/s`, including final-token `lm_head` + greedy argmax)
    and streaming single-token decode (`ms/tok` & `tok/s`, true `O(1)` Design-D + `O(log T)` Dyadic
    caches, including `lm_head` + greedy argmax), using `torch.cuda.Event` on GPU."""
    dev = model.embed_tokens.weight.device
    v_sz = model.cfg.vocab_size
    g = torch.Generator().manual_seed(int(seed) + 909)
    is_cuda = dev.type == "cuda"

    def _time_fn(fn: Any, n_warm: int, n_run: int) -> float:
        for _ in range(n_warm):
            fn()
        if is_cuda:
            stream = torch.cuda.current_stream(dev)
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(stream)
            for _ in range(n_run):
                fn()
            ev1.record(stream)
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1)) / float(n_run)
        t0 = time.perf_counter()
        for _ in range(n_run):
            fn()
        return 1000.0 * (time.perf_counter() - t0) / float(n_run)

    prefill_results: dict[str, Any] = {}
    for seq_l in prefill_seqlens:
        t_len = _validate_pos_int(seq_l, "prefill_seqlen")
        inp = torch.randint(0, v_sz, (1, t_len), generator=g, dtype=torch.long).to(device=dev)

        def _prefill_step(_x: torch.Tensor = inp) -> torch.Tensor:
            h = model.forward_hidden(_x)
            return model.lm_head(h[:, -1:, :]).argmax(dim=-1)

        ms = _time_fn(_prefill_step, warmup_iters, timed_iters)
        prefill_results[str(t_len)] = {
            "seqlen": t_len,
            "ttft_ms": round(ms, 4),
            "prefill_tok_per_sec": round(1000.0 * float(t_len) / max(ms, 1.0e-9), 2),
        }

    # Streaming decode throughput over `decode_steps` tokens (optionally after `decode_context_len` warmup tokens!)
    n_dec = _validate_pos_int(decode_steps, "decode_steps")
    n_ctx = _validate_nonneg_int(decode_context_len, "decode_context_len")
    ctx_toks = torch.randint(0, v_sz, (n_ctx, 1, 1), generator=g, dtype=torch.long).to(device=dev) if n_ctx > 0 else None
    dec_toks = torch.randint(0, v_sz, (n_dec, 1, 1), generator=g, dtype=torch.long).to(device=dev)

    # Pre-populate context caches ONCE before timing so timed decode measures pure per-token generation at `n_ctx`!
    base_caches = model.init_decode_caches(bsz=1, max_seqlen=n_ctx + n_dec + 1)
    if ctx_toks is not None:
        for ci in range(n_ctx):
            _ = model.decode_step_hidden(ctx_toks[ci], base_caches)

    def _run_decode_once() -> float:
        caches = copy.deepcopy(base_caches)
        if is_cuda:
            stream = torch.cuda.current_stream(dev)
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(stream)
            for step_i in range(n_dec):
                h_d = model.decode_step_hidden(dec_toks[step_i], caches)
                _ = model.lm_head(h_d).argmax(dim=-1)
            ev1.record(stream)
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1))
        t0 = time.perf_counter()
        for step_i in range(n_dec):
            h_d = model.decode_step_hidden(dec_toks[step_i], caches)
            _ = model.lm_head(h_d).argmax(dim=-1)
        return 1000.0 * (time.perf_counter() - t0)

    for _ in range(max(1, warmup_iters // 2)):
        _run_decode_once()
    n_dec_runs = max(1, timed_iters // 2)
    dec_total_ms = sum(_run_decode_once() for _ in range(n_dec_runs)) / float(n_dec_runs)
    ms_per_tok = dec_total_ms / float(n_dec)
    return {
        "device": str(dev),
        "timing_backend": "cuda_event" if is_cuda else "perf_counter",
        "includes_lm_head": True,
        "prefill": prefill_results,
        "decode": {
            "decode_context_len": n_ctx,
            "decode_steps": n_dec,
            "total_ms": round(dec_total_ms, 4),
            "ms_per_tok": round(ms_per_tok, 4),
            "decode_tok_per_sec": round(1000.0 / max(ms_per_tok, 1.0e-9), 2),
        },
    }


def run_qwen25_hybrid_pilot_v73(
    teacher: Qwen2HybridModelV73,
    *,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    domain_batches: Mapping[str, Sequence[eval73.EvalBatchV73]],
    niah_probes: Sequence[eval73.NIAHProbeV73],
    h_cfg: HybridConversionConfigV73,
    dataset_provenance: Sequence[eval73.DatasetProvenanceV73] = (),
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    niah_autoregressive: bool = False,
    niah_batch_size: int = 1,
    run_timing_benchmark: bool = False,
    prefill_seqlens: Sequence[int] = (1024, 4096),
    decode_steps: int = 32,
    decode_context_len: int = 0,
    extra_notes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the complete §8.3 4-arm comparison (`Teacher`, `Control A`, `Hybrid D18`,
    `Ablation U18`, plus optional `O6` healed hybrid) and return a strict RFC-8259 JSON dict."""
    dev = teacher.embed_tokens.weight.device
    teacher.eval()

    comp = compile_qwen2_hybrid_arms_v73(
        teacher,
        cal_train_ids,
        cal_val_ids,
        h_cfg,
        cal_train_doc_ids=cal_train_doc_ids,
        cal_val_doc_ids=cal_val_doc_ids,
    )
    arms: dict[str, Qwen2HybridModelV73] = dict(comp["arms"])

    o6_heal_report: dict[str, Any] | None = None
    if h_cfg.heal_steps > 0:
        healed = copy.deepcopy(arms["hybrid_d18_compiled"])
        o6_heal_report = heal_hybrid_with_o6_v73(
            teacher,
            healed,
            [cal_train_ids],
            train_doc_ids=[cal_train_doc_ids],
            steps=h_cfg.heal_steps,
            lr=h_cfg.heal_lr,
            vocab_chunk_size=min(int(h_cfg.heal_vocab_chunk_size), teacher.cfg.vocab_size),
            tok_chunk_size=int(tok_chunk_size),
        )
        arms["hybrid_d18_o6_healed"] = healed

    # Shared teacher hidden callable accepting both doc_ids and attention_mask cleanly
    def _make_hidden_fn(mod: Qwen2HybridModelV73) -> Any:
        def _fn(
            input_ids: torch.Tensor,
            doc_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return mod.forward_hidden(input_ids, doc_ids=doc_ids, attention_mask=attention_mask)
        return _fn

    t_hidden_fn = _make_hidden_fn(teacher)
    v_chunk = min(int(vocab_chunk_size), teacher.cfg.vocab_size)

    arm_reports: dict[str, Any] = {}
    for arm_name, arm_mod in arms.items():
        arm_mod.eval()
        s_hidden_fn = _make_hidden_fn(arm_mod)
        kl_ppl = eval73.evaluate_multidomain_kl_ppl_v73(
            domain_batches,
            teacher_head=teacher.lm_head,
            student_head=arm_mod.lm_head,
            teacher_hidden_fn=t_hidden_fn,
            student_hidden_fn=s_hidden_fn,
            shift_labels=True,
            vocab_chunk_size=v_chunk,
            tok_chunk_size=int(tok_chunk_size),
            path_label=arm_name,
            device=dev,
        )
        niah_res = eval73.evaluate_niah_suite_v73(
            niah_probes,
            teacher_hidden_fn=t_hidden_fn,
            student_hidden_fn=s_hidden_fn,
            teacher_head=teacher.lm_head,
            student_head=arm_mod.lm_head,
            autoregressive=bool(niah_autoregressive),
            batch_size=int(niah_batch_size),
            vocab_chunk_size=v_chunk,
            path_label=arm_name,
            device=dev,
        )
        cache_rep = compute_model_streaming_cache_report(arm_mod, seqlens=h_cfg.cache_eval_seqlens)
        timing_rep = (
            benchmark_model_ttft_and_decode(
                arm_mod,
                prefill_seqlens=prefill_seqlens,
                decode_steps=decode_steps,
                decode_context_len=decode_context_len,
                seed=h_cfg.seed,
            )
            if run_timing_benchmark
            else None
        )
        arm_reports[arm_name] = {
            "parameters": count_model_parameters(arm_mod),
            "kl_ppl": kl_ppl,
            "niah": niah_res,
            "streaming_cache": cache_rep,
            "timing": timing_rep,
        }

    teacher_timing = (
        benchmark_model_ttft_and_decode(
            teacher,
            prefill_seqlens=prefill_seqlens,
            decode_steps=decode_steps,
            decode_context_len=decode_context_len,
            seed=h_cfg.seed,
        )
        if run_timing_benchmark
        else None
    )

    # Analytical Qwen2.5-0.5B accounting cross-check whenever dimensions match `Qwen25HybridSpec`
    q25_ref_check: dict[str, Any] | None = None
    if teacher.cfg.matches_qwen25_0p5b_spec():
        ref_acc = a2d73.qwen25_0p5b_hybrid_accounting(seqlen=8192)
        hy_params = comp["parameter_accounting"]["hybrid_d18_compiled"]["total_trainable_params"]
        t_params = comp["parameter_accounting"]["teacher"]["total_trainable_params"]
        hy_cache_8k = arm_reports["hybrid_d18_compiled"]["streaming_cache"].get("8192")
        q25_ref_check = {
            "exact_teacher_params_match": (t_params == ref_acc["teacher_params"]),
            "exact_hybrid_params_match": (hy_params == ref_acc["hybrid_params"]),
            "exact_t8192_cache_match": (
                hy_cache_8k is not None and hy_cache_8k["model_active_cache_bytes"] == ref_acc["hybrid_cache_bytes"]
            ),
            "ref_teacher_params": ref_acc["teacher_params"],
            "ref_hybrid_params": ref_acc["hybrid_params"],
            "ref_o6_state_bytes": ref_acc["o6_state_bytes"],
            "ref_t8192_hybrid_cache_bytes": ref_acc["hybrid_cache_bytes"],
            "exact_t8192_runtime_cache_bytes": (None if hy_cache_8k is None else hy_cache_8k["exact_runtime_cache_bytes"]),
            "exact_t8192_runtime_reduction": (
                None if hy_cache_8k is None else hy_cache_8k["exact_runtime_reduction_vs_teacher"]
            ),
            "ref_t8192_teacher_cache_bytes": ref_acc["teacher_cache_bytes"],
            "ref_t8192_cache_reduction": round(float(ref_acc["cache_reduction_ratio"]), 4),
        }

    # Key head-to-head §8.3 deltas
    hy_agg = arm_reports["hybrid_d18_compiled"]["kl_ppl"]["aggregate"]
    ca_agg = arm_reports["control_a_pruned_attn"]["kl_ppl"]["aggregate"]
    ab_agg = arm_reports["ablation_u18_uncompiled"]["kl_ppl"]["aggregate"]
    max_t_key = str(h_cfg.cache_eval_seqlens[-1])
    head_to_head = {
        "hybrid_kl_t_to_s": float(hy_agg["kl_t_to_s"]),
        "control_a_kl_t_to_s": float(ca_agg["kl_t_to_s"]),
        "ablation_u18_kl_t_to_s": float(ab_agg["kl_t_to_s"]),
        "hybrid_vs_control_a_kl_delta": float(hy_agg["kl_t_to_s"]) - float(ca_agg["kl_t_to_s"]),
        "hybrid_vs_uncompiled_ablation_kl_gain": float(ab_agg["kl_t_to_s"]) - float(hy_agg["kl_t_to_s"]),
        "hybrid_top1_agreement": float(hy_agg["top1_agreement"]),
        "control_a_top1_agreement": float(ca_agg["top1_agreement"]),
        "ablation_u18_top1_agreement": float(ab_agg["top1_agreement"]),
        "hybrid_rel_ppl_delta_pct": hy_agg["rel_ppl_delta_pct"],
        "control_a_rel_ppl_delta_pct": ca_agg["rel_ppl_delta_pct"],
        "ablation_u18_rel_ppl_delta_pct": ab_agg["rel_ppl_delta_pct"],
        "hybrid_active_cache_reduction_at_max_t": arm_reports["hybrid_d18_compiled"]["streaming_cache"][max_t_key][
            "reduction_vs_teacher"
        ],
        "hybrid_exact_runtime_cache_reduction_at_max_t": arm_reports["hybrid_d18_compiled"]["streaming_cache"][max_t_key][
            "exact_runtime_reduction_vs_teacher"
        ],
        "control_a_active_cache_reduction_at_max_t": arm_reports["control_a_pruned_attn"]["streaming_cache"][max_t_key][
            "reduction_vs_teacher"
        ],
        "exact_student_param_parity": True,
    }

    dep_files = [
        _THIS_FILE,
        _V70_DIR / "attn_to_delta_transport_v73.py",
        _V70_DIR / "subquadratic_grouped_paged_v73.py",
        _V70_DIR / "atg_transport_v70.py",
        _V70_DIR / "eval_suite_v73.py",
        _V67_DIR / "optim_chord_v67.py",
    ]
    prov_notes: dict[str, Any] = {
        "experiment": "chord_v73_section_8_3_all_attn_to_hybrid_qwen25",
        "gradient_steps_zero_backprop": 0,
        "optional_o6_heal_steps": int(h_cfg.heal_steps),
    }
    if extra_notes:
        prov_notes.update(dict(extra_notes))

    provenance = eval73.build_provenance_metadata(
        device=dev,
        datasets=dataset_provenance,
        teacher_config=asdict(teacher.cfg),
        student_config=asdict(h_cfg),
        seeds={"pilot_seed": int(h_cfg.seed)},
        student_path_label="hybrid_d18_compiled",
        repo_root=_REPO_ROOT,
        extra_dependency_files=dep_files,
        notes=prov_notes,
    )

    report: dict[str, Any] = {
        "schema_version": "chord_v73_qwen25_hybrid_pilot_v1",
        "provenance": provenance,
        "teacher_config": asdict(teacher.cfg),
        "hybrid_config": asdict(h_cfg),
        "parameter_accounting": comp["parameter_accounting"],
        "qwen25_0p5b_exact_spec_check": q25_ref_check,
        "layer_selection_dp": comp["layer_selection_dp"],
        "ffn_allocation": comp["ffn_allocation"],
        "per_layer_survey": comp["per_layer_survey"],
        "compile_elapsed_sec": comp["compile_elapsed_sec"],
        "o6_healing": o6_heal_report,
        "teacher_timing": teacher_timing,
        "arms": arm_reports,
        "head_to_head_section_8_3": head_to_head,
    }
    eval73.assert_strict_rfc8259_json(report)
    return report


# ============================================================================
# SECTION 6: Real HuggingFace `Qwen/Qwen2.5-0.5B` Loader & Text Stream Builder
# ============================================================================


def _load_hf_qwen2_and_tokenizer(
    model_id: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    revision: str | None = None,
) -> tuple[Qwen2HybridModelV73, Any, dict[str, Any]]:
    """Load real HuggingFace `Qwen/Qwen2.5-0.5B` (or any `Qwen2ForCausalLM`) into `Qwen2HybridModelV73`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    kw: dict[str, Any] = {"low_cpu_mem_usage": True}
    if revision is not None:
        kw["revision"] = str(revision)
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    except TypeError:
        hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
    tok = AutoTokenizer.from_pretrained(model_id, **({"revision": str(revision)} if revision else {}))
    teacher = Qwen2HybridModelV73.from_hf_qwen2(hf_model, device=device, dtype=dtype)
    meta = {
        "hf_model_id": str(model_id),
        "hf_revision": revision,
        "hf_model_class": type(hf_model).__name__,
        "dtype": str(dtype),
    }
    del hf_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return teacher, tok, meta


def _build_hf_eval_and_cal_batches(
    tokenizer: Any,
    vocab_size: int,
    *,
    cal_train_seqs: int = 4,
    cal_val_seqs: int = 2,
    cal_seqlen: int = 512,
    eval_seqlen: int = 512,
    eval_batches_per_domain: int = 4,
    seed: int = 42,
    synthetic_data: bool = False,
    allow_synthetic_fallback: bool = False,
) -> dict[str, Any]:
    """Load disjoint real HuggingFace `wikitext-2-raw-v1` text splits with explicit article-boundary
    `doc_ids` tracking. Fails closed on dataset load failure unless `allow_synthetic_fallback=True`
    or `synthetic_data=True` is explicitly requested."""
    if synthetic_data:
        out_syn = generate_synthetic_disjoint_splits(
            vocab_size,
            cal_train_shape=(cal_train_seqs, cal_seqlen),
            cal_val_shape=(cal_val_seqs, cal_seqlen),
            eval_domains=("prose", "code", "math"),
            eval_batches_per_domain=eval_batches_per_domain,
            eval_batch_shape=(1, eval_seqlen),
            seed=seed,
        )
        out_syn["cal_train_doc_ids"] = None
        out_syn["cal_val_doc_ids"] = None
        out_syn["data_source"] = "synthetic_explicit"
        return out_syn

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ds_va = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        ds_te = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

        def _pack_stream_with_docs(rows: Any, n_seqs: int, seqlen: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            need = n_seqs * seqlen
            tok_buf: list[int] = []
            doc_buf: list[int] = []
            cur_doc = 0
            saw_any = False
            for row in rows:
                txt = str(row.get("text", "")).strip()
                if not txt:
                    continue
                # WikiText-2 top-level article header `= Title =` (not `= = Sub = =`) starts a new document
                is_article_hdr = txt.startswith("= ") and txt.endswith(" =") and (not txt.startswith("= ="))
                if is_article_hdr and saw_any:
                    cur_doc += 1
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if ids:
                    saw_any = True
                    tok_buf.extend(int(i) for i in ids)
                    doc_buf.extend([cur_doc] * len(ids))
                if len(tok_buf) >= need:
                    break
            if len(tok_buf) < need:
                raise RuntimeError(f"Insufficient tokens in WikiText split: got {len(tok_buf)} < {need}")
            t_mat = torch.tensor(tok_buf[:need], dtype=torch.long).reshape(n_seqs, seqlen)
            d_mat = torch.tensor(doc_buf[:need], dtype=torch.long).reshape(n_seqs, seqlen)
            n_docs = len(set(doc_buf[:need]))
            return t_mat, d_mat, n_docs

        cal_tr, cal_tr_doc, _ = _pack_stream_with_docs(ds_tr, cal_train_seqs, cal_seqlen)
        cal_va, cal_va_doc, _ = _pack_stream_with_docs(ds_va, cal_val_seqs, cal_seqlen)
        eval_toks, eval_docs, eval_n_docs = _pack_stream_with_docs(ds_te, eval_batches_per_domain, eval_seqlen)
        batches = [
            eval73.EvalBatchV73(
                input_ids=eval_toks[i : i + 1],
                target_ids=eval_toks[i : i + 1],
                doc_ids=eval_docs[i : i + 1],
            )
            for i in range(eval_batches_per_domain)
        ]
        # N3: Count actual same-document shifted transitions rather than assuming zero doc boundaries!
        same_doc_transitions = int((eval_docs[:, 1:] == eval_docs[:, :-1]).sum().item()) if eval_seqlen > 1 else 0
        return {
            "cal_train_ids": cal_tr,
            "cal_val_ids": cal_va,
            "cal_train_doc_ids": cal_tr_doc,
            "cal_val_doc_ids": cal_va_doc,
            "domain_batches": {"prose_wikitext2_test": batches},
            "dataset_provenance": [
                eval73.DatasetProvenanceV73(
                    name="wikitext-2-raw-v1",
                    split="test",
                    domain="prose",
                    token_count=same_doc_transitions,
                    n_docs=int(eval_n_docs),
                )
            ],
            "data_source": "wikitext-2-raw-v1",
        }
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Failed to load real HuggingFace dataset `wikitext-2-raw-v1` ({type(exc).__name__}: {exc}). "
                "Refusing silent fallback to synthetic tokens; pass --allow-synthetic-fallback or "
                "--synthetic-data explicitly if synthetic tokens are intended."
            ) from exc
        out_fb = generate_synthetic_disjoint_splits(
            vocab_size,
            cal_train_shape=(cal_train_seqs, cal_seqlen),
            cal_val_shape=(cal_val_seqs, cal_seqlen),
            eval_domains=("prose", "code", "math"),
            eval_batches_per_domain=eval_batches_per_domain,
            eval_batch_shape=(1, eval_seqlen),
            seed=seed,
        )
        out_fb["cal_train_doc_ids"] = None
        out_fb["cal_val_doc_ids"] = None
        out_fb["data_source"] = f"synthetic_fallback({type(exc).__name__})"
        return out_fb


# ============================================================================
# SECTION 7: Comprehensive CPU Self-Test & CLI Entrypoint
# ============================================================================


def _run_self_test() -> dict[str, Any]:
    """Fast, exhaustive CPU verification suite (`-B -Werror`) testing:
      1. Exact `Qwen25HybridSpec` `494,032,768 -> 411,457,408` integer accounting, analytical `35.47x`
         (`2,837,760 B`) AND exact runtime (`2,577,984 B`, `39.05x`) `T=8192` cache match (`B2`),
      2. Duck-typed HuggingFace `Qwen2ForCausalLM` adapter parity (`< 1e-12` FP64, tied + untied) &
         fail-closed validation (`hidden_act`, sliding window, `layer_types`, per-layer `attention_type`,
         `rope_scaling`, `lm_head.bias`, live/meta `tie_word_embeddings` consistency, `B1`),
      3. Exact streaming single-token decode vs full-sequence prefill parity (`< 1e-12` FP64, BF16
         lossless `prom_k`/`prom_v` storage) across `DesignD`, `Dyadic` (`O(log T)` carry-merge
         levels `0,1,2`), and full 4L hybrid model + single-byte exact runtime cache verification (`B2`)
         + cache-length validation (`N5`),
      4. Packed 2-doc document-local RoPE parity against standalone forward AND fresh per-document
         streaming decode on BOTH Doc 0 and Doc 1 (`< 1e-12` FP64, `B4`), packed NaN isolation,
         left/right padding numerical parity (`< 1e-12` FP64), and empty `(0, 10)` / `(2, 0)` shapes,
      5. `_ChunkedTeacherKLLossFn` value & analytical gradient parity vs true FP64 dense oracle (`< 1e-5`
         FP32, `N7`), `0 * NaN` valid-mask isolation, and runtime zero-`[M, V]` allocation trap (`B5`),
      6. Full `--smoke` 4-arm §8.3 pilot + `eval_suite_v73` KL/PPL + NIAH (TF+AR) + strict JSON +
         provenance dependency check (`N4`) + SDPA parity (`N2`) + heterogeneous-window rank-dependent
         DP brute-force optimality check (`B3`) + multi-row shared global article-ID check (`B7`) +
         `num_delta_layers=0` default-schedule check (`N8`),
      7. Optional AdamW-free `O6` healing (`ChordATGOptim(mode="O6")`): exact `actual == theoretical`
         state bytes, `adamw_groups == 0`, post-update `final_kl_loss` honesty, injected-NaN skip
         fail-closed guard (`B6`), and FP64 / biased `lm_head` upfront rejection (`N6`/`B5`),
      8. Upgraded positive-controlled `#666` dispatch purity (full `torch.device` + CPU-factory +
         oversize-alloc trap) on CPU and simulated CUDA (`FakeTensorMode`) across `forward_hidden`,
         `decode_step_hidden` through level-2 dyadic carry (`56` tokens), `_swiglu_width_distortions_gpu`,
         `DesignD.compile_from_teacher(sync_diagnostics=False)`, `Dyadic.calibrate_from_teacher(sync_diagnostics=False)`,
         and `_ChunkedTeacherKLLossFn` forward + backward (`B5`/`B8`).
    """
    import itertools
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    report: dict[str, Any] = {}

    # Shared upgraded `#666` dispatch spy (also used in Test 5 for zero-[M, V] allocation proof!)
    forbidden_ops = {
        "aten::nonzero",
        "aten::_local_scalar_dense",
        "aten::_linalg_check_errors",
        "aten::linalg_svd",
        "aten::_linalg_svd",
        "aten::linalg_qr",
        "aten::geqrf",
        "aten::qr",
        "aten::equal",
        "aten::masked_select",
    }

    def _has_bool_t(obj: Any) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (list, tuple)):
            return any(_has_bool_t(x) for x in obj)
        return False

    def _collect_full_devs(obj: Any, out: set[tuple[str, int | None]]) -> None:
        if isinstance(obj, torch.Tensor):
            out.add((str(obj.device.type), obj.device.index))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_full_devs(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_full_devs(x, out)

    def _collect_numels(obj: Any, out: list[int]) -> None:
        if isinstance(obj, torch.Tensor):
            out.append(int(obj.numel()))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_numels(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_numels(x, out)

    class _PuritySpy(TorchDispatchMode):
        def __init__(
            self,
            *,
            expect_device_type: str | None = None,
            max_alloc_numel: int | None = None,
            trap_host_methods: bool = True,
        ) -> None:
            super().__init__()
            self.expect_device_type = expect_device_type
            self.max_alloc_numel = max_alloc_numel
            self.trap_host_methods = trap_host_methods
            self.hits: list[str] = []
            self.bool_idx: list[str] = []
            self.transfers: list[str] = []
            self.cpu_factories: list[str] = []
            self.oversize_allocs: list[str] = []
            self.host_methods: list[str] = []
            self._orig_methods: dict[str, Any] = {}

        def __enter__(self) -> Any:
            super().__enter__()
            if self.trap_host_methods:
                for mname in ("tolist", "cpu", "numpy"):
                    orig = getattr(torch.Tensor, mname)
                    self._orig_methods[mname] = orig

                    def _wrap(t_self: torch.Tensor, *a: Any, _mn: str = mname, _orig: Any = orig, **kw: Any) -> Any:
                        self.host_methods.append(_mn)
                        return _orig(t_self, *a, **kw)

                    setattr(torch.Tensor, mname, _wrap)
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            for mname, orig in self._orig_methods.items():
                setattr(torch.Tensor, mname, orig)
            self._orig_methods.clear()
            super().__exit__(exc_type, exc_val, exc_tb)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = {} if kwargs is None else kwargs
            sname = func._schema.name if hasattr(func, "_schema") else str(func)
            if sname in forbidden_ops:
                self.hits.append(sname)
            if sname == "aten::index" and _has_bool_t(args[1:]):
                self.bool_idx.append(sname)
            in_d: set[tuple[str, int | None]] = set()
            _collect_full_devs(args, in_d)
            _collect_full_devs(kwargs, in_d)
            if (
                sname == "aten::copy_"
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and isinstance(args[1], torch.Tensor)
                and args[0].device != args[1].device
            ):
                self.transfers.append(f"aten::copy_:{args[1].device}->{args[0].device}")
            out = func(*args, **kwargs)
            out_d: set[tuple[str, int | None]] = set()
            _collect_full_devs(out, out_d)
            if in_d and out_d and ((not out_d.issubset(in_d)) or len(in_d) > 1):
                self.transfers.append(f"{sname}:{sorted(in_d)}->{sorted(out_d)}")
            if self.expect_device_type is not None and out_d:
                if any(dt != self.expect_device_type for dt, _ in out_d):
                    self.cpu_factories.append(f"{sname}:{sorted(out_d)}")
            if self.max_alloc_numel is not None:
                nums: list[int] = []
                _collect_numels(out, nums)
                for n_el in nums:
                    if n_el > self.max_alloc_numel:
                        self.oversize_allocs.append(f"{sname}:numel={n_el}>{self.max_alloc_numel}")
            return out

    # 1. Exact Qwen2.5-0.5B integer parameter & cache check (meta device = 0 RAM!)
    q25_mcfg = Qwen2ModelConfigV73()
    q25_hcfg = HybridConversionConfigV73()
    q25_meta_t = Qwen2HybridModelV73(q25_mcfg, device=torch.device("meta"), dtype=torch.bfloat16)
    q25_dd_sched = q25_hcfg.resolve_delta_window_schedule(q25_mcfg.num_layers)
    q25_modes: list[Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"]] = (
        ["design_d_delta"] * 18 + ["dyadic_grouped_paged"] * 6
    )
    q25_dd_cfgs = [q25_hcfg.make_design_d_config(w) for w in q25_dd_sched] + [None] * 6
    q25_meta_h = Qwen2HybridModelV73(
        q25_mcfg,
        ffn_widths=[q25_hcfg.target_ffn_dim] * 24,
        layer_modes=q25_modes,
        design_d_cfgs=q25_dd_cfgs,
        dyadic_cfg=q25_hcfg.make_dyadic_config(q25_mcfg.rotary_dim),
        device=torch.device("meta"),
        dtype=torch.bfloat16,
    )
    q25_meta_ca = Qwen2HybridModelV73(
        q25_mcfg,
        ffn_widths=[q25_hcfg.target_ffn_dim] * 24,
        layer_modes=["exact_attn"] * 24,
        device=torch.device("meta"),
        dtype=torch.bfloat16,
    )
    ref_acc = a2d73.qwen25_0p5b_hybrid_accounting(seqlen=8192)
    pt_q25 = count_model_parameters(q25_meta_t)
    ph_q25 = count_model_parameters(q25_meta_h)
    pca_q25 = count_model_parameters(q25_meta_ca)
    assert pt_q25["total_trainable_params"] == ref_acc["teacher_params"] == 494_032_768
    assert ph_q25["total_trainable_params"] == pca_q25["total_trainable_params"] == ref_acc["hybrid_params"] == 411_457_408
    assert ph_q25["o6_optimizer_state_bytes"] == ref_acc["o6_state_bytes"] == 1_645_829_632
    q25_cache = compute_model_streaming_cache_report(q25_meta_h, seqlens=(1024, 4096, 8192))
    assert q25_cache["8192"]["model_active_cache_bytes"] == ref_acc["hybrid_cache_bytes"] == 2_837_760
    assert q25_cache["8192"]["dense_teacher_cache_bytes"] == ref_acc["teacher_cache_bytes"] == 100_663_296
    assert abs(q25_cache["8192"]["reduction_vs_teacher"] - ref_acc["cache_reduction_ratio"]) < 1.0e-3
    assert q25_cache["8192"]["exact_runtime_cache_bytes"] <= q25_cache["8192"]["model_active_cache_bytes"]
    assert q25_cache["8192"]["exact_runtime_reduction_vs_teacher"] >= q25_cache["8192"]["reduction_vs_teacher"]
    # N8: num_delta_layers=0 works with default delta_windows (without requiring delta_windows=None!)
    assert HybridConversionConfigV73(num_delta_layers=0).resolve_delta_window_schedule(24) == ()
    report["1_qwen25_0p5b_exact_meta_accounting"] = {
        "teacher_params": pt_q25["total_trainable_params"],
        "hybrid_and_control_a_params": ph_q25["total_trainable_params"],
        "o6_state_bytes": ph_q25["o6_optimizer_state_bytes"],
        "t8192_analytical_cache_bytes": q25_cache["8192"]["model_active_cache_bytes"],
        "t8192_analytical_reduction": q25_cache["8192"]["reduction_vs_teacher"],
        "t8192_exact_runtime_cache_bytes": q25_cache["8192"]["exact_runtime_cache_bytes"],
        "t8192_exact_runtime_reduction": q25_cache["8192"]["exact_runtime_reduction_vs_teacher"],
    }

    # 2. Duck-typed HuggingFace Qwen2ForCausalLM adapter parity (FP64 < 1e-12, tied + untied + B1 fail-closed)
    m_cfg, h_cfg = make_smoke_configs()
    ref_teacher = build_synthetic_qwen2_teacher(m_cfg, seed=7, device=torch.device("cpu"), dtype=torch.float64)

    class _DuckHFModel(nn.Module):
        def __init__(self, src: Qwen2HybridModelV73, **cfg_overrides: Any) -> None:
            super().__init__()

            class _Cfg:
                num_hidden_layers = src.cfg.num_layers
                hidden_size = src.cfg.hidden_size
                intermediate_size = src.cfg.intermediate_size
                num_attention_heads = src.cfg.num_q_heads
                num_key_value_heads = src.cfg.num_kv_heads
                head_dim = src.cfg.head_dim
                vocab_size = src.cfg.vocab_size
                rms_norm_eps = src.cfg.rms_norm_eps
                rope_theta = src.cfg.rope_theta
                tie_word_embeddings = src.cfg.tie_word_embeddings

            self.config = _Cfg()
            for k, v in cfg_overrides.items():
                setattr(self.config, k, v)
            self.model = src
            self.lm_head = src.lm_head

    adapted = Qwen2HybridModelV73.from_hf_qwen2(_DuckHFModel(ref_teacher), device=torch.device("cpu"), dtype=torch.float64)
    x_id_chk = torch.randint(0, m_cfg.vocab_size, (2, 20), dtype=torch.long)
    with torch.no_grad():
        hf_err_tied = float((ref_teacher(x_id_chk) - adapted(x_id_chk)).abs().amax().item())
    assert hf_err_tied < 1.0e-12, f"HF tied adapter parity error: {hf_err_tied}"
    assert adapted.lm_head.weight.data_ptr() == adapted.embed_tokens.weight.data_ptr()

    # Untied embeddings + meta-device untied check + ALL B1 fail-closed architecture guards
    m_cfg_untied = Qwen2ModelConfigV73(**{**asdict(m_cfg), "tie_word_embeddings": False})
    ref_untied = build_synthetic_qwen2_teacher(m_cfg_untied, seed=9, device=torch.device("cpu"), dtype=torch.float64)
    adapted_ut = Qwen2HybridModelV73.from_hf_qwen2(_DuckHFModel(ref_untied), device=torch.device("cpu"), dtype=torch.float64)
    with torch.no_grad():
        hf_err_untied = float((ref_untied(x_id_chk) - adapted_ut(x_id_chk)).abs().amax().item())
    assert hf_err_untied < 1.0e-12 and adapted_ut.lm_head.weight.data_ptr() != adapted_ut.embed_tokens.weight.data_ptr()
    meta_untied = Qwen2HybridModelV73(m_cfg_untied, device=torch.device("meta"), dtype=torch.float32)
    adp_meta_ut = Qwen2HybridModelV73.from_hf_qwen2(_DuckHFModel(meta_untied), device=torch.device("meta"), dtype=torch.float32)
    assert adp_meta_ut.cfg.tie_word_embeddings is False
    for bad_kw in (
        {"hidden_act": "gelu"},
        {"use_sliding_window": True, "max_window_layers": 2},
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"layer_types": ["full_attention", "sliding_attention", "full_attention", "full_attention"]},
    ):
        raised = False
        try:
            _ = Qwen2HybridModelV73.from_hf_qwen2(_DuckHFModel(ref_teacher, **bad_kw))
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for unsupported HF config {bad_kw}"
    # B1: Per-layer attention_type guard, lm_head.bias guard, and mismatched live/meta tie_word_embeddings guards
    duck_lt = _DuckHFModel(copy.deepcopy(ref_teacher))
    setattr(duck_lt.model.layers[1], "attention_type", "sliding_attention")
    for label_b1, bad_duck in (
        ("layer_attention_type", duck_lt),
        ("mismatched_live_tie", _DuckHFModel(ref_untied, tie_word_embeddings=True)),
        ("mismatched_meta_tie", _DuckHFModel(meta_untied, tie_word_embeddings=True)),
    ):
        raised = False
        try:
            _ = Qwen2HybridModelV73.from_hf_qwen2(bad_duck)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for B1 guard {label_b1}"
    duck_bias = _DuckHFModel(copy.deepcopy(ref_teacher))
    duck_bias.lm_head = nn.Linear(m_cfg.hidden_size, m_cfg.vocab_size, bias=True, dtype=torch.float64)
    # B1: Differently-strided alias sharing data_ptr() with embed_tokens.weight must NOT bypass tying guard!
    duck_stride = _DuckHFModel(copy.deepcopy(ref_teacher))
    duck_stride.lm_head = nn.Linear(m_cfg.hidden_size, m_cfg.vocab_size, bias=False, dtype=torch.float64)
    strided_alias = duck_stride.model.embed_tokens.weight.detach().as_strided(
        (m_cfg.vocab_size, m_cfg.hidden_size), (1, m_cfg.vocab_size)
    )
    duck_stride.lm_head.weight = nn.Parameter(strided_alias)
    for lbl_ex, bad_ex in (("lm_head_bias", duck_bias), ("strided_alias_tie", duck_stride)):
        raised = False
        try:
            _ = Qwen2HybridModelV73.from_hf_qwen2(bad_ex)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for B1 guard {lbl_ex}"
    report["2_hf_adapter_parity"] = {
        "tied_max_err": hf_err_tied,
        "untied_max_err": hf_err_untied,
        "b1_fail_closed_guards_passed": True,
    }

    # 3. Streaming O(1)/O(log T) decode vs full-sequence prefill parity (FP64 < 1e-12 + BF16 + B2 byte-exact!)
    dd_stream_max_err = 0.0
    for s_t, w_t in ((0, 4), (4, 2), (2, 4)):
        dd_c = a2d73.DesignDConfig(sink_tokens=s_t, window_size=w_t, chunk_size=4, query_chunk_size=16, key_chunk_size=16)
        mix_s = a2d73.DesignDAttnToDeltaMixerV73(
            m_cfg.hidden_size, m_cfg.num_q_heads, m_cfg.num_kv_heads, m_cfg.head_dim,
            rope_theta=m_cfg.rope_theta, rotary_dim=m_cfg.rotary_dim, cfg=dd_c, dtype=torch.float64,
        )
        with torch.no_grad():
            mix_s.write_beta.fill_(0.35)
            mix_s.slope_y.fill_(1.15)
            mix_s.slope_z.fill_(0.9)
            mix_s.bias_z.fill_(-0.2)
            x_st = torch.randn((2, 24, m_cfg.hidden_size), dtype=torch.float64)
            y_full = mix_s(x_st)
            lc = _LayerDecodeCacheV73(
                "design_d_delta", bsz=2, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim,
                max_seqlen=24, device=torch.device("cpu"), kv_dtype=torch.float64, state_dtype=torch.float64,
                window_size=w_t, sink_tokens=s_t,
            )
            y_steps = torch.cat([_design_d_streaming_step(mix_s, x_st[:, ti : ti + 1, :], lc) for ti in range(24)], dim=1)
        dd_stream_max_err = max(dd_stream_max_err, float((y_full - y_steps).abs().amax().item()))
    assert dd_stream_max_err < 1.0e-12, f"Design-D streaming decode mismatch: {dd_stream_max_err}"

    # (b) Dyadic grouped_paged O(log T) carry-merge stack across T=56 (11 pages -> levels 0, 1, 2!)
    dy_cfg_st = h_cfg.make_dyadic_config(m_cfg.rotary_dim)  # S=2, W=8, P=4, K=3
    dy_mix = Qwen2DyadicPagedMixerV73(
        m_cfg.hidden_size, m_cfg.num_q_heads, m_cfg.num_kv_heads, m_cfg.head_dim,
        rope_theta=m_cfg.rope_theta, rotary_dim=m_cfg.rotary_dim, dyadic_cfg=dy_cfg_st, dtype=torch.float64,
    )
    with torch.no_grad():
        beta_st = torch.linspace(0.85, 1.25, m_cfg.num_q_heads * dy_cfg_st.max_levels, dtype=torch.float32).reshape(
            m_cfg.num_q_heads, dy_cfg_st.max_levels
        )
        bias_st = torch.linspace(-0.25, 0.30, m_cfg.num_q_heads * dy_cfg_st.max_levels, dtype=torch.float32).reshape(
            m_cfg.num_q_heads, dy_cfg_st.max_levels
        )
        dy_mix.dyadic_attn.set_calibration_buffers(beta_st, bias_st)
        x_dy = torch.randn((2, 56, m_cfg.hidden_size), dtype=torch.float64)
        y_dy_full = dy_mix(x_dy)
        lc_dy = _LayerDecodeCacheV73(
            "dyadic_grouped_paged", bsz=2, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim,
            max_seqlen=56, device=torch.device("cpu"), kv_dtype=torch.float64, state_dtype=torch.float64,
            window_size=dy_cfg_st.window_size, sink_tokens=dy_cfg_st.sink_tokens, page_size=dy_cfg_st.page_size,
        )
        y_dy_steps = torch.cat([_dyadic_paged_streaming_step(dy_mix, x_dy[:, ti : ti + 1, :], lc_dy) for ti in range(56)], dim=1)
    dy_stream_err = float((y_dy_full - y_dy_steps).abs().amax().item())
    assert len(lc_dy.dyadic_levels) >= 3 and all(len(lv) <= 3 for lv in lc_dy.dyadic_levels)
    assert dy_stream_err < 1.0e-12, f"Dyadic streaming decode mismatch: {dy_stream_err}"

    # BF16 Dyadic lossless prom_k/prom_v storage parity + exact runtime byte check (B2!)
    dy_mix_bf16 = Qwen2DyadicPagedMixerV73(
        m_cfg.hidden_size, m_cfg.num_q_heads, m_cfg.num_kv_heads, m_cfg.head_dim,
        rope_theta=m_cfg.rope_theta, rotary_dim=m_cfg.rotary_dim, dyadic_cfg=dy_cfg_st, dtype=torch.bfloat16,
    )
    with torch.no_grad():
        x_dy_bf16 = torch.randn((1, 56, m_cfg.hidden_size), dtype=torch.bfloat16)
        y_dy_bf16_full = dy_mix_bf16(x_dy_bf16)
        lc_dy_bf16 = _LayerDecodeCacheV73(
            "dyadic_grouped_paged", bsz=1, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim,
            max_seqlen=56, device=torch.device("cpu"), kv_dtype=torch.bfloat16, state_dtype=torch.float32,
            window_size=dy_cfg_st.window_size, sink_tokens=dy_cfg_st.sink_tokens, page_size=dy_cfg_st.page_size,
        )
        y_dy_bf16_st = torch.cat(
            [_dyadic_paged_streaming_step(dy_mix_bf16, x_dy_bf16[:, ti : ti + 1, :], lc_dy_bf16) for ti in range(56)], dim=1
        )
    dy_bf16_err = float((y_dy_bf16_full.float() - y_dy_bf16_st.float()).abs().amax().item())
    assert dy_bf16_err < 2.0e-2, f"BF16 Dyadic streaming mismatch: {dy_bf16_err}"
    assert all(nd.prom_k.dtype == torch.bfloat16 and nd.prom_v.dtype == torch.bfloat16 for lv in lc_dy_bf16.dyadic_levels for nd in lv)

    # (c) Full 4L Hybrid model (3 Design-D + 1 Dyadic): streaming parity + B2 single-byte runtime match + N5 guard
    hy64 = Qwen2HybridModelV73(
        m_cfg,
        ffn_widths=[96, 96, 96, 96],
        layer_modes=["design_d_delta", "dyadic_grouped_paged", "design_d_delta", "design_d_delta"],
        design_d_cfgs=[h_cfg.make_design_d_config(4), None, h_cfg.make_design_d_config(6), h_cfg.make_design_d_config(6)],
        dyadic_cfg=dy_cfg_st,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    with torch.no_grad():
        ids_st = torch.randint(0, m_cfg.vocab_size, (2, 30), dtype=torch.long)
        h_hy_full = hy64.forward_hidden(ids_st)
        hy_caches = hy64.init_decode_caches(bsz=2, max_seqlen=30)
        h_hy_steps = torch.cat([hy64.decode_step_hidden(ids_st[:, ti : ti + 1], hy_caches) for ti in range(30)], dim=1)
        # B2 exact byte check at bsz=1, T=56 (FP64 AND BF16!)
        ids_56 = torch.randint(0, m_cfg.vocab_size, (1, 56), dtype=torch.long)
        c64_56 = hy64.init_decode_caches(bsz=1, max_seqlen=56)
        for ti in range(56):
            _ = hy64.decode_step_hidden(ids_56[:, ti : ti + 1], c64_56)
        meas_64 = measure_decode_cache_storage_bytes(c64_56)
        rep_64 = compute_model_streaming_cache_report(hy64, seqlens=(56,))["56"]  # Auto-infers FP64 (8/8)!
        assert meas_64 == rep_64["exact_runtime_cache_bytes"], (
            f"FP64 live cache bytes {meas_64} != reported exact_runtime_cache_bytes {rep_64['exact_runtime_cache_bytes']}"
        )
        hy_fp32 = Qwen2HybridModelV73(
            m_cfg,
            ffn_widths=[96, 96, 96, 96],
            layer_modes=["design_d_delta", "dyadic_grouped_paged", "design_d_delta", "design_d_delta"],
            design_d_cfgs=[h_cfg.make_design_d_config(4), None, h_cfg.make_design_d_config(6), h_cfg.make_design_d_config(6)],
            dyadic_cfg=dy_cfg_st,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        c32_56 = hy_fp32.init_decode_caches(bsz=1, max_seqlen=56)
        for ti in range(56):
            _ = hy_fp32.decode_step_hidden(ids_56[:, ti : ti + 1], c32_56)
        meas_32 = measure_decode_cache_storage_bytes(c32_56)
        rep_32 = compute_model_streaming_cache_report(hy_fp32, seqlens=(56,))["56"]  # Auto-infers FP32 (4/4)!
        assert meas_32 == rep_32["exact_runtime_cache_bytes"], (
            f"FP32 live cache bytes {meas_32} != reported exact_runtime_cache_bytes {rep_32['exact_runtime_cache_bytes']}"
        )
        hy_bf16 = Qwen2HybridModelV73(
            m_cfg,
            ffn_widths=[96, 96, 96, 96],
            layer_modes=["design_d_delta", "dyadic_grouped_paged", "design_d_delta", "design_d_delta"],
            design_d_cfgs=[h_cfg.make_design_d_config(4), None, h_cfg.make_design_d_config(6), h_cfg.make_design_d_config(6)],
            dyadic_cfg=dy_cfg_st,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        cbf_56 = hy_bf16.init_decode_caches(bsz=1, max_seqlen=56)
        for ti in range(56):
            _ = hy_bf16.decode_step_hidden(ids_56[:, ti : ti + 1], cbf_56)
        meas_bf = measure_decode_cache_storage_bytes(cbf_56)
        rep_bf = compute_model_streaming_cache_report(hy_bf16, seqlens=(56,))["56"]  # Auto-infers BF16 (2/4)!
        assert meas_bf == rep_bf["exact_runtime_cache_bytes"], (
            f"BF16 live cache bytes {meas_bf} != reported exact_runtime_cache_bytes {rep_bf['exact_runtime_cache_bytes']}"
        )
        # N5: mismatched len(caches) raises ValueError
        n5_raised = False
        try:
            _ = hy64.decode_step_hidden(ids_56[:, :1], c64_56[:-1])
        except ValueError:
            n5_raised = True
        assert n5_raised, "Expected ValueError on mismatched len(caches)"
    hy_model_stream_err = float((h_hy_full - h_hy_steps).abs().amax().item())
    assert hy_model_stream_err < 1.0e-12, f"Full 4L hybrid streaming mismatch: {hy_model_stream_err}"
    report["3_streaming_decode_vs_prefill"] = {
        "design_d_max_err": dd_stream_max_err,
        "dyadic_multilevel_max_err": dy_stream_err,
        "dyadic_bf16_max_err": round(dy_bf16_err, 6),
        "full_4l_hybrid_max_err": hy_model_stream_err,
        "exact_runtime_cache_bytes_bf16_t56": meas_bf,
        "b2_exact_byte_match": True,
    }

    # 4. Packed doc_ids document-local RoPE parity (B4: BOTH Doc 0 & Doc 1 vs standalone + streaming!),
    #    left/right padding bit-exact invariance, NaN isolation, and empty shapes
    with torch.no_grad():
        tok_raw = torch.randint(0, m_cfg.vocab_size, (1, 14), dtype=torch.long)
        h_unpad = hy64.forward_hidden(tok_raw)
        tok_rpad = torch.cat((tok_raw, torch.full((1, 6), 17, dtype=torch.long)), dim=1)
        msk_rpad = torch.tensor([[1] * 14 + [0] * 6], dtype=torch.long)
        h_rpad = hy64.forward_hidden(tok_rpad, attention_mask=msk_rpad)
        rpad_err = float((h_unpad - h_rpad[:, :14, :]).abs().amax().item())
        assert rpad_err < 1.0e-12, f"Right-padding invariance violated: {rpad_err}"

        tok_lpad = torch.cat((torch.full((1, 5), 23, dtype=torch.long), tok_raw), dim=1)
        msk_lpad = torch.tensor([[0] * 5 + [1] * 14], dtype=torch.long)
        h_lpad = hy64.forward_hidden(tok_lpad, attention_mask=msk_lpad)
        lpad_err = float((h_unpad - h_lpad[:, 5:, :]).abs().amax().item())
        assert lpad_err < 1.0e-12, f"Left-padding invariance violated: {lpad_err}"

        # B4: Packed 2-doc (lengths 22 & 26 so BOTH trigger Dyadic remote pages!) vs standalone forward AND streaming!
        tok_d0 = torch.randint(0, m_cfg.vocab_size, (1, 22), dtype=torch.long)
        tok_d1 = torch.randint(0, m_cfg.vocab_size, (1, 26), dtype=torch.long)
        docs_2 = torch.tensor([[0] * 22 + [1] * 26], dtype=torch.long)
        h_d0_solo = hy64.forward_hidden(tok_d0)
        h_d1_solo = hy64.forward_hidden(tok_d1)
        h_pack = hy64.forward_hidden(torch.cat((tok_d0, tok_d1), dim=1), doc_ids=docs_2)
        doc0_iso_err = float((h_d0_solo - h_pack[:, :22, :]).abs().amax().item())
        doc1_iso_err = float((h_d1_solo - h_pack[:, 22:, :]).abs().amax().item())
        c_d1 = hy64.init_decode_caches(bsz=1, max_seqlen=26)
        h_d1_stream = torch.cat([hy64.decode_step_hidden(tok_d1[:, ti : ti + 1], c_d1) for ti in range(26)], dim=1)
        doc1_stream_err = float((h_d1_stream - h_pack[:, 22:, :]).abs().amax().item())
        assert doc0_iso_err < 1.0e-12, f"Packed Doc-0 isolation violated: {doc0_iso_err}"
        assert doc1_iso_err < 1.0e-12, f"B4 Packed Doc-1 document-local RoPE mismatch: {doc1_iso_err}"
        assert doc1_stream_err < 1.0e-12, f"B4 Packed Doc-1 vs fresh streaming decode mismatch: {doc1_stream_err}"

        # Inject NaN into Doc 1 hidden state before layer 0 and verify Doc 0 output is 100% finite & bit-exact!
        h_nan_in = hy64.embed_tokens(torch.cat((tok_d0, tok_d1), dim=1)).clone()
        h_nan_in[:, 27, :] = float("nan")
        eff_d2, pos_d2, _ = _prepare_doc_and_position_ids(1, 48, torch.device("cpu"), doc_ids=docs_2)
        h_cur = h_nan_in
        for lay_i in hy64.layers:
            h_cur = lay_i(h_cur, doc_ids=eff_d2, position_ids=pos_d2)
        h_nan_out = hy64.norm(h_cur)
        assert bool(torch.isfinite(h_nan_out[:, :22, :]).all().item()), "Doc-1 NaN leaked into Doc-0!"
        nan_iso_err = float((h_d0_solo - h_nan_out[:, :22, :]).abs().amax().item())
        assert nan_iso_err < 1.0e-12, f"Doc-1 NaN perturbed Doc-0: {nan_iso_err}"

        # Empty shapes (0, 10) and (2, 0)
        assert tuple(hy64.forward_hidden(torch.empty((0, 10), dtype=torch.long)).shape) == (0, 10, m_cfg.hidden_size)
        assert tuple(hy64.forward_hidden(torch.empty((2, 0), dtype=torch.long)).shape) == (2, 0, m_cfg.hidden_size)
    report["4_packing_padding_empty_invariance"] = {
        "right_pad_err": rpad_err,
        "left_pad_err": lpad_err,
        "packed_doc0_iso_err": doc0_iso_err,
        "packed_doc1_doc_local_rope_err": doc1_iso_err,
        "packed_doc1_vs_streaming_err": doc1_stream_err,
        "packed_nan_iso_err": nan_iso_err,
    }

    # 5. `_ChunkedTeacherKLLossFn` (B5 + N7): FP64 dense oracle parity, 0*NaN mask isolation, AND zero-[M,V] alloc trap!
    g_kl = torch.Generator().manual_seed(123)
    m_kl, v_kl, d_kl = 64, 256, 16  # M*V = 16,384 > V*D = 4,096 > tile 16*37 = 592!
    ht_kl = torch.randn((4, 16, d_kl), generator=g_kl, dtype=torch.float32)
    hs_kl_a = torch.randn((4, 16, d_kl), generator=g_kl, dtype=torch.float32, requires_grad=True)
    wt_kl = torch.randn((v_kl, d_kl), generator=g_kl, dtype=torch.float32) * 0.2
    ws_kl_a = (torch.randn((v_kl, d_kl), generator=g_kl, dtype=torch.float32) * 0.2).requires_grad_(True)
    # True FP64 dense oracle (`N7`)
    hs_kl_64 = hs_kl_a.detach().to(torch.float64).requires_grad_(True)
    ws_kl_64 = ws_kl_a.detach().to(torch.float64).requires_grad_(True)
    zt_64 = F.linear(ht_kl.to(torch.float64).reshape(-1, d_kl), wt_kl.to(torch.float64))
    zs_64 = F.linear(hs_kl_64.reshape(-1, d_kl), ws_kl_64)
    loss_64 = F.kl_div(F.log_softmax(zs_64, dim=-1), F.softmax(zt_64, dim=-1), reduction="batchmean")
    loss_64.backward()
    # Trap ANY allocation >= M*V during BOTH forward AND backward (`B5`)!
    with _PuritySpy(max_alloc_numel=m_kl * v_kl - 1) as sp_kl_mem:
        loss_chunk = _chunked_teacher_kl_loss(
            ht_kl, hs_kl_a, wt_kl, ws_kl_a, vocab_chunk_size=37, tok_chunk_size=16
        )
        loss_chunk.backward()
    assert not sp_kl_mem.oversize_allocs and not sp_kl_mem.hits, (
        f"B5 zero-[M,V] trap triggered: {sp_kl_mem.oversize_allocs}, {sp_kl_mem.hits}"
    )
    kl_val_err = abs(float(loss_chunk.item()) - float(loss_64.item()))
    assert hs_kl_a.grad is not None and hs_kl_64.grad is not None
    assert ws_kl_a.grad is not None and ws_kl_64.grad is not None
    kl_gh_err = float((hs_kl_a.grad.to(torch.float64) - hs_kl_64.grad).abs().amax().item())
    kl_gw_err = float((ws_kl_a.grad.to(torch.float64) - ws_kl_64.grad).abs().amax().item())
    assert kl_val_err < 1.0e-5 and kl_gh_err < 1.0e-5 and kl_gw_err < 1.0e-5

    # Valid-mask + 0*NaN isolation check
    msk_kl = torch.ones((4, 16), dtype=torch.long)
    msk_kl[:, 12:] = 0
    ht_nan = ht_kl.clone()
    ht_nan[:, 12:, :] = float("nan")
    hs_nan_base = hs_kl_a.detach().clone()
    hs_nan_base[:, 12:, :] = float("nan")
    hs_nan = hs_nan_base.requires_grad_(True)
    ws_nan = ws_kl_a.detach().clone().requires_grad_(True)
    loss_msk = _chunked_teacher_kl_loss(
        ht_nan, hs_nan, wt_kl, ws_nan, valid_mask=msk_kl, vocab_chunk_size=37, tok_chunk_size=16
    )
    loss_msk.backward()
    assert math.isfinite(float(loss_msk.item()))
    assert hs_nan.grad is not None and ws_nan.grad is not None
    assert bool(torch.isfinite(hs_nan.grad).all().item()) and bool(torch.isfinite(ws_nan.grad).all().item())
    assert float(hs_nan.grad[:, 12:, :].abs().amax().item()) == 0.0
    # Match exact FP64 valid-subset oracle
    hs_v64 = hs_kl_a.detach()[:, :12, :].to(torch.float64).requires_grad_(True)
    ws_v64 = ws_kl_a.detach().to(torch.float64).requires_grad_(True)
    l_v64 = F.kl_div(
        F.log_softmax(F.linear(hs_v64.reshape(-1, d_kl), ws_v64), dim=-1),
        F.softmax(F.linear(ht_kl[:, :12, :].to(torch.float64).reshape(-1, d_kl), wt_kl.to(torch.float64)), dim=-1),
        reduction="batchmean",
    )
    l_v64.backward()
    assert abs(float(loss_msk.item()) - float(l_v64.item())) < 1.0e-5
    assert hs_v64.grad is not None and ws_v64.grad is not None
    assert float((hs_nan.grad[:, :12, :].to(torch.float64) - hs_v64.grad).abs().amax().item()) < 1.0e-5
    assert float((ws_nan.grad.to(torch.float64) - ws_v64.grad).abs().amax().item()) < 1.0e-5
    report["5_chunked_kl_value_and_grad_parity"] = {
        "val_err_vs_fp64_oracle": kl_val_err,
        "grad_h_err_vs_fp64_oracle": kl_gh_err,
        "grad_w_err_vs_fp64_oracle": kl_gw_err,
        "zero_mv_alloc_trap_passed": True,
        "mask_zero_times_nan_isolated": True,
    }

    # 6. Full `--smoke` 4-arm §8.3 conversion + eval_suite_v73 KL/PPL + NIAH (TF + AR) + strict JSON
    #    + B3 heterogeneous rank-dependent DP brute-force optimality + B7 global doc_ids + N2/N4/N8!
    smoke_teacher = build_synthetic_qwen2_teacher(m_cfg, seed=42, device=torch.device("cpu"), dtype=torch.float32)
    splits = generate_synthetic_disjoint_splits(
        m_cfg.vocab_size,
        cal_train_shape=(2, 48),
        cal_val_shape=(2, 48),
        eval_domains=("prose", "code"),
        eval_batches_per_domain=2,
        eval_batch_shape=(2, 40),
        seed=42,
    )
    niah_probes = eval73.generate_niah_probes_v73(
        context_lengths=[32, 48],
        depths=[0.25, 0.75],
        n_trials_per_cell=1,
        n_needles=1,
        seed=42,
        vocab_size=m_cfg.vocab_size,
        answer_length=2,
        key_length=2,
    )
    pilot_rep = run_qwen25_hybrid_pilot_v73(
        smoke_teacher,
        cal_train_ids=splits["cal_train_ids"],
        cal_val_ids=splits["cal_val_ids"],
        domain_batches=splits["domain_batches"],
        niah_probes=niah_probes,
        h_cfg=h_cfg,
        dataset_provenance=splits["dataset_provenance"],
        vocab_chunk_size=64,
        tok_chunk_size=32,
        niah_autoregressive=True,
        niah_batch_size=2,
        run_timing_benchmark=False,
    )
    assert pilot_rep["parameter_accounting"]["exact_student_param_parity"] is True
    assert pilot_rep["layer_selection_dp"]["dp_cert_valid"] is True
    assert pilot_rep["layer_selection_dp"]["pareto_all_certs_valid"] is True
    assert sum(pilot_rep["ffn_allocation"]["widths"]) == m_cfg.num_layers * h_cfg.target_ffn_dim
    assert pilot_rep["head_to_head_section_8_3"]["hybrid_active_cache_reduction_at_max_t"] > 1.0
    assert pilot_rep["head_to_head_section_8_3"]["hybrid_exact_runtime_cache_reduction_at_max_t"] > 1.0
    assert pilot_rep["head_to_head_section_8_3"]["control_a_active_cache_reduction_at_max_t"] == 1.0
    # N4: Provenance hashes include pilot file AND optim_chord_v67.py
    dep_keys = set(pilot_rep["provenance"]["dependency_sha256"].keys())
    assert any("pilot_qwen25_0p5b_hybrid_v73.py" in k for k in dep_keys), f"Missing pilot dep hash: {dep_keys}"
    assert any("optim_chord_v67.py" in k for k in dep_keys), f"Missing optim dep hash: {dep_keys}"
    hy_kl = float(pilot_rep["arms"]["hybrid_d18_compiled"]["kl_ppl"]["aggregate"]["kl_t_to_s"])
    ca_kl = float(pilot_rep["arms"]["control_a_pruned_attn"]["kl_ppl"]["aggregate"]["kl_t_to_s"])
    ab_kl = float(pilot_rep["arms"]["ablation_u18_uncompiled"]["kl_ppl"]["aggregate"]["kl_t_to_s"])
    assert math.isfinite(hy_kl) and math.isfinite(ca_kl) and math.isfinite(ab_kl)
    eval73.assert_strict_rfc8259_json(pilot_rep)

    # B3: Heterogeneous-window rank-dependent DP exact brute-force optimality verification!
    h_cfg_het = HybridConversionConfigV73(
        **{**asdict(h_cfg), "num_delta_layers": 2, "delta_windows": (2, 10), "max_consecutive_delta": 2}
    )
    smoke_teacher.use_sdpa = True
    comp_het = compile_qwen2_hybrid_arms_v73(
        smoke_teacher,
        splits["cal_train_ids"],
        splits["cal_val_ids"],
        h_cfg_het,
        # B7: Shared global article ID 0 spanning row 0 and prefix of row 1!
        cal_train_doc_ids=torch.tensor([[0] * 48, [0] * 24 + [1] * 24], dtype=torch.long),
        cal_val_doc_ids=torch.tensor([[0] * 24 + [1] * 24, [2] * 48], dtype=torch.long),
    )
    smoke_teacher.use_sdpa = False
    assert comp_het["arms"]["control_a_pruned_attn"].use_sdpa is True  # N2 SDPA parity!
    dp_het = comp_het["layer_selection_dp"]
    assert dp_het["rank_dependent_dp"] is True
    assert dp_het["surveyed_delta_windows"] == [2, 10]
    assert dp_het["dp_cert_valid"] is True
    dc_2 = dp_het["delta_costs_by_window"]["2"]
    dc_10 = dp_het["delta_costs_by_window"]["10"]
    pc_het = dp_het["paged_costs"]
    # Brute-force enumerate all feasible ordered 2-subsets with max_consecutive_delta=2 (all pairs of 4 layers!)
    bf_best = float("inf")
    for i0, i1 in itertools.combinations(range(m_cfg.num_layers), 2):
        cost_pair = dc_2[i0] + dc_10[i1] + sum(pc_het[j] for j in range(m_cfg.num_layers) if j not in (i0, i1))
        bf_best = min(bf_best, cost_pair)
    assert abs(dp_het["optimal_cost"] - bf_best) < 1.0e-12, (
        f"B3 rank-dependent DP cost {dp_het['optimal_cost']} != brute-force min {bf_best}"
    )
    hy_het = comp_het["arms"]["hybrid_d18_compiled"]
    assigned_wins_live = [
        lay.self_attn.cfg.window_size
        for lay in hy_het.layers
        if isinstance(lay, Qwen2HybridDecoderLayerV73) and isinstance(lay.self_attn, a2d73.DesignDAttnToDeltaMixerV73)
    ]
    assert assigned_wins_live == [2, 10]

    # N8 edge check: num_delta_layers=0 (all-Dyadic) + explicit custom mismatch still fails closed
    h_cfg_zero = HybridConversionConfigV73(
        **{**asdict(h_cfg), "num_delta_layers": 0, "delta_windows": None, "ffn_mode": "uniform"}
    )
    comp_zero = compile_qwen2_hybrid_arms_v73(smoke_teacher, splits["cal_train_ids"], splits["cal_val_ids"], h_cfg_zero)
    assert comp_zero["layer_selection_dp"]["delta_indices"] == []
    assert len(comp_zero["layer_selection_dp"]["paged_indices"]) == m_cfg.num_layers
    assert comp_zero["parameter_accounting"]["exact_student_param_parity"] is True
    n8_bad = False
    try:
        _ = HybridConversionConfigV73(num_delta_layers=0, delta_windows=(8,)).resolve_delta_window_schedule(4)
    except ValueError:
        n8_bad = True
    assert n8_bad, "Expected ValueError for explicit non-default delta_windows with num_delta_layers=0"

    report["6_smoke_4arm_pilot"] = {
        "teacher_params": pilot_rep["parameter_accounting"]["teacher"]["total_trainable_params"],
        "student_params_parity": pilot_rep["parameter_accounting"]["hybrid_d18_compiled"]["total_trainable_params"],
        "control_a_kl": round(ca_kl, 6),
        "hybrid_compiled_kl": round(hy_kl, 6),
        "ablation_uncompiled_kl": round(ab_kl, 6),
        "dp_delta_indices": pilot_rep["layer_selection_dp"]["delta_indices"],
        "ffn_widths": pilot_rep["ffn_allocation"]["widths"],
        "b3_het_dp_bruteforce_gap": abs(dp_het["optimal_cost"] - bf_best),
        "cache_reduction_at_1024": pilot_rep["head_to_head_section_8_3"]["hybrid_active_cache_reduction_at_max_t"],
    }

    # 7. Optional AdamW-free O6 2-step healing + B5/B6/N6 honesty & fail-closed guards
    h_cfg_heal = HybridConversionConfigV73(**{**asdict(h_cfg), "heal_steps": 2})
    comp_h = compile_qwen2_hybrid_arms_v73(smoke_teacher, splits["cal_train_ids"], splits["cal_val_ids"], h_cfg_heal)
    healed_mod = copy.deepcopy(comp_h["arms"]["hybrid_d18_compiled"])
    heal_msk = torch.ones_like(splits["cal_train_ids"])
    heal_msk[:, -4:] = 0
    heal_res = heal_hybrid_with_o6_v73(
        smoke_teacher,
        healed_mod,
        [splits["cal_train_ids"]],
        train_attention_masks=[heal_msk],
        steps=2,
        lr=1.0e-4,
        vocab_chunk_size=64,
        tok_chunk_size=32,
    )
    assert heal_res["requested_steps"] == 2 and heal_res["accepted_steps"] == 2 and heal_res["skipped_steps"] == 0
    assert heal_res["adamw_groups"] == 0
    assert heal_res["vocab_chunk_size"] < m_cfg.vocab_size
    assert heal_res["actual_o6_persistent_state_bytes"] == heal_res["theoretical_o6_state_bytes"]
    assert all(math.isfinite(v) for v in heal_res["pre_step_losses"])
    # B6: Verify final_kl_loss equals TRUE post-update eval KL loss!
    with torch.no_grad():
        healed_mod.eval()
        h_t_chk = smoke_teacher.forward_hidden(splits["cal_train_ids"], attention_mask=heal_msk)
        h_s_chk = healed_mod.forward_hidden(splits["cal_train_ids"], attention_mask=heal_msk)
        post_kl_recomp = float(
            _chunked_teacher_kl_loss(
                h_t_chk, h_s_chk, smoke_teacher.lm_head.weight, healed_mod.lm_head.weight,
                valid_mask=heal_msk, vocab_chunk_size=64, tok_chunk_size=32,
            ).item()
        )
    assert abs(heal_res["final_kl_loss"] - post_kl_recomp) < 1.0e-6, (
        f"B6 post-update final_kl_loss mismatch: {heal_res['final_kl_loss']} vs {post_kl_recomp}"
    )

    # B6: Injected non-finite gradient triggers ChordATGOptim skip & fails closed unless allow_skipped_steps=True!
    skip_mod = copy.deepcopy(comp_h["arms"]["hybrid_d18_compiled"])
    h_hook = skip_mod.norm.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        skip_raised = False
        try:
            _ = heal_hybrid_with_o6_v73(
                smoke_teacher, skip_mod, [splits["cal_train_ids"]], steps=1, lr=1.0e-4, vocab_chunk_size=64
            )
        except RuntimeError:
            skip_raised = True
        assert skip_raised, "Expected RuntimeError when ChordATGOptim skips non-finite step"
        skip_allowed = heal_hybrid_with_o6_v73(
            smoke_teacher, skip_mod, [splits["cal_train_ids"]], steps=1, lr=1.0e-4, vocab_chunk_size=64,
            allow_skipped_steps=True,
        )
        assert skip_allowed["skipped_steps"] == 1 and skip_allowed["accepted_steps"] == 0
    finally:
        h_hook.remove()

    # N6 / B5: FP64 weights & biased lm_head rejected up front
    fp64_raised = False
    try:
        _ = heal_hybrid_with_o6_v73(ref_teacher, hy64, [splits["cal_train_ids"]], steps=1)
    except ValueError:
        fp64_raised = True
    assert fp64_raised, "Expected ValueError for float64 O6 healing"
    biased_s = copy.deepcopy(comp_h["arms"]["hybrid_d18_compiled"])
    biased_s.lm_head = nn.Linear(m_cfg.hidden_size, m_cfg.vocab_size, bias=True, dtype=torch.float32)
    bias_heal_raised = False
    try:
        _ = heal_hybrid_with_o6_v73(smoke_teacher, biased_s, [splits["cal_train_ids"]], steps=1)
    except ValueError:
        bias_heal_raised = True
    assert bias_heal_raised, "Expected ValueError for biased lm_head in O6 healing"
    report["7_o6_heal_smoke_and_guards"] = {
        "accepted_steps": heal_res["accepted_steps"],
        "skipped_steps": heal_res["skipped_steps"],
        "adamw_groups": heal_res["adamw_groups"],
        "state_bytes_exact_match": True,
        "post_update_kl_verified": True,
        "nan_skip_fail_closed_verified": True,
        "fp64_and_bias_guards_verified": True,
    }

    # 8. Upgraded `#666` / `#786` Dispatch Purity Audit (CPU + Simulated CUDA FakeTensorMode + positive controls!)
    with _PuritySpy() as sp_ctrl1:
        t_p1 = torch.tensor([1.0, 2.0])
        _ = t_p1[0].item()
        _ = torch.nonzero(torch.tensor([1, 0, 1]))
        _ = torch.equal(t_p1, t_p1)
        _ = torch.masked_select(t_p1, torch.tensor([True, False]))
        _ = t_p1.tolist()
        _ = t_p1.cpu()
        _ = t_p1.numpy()
    assert (
        "aten::_local_scalar_dense" in sp_ctrl1.hits
        and "aten::nonzero" in sp_ctrl1.hits
        and "aten::equal" in sp_ctrl1.hits
        and "aten::masked_select" in sp_ctrl1.hits
    )
    assert {"tolist", "cpu", "numpy"}.issubset(set(sp_ctrl1.host_methods))
    with FakeTensorMode(allow_non_fake_inputs=False):
        xf_c = torch.empty((4,), device="cuda", dtype=torch.float32)
        xc_pre = torch.empty((4,), device="cpu", dtype=torch.float32)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=100) as sp_ctrl2:
            _ = xf_c.cpu().to("cuda:0")
            xf_c.copy_(xc_pre)
            _ = xc_pre + 1.0  # Pre-existing CPU tensor op trapped under expect_device_type="cuda"!
            _ = torch.zeros((4,), device="cpu")
            _ = torch.empty((16, 16), device="cuda")
    assert len(sp_ctrl2.transfers) >= 3
    assert len(sp_ctrl2.cpu_factories) >= 2
    assert len(sp_ctrl2.oversize_allocs) >= 1

    # CPU purity on Control A and Hybrid D3+P1 (with doc_ids AND attention_mask)
    ids_p = torch.randint(0, m_cfg.vocab_size, (2, 32), dtype=torch.long)
    doc_p = torch.tensor([[0] * 16 + [1] * 16, [0] * 16 + [1] * 16], dtype=torch.long)
    msk_p = torch.tensor([[1] * 28 + [0] * 4, [1] * 24 + [0] * 8], dtype=torch.long)
    with torch.no_grad():
        for arm_k in ("control_a_pruned_attn", "hybrid_d18_compiled"):
            mod_k = comp_h["arms"][arm_k]
            with _PuritySpy() as sp_cpu:
                _ = mod_k.forward_hidden(ids_p, doc_ids=doc_p, attention_mask=msk_p)
            assert not sp_cpu.hits and not sp_cpu.bool_idx and not sp_cpu.transfers and not sp_cpu.host_methods, (
                f"Purity violation on {arm_k}: {sp_cpu.hits}, {sp_cpu.bool_idx}, {sp_cpu.transfers}, {sp_cpu.host_methods}"
            )

    # Simulated CUDA FakeTensorMode purity on ALL hot, streaming (56 tokens -> carry level 2!),
    # SwiGLU curve, Design-D compiler, Dyadic calibrator, AND chunked KL forward+backward (`B5`/`B8`)!
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_modes: list[Literal["exact_attn", "design_d_delta", "dyadic_grouped_paged"]] = [
            "design_d_delta", "design_d_delta", "design_d_delta", "dyadic_grouped_paged"
        ]
        fk_dd = [h_cfg.make_design_d_config(w) for w in (4, 6, 6)] + [None]
        fk_hy = Qwen2HybridModelV73(
            m_cfg,
            ffn_widths=[96, 96, 96, 96],
            layer_modes=fk_modes,
            design_d_cfgs=fk_dd,
            dyadic_cfg=h_cfg.make_dyadic_config(m_cfg.rotary_dim),
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
        )
        fk_ids = torch.zeros((1, 48), device="cuda", dtype=torch.long)
        fk_doc = torch.zeros((1, 48), device="cuda", dtype=torch.long)
        fk_msk = torch.ones((1, 48), device="cuda", dtype=torch.long)
        fk_x_cal = torch.zeros((1, 48, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
        fk_dd_mix = fk_hy.layers[0].self_attn
        fk_dy_mix = fk_hy.layers[3].self_attn
        fk_mlp = fk_hy.layers[0].mlp
        assert isinstance(fk_dd_mix, a2d73.DesignDAttnToDeltaMixerV73)
        assert isinstance(fk_dy_mix, Qwen2DyadicPagedMixerV73)
        assert isinstance(fk_mlp, Qwen2SwiGLUMLPV73)
        with _PuritySpy(expect_device_type="cuda") as sp_fk:
            with torch.no_grad():
                _ = fk_hy.forward_hidden(fk_ids, doc_ids=fk_doc, attention_mask=fk_msk)
                fk_caches = fk_hy.init_decode_caches(bsz=1, max_seqlen=56)
                fk_tok1 = torch.zeros((1, 1), device="cuda", dtype=torch.long)
                for _ in range(56):  # Exercises level 0, 1, AND 2 dyadic carry-merges!
                    _ = fk_hy.decode_step_hidden(fk_tok1, fk_caches)
                _ = _swiglu_width_distortions_gpu(
                    fk_mlp, torch.zeros((32, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16), [64, 80, 96]
                )
                _ = fk_dd_mix.compile_from_teacher(
                    fk_x_cal, fk_x_cal, doc_ids_train=fk_doc, doc_ids_val=fk_doc,
                    fit_wv_wo=True, incumbent_oob_policy="reject", sync_diagnostics=False,
                )
                _ = fk_dy_mix.calibrate_from_teacher(
                    fk_x_cal, fk_x_cal, doc_ids_train=fk_doc, doc_ids_val=fk_doc, sync_diagnostics=False,
                )
            # Chunked KL forward + analytical backward under simulated CUDA FakeTensorMode (`B5`/`B8`):
            # invoke static forward/backward directly to bypass C++ autograd's GPU-driver `hasPrimaryContext`
            # check on GPU-less hosts while executing 100% of forward + backward CUDA ops under `_PuritySpy`!
            class _FakeCtx:
                def __init__(self) -> None:
                    self.saved_tensors: tuple[torch.Tensor, ...] = ()
                    self.needs_input_grad = (False, True, False, True, False, False, False)

                def save_for_backward(self, *tensors: torch.Tensor) -> None:
                    self.saved_tensors = tensors

            fk_ht = torch.zeros((2, 16, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
            fk_hs = torch.zeros((2, 16, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
            fk_wt = torch.zeros((m_cfg.vocab_size, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
            fk_ws = torch.zeros((m_cfg.vocab_size, m_cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
            fk_ctx = _FakeCtx()
            fk_loss = _ChunkedTeacherKLLossFn.forward(
                fk_ctx, fk_ht, fk_hs, fk_wt, fk_ws,
                torch.ones((2, 16), device="cuda", dtype=torch.long), 64, 16,
            )
            _, fk_ghs, _, fk_gws, _, _, _ = _ChunkedTeacherKLLossFn.backward(fk_ctx, torch.ones_like(fk_loss))
            assert fk_ghs is not None and tuple(fk_ghs.shape) == tuple(fk_hs.shape)
            assert fk_gws is not None and tuple(fk_gws.shape) == tuple(fk_ws.shape)
        assert (
            not sp_fk.hits
            and not sp_fk.bool_idx
            and not sp_fk.transfers
            and not sp_fk.cpu_factories
            and not sp_fk.host_methods
        ), (
            f"FakeTensor CUDA purity violation: hits={sp_fk.hits}, bool={sp_fk.bool_idx}, "
            f"transfers={sp_fk.transfers}, cpu_factories={sp_fk.cpu_factories}, host_methods={sp_fk.host_methods}"
        )

    report["8_dispatch_purity_cpu_and_fake_cuda_passed"] = True
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    report["all_passed"] = True
    eval73.assert_strict_rfc8259_json(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 §8.3 Pilot: Pure All-Attention (Qwen2.5-0.5B) -> Hybrid Conversion vs Control A"
    )
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU verification suite")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic 4L 4-arm §8.3 pilot")
    parser.add_argument("--hf-model", type=str, default=None, help="HuggingFace Qwen2 model ID (e.g. Qwen/Qwen2.5-0.5B)")
    parser.add_argument("--hf-revision", type=str, default=None, help="Optional pinned HF git revision/commit")
    parser.add_argument("--device", type=str, default=None, help="Target device (default: cuda if available else cpu)")
    parser.add_argument("--dtype", type=str, default="bf16", help="Model dtype: fp64|fp32|bf16|fp16")
    parser.add_argument("--num-delta-layers", type=int, default=None, help="Number of layers converted to Design-D")
    parser.add_argument("--target-ffn-dim", type=int, default=None, help="Mean FFN intermediate width budget")
    parser.add_argument("--ffn-mode", choices=("dp_nonuniform", "uniform"), default="dp_nonuniform")
    parser.add_argument("--heal-steps", type=int, default=0, help="Optional AdamW-free O6 healing steps (0=pure zero-backprop)")
    parser.add_argument("--cal-train-seqs", type=int, default=4)
    parser.add_argument("--cal-val-seqs", type=int, default=2)
    parser.add_argument("--cal-seqlen", type=int, default=512)
    parser.add_argument("--eval-seqlen", type=int, default=512)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--synthetic-data", action="store_true", help="Explicitly use synthetic token splits with --hf-model")
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Allow fallback to synthetic splits if WikiText-2 fails to load (fail-closed by default)",
    )
    parser.add_argument("--niah-autoregressive", action="store_true")
    parser.add_argument("--benchmark-timing", action="store_true", help="Run whole-model TTFT & streaming decode benchmark")
    parser.add_argument("--decode-context-len", type=int, default=0, help="Prefill context tokens before timed decode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Optional output path for strict RFC-8259 JSON report")
    args = parser.parse_args(argv)

    if args.self_test:
        res = _run_self_test()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if int(args.heal_steps) < 0:
        parser.error("--heal-steps must be >= 0")

    if args.smoke:
        dev = _resolve_device(args.device)
        dt = _parse_dtype("fp32" if args.dtype == "bf16" and dev.type == "cpu" else args.dtype)
        if int(args.heal_steps) > 0 and dt == torch.float64:
            parser.error("--heal-steps > 0 is not supported with --dtype fp64; use bf16, fp16, or fp32")
        m_cfg, h_cfg = make_smoke_configs()
        h_kw = asdict(h_cfg)
        h_kw["ffn_mode"] = args.ffn_mode
        h_kw["heal_steps"] = int(args.heal_steps)
        h_kw["seed"] = int(args.seed)
        if args.num_delta_layers is not None:
            h_kw["num_delta_layers"] = int(args.num_delta_layers)
            h_kw["delta_windows"] = None
        if args.target_ffn_dim is not None:
            h_kw["target_ffn_dim"] = int(args.target_ffn_dim)
        h_cfg = HybridConversionConfigV73(**h_kw)
        teacher = build_synthetic_qwen2_teacher(m_cfg, seed=h_cfg.seed, device=dev, dtype=dt)
        splits = generate_synthetic_disjoint_splits(
            m_cfg.vocab_size,
            cal_train_shape=(2, 48),
            cal_val_shape=(2, 48),
            eval_domains=("prose", "code"),
            eval_batches_per_domain=2,
            eval_batch_shape=(2, 40),
            seed=h_cfg.seed,
        )
        probes = eval73.generate_niah_probes_v73(
            context_lengths=[32, 48],
            depths=[0.25, 0.75],
            n_trials_per_cell=1,
            n_needles=1,
            seed=h_cfg.seed,
            vocab_size=m_cfg.vocab_size,
            answer_length=2,
            key_length=2,
        )
        rep = run_qwen25_hybrid_pilot_v73(
            teacher,
            cal_train_ids=splits["cal_train_ids"],
            cal_val_ids=splits["cal_val_ids"],
            domain_batches=splits["domain_batches"],
            niah_probes=probes,
            h_cfg=h_cfg,
            dataset_provenance=splits["dataset_provenance"],
            vocab_chunk_size=64,
            tok_chunk_size=32,
            niah_autoregressive=bool(args.niah_autoregressive),
            niah_batch_size=2,
            run_timing_benchmark=bool(args.benchmark_timing),
            prefill_seqlens=(32, 64),
            decode_steps=16,
            decode_context_len=int(args.decode_context_len),
            extra_notes={"mode": "smoke", "data_source": "synthetic_smoke"},
        )
        if args.out:
            sha = eval73.save_json_atomic(args.out, rep)
            print(f"[SAVED] {args.out} (sha256={sha})")
        else:
            print(json.dumps(rep, indent=2, allow_nan=False))
        return 0

    if args.hf_model:
        dev = _resolve_device(args.device)
        dt = _parse_dtype(args.dtype)
        if int(args.heal_steps) > 0 and dt == torch.float64:
            parser.error("--heal-steps > 0 is not supported with --dtype fp64; use bf16, fp16, or fp32")
        teacher, tok, hf_meta = _load_hf_qwen2_and_tokenizer(
            args.hf_model, device=dev, dtype=dt, revision=args.hf_revision
        )
        teacher.use_sdpa = (dev.type == "cuda")
        h_kw = asdict(HybridConversionConfigV73())
        h_kw["ffn_mode"] = args.ffn_mode
        h_kw["heal_steps"] = int(args.heal_steps)
        h_kw["seed"] = int(args.seed)
        if args.num_delta_layers is not None:
            h_kw["num_delta_layers"] = int(args.num_delta_layers)
            if int(args.num_delta_layers) != 18:
                h_kw["delta_windows"] = None
        if args.target_ffn_dim is not None:
            h_kw["target_ffn_dim"] = int(args.target_ffn_dim)
        h_cfg = HybridConversionConfigV73(**h_kw)
        splits = _build_hf_eval_and_cal_batches(
            tok,
            teacher.cfg.vocab_size,
            cal_train_seqs=int(args.cal_train_seqs),
            cal_val_seqs=int(args.cal_val_seqs),
            cal_seqlen=int(args.cal_seqlen),
            eval_seqlen=int(args.eval_seqlen),
            eval_batches_per_domain=int(args.eval_batches),
            seed=h_cfg.seed,
            synthetic_data=bool(args.synthetic_data),
            allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
        )
        probes = eval73.generate_niah_probes_v73(
            context_lengths=[256, 512, 1024],
            depths=[0.1, 0.5, 0.9],
            n_trials_per_cell=1,
            n_needles=1,
            seed=h_cfg.seed,
            tokenizer=tok,
            vocab_size=teacher.cfg.vocab_size,
        )
        rep = run_qwen25_hybrid_pilot_v73(
            teacher,
            cal_train_ids=splits["cal_train_ids"],
            cal_val_ids=splits["cal_val_ids"],
            cal_train_doc_ids=splits.get("cal_train_doc_ids"),
            cal_val_doc_ids=splits.get("cal_val_doc_ids"),
            domain_batches=splits["domain_batches"],
            niah_probes=probes,
            h_cfg=h_cfg,
            dataset_provenance=splits["dataset_provenance"],
            vocab_chunk_size=16384,
            tok_chunk_size=256,
            niah_autoregressive=bool(args.niah_autoregressive),
            niah_batch_size=1,
            run_timing_benchmark=bool(args.benchmark_timing),
            prefill_seqlens=(1024, 4096, 8192),
            decode_steps=64,
            decode_context_len=int(args.decode_context_len),
            extra_notes={"mode": "hf_live", "data_source": splits["data_source"], **hf_meta},
        )
        if args.out:
            sha = eval73.save_json_atomic(args.out, rep)
            print(f"[SAVED] {args.out} (sha256={sha})")
        else:
            print(json.dumps(rep, indent=2, allow_nan=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
