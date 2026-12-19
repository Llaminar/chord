# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 macro-block configs, IEEE/FP bounds, norms, RoPE, Clos-3 & reversible rails.

Modularized from `benchmarks/v7_0_transport/chord_v70_macroblock.py` with zero behavioral or
numerical changes.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


# ============================================================================
# SECTION 1: Configuration Dataclasses & Verified Presets
# ============================================================================

@dataclass
class QwenHybridTeacherConfig:
    """Configuration for a Qwen3.5 / Qwen3.8 hybrid `3x Gated DeltaNet + 1x Gated Attn` teacher."""

    vocab_size: int = 256
    hidden_size: int = 128
    n_macro_blocks: int = 2
    delta_per_macro: int = 3
    ffn_size: int = 256
    delta_num_k_heads: int = 4
    delta_num_v_heads: int = 4
    delta_head_k_dim: int = 16
    delta_head_v_dim: int = 16
    conv_kernel_size: int = 4
    attn_num_q_heads: int = 4
    attn_num_kv_heads: int = 2
    attn_head_dim: int = 32
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1.0e7
    rms_norm_eps: float = 1.0e-6
    rmsnorm_unit_offset: bool = True
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be > 0")
        if self.n_macro_blocks <= 0 or self.delta_per_macro <= 0:
            raise ValueError("n_macro_blocks and delta_per_macro must be > 0")
        if self.ffn_size <= 0:
            raise ValueError("ffn_size must be > 0")
        if self.delta_num_k_heads <= 0 or self.delta_num_v_heads <= 0:
            raise ValueError("delta head counts must be > 0")
        if self.delta_num_v_heads % self.delta_num_k_heads != 0:
            raise ValueError(
                f"delta_num_v_heads ({self.delta_num_v_heads}) must be divisible by "
                f"delta_num_k_heads ({self.delta_num_k_heads})"
            )
        if self.delta_head_k_dim <= 0 or self.delta_head_v_dim <= 0:
            raise ValueError("delta_head_k_dim and delta_head_v_dim must be > 0")
        if self.conv_kernel_size <= 0:
            raise ValueError("conv_kernel_size must be > 0")
        if self.attn_num_q_heads <= 0 or self.attn_num_kv_heads <= 0:
            raise ValueError("attn head counts must be > 0")
        if self.attn_num_q_heads % self.attn_num_kv_heads != 0:
            raise ValueError(
                f"attn_num_q_heads ({self.attn_num_q_heads}) must be divisible by "
                f"attn_num_kv_heads ({self.attn_num_kv_heads})"
            )
        if self.attn_head_dim <= 0:
            raise ValueError("attn_head_dim must be > 0")
        if (not math.isfinite(self.partial_rotary_factor)) or not (0.0 <= self.partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be finite in [0, 1], got {self.partial_rotary_factor}")
        rot_dim = int(self.attn_head_dim * self.partial_rotary_factor)
        if rot_dim < 0 or rot_dim > self.attn_head_dim or (rot_dim % 2 != 0):
            raise ValueError(
                f"partial_rotary_factor={self.partial_rotary_factor} produces invalid rotary_dim={rot_dim} "
                f"for attn_head_dim={self.attn_head_dim}"
            )
        if (not math.isfinite(self.rope_theta)) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive and finite, got {self.rope_theta}")
        if (not math.isfinite(self.rms_norm_eps)) or self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive and finite")

    @property
    def num_hidden_layers(self) -> int:
        return self.n_macro_blocks * (self.delta_per_macro + 1)

    @property
    def rotary_dim(self) -> int:
        return int(self.attn_head_dim * self.partial_rotary_factor)

    @property
    def delta_key_dim(self) -> int:
        return self.delta_num_k_heads * self.delta_head_k_dim

    @property
    def delta_value_dim(self) -> int:
        return self.delta_num_v_heads * self.delta_head_v_dim


def planted_128_teacher_config() -> QwenHybridTeacherConfig:
    """Stage 1 planted `d_T=128` hybrid teacher preset for zero-shot `128 -> 64` compilation."""
    return QwenHybridTeacherConfig(
        vocab_size=256,
        hidden_size=128,
        n_macro_blocks=2,
        delta_per_macro=3,
        ffn_size=256,
        delta_num_k_heads=4,
        delta_num_v_heads=4,
        delta_head_k_dim=16,
        delta_head_v_dim=16,
        conv_kernel_size=4,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=32,
        partial_rotary_factor=0.25,
        rope_theta=1.0e7,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=False,
    )


def qwen35_0p8b_config() -> QwenHybridTeacherConfig:
    """Verified HuggingFace `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForConditionalGeneration`) preset."""
    return QwenHybridTeacherConfig(
        vocab_size=248320,
        hidden_size=1024,
        n_macro_blocks=6,
        delta_per_macro=3,
        ffn_size=3584,
        delta_num_k_heads=16,
        delta_num_v_heads=16,
        delta_head_k_dim=128,
        delta_head_v_dim=128,
        conv_kernel_size=4,
        attn_num_q_heads=8,
        attn_num_kv_heads=2,
        attn_head_dim=256,
        partial_rotary_factor=0.25,
        rope_theta=1.0e7,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=True,
    )


def qwen38_27b_config() -> QwenHybridTeacherConfig:
    """Verified HuggingFace `Qwen/Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`) preset."""
    return QwenHybridTeacherConfig(
        vocab_size=248320,
        hidden_size=5120,
        n_macro_blocks=16,
        delta_per_macro=3,
        ffn_size=17408,
        delta_num_k_heads=16,
        delta_num_v_heads=48,
        delta_head_k_dim=128,
        delta_head_v_dim=128,
        conv_kernel_size=4,
        attn_num_q_heads=24,
        attn_num_kv_heads=4,
        attn_head_dim=256,
        partial_rotary_factor=0.25,
        rope_theta=1.0e7,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=False,
    )


@dataclass
class ChordV70Config:
    """Configuration for the Qwen3.5/3.8-isomorphic Chord v7.0 Macro-Block Student.

    `delta_head_k_dim` and `delta_head_v_dim` accept either an `int` or a per-macro-block
    sequence of `int` of length `n_macro_blocks`, natively supporting asymmetric `(r_k, r_v)`
    state compression and heterogeneous Hankel-cut rank budgets across macro-blocks.
    """

    vocab_size: int = 256
    hidden_size: int = 64
    n_macro_blocks: int = 2
    delta_per_macro: int = 3
    ffn_size: int = 128
    delta_num_k_heads: int = 4
    delta_num_v_heads: int = 4
    delta_head_k_dim: int | tuple[int, ...] = 12
    delta_head_v_dim: int | tuple[int, ...] = 16
    conv_kernel_size: int = 4
    attn_num_q_heads: int = 4
    attn_num_kv_heads: int = 2
    attn_head_dim: int = 16
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1.0e7
    rms_norm_eps: float = 1.0e-6
    clos_b: int | None = None
    clos_a_mid: int | None = None
    use_clos3: bool = True
    strict_clos3: bool = False
    use_oscillatory_rope: bool = False
    osc_rho: float = 0.9
    osc_pairs: int = 8
    attn_mode: str = "anchor_exact"  # "exact" | "anchor_exact" | "paged_secant" | "grouped_paged"
    window_size: int = 16
    page_size: int = 8
    secant_rank: int = 4
    page_open_tol: float | None = None
    sink_tokens: int = 4
    page_outliers: int = 1
    use_reversible_rails: bool = False
    ffn_stages_per_rail: int = 2
    tie_word_embeddings: bool = False
    absorbed_rms_gains: bool = True
    per_layer_ffn_sizes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be > 0")
        if self.n_macro_blocks <= 0 or self.delta_per_macro <= 0:
            raise ValueError("n_macro_blocks and delta_per_macro must be > 0")
        if self.ffn_size <= 0:
            raise ValueError("ffn_size must be > 0")
        if self.delta_num_k_heads <= 0 or self.delta_num_v_heads <= 0:
            raise ValueError("delta head counts must be > 0")
        if self.delta_num_v_heads % self.delta_num_k_heads != 0:
            raise ValueError("delta_num_v_heads must be divisible by delta_num_k_heads")
        for name in ("delta_head_k_dim", "delta_head_v_dim"):
            val = getattr(self, name)
            if isinstance(val, int) and not isinstance(val, bool):
                if val <= 0:
                    raise ValueError(f"{name} must be > 0")
            else:
                seq = tuple(val)
                if len(seq) != self.n_macro_blocks or any(
                    (not isinstance(x, int)) or isinstance(x, bool) or x <= 0 for x in seq
                ):
                    raise ValueError(f"{name} sequence must have {self.n_macro_blocks} positive ints, got {seq}")
                setattr(self, name, seq)
        if self.conv_kernel_size <= 0:
            raise ValueError("conv_kernel_size must be > 0")
        if self.attn_num_q_heads <= 0 or self.attn_num_kv_heads <= 0:
            raise ValueError("attn head counts must be > 0")
        if self.attn_num_q_heads % self.attn_num_kv_heads != 0:
            raise ValueError("attn_num_q_heads must be divisible by attn_num_kv_heads")
        if self.attn_head_dim <= 0:
            raise ValueError("attn_head_dim must be > 0")
        if (not math.isfinite(self.partial_rotary_factor)) or not (0.0 <= self.partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be finite in [0, 1], got {self.partial_rotary_factor}")
        rot_dim = int(self.attn_head_dim * self.partial_rotary_factor)
        if rot_dim < 0 or rot_dim > self.attn_head_dim or (rot_dim % 2 != 0):
            raise ValueError(f"Invalid rotary_dim={rot_dim} for attn_head_dim={self.attn_head_dim}")
        if (not math.isfinite(self.rope_theta)) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive and finite, got {self.rope_theta}")
        if (not math.isfinite(self.rms_norm_eps)) or self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive and finite")
        if self.attn_mode not in ("exact", "anchor_exact", "paged_secant", "grouped_paged"):
            raise ValueError(f"Unsupported attn_mode={self.attn_mode!r}")
        if self.window_size <= 0 or self.page_size <= 0 or self.secant_rank < 0:
            raise ValueError("window_size and page_size must be > 0; secant_rank must be >= 0")
        if self.page_open_tol is not None and ((not math.isfinite(self.page_open_tol)) or self.page_open_tol < 0.0):
            raise ValueError(f"page_open_tol must be None or finite >= 0, got {self.page_open_tol}")
        if isinstance(self.sink_tokens, bool) or (not isinstance(self.sink_tokens, int)) or self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be a non-negative int (non-bool), got {self.sink_tokens!r}")
        if isinstance(self.page_outliers, bool) or (not isinstance(self.page_outliers, int)) or self.page_outliers < 0:
            raise ValueError(f"page_outliers must be a non-negative int (non-bool), got {self.page_outliers!r}")
        if self.osc_pairs <= 0:
            raise ValueError(f"osc_pairs must be > 0, got {self.osc_pairs}")
        if (not math.isfinite(self.osc_rho)) or not (0.0 <= self.osc_rho < 0.999):
            raise ValueError(f"osc_rho must be finite in [0, 0.999) for BIBO stability, got {self.osc_rho}")
        if self.ffn_stages_per_rail < 2:
            raise ValueError(
                f"ffn_stages_per_rail must be >= 2 to avoid the 1-layer quadratic SwiGLU obstruction, "
                f"got {self.ffn_stages_per_rail}"
            )
        if self.clos_b is None:
            # Choose largest clean factor near sqrt(hidden_size)
            root = int(math.isqrt(self.hidden_size))
            chosen = 1
            for cand in range(root, 0, -1):
                if self.hidden_size % cand == 0:
                    chosen = cand
                    break
            self.clos_b = chosen
        if self.clos_b <= 0 or (self.hidden_size % self.clos_b != 0):
            raise ValueError(
                f"clos_b={self.clos_b} must be a positive divisor of hidden_size={self.hidden_size}"
            )
        if self.clos_a_mid is not None and self.clos_a_mid <= 0:
            raise ValueError("clos_a_mid must be > 0 when specified")
        if self.per_layer_ffn_sizes is not None:
            if isinstance(self.per_layer_ffn_sizes, (str, bytes, bytearray, dict)):
                raise ValueError(
                    f"per_layer_ffn_sizes must be a sequence of positive ints, "
                    f"got {type(self.per_layer_ffn_sizes).__name__}"
                )
            seq_ffn = tuple(self.per_layer_ffn_sizes)
            expected_layers = self.n_macro_blocks * (self.delta_per_macro + 1)
            if len(seq_ffn) != expected_layers or any(
                (not isinstance(x, int)) or isinstance(x, bool) or x <= 0 for x in seq_ffn
            ):
                raise ValueError(
                    f"per_layer_ffn_sizes must have {expected_layers} positive ints "
                    f"(n_macro_blocks * (delta_per_macro + 1)), got {seq_ffn}"
                )
            self.per_layer_ffn_sizes = seq_ffn

    @property
    def rotary_dim(self) -> int:
        return int(self.attn_head_dim * self.partial_rotary_factor)

    @property
    def clos_a(self) -> int:
        assert self.clos_b is not None
        return self.hidden_size // self.clos_b

    def macro_delta_dims(self, macro_idx: int) -> tuple[int, int]:
        if isinstance(macro_idx, bool) or macro_idx < 0 or macro_idx >= self.n_macro_blocks:
            raise IndexError(f"macro_idx={macro_idx} out of range [0, {self.n_macro_blocks})")
        rk = self.delta_head_k_dim if isinstance(self.delta_head_k_dim, int) else int(self.delta_head_k_dim[macro_idx])
        rv = self.delta_head_v_dim if isinstance(self.delta_head_v_dim, int) else int(self.delta_head_v_dim[macro_idx])
        return rk, rv

    @property
    def total_ffn_layers(self) -> int:
        return int(self.n_macro_blocks) * (int(self.delta_per_macro) + 1)

    def ffn_size_for_layer(self, macro_idx: int, sub_idx: int) -> int:
        """Return the SwiGLU FFN intermediate width for `(macro_idx, sub_idx)`.

        `sub_idx in 0..delta_per_macro-1` addresses the Delta sub-layers and
        `sub_idx == delta_per_macro` addresses the macro-block's boundary Attn sub-layer.
        """
        if isinstance(macro_idx, bool) or macro_idx < 0 or macro_idx >= self.n_macro_blocks:
            raise IndexError(f"macro_idx={macro_idx} out of range [0, {self.n_macro_blocks})")
        if isinstance(sub_idx, bool) or sub_idx < 0 or sub_idx > self.delta_per_macro:
            raise IndexError(f"sub_idx={sub_idx} out of range [0, {self.delta_per_macro}]")
        if self.per_layer_ffn_sizes is None:
            return int(self.ffn_size)
        return int(self.per_layer_ffn_sizes[macro_idx * (self.delta_per_macro + 1) + sub_idx])

    def resolved_per_layer_ffn_sizes(self) -> tuple[int, ...]:
        """Return explicit tuple of all `n_macro_blocks * (delta_per_macro + 1)` FFN widths."""
        if self.per_layer_ffn_sizes is not None:
            return self.per_layer_ffn_sizes
        return (int(self.ffn_size),) * self.total_ffn_layers

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary (round-trips via `from_dict`)."""
        raw = asdict(self)
        for key in ("delta_head_k_dim", "delta_head_v_dim", "per_layer_ffn_sizes"):
            val = raw.get(key)
            if isinstance(val, tuple):
                raw[key] = list(val)
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChordV70Config:
        """Construct and strictly validate a `ChordV70Config` from a dict (fail-closed on unknown keys or wrong types)."""
        if not isinstance(data, dict):
            raise TypeError(f"ChordV70Config.from_dict expects dict, got {type(data).__name__}")
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown ChordV70Config keys: {unknown}")

        int_fields = {
            "vocab_size", "hidden_size", "n_macro_blocks", "delta_per_macro", "ffn_size",
            "delta_num_k_heads", "delta_num_v_heads", "conv_kernel_size", "attn_num_q_heads",
            "attn_num_kv_heads", "attn_head_dim", "osc_pairs", "window_size", "page_size",
            "secant_rank", "sink_tokens", "page_outliers", "ffn_stages_per_rail",
        }
        opt_int_fields = {"clos_b", "clos_a_mid"}
        int_or_seq_fields = {"delta_head_k_dim", "delta_head_v_dim"}
        opt_seq_int_fields = {"per_layer_ffn_sizes"}
        float_fields = {"partial_rotary_factor", "rope_theta", "rms_norm_eps", "osc_rho"}
        opt_float_fields = {"page_open_tol"}
        bool_fields = {
            "use_clos3", "strict_clos3", "use_oscillatory_rope", "use_reversible_rails",
            "tie_word_embeddings", "absorbed_rms_gains",
        }
        str_fields = {"attn_mode"}

        def _is_strict_int(v: Any) -> bool:
            return isinstance(v, int) and (not isinstance(v, bool))

        def _is_strict_finite_float(v: Any) -> bool:
            return isinstance(v, (int, float)) and (not isinstance(v, bool)) and math.isfinite(float(v))

        cleaned: dict[str, Any] = {}
        for k, v in data.items():
            if k in bool_fields:
                if not isinstance(v, bool):
                    raise ValueError(f"ChordV70Config.{k} must be bool, got {type(v).__name__} ({v!r})")
                cleaned[k] = v
            elif k in int_fields:
                if not _is_strict_int(v):
                    raise ValueError(f"ChordV70Config.{k} must be int (non-bool), got {type(v).__name__} ({v!r})")
                cleaned[k] = v
            elif k in opt_int_fields:
                if v is not None and (not _is_strict_int(v)):
                    raise ValueError(f"ChordV70Config.{k} must be int or None, got {type(v).__name__} ({v!r})")
                cleaned[k] = v
            elif k in int_or_seq_fields:
                if _is_strict_int(v):
                    cleaned[k] = v
                elif isinstance(v, (list, tuple)) and all(_is_strict_int(x) for x in v):
                    cleaned[k] = tuple(v)
                else:
                    raise ValueError(f"ChordV70Config.{k} must be int or sequence of ints, got {v!r}")
            elif k in opt_seq_int_fields:
                if v is None:
                    cleaned[k] = None
                elif isinstance(v, (list, tuple)) and all(_is_strict_int(x) for x in v):
                    cleaned[k] = tuple(v)
                else:
                    raise ValueError(f"ChordV70Config.{k} must be None or sequence of ints, got {v!r}")
            elif k in float_fields:
                if not _is_strict_finite_float(v):
                    raise ValueError(f"ChordV70Config.{k} must be finite float, got {type(v).__name__} ({v!r})")
                cleaned[k] = float(v)
            elif k in opt_float_fields:
                if v is not None and (not _is_strict_finite_float(v)):
                    raise ValueError(f"ChordV70Config.{k} must be finite float or None, got {type(v).__name__} ({v!r})")
                cleaned[k] = None if v is None else float(v)
            elif k in str_fields:
                if not isinstance(v, str):
                    raise ValueError(f"ChordV70Config.{k} must be str, got {type(v).__name__} ({v!r})")
                cleaned[k] = v
            else:
                raise ValueError(f"Unclassified ChordV70Config key: {k!r}")
        return cls(**cleaned)

    def _proj_params(self, in_features: int, out_features: int) -> int:
        if self.use_clos3 and self.clos_b is not None:
            if (in_features % self.clos_b == 0) and (out_features % self.clos_b == 0):
                b = int(self.clos_b)
                a_in = in_features // b
                a_out = out_features // b
                a_mid = a_in if self.clos_a_mid is None else int(self.clos_a_mid)
                return b * a_mid * a_in + a_mid * b * b + b * a_out * a_mid
            if self.strict_clos3:
                raise ValueError(
                    f"strict_clos3=True but in_features={in_features} or out_features={out_features} "
                    f"is not divisible by clos_b={self.clos_b}"
                )
        return in_features * out_features

    def parameter_summary(self) -> dict[str, int]:
        """Exact analytical unique-parameter breakdown matching `count_parameters(ChordV70Model(self))`."""
        d = int(self.hidden_size)
        embed_p = int(self.vocab_size) * d
        lm_head_p = 0 if self.tie_word_embeddings else int(self.vocab_size) * d
        vocab_p = embed_p + lm_head_p
        norm_gain = 0 if self.absorbed_rms_gains else d
        norm_p = norm_gain  # final_norm
        delta_p = 0
        attn_p = 0
        ffn_p = 0
        attn_q_dim = int(self.attn_num_q_heads) * int(self.attn_head_dim)
        attn_kv_dim = int(self.attn_num_kv_heads) * int(self.attn_head_dim)
        for m in range(self.n_macro_blocks):
            rk, rv = self.macro_delta_dims(m)
            k_dim = int(self.delta_num_k_heads) * rk
            v_dim = int(self.delta_num_v_heads) * rv
            qkv_dim = 2 * k_dim + v_dim
            for j in range(self.delta_per_macro):
                norm_p += 2 * norm_gain
                delta_p += d * (qkv_dim + v_dim + 2 * int(self.delta_num_v_heads))
                delta_p += 3 * qkv_dim * int(self.conv_kernel_size) + 5 * qkv_dim
                delta_p += 2 * int(self.delta_num_v_heads) + rv
                delta_p += self._proj_params(v_dim, d)
                if self.use_oscillatory_rope:
                    op = int(self.osc_pairs)
                    delta_p += d * op + 4 * op + (2 * op) * d
                ffn_p += 3 * d * self.ffn_size_for_layer(m, j)
            norm_p += 2 * norm_gain
            attn_p += d * (2 * attn_q_dim + 2 * attn_kv_dim) + 2 * int(self.attn_head_dim)
            attn_p += self._proj_params(attn_q_dim, d)
            ffn_w_a = self.ffn_size_for_layer(m, self.delta_per_macro)
            ffn_p += 3 * d * ffn_w_a
            if self.use_reversible_rails:
                norm_p += int(self.ffn_stages_per_rail) * norm_gain
                ffn_p += int(self.ffn_stages_per_rail) * 3 * d * ffn_w_a
        core_p = delta_p + attn_p + ffn_p + norm_p
        total_p = core_p + vocab_p
        return {
            "total_params": int(total_p),
            "core_params": int(core_p),
            "vocab_params": int(vocab_p),
            "embed_params": int(embed_p),
            "lm_head_params": int(lm_head_p),
            "delta_params": int(delta_p),
            "attn_params": int(attn_p),
            "ffn_params": int(ffn_p),
            "norm_params": int(norm_p),
        }

    def forward_flops(self, seq_len: int = 128) -> dict[str, float]:
        """Exact per-token forward FLOPs (`2 * MACs`) accounting for nonuniform `per_layer_ffn_sizes`."""
        if isinstance(seq_len, bool) or seq_len <= 0:
            raise ValueError(f"seq_len must be a positive int, got {seq_len!r}")
        d = int(self.hidden_size)
        t_seq = int(seq_len)
        attn_q_dim = int(self.attn_num_q_heads) * int(self.attn_head_dim)
        attn_kv_dim = int(self.attn_num_kv_heads) * int(self.attn_head_dim)
        delta_flops = 0.0
        attn_flops = 0.0
        ffn_flops = 0.0
        for m in range(self.n_macro_blocks):
            rk, rv = self.macro_delta_dims(m)
            k_dim = int(self.delta_num_k_heads) * rk
            v_dim = int(self.delta_num_v_heads) * rv
            qkv_dim = 2 * k_dim + v_dim
            out_proj_m = self._proj_params(v_dim, d)
            for j in range(self.delta_per_macro):
                delta_flops += 2.0 * (
                    d * (qkv_dim + v_dim + 2 * int(self.delta_num_v_heads))
                    + 3 * qkv_dim * int(self.conv_kernel_size)
                    + out_proj_m
                    + 2 * int(self.delta_num_v_heads) * rk * rv
                )
                if self.use_oscillatory_rope:
                    delta_flops += 2.0 * (3 * d * int(self.osc_pairs))
                ffn_flops += 6.0 * d * self.ffn_size_for_layer(m, j)
            o_proj_m = self._proj_params(attn_q_dim, d)
            if self.attn_mode == "paged_secant" and self.page_open_tol is None:
                n_rem = max(0, (t_seq - int(self.window_size)) // int(self.page_size))
                eff_ctx = min(t_seq, int(self.window_size) + int(self.page_size)) + n_rem * (1 + int(self.secant_rank))
            elif self.attn_mode == "grouped_paged":
                w_sz = int(self.window_size)
                p_sz = int(self.page_size)
                s_sz = int(self.sink_tokens)
                k_out = min(int(self.page_outliers), max(0, p_sz - 1))
                n_rem = max(0, (t_seq - w_sz) // p_sz)
                total_pairs = 0.5 * float(t_seq) * float(t_seq + 1)
                total_savings = 0.0
                if n_rem > 0 and p_sz > 1:
                    p_b = s_sz // p_sz
                    if p_b < n_rem:
                        s_pb = s_sz % p_sz
                        g_pb = s_pb + min(p_sz - s_pb, k_out + 1)
                        q_cnt_pb = (t_seq - w_sz + 1) - (p_b + 1) * p_sz
                        total_savings += float(q_cnt_pb * (p_sz - g_pb))
                    p_lo = p_b + 1
                    if p_lo < n_rem:
                        g_std = min(p_sz, k_out + 1)
                        cnt_pages = n_rem - p_lo
                        q_first = (t_seq - w_sz + 1) - (p_lo + 1) * p_sz
                        q_last = (t_seq - w_sz + 1) - n_rem * p_sz
                        sum_q_cnt = (cnt_pages * (q_first + q_last)) // 2
                        total_savings += float(sum_q_cnt * (p_sz - g_std))
                eff_ctx = (total_pairs - total_savings) / float(t_seq)
            else:
                eff_ctx = 0.5 * (t_seq + 1)
            attn_flops += 2.0 * (
                d * (2 * attn_q_dim + 2 * attn_kv_dim)
                + o_proj_m
                + 2.0 * int(self.attn_num_q_heads) * int(self.attn_head_dim) * eff_ctx
            )
            ffn_w_a = self.ffn_size_for_layer(m, self.delta_per_macro)
            ffn_flops += 6.0 * d * ffn_w_a
            if self.use_reversible_rails:
                ffn_flops += float(self.ffn_stages_per_rail) * 6.0 * d * ffn_w_a
        lm_head_flops = 2.0 * d * int(self.vocab_size)
        core_flops = delta_flops + attn_flops + ffn_flops
        return {
            "core_flops_per_tok": float(core_flops),
            "total_flops_per_tok": float(core_flops + lm_head_flops),
            "delta_flops_per_tok": float(delta_flops),
            "attn_flops_per_tok": float(attn_flops),
            "ffn_flops_per_tok": float(ffn_flops),
            "lm_head_flops_per_tok": float(lm_head_flops),
        }


# ============================================================================
# SECTION 2: Lean-Synced Mathematical Primitives (Exact in FP32 & FP64!)
# ============================================================================

def _scaled_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Overflow- and underflow-free Euclidean norm scaling nonzero rows by exact `max(|x|)`
    (even when `< 1.0`). Handles exact zeros cleanly with finite zero gradient and propagates Inf/NaN.
    """
    if x.numel() == 0:
        out_shape = list(x.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            out_shape.pop(dim)
        return torch.empty(out_shape, device=x.device, dtype=x.dtype)
    s = x.detach().abs().amax(dim=dim, keepdim=True)
    is_pos_fin = (s > 0.0) & torch.isfinite(s)
    s_safe = torch.where(is_pos_fin, s, torch.ones_like(s))
    x_u = x / s_safe
    sq = (x_u * x_u).sum(dim=dim, keepdim=True)
    norm_u = torch.where(
        is_pos_fin,
        torch.sqrt(torch.where(is_pos_fin, sq, torch.ones_like(sq))),
        torch.where(s == 0.0, torch.zeros_like(sq), s),
    )
    res = s_safe * norm_u
    return res if keepdim else res.squeeze(dim)


def _ieee_subnormal_or_nonfinite_mask(
    t: torch.Tensor,
    *,
    flag_fp16_subnormal: bool = False,
) -> torch.Tensor:
    """Flush-independent integer bit-view mask of IEEE-754 nonfinite or flushable subnormal elements.

    Inspects raw bit patterns via `.view(int16/int32/int64)` with ZERO floating-point operations so
    stored subnormals (`bfloat16`/`float32` `< 2^-126`, `float64` `< 2^-1022`) cannot be silently
    flushed to `0.0` under `torch.set_flush_denormal(True)` prior to validation (B2/B7/B9).
    Note: `float16` subnormals (`>= 2^-24`) promote losslessly to normal `float32`/`float64` even
    under denormal flushing, so `flag_fp16_subnormal=False` flags `float16` Inf/NaN only unless
    explicitly enabled.
    """
    if t.numel() == 0 or t.is_meta:
        return torch.zeros(t.shape, device=t.device, dtype=torch.bool)
    tc = t.detach().contiguous()
    dt = tc.dtype
    if dt == torch.float64:
        u = tc.view(torch.int64)
        exp = u & 0x7FF0000000000000
        mant = u & 0x000FFFFFFFFFFFFF
        return ((exp == 0) & (mant != 0)) | (exp == 0x7FF0000000000000)
    if dt == torch.float32:
        u = tc.view(torch.int32)
        exp = u & 0x7F800000
        mant = u & 0x007FFFFF
        return ((exp == 0) & (mant != 0)) | (exp == 0x7F800000)
    if dt == torch.bfloat16:
        u = tc.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = u & 0x7F80
        mant = u & 0x007F
        return ((exp == 0) & (mant != 0)) | (exp == 0x7F80)
    if dt == torch.float16:
        u = tc.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = u & 0x7C00
        mant = u & 0x03FF
        if flag_fp16_subnormal:
            return ((exp == 0) & (mant != 0)) | (exp == 0x7C00)
        return exp == 0x7C00
    # Unknown floating-point representation: fail closed!
    return torch.ones(tc.shape, device=tc.device, dtype=torch.bool)


def _has_ieee_subnormal_or_nonfinite(
    t: torch.Tensor,
    *,
    flag_fp16_subnormal: bool = False,
) -> bool:
    """Return True iff `t` contains any nonfinite or flushable IEEE-754 subnormal bit pattern."""
    if t.numel() == 0 or t.is_meta:
        return False
    return bool(_ieee_subnormal_or_nonfinite_mask(t, flag_fp16_subnormal=flag_fp16_subnormal).any().item())


def _is_safe_normal_f64(val: float) -> bool:
    """Return True iff `val` is exact `0.0` or safely inside normal FP64 range `[1e-250, 1e250]`
    (leaving >40 orders of magnitude headroom against `gamma * x` denormal flushing)."""
    if not math.isfinite(val):
        return False
    av = abs(val)
    return av == 0.0 or (1.0e-250 <= av <= 1.0e250)


def _all_safe_normal_or_zero_f64(t: torch.Tensor) -> bool:
    """Return True iff every element of `t` is non-subnormal, finite, and exact `0.0` or in `[1e-250, 1e250]`."""
    if t.numel() == 0:
        return True
    if _has_ieee_subnormal_or_nonfinite(t):
        return False
    td = t.detach().double()
    if not bool(torch.isfinite(td).all().item()):
        return False
    at = td.abs()
    return bool(((at == 0.0) | ((at >= 1.0e-250) & (at <= 1.0e250))).all().item())


def _gamma_for_dtype(n: int, dt: torch.dtype) -> float:
    """Higham rounding factor `gamma_n(u) = n*u / (1 - n*u)` for `dt` (fails closed to `+inf`)."""
    u = 0.5 * float(torch.finfo(dt).eps)
    nu = float(max(0, int(n))) * u
    if nu >= 0.5:
        return float("inf")
    return nu / (1.0 - nu)


def _validated_spectral_ub_f64(mat: torch.Tensor) -> float:
    """Elementary validated upper bound on `||mat||_2` via scaled Frobenius and Schur `sqrt(||.||_1 ||.||_inf)`.

    Requires ZERO SVD/eigensolve calls and never underflows or overflows on normal FP64 matrices in `[1e-295, 1e295]`.
    """
    if mat.numel() == 0:
        return 0.0
    m = mat.detach().double()
    if not bool(torch.isfinite(m).all().item()):
        return float("inf")
    s = float(m.abs().max().item())
    if s == 0.0:
        return 0.0
    if not _is_safe_normal_f64(s):
        return float("inf")
    d0, d1 = int(m.shape[0]), int(m.shape[1])
    ms = m / s
    frob_u = math.sqrt(float((ms * ms).sum().item()))
    frob_ub = s * frob_u * (1.0 + 2.0 * _gamma_for_dtype(d0 * d1 + 10, torch.float64))
    norm1_u = float(ms.abs().sum(dim=0).max().item())
    norminf_u = float(ms.abs().sum(dim=1).max().item())
    schur_ub = s * math.sqrt(norm1_u * norminf_u) * (1.0 + 2.0 * _gamma_for_dtype(d0 + d1 + 10, torch.float64))
    ub = min(frob_ub, schur_ub)
    return ub if _is_safe_normal_f64(ub) else float("inf")


def _safe_normal_mask_f64(t: torch.Tensor) -> torch.Tensor:
    """Vectorized elementwise mask for exact `0.0` or safe normal FP64 range `[1e-250, 1e250]`."""
    at = t.detach().abs()
    return torch.isfinite(t) & ((at == 0.0) | ((at >= 1.0e-250) & (at <= 1.0e250)))


def _nan_to_inf_max_f64(t: torch.Tensor) -> torch.Tensor:
    """Vectorized NaN-safe fail-closed maximum (maps any NaN to `+inf`, ZERO `.item()`)."""
    if t.numel() == 0:
        return torch.zeros((), device=t.device, dtype=torch.float64)
    return torch.where(torch.isnan(t), torch.full_like(t, float("inf")), t).amax()


def _gamma_f64_tensor(n_t: torch.Tensor) -> torch.Tensor:
    """Vectorized Higham rounding factor `gamma_n(u_64)` failing closed to `+inf` (ZERO `.item()`)."""
    u64 = 1.1102230246251565e-16
    nu = n_t.clamp_min(0).to(dtype=torch.float64) * u64
    safe_den = torch.where(nu < 0.5, 1.0 - nu, torch.ones_like(nu))
    return torch.where(nu >= 0.5, torch.full_like(nu, float("inf")), nu / safe_den)


def _batched_validated_spectral_ub_f64(mat: torch.Tensor) -> torch.Tensor:
    """Vectorized batched elementary upper bound on `||mat[..., :, :]||_2` (ZERO SVD, ZERO `.item()`)."""
    if mat.numel() == 0:
        return torch.zeros(mat.shape[:-2], device=mat.device, dtype=torch.float64)
    m = mat.detach().to(dtype=torch.float64)
    inf_out = torch.full(m.shape[:-2], float("inf"), device=m.device, dtype=torch.float64)
    all_fin = torch.isfinite(m).all(dim=(-2, -1))
    s = torch.where(all_fin, m.abs().amax(dim=(-2, -1)), inf_out)
    is_zero = all_fin & (s == 0.0)
    s_ok = all_fin & (s > 0.0) & _safe_normal_mask_f64(s)
    s_safe = torch.where(s_ok, s, torch.ones_like(s))
    ms = torch.where(
        s_ok.unsqueeze(-1).unsqueeze(-1),
        m / s_safe.unsqueeze(-1).unsqueeze(-1),
        torch.zeros_like(m),
    )
    d0, d1 = int(m.shape[-2]), int(m.shape[-1])
    frob_u = torch.sqrt((ms * ms).sum(dim=(-2, -1)))
    frob_ub = s_safe * frob_u * (1.0 + 2.0 * _gamma_for_dtype(d0 * d1 + 10, torch.float64))
    norm1_u = ms.abs().sum(dim=-2).amax(dim=-1)
    norminf_u = ms.abs().sum(dim=-1).amax(dim=-1)
    schur_ub = s_safe * torch.sqrt(norm1_u * norminf_u) * (1.0 + 2.0 * _gamma_for_dtype(d0 + d1 + 10, torch.float64))
    ub = torch.minimum(frob_ub, schur_ub)
    ub_ok = s_ok & _safe_normal_mask_f64(ub)
    return torch.where(is_zero, torch.zeros_like(ub), torch.where(ub_ok, ub, inf_out))


def _gamma_f64(n: int) -> float:
    """Exact Higham FP64 rounding factor `gamma_n = n*u / (1 - n*u)` (fails closed to +inf if `n*u >= 0.5`)."""
    u64 = 1.1102230246251565e-16  # 2^-53
    nu = float(max(0, int(n))) * u64
    if nu >= 0.5:
        return float("inf")
    return nu / (1.0 - nu)


def _max_cert_f64(a: float, b: float) -> float:
    """NaN-safe fail-closed maximum for certificates (any NaN yields `+inf`)."""
    if math.isnan(a) or math.isnan(b):
        return float("inf")
    return a if a >= b else b


def _compute_doc_segment_ids(doc_ids: torch.Tensor, expected_shape: tuple[int, int] | None = None) -> torch.Tensor:
    """Convert `[B, T]` integer document IDs into monotonically non-decreasing contiguous segment IDs."""
    if doc_ids.is_floating_point() or doc_ids.is_complex() or doc_ids.dtype == torch.bool:
        raise TypeError(f"doc_ids must have an integer dtype, got {doc_ids.dtype}")
    if doc_ids.ndim != 2:
        raise ValueError(f"doc_ids must be 2D [B, T], got shape {tuple(doc_ids.shape)}")
    if expected_shape is not None and tuple(doc_ids.shape) != expected_shape:
        raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != expected {expected_shape}")
    bsz, seqlen = doc_ids.shape
    if seqlen == 0:
        return torch.zeros_like(doc_ids, dtype=torch.long)
    changes = torch.zeros((bsz, seqlen), device=doc_ids.device, dtype=torch.long)
    if seqlen > 1:
        changes[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1]).long()
    return changes.cumsum(dim=1)


def rms_norm_v70(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Exact overflow-safe RMSNorm matching Lean `rmsNorm` and HF `Qwen3_5RMSNorm` (`1 + w` gain).

    Preserves full FP64 precision when `x.dtype == torch.float64`, promotes lower
    precision inputs (`float16`/`bfloat16`) to `float32` (with autocast disabled), and rescales
    large rows (`max |x| > 1`) by a detached row max so extreme finite inputs (e.g. `1e20` in FP32)
    never overflow on squaring while preserving exact forward values and exact gradients.
    """
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if x.numel() == 0:
        return x.clone()
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(work_dtype)
        row_max = xw.detach().abs().amax(dim=-1, keepdim=True)
        scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_scale = 1.0 / scale
        x_scaled = xw * inv_scale
        eps_scaled = float(eps) * inv_scale * inv_scale
        msq = (x_scaled * x_scaled).mean(dim=-1, keepdim=True)
        y = x_scaled * torch.rsqrt(msq + eps_scaled)
        if weight is not None:
            w = weight.to(device=x.device, dtype=work_dtype)
            gain = (1.0 + w) if unit_offset else w
            y = y * gain
    return y.to(orig_dtype)


class RMSNormV70(nn.Module):
    """RMSNorm supporting gain-free (absorbed), standard (`w`), and Qwen3.5/3.8 (`1 + w`) modes."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1.0e-6,
        gain_free: bool = False,
        unit_offset: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0 or (not math.isfinite(eps)) or eps <= 0.0:
            raise ValueError(f"dim ({dim}) and eps ({eps}) must be > 0 and finite")
        self.dim = int(dim)
        self.eps = float(eps)
        self.gain_free = bool(gain_free)
        self.unit_offset = bool(unit_offset)
        if self.gain_free:
            self.register_parameter("weight", None)
        else:
            init_val = torch.zeros(self.dim) if self.unit_offset else torch.ones(self.dim)
            self.weight = nn.Parameter(init_val)

    def effective_gain(self, *, dtype: torch.dtype | None = None, device: torch.device | None = None) -> torch.Tensor:
        """Return effective multiplicative gain, resolving `1 + w` in `>= FP32` (`FP64` if `FP64`)."""
        if self.weight is None:
            dt = dtype if dtype is not None else torch.float32
            dev = device if device is not None else torch.device("cpu")
            return torch.ones(self.dim, dtype=dt, device=dev)
        w = self.weight
        dev = device if device is not None else w.device
        if self.unit_offset:
            work_dt = torch.float64 if (w.dtype == torch.float64 or dtype == torch.float64) else torch.float32
            g = 1.0 + w.to(device=dev, dtype=work_dt)
            return g.to(dtype=dtype) if dtype is not None else g
        if dtype is not None or device is not None:
            return w.to(device=dev, dtype=dtype if dtype is not None else w.dtype)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_v70(x, self.weight, eps=self.eps, unit_offset=self.unit_offset)


class RMSNormGatedV70(nn.Module):
    """Gated RMSNorm matching official HF `Qwen3_5RMSNormGated` cast order (`RMSNorm(x) * SiLU(z.float())`)."""

    def __init__(self, dim: int, *, eps: float = 1.0e-6, unit_offset: bool = False) -> None:
        super().__init__()
        if dim <= 0 or (not math.isfinite(eps)) or eps <= 0.0:
            raise ValueError("dim and eps must be > 0 and finite")
        self.dim = int(dim)
        self.eps = float(eps)
        self.unit_offset = bool(unit_offset)
        init_val = torch.zeros(self.dim) if self.unit_offset else torch.ones(self.dim)
        self.weight = nn.Parameter(init_val)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            normed = rms_norm_v70(x, None, eps=self.eps, unit_offset=False)
            if self.unit_offset:
                gain = 1.0 + self.weight.to(device=x.device, dtype=work_dtype)
                normed = gain * normed.to(dtype=work_dtype)
            else:
                # Match official HF Qwen3_5RMSNormGated: retain self.weight dtype and let PyTorch promote!
                normed = self.weight.to(device=x.device) * normed
            gated = normed * F.silu(z.to(dtype=work_dtype))
        return gated.to(dtype=orig_dtype)


class Clos3LinearV70(nn.Module):
    """Exact 3-factor Clos-Monarch linear operator matching Lean `closDense` (`ATGWeightTransportV70.lean`).

    Factors:
      - `b1`: `[b, a_mid, a_in]` where `a_in = in_features // b`
      - `b2`: `[a_mid, b, b]`
      - `b3`: `[b, a_out, a_mid]` where `a_out = out_features // b`

    Block `(i, j)` of the dense matrix `W = to_dense()` (`[out_features, in_features]`) is
    EXACTLY `b3[i] @ diag(b2[:, i, j]) @ b1[j]`, and `forward(x)` equals `x @ W.T (+ bias)`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        b: int,
        a_mid: int | None = None,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0 or b <= 0:
            raise ValueError(f"in_features={in_features}, out_features={out_features}, b={b} must be > 0")
        if (in_features % b != 0) or (out_features % b != 0):
            raise ValueError(
                f"in_features ({in_features}) and out_features ({out_features}) must both be divisible by b={b}"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.b = int(b)
        self.a_in = self.in_features // self.b
        self.a_out = self.out_features // self.b
        self.a_mid = self.a_in if a_mid is None else int(a_mid)
        if self.a_mid <= 0:
            raise ValueError(f"a_mid must be > 0, got {self.a_mid}")

        self.b1 = nn.Parameter(torch.empty(self.b, self.a_mid, self.a_in))
        self.b2 = nn.Parameter(torch.empty(self.a_mid, self.b, self.b))
        self.b3 = nn.Parameter(torch.empty(self.b, self.a_out, self.a_mid))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            # Balanced orthogonal-scale initialization across all 3 legs
            s1 = 1.0 / math.sqrt(float(self.a_in))
            s2 = 1.0 / math.sqrt(float(self.b))
            s3 = 1.0 / math.sqrt(float(self.a_mid))
            nn.init.normal_(self.b1, mean=0.0, std=s1)
            nn.init.normal_(self.b2, mean=0.0, std=s2)
            nn.init.normal_(self.b3, mean=0.0, std=s3)
            if self.bias is not None:
                self.bias.zero_()

    @torch.no_grad()
    def set_factors(
        self,
        b1: torch.Tensor,
        b2: torch.Tensor,
        b3: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        """Transactionally load Clos-3 factors `(b1, b2, b3)` with strict shape and post-cast finiteness checks."""
        staged: list[tuple[nn.Parameter, torch.Tensor]] = []
        for name, src, dst in (("b1", b1, self.b1), ("b2", b2, self.b2), ("b3", b3, self.b3)):
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(f"Clos3LinearV70.{name} shape mismatch: got {tuple(src.shape)}, expected {tuple(dst.shape)}")
            if not bool(torch.isfinite(src).all().item()):
                raise ValueError(f"Clos3LinearV70.{name} contains nonfinite values")
            cast = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
            if not bool(torch.isfinite(cast).all().item()):
                raise ValueError(
                    f"Clos3LinearV70.{name} overflows or becomes nonfinite after cast to {dst.dtype}"
                )
            staged.append((dst, cast))
        if bias is not None:
            if self.bias is None:
                raise ValueError("bias tensor supplied to Clos3LinearV70 initialized with bias=False")
            if tuple(bias.shape) != tuple(self.bias.shape):
                raise ValueError(f"Clos3LinearV70.bias shape mismatch: {tuple(bias.shape)} vs {tuple(self.bias.shape)}")
            if not bool(torch.isfinite(bias).all().item()):
                raise ValueError("Clos3LinearV70.bias contains nonfinite values")
            cast_b = bias.detach().to(device=self.bias.device, dtype=self.bias.dtype, copy=True)
            if not bool(torch.isfinite(cast_b).all().item()):
                raise ValueError(
                    f"Clos3LinearV70.bias overflows or becomes nonfinite after cast to {self.bias.dtype}"
                )
            staged.append((self.bias, cast_b))
        # Commit all factors atomically only after every validation & cast check succeeds!
        for dst, cast in staged:
            dst.copy_(cast)

    # Alias matching #357 naming
    load_factors = set_factors

    def to_dense(self) -> torch.Tensor:
        """Assemble exact dense `[out_features, in_features]` matrix matching Lean `closDense`."""
        return torch.einsum("ips,sij,jsq->ipjq", self.b3, self.b2, self.b1).reshape(
            self.out_features, self.in_features
        )

    @torch.no_grad()
    def factor_op_norms_f64(self) -> tuple[float, float, float]:
        """Exact FP64 block-spectral norms `(max_j ||B1[j]||_2, max_s ||B2[s]||_2, max_i ||B3[i]||_2)`."""
        n1 = float(torch.linalg.svdvals(self.b1.detach().double()).max().item())
        n2 = float(torch.linalg.svdvals(self.b2.detach().double()).max().item())
        n3 = float(torch.linalg.svdvals(self.b3.detach().double()).max().item())
        return n1, n2, n3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or int(x.size(-1)) != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got shape {tuple(x.shape)}")
        lead = x.shape[:-1]
        n_rows = int(math.prod(lead))
        h = x.reshape(n_rows, self.b, self.a_in)
        h1 = torch.einsum("njq,jsq->nsj", h, self.b1.to(dtype=x.dtype))
        h2 = torch.einsum("nsj,sij->nsi", h1, self.b2.to(dtype=x.dtype))
        h3 = torch.einsum("nsi,ips->nip", h2, self.b3.to(dtype=x.dtype))
        out = h3.reshape(*lead, self.out_features)
        if self.bias is not None:
            out = out + self.bias.to(dtype=x.dtype)
        return out


def apply_partial_rope(
    x: torch.Tensor,
    rotary_dim: int,
    *,
    rope_theta: float = 1.0e7,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply partial RoPE (`rotate_half`) to the first `rotary_dim` channels of `[B, T, H, D]`.

    Matches official HF `Qwen3_5Attention` (`partial_rotary_factor = 0.25`, `64/256` rotary
    dims, `192/256` unrotated dims with zero rotary dispersion). Preserves FP64 precision.
    """
    if rotary_dim == 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, H, D], got {tuple(x.shape)}")
    bsz, seqlen, _heads, dim = x.shape
    if rotary_dim < 0 or rotary_dim > dim or (rotary_dim % 2 != 0):
        raise ValueError(f"Invalid rotary_dim={rotary_dim} for head_dim={dim}")
    if (not math.isfinite(rope_theta)) or rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be positive and finite, got {rope_theta}")
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    half = rotary_dim // 2
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=work_dtype) / float(rotary_dim))
        )
        if positions is None:
            pos = torch.arange(seqlen, device=x.device, dtype=work_dtype).unsqueeze(0).expand(bsz, seqlen)
        else:
            pos = positions.to(device=x.device, dtype=work_dtype)
        angles = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, T, half]
        cos_a = torch.cos(angles).unsqueeze(2).to(dtype=x.dtype)  # [B, T, 1, half]
        sin_a = torch.sin(angles).unsqueeze(2).to(dtype=x.dtype)

    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos_a - x2 * sin_a
    y2 = x2 * cos_a + x1 * sin_a
    if rotary_dim == dim:
        return torch.cat((y1, y2), dim=-1)
    return torch.cat((y1, y2, x_pass), dim=-1)


def _make_linear_or_clos3(
    in_features: int,
    out_features: int,
    *,
    use_clos3: bool,
    clos_b: int | None,
    clos_a_mid: int | None = None,
    strict_clos3: bool = False,
) -> nn.Module:
    if use_clos3 and clos_b is not None:
        if (in_features % clos_b == 0) and (out_features % clos_b == 0):
            return Clos3LinearV70(in_features, out_features, b=clos_b, a_mid=clos_a_mid, bias=False)
        if strict_clos3:
            raise ValueError(
                f"strict_clos3=True but in_features={in_features} or out_features={out_features} "
                f"is not divisible by clos_b={clos_b}"
            )
    return nn.Linear(in_features, out_features, bias=False)


# ============================================================================
# SECTION 4: SwiGLU FFN & Multi-Stage Alternating Reversible Rail FFN
# ============================================================================

class SwiGLUFFNV70(nn.Module):
    """Exact SwiGLU FFN: `down_proj(SiLU(gate_proj(x)) * up_proj(x))`."""

    def __init__(self, hidden_size: int, ffn_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.ffn_size = int(ffn_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.ffn_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.ffn_size, bias=False)
        self.down_proj = nn.Linear(self.ffn_size, self.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        g_pre = self.gate_proj(x)
        u_pre = self.up_proj(x)
        out = self.down_proj(F.silu(g_pre) * u_pre)
        if return_trace:
            return out, {"gate_pre": g_pre, "up_pre": u_pre, "out": out}
        return out


class AlternatingRailSwiGLUV70(nn.Module):
    """Multi-stage (`>= 2`) SwiGLU FFN on alternating reversible rails `(u, v)`.

    Avoids the 1-layer quadratic even-part SwiGLU obstruction (`swiglu_depth_even_part_obstruction`)
    by executing `n_stages >= 2` alternating reversible shear steps:
      - Even stage `s`: `u <- u + F_s(RMSNorm(v))`
      - Odd stage  `s`: `v <- v + F_s(RMSNorm(u))`
    Supports exact algebraic inversion via `.inverse(u_out, v_out)`!
    """

    def __init__(
        self,
        hidden_size: int,
        ffn_size: int,
        *,
        n_stages: int = 2,
        rms_norm_eps: float = 1.0e-6,
        gain_free: bool = True,
    ) -> None:
        super().__init__()
        if n_stages < 2:
            raise ValueError(f"AlternatingRailSwiGLUV70 requires n_stages >= 2, got {n_stages}")
        self.hidden_size = int(hidden_size)
        self.ffn_size = int(ffn_size)
        self.n_stages = int(n_stages)
        self.norms = nn.ModuleList(
            [RMSNormV70(self.hidden_size, eps=rms_norm_eps, gain_free=gain_free) for _ in range(self.n_stages)]
        )
        self.stages = nn.ModuleList([SwiGLUFFNV70(self.hidden_size, self.ffn_size) for _ in range(self.n_stages)])

    def forward_rails(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        *,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[dict[str, torch.Tensor]]]:
        traces: list[dict[str, torch.Tensor]] = []
        for s_idx in range(self.n_stages):
            if s_idx % 2 == 0:
                xn = self.norms[s_idx](v)
                res = self.stages[s_idx](xn, return_trace=return_trace)
                if return_trace:
                    delta, tr = res  # type: ignore[misc]
                    tr["x_norm"] = xn
                    traces.append(tr)
                else:
                    delta = res  # type: ignore[assignment]
                u = u + delta
            else:
                xn = self.norms[s_idx](u)
                res = self.stages[s_idx](xn, return_trace=return_trace)
                if return_trace:
                    delta, tr = res  # type: ignore[misc]
                    tr["x_norm"] = xn
                    traces.append(tr)
                else:
                    delta = res  # type: ignore[assignment]
                v = v + delta
        if return_trace:
            return u, v, traces
        return u, v

    @torch.no_grad()
    def inverse(self, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact algebraic inverse of `forward_rails(u0, v0)`."""
        for s_idx in range(self.n_stages - 1, -1, -1):
            if s_idx % 2 == 0:
                u = u - self.stages[s_idx](self.norms[s_idx](v))
            else:
                v = v - self.stages[s_idx](self.norms[s_idx](u))
        return u, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply alternating rails from `(x, x)` and project back via overflow-safe rail average.

        Note: exact invertibility holds on the two-rail pair `(u, v)` via `forward_rails` / `inverse`;
        averaging rails projects back to a single residual stream.
        """
        u_out, v_out = self.forward_rails(x, x)
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return (0.5 * u_out.to(dtype=work_dtype) + 0.5 * v_out.to(dtype=work_dtype)).to(dtype=x.dtype)
