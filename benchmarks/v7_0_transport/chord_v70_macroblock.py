# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.0 Lean-Synced Macro-Block Student, Hybrid Teacher Reference & HF Adapter.

Implements the Qwen3.5/3.8-isomorphic Chord v7.0 student architecture synchronized with
`Chord/ATGWeightTransportV70.lean` (`Chord.V70`, 57 verified public theorems):

  - Exact gain-free / unit-offset (`1 + w`) RMSNorm (`rms_norm_v70`, `RMSNormV70`,
    `RMSNormGatedV70`) matching `rmsNorm_orthogonal_equivariant` and
    `rmsNorm_retained_width_transport`.
  - Exact 3-factor Clos-Monarch linear layer (`Clos3LinearV70`) matching Lean `closDense`
    (`W[i, j] = B3[i] @ diag(B2[:, i, j]) @ B1[j]`) for both square and rectangular maps.
  - Exact document-segmented width-4 conjunctive SiLU convolution (`SegConjConv4SiLU`)
    matching `siluAct_eq_conj3_exact` and `segConjConv4_silu_exact`
    (`w_a = w_b = w_T / 2`, `w_c = 0`, `m2 = 1`, `m3 = 0`).
  - Exact Delta pre-read to post-read algebraic lift (`delta_post_read_from_pre_read`)
    matching `delta_postRead_from_preRead` with zero extra recurrent state and native
    asymmetric `(r_k, r_v)` Delta state banks (`r_k != r_v`).
  - Optional BIBO-stable oscillatory RoPE complex-pole scan (`OscillatoryRoPEScanV70`)
    matching `oscRoPEScan` and `oscillatory_rope_scan_bibo`.
  - Intermediate semantic paged retrieval interface at EVERY macro-block boundary
    (`PositiveNullAnchorPagedAttentionV70`) supporting:
      * `"exact"`: causal partial-RoPE gated GQA attention,
      * `"anchor_exact"`: exact positive-null anchor embedding
        matching `ordinarySoftmax_anchor_and_cov_invariant` (`C'_c = C_c`) with
        cancellation-free unshifted accumulation,
      * `"paged_secant"`: local exact window + exact Lean §VI.4 symmetric-ball rank-r
        Secant Page Cache (`pageSecantZ`, `pageSecantLowRankApprox`) returning per-query/head
        pre-gate retrieval error certificates (`eps_r`, separating analytical secant error
        from a conservative FP rounding enclosure) matching
        `paged_secantLowRank_retrieval_cert` / `paged_ball_mixed_secant_remote_cert`.
  - Multi-stage (`>= 2`) SwiGLU FFN on alternating reversible rails
    (`AlternatingRailSwiGLUV70`, invertible on the two-rail pair `(u, v)` via
    `forward_rails` / `inverse`, paired with `SwiGLUFFNV70` sub-layers).
  - Clean `QwenHybridTeacher` reference (3x Gated DeltaNet + 1x Partial-RoPE Gated Full
    Attention per macro-block) and official HuggingFace `Qwen3_5ForConditionalGeneration`
    language-backbone + LM-head (`Qwen3.5-0.8B` / `Qwen3.8-27B`) canonical weight adapter
    `extract_qwen35_or_38_macroblocks`.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import inspect
import json
import math
import textwrap
from dataclasses import dataclass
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
    attn_mode: str = "anchor_exact"  # "exact" | "anchor_exact" | "paged_secant"
    window_size: int = 16
    page_size: int = 8
    secant_rank: int = 4
    page_open_tol: float | None = None
    use_reversible_rails: bool = False
    ffn_stages_per_rail: int = 2
    tie_word_embeddings: bool = False
    absorbed_rms_gains: bool = True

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
        if self.attn_mode not in ("exact", "anchor_exact", "paged_secant"):
            raise ValueError(f"Unsupported attn_mode={self.attn_mode!r}")
        if self.window_size <= 0 or self.page_size <= 0 or self.secant_rank < 0:
            raise ValueError("window_size and page_size must be > 0; secant_rank must be >= 0")
        if self.page_open_tol is not None and ((not math.isfinite(self.page_open_tol)) or self.page_open_tol < 0.0):
            raise ValueError(f"page_open_tol must be None or finite >= 0, got {self.page_open_tol}")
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

    @property
    def rotary_dim(self) -> int:
        return int(self.attn_head_dim * self.partial_rotary_factor)

    @property
    def clos_a(self) -> int:
        assert self.clos_b is not None
        return self.hidden_size // self.clos_b

    def macro_delta_dims(self, macro_idx: int) -> tuple[int, int]:
        if macro_idx < 0 or macro_idx >= self.n_macro_blocks:
            raise IndexError(f"macro_idx={macro_idx} out of range [0, {self.n_macro_blocks})")
        rk = self.delta_head_k_dim if isinstance(self.delta_head_k_dim, int) else int(self.delta_head_k_dim[macro_idx])
        rv = self.delta_head_v_dim if isinstance(self.delta_head_v_dim, int) else int(self.delta_head_v_dim[macro_idx])
        return rk, rv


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


class _LazyPagedSecantCert(dict):
    """Dict of `paged_secant` certificates keeping scalar reductions on-device until inspected.

    Guarantees ZERO GPU->CPU host syncs (`.cpu()`/`.item()`/`.tolist()`) inside `_compute_paged_secant`
    while materializing exact Python `float`/`bool`/`int` scalar fields in a single batched host read
    whenever a caller inspects any scalar summary key (`eps_r_max`, `all_certified`, `opened_pages`, etc.).
    """

    _LAZY_KEYS: tuple[str, ...] = (
        "eps_r_max",
        "eps_r_analytical_max",
        "eps_r_fp_max",
        "all_certified",
        "tol_satisfied",
        "opened_pages",
        "total_remote_pages",
    )

    def __init__(
        self,
        *,
        eps_r: torch.Tensor,
        eps_r_max_t: torch.Tensor,
        eps_alg_max_t: torch.Tensor,
        eps_fp_max_t: torch.Tensor,
        all_cert_t: torch.Tensor,
        tol_ok_t: torch.Tensor,
        opened_pages_t: torch.Tensor,
        total_remote_pages_t: torch.Tensor,
    ) -> None:
        super().__init__(mode="paged_secant", eps_r=eps_r)
        self._lazy_tensors: tuple[torch.Tensor, ...] | None = (
            eps_r_max_t.detach(),
            eps_alg_max_t.detach(),
            eps_fp_max_t.detach(),
            all_cert_t.detach(),
            tol_ok_t.detach(),
            opened_pages_t.detach(),
            total_remote_pages_t.detach(),
        )
        self._materialized = False

    def _materialize(self) -> None:
        if self._materialized:
            return
        assert self._lazy_tensors is not None
        e_max_t, e_alg_t, e_fp_t, all_c_t, tol_t, open_t, tot_t = self._lazy_tensors
        # Coalesced single batched host read for all 7 summary scalars (exact in FP64 for counts < 2^53)
        vals = (
            torch.stack(
                (
                    e_max_t.to(dtype=torch.float64),
                    e_alg_t.to(dtype=torch.float64),
                    e_fp_t.to(dtype=torch.float64),
                    all_c_t.to(dtype=torch.float64),
                    tol_t.to(dtype=torch.float64),
                    open_t.to(dtype=torch.float64),
                    tot_t.to(dtype=torch.float64),
                )
            )
            .tolist()
        )
        super().__setitem__("eps_r_max", float(vals[0]))
        super().__setitem__("eps_r_analytical_max", float(vals[1]))
        super().__setitem__("eps_r_fp_max", float(vals[2]))
        super().__setitem__("all_certified", bool(int(vals[3])))
        super().__setitem__("tol_satisfied", bool(int(vals[4])))
        super().__setitem__("opened_pages", int(vals[5]))
        super().__setitem__("total_remote_pages", int(vals[6]))
        self._lazy_tensors = None
        self._materialized = True

    def __contains__(self, key: object) -> bool:
        if key in self._LAZY_KEYS:
            return True
        return super().__contains__(key)

    def __getitem__(self, key: str) -> Any:
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().get(key, default)

    def keys(self):  # type: ignore[override]
        self._materialize()
        return super().keys()

    def values(self):  # type: ignore[override]
        self._materialize()
        return super().values()

    def items(self):  # type: ignore[override]
        self._materialize()
        return super().items()

    def __iter__(self):  # type: ignore[override]
        self._materialize()
        return super().__iter__()

    def __len__(self) -> int:
        return 2 + len(self._LAZY_KEYS) if not self._materialized else super().__len__()

    def copy(self) -> dict[str, Any]:
        self._materialize()
        return dict(super().items())

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        return super().__eq__(other)

    def pop(self, key: str, *args: Any) -> Any:  # type: ignore[override]
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().setdefault(key, default)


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


def doc_masked_causal_conv1d(
    x: torch.Tensor,
    weight_conv1d: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact document-segmented causal depthwise 1D convolution matching `truncCausalConv`.

    Args:
        x: `[B, T, C]` sequence tensor.
        weight_conv1d: `[C, 1, K]` PyTorch `Conv1d` weight (`weight[:, 0, K-1]` = lag 0,
            `weight[:, 0, 0]` = lag `K-1`).
        bias: Optional `[C]` bias.
        doc_ids: Optional `[B, T]` document IDs; convolution is strictly truncated at
            each document start `t0` (zero leakage across document boundaries).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, C] tensor, got shape {tuple(x.shape)}")
    bsz, seqlen, channels = x.shape
    if weight_conv1d.ndim != 3 or int(weight_conv1d.size(0)) != channels or int(weight_conv1d.size(1)) != 1:
        raise ValueError(
            f"Expected conv1d weight [C={channels}, 1, K], got {tuple(weight_conv1d.shape)}"
        )
    k_size = int(weight_conv1d.size(2))
    # Convert PyTorch left-padded Conv1d kernel order to lag order: w_lag[:, d] multiplies x[:, t - d]
    w_lag = weight_conv1d.squeeze(1).flip(-1).to(device=x.device, dtype=x.dtype)  # [C, K]
    seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None
    out = torch.zeros_like(x)
    for d in range(min(k_size, seqlen)):
        wd = w_lag[:, d].view(1, 1, channels)
        if d == 0:
            out = out + x * wd
        else:
            x_prev = x[:, :-d, :]
            if seg_ids is not None:
                same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=x.dtype)
                x_prev = x_prev * same
            out = out + F.pad(x_prev, (0, 0, d, 0)) * wd
    if bias is not None:
        out = out + bias.to(device=x.device, dtype=x.dtype).view(1, 1, channels)
    return out


class SegConjConv4SiLU(nn.Module):
    """Exact document-segmented conjunctive width-K ShortConv matching Lean `segConjConv4_silu_exact`.

    Computes `conj3(tanh, m2, m3, a, b, c) = a + m2 * (a * tanh(b)) + m3 * (a * tanh(b) * tanh(c))`
    where `a, b, c` are document-segmented causal convolutions with lag-ordered kernels
    `w_a, w_b, w_c` (`[C, K]`, lag `0` at index `0`).

    Setting `w_a = w_b = w_T / 2`, `w_c = 0`, `m2 = 1`, `m3 = 0` reproduces
    `SiLU(truncCausalConv(K, w_T, x))` identically (Lean `siluAct_eq_conj3_exact`).
    """

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        if channels <= 0 or kernel_size <= 0:
            raise ValueError("channels and kernel_size must be > 0")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.w_a = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.w_b = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.w_c = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.b_a = nn.Parameter(torch.zeros(self.channels))
        self.b_b = nn.Parameter(torch.zeros(self.channels))
        self.b_c = nn.Parameter(torch.zeros(self.channels))
        self.m2 = nn.Parameter(torch.ones(self.channels))
        self.m3 = nn.Parameter(torch.zeros(self.channels))
        with torch.no_grad():
            # Default near-identity SiLU-compatible init at lag 0 (m3=0 preserves exact SiLU
            # while non-zero w_c[:, 0] keeps dy/dm3 live if the third branch is trained!)
            self.w_a[:, 0] = 0.5
            self.w_b[:, 0] = 0.5
            self.w_c[:, 0] = 0.5

    @torch.no_grad()
    def load_from_silu_conv1d(
        self,
        weight_conv1d: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        activate_third_branch: bool = False,
    ) -> None:
        """Transactionally transplant a PyTorch causal `Conv1d` + `SiLU` (Lean `segConjConv4_silu_exact`).

        By default (`activate_third_branch=False`), zeroes `(w_c, b_c, m3)` for exact Lean SiLU
        initialization; pass `activate_third_branch=True` to copy `(half_w, half_b)` into `(w_c, b_c)`
        while keeping `m3 = 0` so `dy/dm3` is immediately nonzero for healing/fine-tuning.
        """
        if weight_conv1d.ndim != 3 or tuple(weight_conv1d.shape) != (self.channels, 1, self.kernel_size):
            raise ValueError(
                f"Expected weight_conv1d [{self.channels}, 1, {self.kernel_size}], got {tuple(weight_conv1d.shape)}"
            )
        if not bool(torch.isfinite(weight_conv1d).all().item()):
            raise ValueError("weight_conv1d contains nonfinite values")
        w_lag_f64 = 0.5 * weight_conv1d.squeeze(1).flip(-1).double()
        half_w = w_lag_f64.to(device=self.w_a.device, dtype=self.w_a.dtype)
        if not bool(torch.isfinite(half_w).all().item()):
            raise ValueError(f"Transplanted weight_conv1d becomes nonfinite after cast to {self.w_a.dtype}")
        half_b: torch.Tensor | None = None
        if bias is not None:
            if tuple(bias.shape) != (self.channels,):
                raise ValueError(f"Expected bias [{self.channels}], got {tuple(bias.shape)}")
            if not bool(torch.isfinite(bias).all().item()):
                raise ValueError("bias contains nonfinite values")
            half_b = (0.5 * bias.double()).to(device=self.b_a.device, dtype=self.b_a.dtype)
            if not bool(torch.isfinite(half_b).all().item()):
                raise ValueError(f"Transplanted bias becomes nonfinite after cast to {self.b_a.dtype}")
        self.w_a.copy_(half_w)
        self.w_b.copy_(half_w)
        if activate_third_branch:
            self.w_c.copy_(half_w)
        else:
            self.w_c.zero_()
        self.m2.fill_(1.0)
        self.m3.zero_()
        if half_b is not None:
            self.b_a.copy_(half_b)
            self.b_b.copy_(half_b)
            if activate_third_branch:
                self.b_c.copy_(half_b)
            else:
                self.b_c.zero_()
        else:
            self.b_a.zero_()
            self.b_b.zero_()
            self.b_c.zero_()

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or int(x.size(-1)) != self.channels:
            raise ValueError(f"Expected [B, T, {self.channels}], got {tuple(x.shape)}")
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        bsz, seqlen, channels = x.shape
        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            wa = self.w_a.to(device=x.device, dtype=work_dtype)
            wb = self.w_b.to(device=x.device, dtype=work_dtype)
            wc = self.w_c.to(device=x.device, dtype=work_dtype)
            conv_a = self.b_a.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            conv_b = self.b_b.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            conv_c = self.b_c.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            for d in range(min(self.kernel_size, seqlen)):
                if d == 0:
                    conv_a = conv_a + xw * wa[:, 0].view(1, 1, channels)
                    conv_b = conv_b + xw * wb[:, 0].view(1, 1, channels)
                    conv_c = conv_c + xw * wc[:, 0].view(1, 1, channels)
                else:
                    xp = xw[:, :-d, :]
                    if seg_ids is not None:
                        same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=work_dtype)
                        xp = xp * same
                    xp_pad = F.pad(xp, (0, 0, d, 0))
                    conv_a = conv_a + xp_pad * wa[:, d].view(1, 1, channels)
                    conv_b = conv_b + xp_pad * wb[:, d].view(1, 1, channels)
                    conv_c = conv_c + xp_pad * wc[:, d].view(1, 1, channels)
            m2 = self.m2.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
            m3 = self.m3.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
            # Cancellation-free algebraic identity: a + m2*a*tanh(b) == a*(1 - m2) + 2*a*m2*sigmoid(2*b)
            # Prevents FP16/BF16 cancellation of SiLU(z) and its gradient for large negative z!
            y_w = conv_a * (1.0 - m2) + 2.0 * conv_a * m2 * torch.sigmoid(2.0 * conv_b)
            y_w = y_w + m3 * (conv_a * torch.tanh(conv_b) * torch.tanh(conv_c))
        return y_w.to(dtype=orig_dtype)


def delta_post_read_from_pre_read(
    a: torch.Tensor,
    beta: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    s_pre: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact zero-extra-state pre-read -> post-read Delta lift (Lean `delta_postRead_from_preRead`).

    Given pre-update state `s_pre` (`[..., r_v, r_k]`, allowing asymmetric `r_k != r_v`),
    keys/queries `k, q` (`[..., r_k]`), value `v` (`[..., r_v]`), and scalars `a, beta` (`[...]`):
      - `r_pre = s_pre @ q`
      - `b = s_pre @ k`
      - `r_post = a * r_pre + beta * (v - a * b) * <k, q>`  (equals `s_post @ q` identically!)
      - `s_post = a * (s_pre - beta * (b outer k)) + beta * (v outer k)`

    Intermediate contractions are promoted to `>= FP32` (`FP64` if any operand is `FP64`) with
    autocast disabled, then all four outputs `(r_post, s_post, r_pre, b)` are cast back to
    `s_pre.dtype`; for reduced-precision `s_pre.dtype` (e.g. `FP16`), intermediate auxiliary
    reads (`r_pre`, `b`) whose magnitudes exceed `finfo(s_pre.dtype).max` can overflow on final
    cast even while `r_post` and `s_post` remain finite and accurate.
    """
    orig_dtype = s_pre.dtype
    work_dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (a, beta, k, q, v, s_pre))
        else torch.float32
    )
    # Promote operands to >= FP32 (FP64 if any input is FP64) before contractions (B6)!
    with torch.amp.autocast(device_type=s_pre.device.type, enabled=False):
        aw = a.to(dtype=work_dtype)
        bw = beta.to(dtype=work_dtype)
        kw = k.to(dtype=work_dtype)
        qw = q.to(dtype=work_dtype)
        vw = v.to(dtype=work_dtype)
        sw = s_pre.to(dtype=work_dtype)
        r_pre = torch.einsum("...vk,...k->...v", sw, qw)
        b = torch.einsum("...vk,...k->...v", sw, kw)
        kq = (kw * qw).sum(dim=-1, keepdim=True)
        a_v = aw.unsqueeze(-1)
        beta_v = bw.unsqueeze(-1)
        r_post = a_v * r_pre + beta_v * (vw - a_v * b) * kq
        a_m = a_v.unsqueeze(-1)
        beta_m = beta_v.unsqueeze(-1)
        s_post = a_m * (sw - beta_m * b.unsqueeze(-1) * kw.unsqueeze(-2)) + beta_m * vw.unsqueeze(-1) * kw.unsqueeze(-2)
    return (
        r_post.to(dtype=orig_dtype),
        s_post.to(dtype=orig_dtype),
        r_pre.to(dtype=orig_dtype),
        b.to(dtype=orig_dtype),
    )


def _safe_l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Overflow-safe L2 normalization `x / sqrt(||x||_2^2 + eps)` with fixed `eps` and clean 0-input grad."""
    if x.numel() == 0:
        return x
    row_max = x.detach().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
    inv_scale = 1.0 / scale
    x_s = x * inv_scale
    eps_s = float(eps) * inv_scale * inv_scale
    return x_s * torch.rsqrt((x_s * x_s).sum(dim=-1, keepdim=True) + eps_s)


def run_gated_delta_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    l2_norm_qk: bool = True,
    scale_q_by_inv_sqrt_rk: bool = True,
    l2_norm_eps: float = 1.0e-6,
    use_post_read_lift: bool = True,
    return_states: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run causal document-segmented Gated DeltaNet recurrence supporting asymmetric `(r_k, r_v)`.

    Matches HF `torch_recurrent_gated_delta_rule` precision semantics: promotes `q, k, v, a, beta`
    and recurrent state `S` to `>= FP32` (`FP64` when `q.dtype == torch.float64`), uses fixed
    `l2_norm_eps = 1e-6` across all dtypes, and decouples `1 / sqrt(r_k)` query scaling from
    `l2_norm_qk`.

    Args:
        q: `[B, T, H_k, r_k]`
        k: `[B, T, H_k, r_k]`
        v: `[B, T, H_v, r_v]` (`H_v % H_k == 0`, GQA repeat on `q, k`)
        a: `[B, T, H_v]` decay in `(0, 1]`
        beta: `[B, T, H_v]` step size in `(0, 1)` (or `(0, 2)`)
    Returns:
        `(out [B, T, H_v, r_v] in q.dtype, s_final [B, H_v, r_v, r_k] in work_dtype, s_seq_or_none)`
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or a.ndim != 3 or beta.ndim != 3:
        raise ValueError("Expected q,k,v 4D [B,T,H,D] and a,beta 3D [B,T,H_v]")
    bsz, seqlen, h_k, r_k = q.shape
    if tuple(k.shape) != (bsz, seqlen, h_k, r_k):
        raise ValueError(f"k shape {tuple(k.shape)} != q shape {tuple(q.shape)}")
    v_bsz, v_seq, h_v, r_v = v.shape
    if (v_bsz, v_seq) != (bsz, seqlen):
        raise ValueError(f"v batch/seq {(v_bsz, v_seq)} != {(bsz, seqlen)}")
    if tuple(a.shape) != (bsz, seqlen, h_v) or tuple(beta.shape) != (bsz, seqlen, h_v):
        raise ValueError(f"a/beta shapes {tuple(a.shape)}, {tuple(beta.shape)} != {(bsz, seqlen, h_v)}")
    if h_v % h_k != 0:
        raise ValueError(f"h_v ({h_v}) must be divisible by h_k ({h_k})")
    if (not math.isfinite(l2_norm_eps)) or l2_norm_eps <= 0.0:
        raise ValueError(f"l2_norm_eps must be positive and finite, got {l2_norm_eps}")

    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    rep = h_v // h_k
    seg_ids = _compute_doc_segment_ids(doc_ids.to(device=q.device), (bsz, seqlen)) if doc_ids is not None else None
    # Disable autocast around promoted >= FP32 normalization, state updates, and einsum contractions (B6)!
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_work = q.to(dtype=work_dtype)
        k_work = k.to(dtype=work_dtype)
        v_work = v.to(dtype=work_dtype)
        a_work = a.to(dtype=work_dtype)
        beta_work = beta.to(dtype=work_dtype)

        if l2_norm_qk:
            q_work = _safe_l2_norm(q_work, float(l2_norm_eps))
            k_work = _safe_l2_norm(k_work, float(l2_norm_eps))
        if scale_q_by_inv_sqrt_rk:
            q_work = q_work * (1.0 / math.sqrt(float(r_k)))
        if rep > 1:
            q_work = q_work.repeat_interleave(rep, dim=2)
            k_work = k_work.repeat_interleave(rep, dim=2)

        s = torch.zeros((bsz, h_v, r_v, r_k), device=q.device, dtype=work_dtype)
        outs: list[torch.Tensor] = []
        states_list: list[torch.Tensor] = []

        for t in range(seqlen):
            if seg_ids is not None and t > 0:
                keep = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1, 1).to(dtype=work_dtype)
                s = s * keep
            qt = q_work[:, t]
            kt = k_work[:, t]
            vt = v_work[:, t]
            at = a_work[:, t]
            bt = beta_work[:, t]
            if use_post_read_lift:
                r_post, s_next, _r_pre, _b = delta_post_read_from_pre_read(at, bt, kt, qt, vt, s)
            else:
                b_vec = torch.einsum("bvk,bk->bv", s.reshape(-1, r_v, r_k), kt.reshape(-1, r_k)).reshape(bsz, h_v, r_v)
                s_next = (
                    at[..., None, None] * (s - bt[..., None, None] * b_vec.unsqueeze(-1) * kt.unsqueeze(-2))
                    + bt[..., None, None] * vt.unsqueeze(-1) * kt.unsqueeze(-2)
                )
                r_post = torch.einsum("bhvk,bhk->bhv", s_next, qt)
            s = s_next
            outs.append(r_post)
            if return_states:
                states_list.append(s)

        out_w = (
            torch.stack(outs, dim=1)
            if seqlen > 0
            else torch.empty((bsz, 0, h_v, r_v), device=q.device, dtype=work_dtype)
        )
        s_seq = torch.stack(states_list, dim=1) if (return_states and seqlen > 0) else None
    return out_w.to(dtype=orig_dtype), s, s_seq


class OscillatoryRoPEScanV70(nn.Module):
    """BIBO-stable oscillatory complex-pole scan matching Lean `oscRoPEScan` & `oscillatory_rope_scan_bibo`.

    Recurrence per oscillatory pair `p` (`0 <= rho_p <= max_rho < 1`):
      `r_0 = v_0 * b_p`
      `r_{t+1} = rho_p * R(theta_p) r_t + v_{t+1} * b_p`
    where `R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]` is a 2D rotation.

    Exact zero poles (`rho_p = 0`) are represented identically via `rho = max_rho * |tanh(rho_raw)|`.
    Poles, rotations, and recurrent states always execute in `>= FP32` (`FP64` if `v.dtype == float64`)
    so reduced-precision dtypes (`FP16`/`BF16`) never round `rho` to `1.0` or lose BIBO contraction.
    """

    def __init__(self, n_pairs: int, *, init_rho: float = 0.9, max_rho: float = 0.999) -> None:
        super().__init__()
        if n_pairs <= 0:
            raise ValueError("n_pairs must be > 0")
        if (
            (not math.isfinite(init_rho))
            or (not math.isfinite(max_rho))
            or not (0.0 <= init_rho < max_rho < 1.0)
        ):
            raise ValueError(f"Expected finite 0 <= init_rho ({init_rho}) < max_rho ({max_rho}) < 1")
        if float(torch.tensor(max_rho, dtype=torch.float32).item()) >= 1.0:
            raise ValueError(f"max_rho={max_rho} rounds to >= 1.0 in FP32 and cannot guarantee strict contraction")
        self.n_pairs = int(n_pairs)
        self.max_rho = float(max_rho)
        raw_val = 0.0 if init_rho == 0.0 else math.atanh(init_rho / max_rho)
        self.rho_raw = nn.Parameter(torch.full((self.n_pairs,), raw_val))
        # Log-spaced angular frequencies analogous to RoPE bands
        freqs = 10000.0 ** (-torch.arange(self.n_pairs, dtype=torch.float32) / float(max(1, self.n_pairs)))
        self.theta = nn.Parameter(freqs)
        b_init = torch.zeros(self.n_pairs, 2)
        b_init[:, 0] = 1.0 - init_rho
        self.b = nn.Parameter(b_init)

    def _work_dtype(self, ref_dtype: torch.dtype | None = None) -> torch.dtype:
        dt = self.rho_raw.dtype if ref_dtype is None else ref_dtype
        return torch.float64 if dt == torch.float64 else torch.float32

    def rho(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Strictly contractive pole radii in `[0, max_rho]` computed in `>= FP32` (`FP64` if `FP64`)."""
        work_dt = self._work_dtype(dtype)
        max_r = float(torch.tensor(self.max_rho, dtype=work_dt).item())
        return max_r * torch.tanh(self.rho_raw.to(dtype=work_dt)).abs()

    @torch.no_grad()
    def set_poles(self, rho: torch.Tensor, theta: torch.Tensor, b: torch.Tensor) -> None:
        """Transactionally set `(rho, theta, b)` with exact `rho = 0` support and strict finiteness checks."""
        if tuple(rho.shape) != (self.n_pairs,) or tuple(theta.shape) != (self.n_pairs,) or tuple(b.shape) != (self.n_pairs, 2):
            raise ValueError("OscillatoryRoPEScanV70.set_poles shape mismatch")
        if not (
            bool(torch.isfinite(rho).all().item())
            and bool(torch.isfinite(theta).all().item())
            and bool(torch.isfinite(b).all().item())
        ):
            raise ValueError("OscillatoryRoPEScanV70.set_poles received nonfinite values")
        if bool((rho < 0.0).any().item()) or bool((rho >= self.max_rho).any().item()):
            raise ValueError(f"rho must lie in [0, {self.max_rho})")
        ratio = rho.double() / self.max_rho
        raw = torch.where(ratio == 0.0, torch.zeros_like(ratio), torch.atanh(ratio))
        raw_c = raw.detach().to(device=self.rho_raw.device, dtype=self.rho_raw.dtype, copy=True)
        th_c = theta.detach().to(device=self.theta.device, dtype=self.theta.dtype, copy=True)
        b_c = b.detach().to(device=self.b.device, dtype=self.b.dtype, copy=True)
        if not (
            bool(torch.isfinite(raw_c).all().item())
            and bool(torch.isfinite(th_c).all().item())
            and bool(torch.isfinite(b_c).all().item())
        ):
            raise ValueError("OscillatoryRoPEScanV70.set_poles overflows target parameter dtype")
        self.rho_raw.copy_(raw_c)
        self.theta.copy_(th_c)
        self.b.copy_(b_c)

    @torch.no_grad()
    def bibo_gain_bound(self, v_max: float = 1.0, *, exec_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Exact analytical Lean `oscillatory_rope_scan_bibo` bound `(||b||_2 / (1 - rho)) * v_max`
        evaluated on the exact execution poles (`>= FP32`, `FP64` if `FP64`) using underflow-free `hypot`."""
        if (not math.isfinite(v_max)) or v_max < 0.0:
            raise ValueError(f"v_max must be finite and >= 0, got {v_max}")
        work_dt = self._work_dtype(exec_dtype)
        r = self.rho(dtype=work_dt).detach().double()
        bw = self.b.detach().to(dtype=work_dt).double()
        bn = torch.hypot(bw[..., 0], bw[..., 1])
        return (bn / (1.0 - r)) * float(v_max)

    @torch.no_grad()
    def numerical_bibo_bound(
        self,
        v_max: float = 1.0,
        *,
        exec_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Rounding-aware FP upper bound on `||forward(v)||_2` for `|v| <= v_max`, validating
        `work_dtype` range independently of destination cast and failing closed to `+inf` on overflow."""
        if (not math.isfinite(v_max)) or v_max < 0.0:
            raise ValueError(f"v_max must be finite and >= 0, got {v_max}")
        out_dt = self.rho_raw.dtype if exec_dtype is None else exec_dtype
        work_dt = self._work_dtype(out_dt)
        u_w = 0.5 * float(torch.finfo(work_dt).eps)
        tiny_w = float(torch.finfo(work_dt).tiny)
        max_work = float(torch.finfo(work_dt).max)
        u_out = 0.5 * float(torch.finfo(out_dt).eps)
        tiny_out = float(torch.finfo(out_dt).tiny)
        max_out = float(torch.finfo(out_dt).max)
        sub_floor = 1.0e-250 if work_dt == torch.float64 else 1.0e-24

        src_safe = (
            (~_ieee_subnormal_or_nonfinite_mask(self.b).any(dim=-1))
            & (~_ieee_subnormal_or_nonfinite_mask(self.theta))
            & (~_ieee_subnormal_or_nonfinite_mask(self.rho_raw))
        )
        r = self.rho(dtype=work_dt).detach().double()
        th_w = self.theta.detach().to(dtype=work_dt)
        rot_safe = src_safe & torch.isfinite(th_w) & torch.isfinite(torch.cos(th_w)) & torch.isfinite(torch.sin(th_w))
        bw = self.b.detach().to(dtype=work_dt).double()
        bn = torch.hypot(bw[..., 0], bw[..., 1])
        b_abs_max = bw.abs().amax(dim=-1)
        r_eff = r * (1.0 + 16.0 * u_w)
        denom = 1.0 - r_eff
        v_f = float(v_max)
        num = (bn * v_f) * (1.0 + 16.0 * u_w) + 8.0 * tiny_w
        work_ub = torch.where(denom > 0.0, num / denom.clamp(min=1.0e-300), torch.full_like(num, float("inf")))
        # Independent work_dtype overflow/subnormal/rotation fail-closed check (B10)!
        work_safe = (
            rot_safe
            & torch.isfinite(bw).all(dim=-1)
            & torch.isfinite(r)
            & (denom > 0.0)
            & (v_f <= max_work)
            & ((v_f == 0.0) or (v_f >= sub_floor))
            & (b_abs_max <= max_work)
            & ((b_abs_max * v_f) <= max_work)
            & (work_ub * (1.0 + 2.0 * math.sqrt(2.0) * u_w) <= max_work)
            & ((bn == 0.0) | (bn >= sub_floor))
            & ((work_ub == 0.0) | (work_ub >= sub_floor))
        )
        work_ub = torch.where(work_safe, work_ub, torch.full_like(work_ub, float("inf")))
        # Final cast work_dtype -> out_dt (also checked against max_out!)
        if out_dt != work_dt:
            out_ub = work_ub * (1.0 + math.sqrt(2.0) * u_out) + math.sqrt(2.0) * tiny_out
            out_ok = torch.isfinite(work_ub) & (work_ub <= max_out) & (out_ub <= max_out)
            return torch.where(out_ok, out_ub, torch.full_like(out_ub, float("inf")))
        return work_ub

    def forward(self, v: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Scan scalar driving sequences `v [B, T, n_pairs]` -> oscillatory pairs `[B, T, n_pairs, 2]`."""
        if v.ndim != 3 or int(v.size(-1)) != self.n_pairs:
            raise ValueError(f"Expected v [B, T, {self.n_pairs}], got {tuple(v.shape)}")
        bsz, seqlen, _ = v.shape
        orig_dtype = v.dtype
        if seqlen == 0:
            return torch.empty((bsz, 0, self.n_pairs, 2), device=v.device, dtype=orig_dtype)
        work_dtype = self._work_dtype(orig_dtype)
        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=v.device), (bsz, seqlen)) if doc_ids is not None else None
        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            vw = v.to(dtype=work_dtype)
            rho = self.rho(dtype=work_dtype).to(device=v.device).view(1, self.n_pairs, 1)
            th = self.theta.to(device=v.device, dtype=work_dtype).view(1, self.n_pairs)
            cos_t = torch.cos(th)
            sin_t = torch.sin(th)
            b_vec = self.b.to(device=v.device, dtype=work_dtype).view(1, self.n_pairs, 2)

            state = torch.zeros((bsz, self.n_pairs, 2), device=v.device, dtype=work_dtype)
            outs: list[torch.Tensor] = []
            for t in range(seqlen):
                if seg_ids is not None and t > 0:
                    keep = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1).to(dtype=work_dtype)
                    state = state * keep
                if t == 0:
                    state = vw[:, 0].unsqueeze(-1) * b_vec
                else:
                    rx = state[..., 0] * cos_t - state[..., 1] * sin_t
                    ry = state[..., 0] * sin_t + state[..., 1] * cos_t
                    rot = torch.stack((rx, ry), dim=-1)
                    state = rho * rot + vw[:, t].unsqueeze(-1) * b_vec
                outs.append(state)
            res_w = torch.stack(outs, dim=1)
        return res_w.to(dtype=orig_dtype)


# ============================================================================
# SECTION 3: Partial RoPE & Positive-Null Anchor + §VI.4 Secant Paged Attention
# ============================================================================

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


def _exact_attn_fp_bound(
    qh_w: torch.Tensor,
    kh_w: torch.Tensor,
    vh_w: torch.Tensor,
    valid: torch.Tensor,
    out_h_w: torch.Tensor,
    out_cast_h: torch.Tensor,
    work_dtype: torch.dtype,
    *,
    q_src: torch.Tensor | None = None,
    k_src: torch.Tensor | None = None,
    v_src: torch.Tensor | None = None,
) -> tuple[float, bool]:
    """Honest conservative FP rounding enclosure for `"exact"` / `"anchor_exact"` attention (B7).

    Bounds score-formation rounding (`2 M_v tanh(delta_s / 2)`), `work_dtype` softmax/value
    accumulation rounding, and `work_dtype -> orig_dtype` output cast rounding, failing closed
    to `+inf` on nonfinite, flushable IEEE subnormal source inputs, or subnormal-adjacent intermediates.
    """
    with torch.no_grad(), torch.amp.autocast(device_type=qh_w.device.type, enabled=False):
        # Flush-independent bit check on BOTH raw pre-cast inputs and work_dtype operands BEFORE float ops (B7)!
        for src_t in (q_src, k_src, v_src, qh_w, kh_w, vh_w):
            if src_t is not None and _has_ieee_subnormal_or_nonfinite(src_t):
                return float("inf"), False
        if not (
            bool(torch.isfinite(qh_w.detach()).all().item())
            and bool(torch.isfinite(kh_w.detach()).all().item())
            and bool(torch.isfinite(vh_w.detach()).all().item())
            and bool(torch.isfinite(out_h_w.detach()).all().item())
            and bool(torch.isfinite(out_cast_h.detach()).all().item())
        ):
            return float("inf"), False
        _bsz, _heads, seqlen, d_h = qh_w.shape
        if seqlen == 0:
            return 0.0, True
        scale = 1.0 / math.sqrt(float(d_h))
        sub_lo = 1.0e-250 if work_dtype == torch.float64 else 1.0e-24
        sub_hi = 1.0e250 if work_dtype == torch.float64 else 1.0e24

        qh_d = qh_w.detach().double()
        kh_d = kh_w.detach().double()
        vh_d = vh_w.detach().double()
        v_norms = _scaled_l2_norm(vh_d, dim=-1)  # [B, H, T]
        max_v_norm = torch.where(valid, v_norms.unsqueeze(-2), torch.zeros_like(v_norms.unsqueeze(-2))).amax(dim=-1)
        # Match execution kernel order `matmul(|q|, |k|^T) * scale` so scaled query cannot flush prematurely (B7)!
        raw_abs_dots = torch.matmul(qh_d.abs(), kh_d.abs().transpose(-1, -2))
        abs_dots = raw_abs_dots * scale
        raw_valid = torch.where(valid, raw_abs_dots, torch.zeros_like(raw_abs_dots))
        abs_valid = torch.where(valid, abs_dots, torch.zeros_like(abs_dots))
        nonzero_overlap = (
            torch.matmul(
                (qh_d != 0.0).to(dtype=torch.float64),
                (kh_d != 0.0).to(dtype=torch.float64).transpose(-1, -2),
            )
            > 0.0
        )
        flushed_dot = bool((valid & nonzero_overlap & ((raw_abs_dots == 0.0) | (abs_dots == 0.0))).any().item())
        max_abs_dot = abs_valid.amax(dim=-1)

        if (
            flushed_dot
            or (not bool(torch.isfinite(max_v_norm).all().item()))
            or (not bool(torch.isfinite(raw_valid).all().item()))
            or (not bool(torch.isfinite(abs_valid).all().item()))
            or (not bool((((v_norms == 0.0) | ((v_norms >= sub_lo) & (v_norms <= sub_hi)))).all().item()))
            or (not bool((((raw_valid == 0.0) | ((raw_valid >= sub_lo) & (raw_valid <= sub_hi)))).all().item()))
            or (not bool((((abs_valid == 0.0) | ((abs_valid >= sub_lo) & (abs_valid <= sub_hi)))).all().item()))
        ):
            return float("inf"), False

        g_score = _gamma_for_dtype(d_h + 8, work_dtype)
        g_acc = _gamma_for_dtype(seqlen + d_h + 16, work_dtype)
        tiny_w = float(torch.finfo(work_dtype).tiny)
        if not (math.isfinite(g_score) and math.isfinite(g_acc)):
            return float("inf"), False

        delta_s = g_score * max_abs_dot
        eps_score = 2.0 * max_v_norm * torch.tanh(delta_s.clamp(max=100.0) * 0.5)
        eps_acc = 2.0 * g_acc * max_v_norm + float(seqlen + 4) * tiny_w * math.sqrt(float(d_h))
        eps_cast = _scaled_l2_norm(out_cast_h.detach().double() - out_h_w.detach().double(), dim=-1) * (
            1.0 + 2.0 * _gamma_f64(d_h + 6)
        )
        eps_tot = (eps_score + eps_acc + eps_cast) * (1.0 + 4.0 * 1.1102230246251565e-16)
        if not bool(torch.isfinite(eps_tot).all().item()):
            return float("inf"), False
        mx = float(eps_tot.max().item())
        return (mx, True) if math.isfinite(mx) else (float("inf"), False)


class PositiveNullAnchorPagedAttentionV70(nn.Module):
    """Intermediate Macro-Block Semantic Paged Retrieval Interface (`Qwen3_5Attention`-compatible).

    Supports three mathematically linked retrieval modes over the EXACT SAME weights:
      1. `"exact"`: Causal partial-RoPE GQA softmax attention with output sigmoid gate
         (evaluated in `>= FP32`, `FP64` if input is `FP64`, with autocast disabled).
      2. `"anchor_exact"`: Exact positive-null anchor embedding (Lean
         `ordinarySoftmax_anchor_and_cov_invariant`) with anchor `i0 = t` (always visible),
         explicit anchor log-mass `log_u = s_{t,t} - m_t`, and cancellation-free unshifted
         accumulation in `>= FP32` (`FP64` if `FP64`, autocast disabled). Both `"exact"` and
         `"anchor_exact"` distinguish `eps_r_analytical_max = 0.0` from conservative FP rounding
         enclosure `eps_r_fp_max`.
      3. `"paged_secant"`: Exact local window (`window_size`, containing anchor `i0 = t`) plus
         exact Lean §VI.4 symmetric-ball rank-`r` Secant Page Cache (`pageSecantZ`,
         `pageSecantLowRankApprox`, `paged_secantLowRank_retrieval_cert`,
         `paged_ball_mixed_secant_remote_cert`), returning per-query/head pre-gate retrieval
         error certificates `eps_r` separating analytical secant error from a conservative
         floating-point rounding enclosure (failing closed to `+inf` outside safe normal range).

    Autograd semantics in `"paged_secant"` mode:
      - Keeps centroid scores `m_c`, underflow/overflow-free scaled ball radii `Delta_c`, and
        secant weights `(U_c, b_c)` differentiable as tensors (detaching only the common shift `M`,
        certificate bounds, and discrete page-opening decisions).
      - Bypasses SVD and `svdvals` completely when `secant_rank == 0` (using validated scaled
        Frobenius/Schur norm bounds) or `secant_rank >= min(d_h, m_c - 1)`.
      - For genuinely truncated ranks (`0 < secant_rank < min(d_h, m_c - 1)`) during training
        (`k.requires_grad` or `v.requires_grad`), uses a detached orthonormal SVD projector
        `U_r (U_r^T C_c)` (identical forward value, finite smooth surrogate backward even on
        repeated or zero singular values). Adaptive opening (`page_open_tol is not None`) is
        piecewise differentiable across page-opening thresholds.
    """

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 1.0e7,
        rms_norm_eps: float = 1.0e-6,
        qk_norm_gain_free: bool = False,
        qk_norm_unit_offset: bool = True,
        use_clos3_o_proj: bool = False,
        strict_clos3: bool = False,
        clos_b: int | None = None,
        clos_a_mid: int | None = None,
        default_mode: str = "anchor_exact",
        window_size: int = 16,
        page_size: int = 8,
        secant_rank: int = 4,
        page_open_tol: float | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("hidden_size, num_q_heads, num_kv_heads, and head_dim must be > 0")
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if window_size <= 0 or page_size <= 0 or secant_rank < 0:
            raise ValueError("window_size and page_size must be > 0; secant_rank must be >= 0")
        if default_mode not in ("exact", "anchor_exact", "paged_secant"):
            raise ValueError(f"Unsupported default_mode={default_mode!r}")
        if (not math.isfinite(partial_rotary_factor)) or not (0.0 <= partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be finite in [0, 1], got {partial_rotary_factor}")
        if (not math.isfinite(rope_theta)) or rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive and finite, got {rope_theta}")
        if page_open_tol is not None and ((not math.isfinite(page_open_tol)) or page_open_tol < 0.0):
            raise ValueError(f"page_open_tol must be None or finite >= 0, got {page_open_tol}")
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(self.head_dim * partial_rotary_factor)
        if self.rotary_dim < 0 or self.rotary_dim > self.head_dim or (self.rotary_dim % 2 != 0):
            raise ValueError(f"Invalid rotary_dim={self.rotary_dim} for head_dim={self.head_dim}")
        self.rope_theta = float(rope_theta)
        self.default_mode = str(default_mode)
        self.window_size = int(window_size)
        self.page_size = int(page_size)
        self.secant_rank = int(secant_rank)
        self.page_open_tol = page_open_tol

        # Double-width q_proj splits (q, sigmoid_gate) matching official HF Qwen3_5Attention
        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.q_norm = RMSNormV70(
            self.head_dim, eps=rms_norm_eps, gain_free=qk_norm_gain_free, unit_offset=qk_norm_unit_offset
        )
        self.k_norm = RMSNormV70(
            self.head_dim, eps=rms_norm_eps, gain_free=qk_norm_gain_free, unit_offset=qk_norm_unit_offset
        )
        self.o_proj = _make_linear_or_clos3(
            self.num_q_heads * self.head_dim,
            self.hidden_size,
            use_clos3=use_clos3_o_proj,
            clos_b=clos_b,
            clos_a_mid=clos_a_mid,
            strict_clos3=strict_clos3,
        )

    def _compute_anchor_exact(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact positive-null anchor softmax matching Lean `ordinarySoftmax_anchor_and_cov_invariant`.

        Retains the anchor decomposition (`log_u = s_{t,t} - m_t`, `u_mass = exp(log_u)`,
        `z_total = u_mass + sum_{j != t} w_j`) while accumulating the normalized unshifted
        weighted sum `(u_mass * v_t + sum_{j != t} w_j * v_j) / z_total` in `>= FP32` (`FP64`
        if input is `FP64`) so extreme values never suffer anchor cancellation or FP16 overflow.
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        if seqlen == 0:
            return torch.empty_like(v), {
                "mode": "anchor_exact",
                "eps_r_max": 0.0,
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": 0.0,
                "log_u_min": 0.0,
                "all_certified": True,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        scale = 1.0 / math.sqrt(float(d_h))
        # Disable autocast so promoted >= FP32 score/anchor/value accumulation is never downcast (B7)!
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            qh = q.permute(0, 2, 1, 3).to(dtype=work_dtype)
            kh = k.permute(0, 2, 1, 3).to(dtype=work_dtype)
            vh = v.permute(0, 2, 1, 3).to(dtype=work_dtype)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale

            causal = torch.tril(torch.ones((seqlen, seqlen), device=q.device, dtype=torch.bool))
            valid = causal.unsqueeze(0).unsqueeze(0).expand(bsz, heads, seqlen, seqlen)
            if seg_ids is not None:
                same_seg = (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)
                valid = valid & same_seg

            neg_inf = torch.tensor(float("-inf"), device=q.device, dtype=work_dtype)
            s_valid = torch.where(valid, scores, neg_inf)
            m_row = s_valid.max(dim=-1, keepdim=True).values  # [B, H, T, 1]

            # Separate anchor i0 = t (`log_u = s_{t,t} - m_t`, `u_mass = exp(log_u)`) and R' = R \ {t}
            diag_idx = torch.arange(seqlen, device=q.device)
            s_anchor = scores[:, :, diag_idx, diag_idx].unsqueeze(-1)  # [B, H, T, 1]
            log_u = s_anchor - m_row  # finite <= 0 whenever scores are finite (exact log null mass!)
            u_mass = torch.exp(log_u)

            off_diag = valid.clone()
            off_diag[:, :, diag_idx, diag_idx] = False
            w_rest = torch.where(off_diag, torch.exp(s_valid - m_row), torch.zeros_like(scores))  # [B, H, T, T]
            z_total = u_mass + w_rest.sum(dim=-1, keepdim=True)  # exact ordinarySoftmaxZ * exp(-m_row)

            # Cancellation-free unshifted weighted sum algebraically identical to v_t + sum w_j(v_j - v_t) / z_total
            out_h = (u_mass * vh + torch.matmul(w_rest, vh)) / z_total
            out_cast_h = out_h.to(dtype=orig_dtype)
            out = out_cast_h.permute(0, 2, 1, 3)
            log_u_min = float(log_u.detach().min().item())
            eps_fp_max, fp_ok = _exact_attn_fp_bound(
                qh, kh, vh, valid, out_h, out_cast_h, work_dtype, q_src=q, k_src=k, v_src=v
            )
        return out, {
            "mode": "anchor_exact",
            "eps_r_max": eps_fp_max,
            "eps_r_analytical_max": 0.0,
            "eps_r_fp_max": eps_fp_max,
            "log_u_min": log_u_min,
            "all_certified": fp_ok,
            "opened_pages": 0,
            "total_remote_pages": 0,
        }

    def _paged_secant_partition(
        self,
        bsz: int,
        seqlen: int,
        seg_ids: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Vectorized same-document page partition matching Lean §VI.4 (ZERO Python loops, ZERO `.item()`).

        Because every remote page `[p_start, p_end)` satisfies `p_end <= win_lo(t) <= t < seg_end(t)`
        within a contiguous document segment, EVERY remote-capable page has exact length `m_len == page_size`
        and there are at most `n_rem_cap = max(0, (seqlen - window_size) // page_size)` remote-capable pages
        per batch item regardless of `seg_ids`.
        """
        win_sz = self.window_size
        page_sz = self.page_size
        t_idx = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        if seg_ids is None:
            seg_vals = torch.zeros((bsz, seqlen), device=device, dtype=torch.long)
            seg_start = seg_vals
            seg_end = torch.full((bsz, seqlen), seqlen, device=device, dtype=torch.long)
        else:
            seg_vals = seg_ids.to(device=device, dtype=torch.long)
            is_seg_start = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
            is_seg_end = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
            if seqlen > 1:
                diff = seg_vals[:, 1:] != seg_vals[:, :-1]
                is_seg_start[:, 1:] = diff
                is_seg_end[:, :-1] = diff
            seg_start = torch.where(is_seg_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=1).values
            end_cand = torch.where(is_seg_end, t_idx + 1, torch.full_like(t_idx, seqlen))
            seg_end = end_cand.flip(1).cummin(dim=1).values.flip(1)

        doc_pos = t_idx - seg_start
        win_lo = torch.maximum(seg_start, t_idx - (win_sz - 1))
        rem_end = seg_start + ((win_lo - seg_start) // page_sz) * page_sz

        n_rem_cap = max(0, (seqlen - win_sz) // page_sz)
        if n_rem_cap == 0:
            return seg_vals, seg_start, doc_pos, win_lo, rem_end, 0, None, None, None

        is_rem_start = ((doc_pos % page_sz) == 0) & ((t_idx + page_sz + win_sz) <= seg_end)
        slot_idx = is_rem_start.to(torch.long).cumsum(dim=1) - 1
        safe_slot = slot_idx.clamp(0, n_rem_cap - 1)
        page_starts = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.long)
        page_starts.scatter_add_(1, safe_slot, torch.where(is_rem_start, t_idx, torch.zeros_like(t_idx)))
        page_valid_cnt = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.long)
        page_valid_cnt.scatter_add_(1, safe_slot, is_rem_start.to(torch.long))
        page_valid = page_valid_cnt > 0  # [B, N_p]

        offs = torch.arange(page_sz, device=device, dtype=torch.long).view(1, 1, page_sz)
        page_tok_idx = (page_starts.unsqueeze(-1) + offs).clamp(0, seqlen - 1)  # [B, N_p, P]
        page_seg = seg_vals.gather(1, page_starts)  # [B, N_p]
        page_ends = page_starts + page_sz  # [B, N_p]
        rem_mask = (
            page_valid.unsqueeze(1)
            & (page_seg.unsqueeze(1) == seg_vals.unsqueeze(2))
            & (page_ends.unsqueeze(1) <= win_lo.unsqueeze(2))
        )  # [B, T, N_p]
        return seg_vals, seg_start, doc_pos, win_lo, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask

    def _compute_paged_secant_fast_fp32(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Vectorized GPU FP32 fast-path for training/eval (`return_trace=False`, `page_open_tol=None`, `orig_dtype != fp64`).

        Executes 100% vectorized batched GPU tensor ops with ZERO Python `(b, h, t, pg)` loops,
        ZERO `.cpu()`, ZERO `.item()`, `O(B*H*T*(W+P+N_p))` linear memory, detached value-scale
        overflow immunity, and thin-QR `[P x P]` SVD when `P < d_h`.
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        device = q.device
        scale = 1.0 / math.sqrt(float(d_h))
        page_sz = self.page_size
        win_sz = self.window_size
        rank_r = self.secant_rank
        need_kv_grad = bool(k.requires_grad or v.requires_grad)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_bh_raw = q.permute(0, 2, 1, 3).to(dtype=torch.float32)  # [B, H, T, d_h]
            k_bh_raw = k.permute(0, 2, 1, 3).to(dtype=torch.float32)
            v_bh_raw = v.permute(0, 2, 1, 3).to(dtype=torch.float32)

            # Causal/same-doc nonfinite operand sanitization (prevents IEEE 0.0 * inf/NaN pollution
            # from future or cross-document tokens while propagating NaN ONLY to affected queries, B1!)
            q_fin_el = torch.isfinite(q_bh_raw.detach())
            k_fin_el = torch.isfinite(k_bh_raw.detach())
            v_fin_el = torch.isfinite(v_bh_raw.detach())
            q_fin_tok = q_fin_el.all(dim=-1)  # [B, H, T]
            k_fin_tok = k_fin_el.all(dim=-1)
            v_fin_tok = v_fin_el.all(dim=-1)
            q_bh = torch.where(q_fin_el, q_bh_raw, torch.zeros_like(q_bh_raw))
            k_bh = torch.where(k_fin_el, k_bh_raw, torch.zeros_like(k_bh_raw))
            v_clean_raw = torch.where(v_fin_el, v_bh_raw, torch.zeros_like(v_bh_raw))

            # Detached homogeneous value rescaling on finite elements only (prevents FP32 overflow on large |v|)
            v_max_abs = v_clean_raw.detach().abs().amax(dim=(-2, -1), keepdim=True)
            v_scale = torch.where(
                v_max_abs > 1.0,
                v_max_abs,
                torch.ones_like(v_max_abs),
            )
            v_bh = v_clean_raw / v_scale

            qt_sc = q_bh * scale
            q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H, T]
            q_fin_tok = q_fin_tok & torch.isfinite(qt_sc.detach()).all(dim=-1) & torch.isfinite(q_norm_t.detach())

            _, _, _, _, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask = self._paged_secant_partition(
                bsz, seqlen, seg_ids, device
            )

            # 1. Local exact visible window `[rem_end[b, t], t]` in linear O(B*H*T*(W+P)) striped matmuls
            l_vis_max = min(seqlen, win_sz + page_sz - 1)
            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            m_vis_chunks: list[torch.Tensor] = []
            z_vis_loc_chunks: list[torch.Tensor] = []
            num_vis_loc_chunks: list[torch.Tensor] = []
            vis_ok_chunks: list[torch.Tensor] = []
            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q_len, K_len]
                s_sub = torch.matmul(qt_sc[:, :, t0:t1, :], k_bh[:, :, k0:t1, :].transpose(-1, -2))
                kv_fin_sub = k_fin_tok[:, :, k0:t1].unsqueeze(-2) & v_fin_tok[:, :, k0:t1].unsqueeze(-2)
                vis_ok_sub = ((~vis_m) | (kv_fin_sub & torch.isfinite(s_sub.detach()))).all(dim=-1)
                m_sub = torch.where(
                    vis_m, s_sub.detach(), torch.full_like(s_sub, float("-inf"))
                ).amax(dim=-1)
                m_sub_safe = torch.where(torch.isfinite(m_sub), m_sub, torch.zeros_like(m_sub))
                s_shift = torch.where(
                    vis_m & vis_ok_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1),
                    s_sub - m_sub_safe.unsqueeze(-1),
                    torch.zeros_like(s_sub),
                )
                w_loc = torch.where(
                    vis_m & vis_ok_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1),
                    torch.exp(s_shift),
                    torch.zeros_like(s_sub),
                )
                m_vis_chunks.append(m_sub)
                z_vis_loc_chunks.append(w_loc.sum(dim=-1))
                num_vis_loc_chunks.append(torch.matmul(w_loc, v_bh[:, :, k0:t1, :]))
                vis_ok_chunks.append(vis_ok_sub)

            m_vis = m_vis_chunks[0] if len(m_vis_chunks) == 1 else torch.cat(m_vis_chunks, dim=2)
            z_vis_loc = z_vis_loc_chunks[0] if len(z_vis_loc_chunks) == 1 else torch.cat(z_vis_loc_chunks, dim=2)
            num_vis_loc = num_vis_loc_chunks[0] if len(num_vis_loc_chunks) == 1 else torch.cat(num_vis_loc_chunks, dim=2)
            vis_ok = vis_ok_chunks[0] if len(vis_ok_chunks) == 1 else torch.cat(vis_ok_chunks, dim=2)

            if n_rem_cap == 0:
                query_ok = q_fin_tok & vis_ok & torch.isfinite(m_vis)
                z_safe = torch.where(query_ok, z_vis_loc, torch.ones_like(z_vis_loc))
                y_w = torch.where(
                    query_ok.unsqueeze(-1),
                    (num_vis_loc / z_safe.unsqueeze(-1)) * v_scale,
                    torch.full_like(num_vis_loc, float("nan")),
                )
                out_final = y_w.to(dtype=orig_dtype).permute(0, 2, 1, 3)
                return out_final, {"mode": "paged_secant"}

            assert page_valid is not None and page_tok_idx is not None and rem_mask is not None
            rem_mask_h = rem_mask.unsqueeze(1)  # [B, 1, T, N_p]
            idx_gather = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz, 1).expand(
                bsz, heads, n_rem_cap * page_sz, d_h
            )
            kp = k_bh.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)
            vp = v_bh.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)

            tok_idx_bh = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz).expand(
                bsz, heads, n_rem_cap * page_sz
            )
            pg_kv_fin = (
                page_valid.unsqueeze(1)
                & k_fin_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
                & v_fin_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
            )  # [B, H, N_p]

            k_bar = kp.mean(dim=-2)  # [B, H, N_p, d_h]
            v_sum = vp.sum(dim=-2)
            v_bar = vp.mean(dim=-2)
            dk = kp - k_bar.unsqueeze(-2)
            dv = vp - v_bar.unsqueeze(-2)
            r_k_rad_t = _scaled_l2_norm(dk, dim=-1).amax(dim=-1)  # [B, H, N_p]

            s_bar_t = torch.matmul(qt_sc, k_bar.transpose(-1, -2))  # [B, H, T, N_p]
            delta_t = q_norm_t.unsqueeze(-1) * r_k_rad_t.unsqueeze(-2)  # [B, H, T, N_p]

            pg_pair_ok = pg_kv_fin.unsqueeze(-2) & torch.isfinite(s_bar_t.detach() + delta_t.detach())
            rem_active_ok = rem_mask_h & pg_pair_ok
            rem_ok = ((~rem_mask_h) | pg_pair_ok).all(dim=-1)  # [B, H, T]

            hi_rem = torch.where(
                rem_active_ok,
                s_bar_t.detach() + delta_t.detach(),
                torch.full_like(s_bar_t, float("-inf")),
            ).amax(dim=-1)
            m_shift = torch.maximum(m_vis, hi_rem).detach()
            query_ok = q_fin_tok & vis_ok & rem_ok & torch.isfinite(m_vis) & torch.isfinite(m_shift)
            m_shift_safe = torch.where(query_ok, m_shift, torch.zeros_like(m_shift))
            rem_active_ok = rem_active_ok & query_ok.unsqueeze(-1)

            scale_vis = torch.where(
                query_ok,
                torch.exp(torch.where(query_ok, m_vis - m_shift_safe, torch.zeros_like(m_vis))),
                torch.zeros_like(m_vis),
            )
            z_vis = scale_vis * z_vis_loc
            num_vis = scale_vis.unsqueeze(-1) * num_vis_loc

            s_bar_safe = torch.where(rem_active_ok, s_bar_t, torch.zeros_like(s_bar_t))
            delta_safe = torch.where(rem_active_ok, delta_t, torch.zeros_like(delta_t))
            e_hi_t = torch.where(
                rem_active_ok,
                torch.exp((s_bar_safe - m_shift_safe.unsqueeze(-1)) + delta_safe),
                torch.zeros_like(s_bar_t),
            )
            u_c_t = e_hi_t * 0.5 * (1.0 + torch.exp(-2.0 * delta_safe))
            two_d = 2.0 * delta_safe
            safe_two_d = torch.where(two_d > 1.0e-3, two_d, torch.ones_like(two_d))
            slope_ratio = torch.where(
                two_d > 1.0e-3,
                -torch.expm1(-safe_two_d) / safe_two_d,
                1.0 - delta_safe + (2.0 / 3.0) * (delta_safe * delta_safe),
            )
            b_c_t = e_hi_t * slope_ratio

            z_rem = float(page_sz) * u_c_t.sum(dim=-1)
            num_rem = torch.matmul(u_c_t, v_sum)  # [B, H, T, d_h]

            # Low-rank covariance contraction via two batched GEMMs (striped when T > 512 for linear memory!)
            if page_sz > 1 and rank_r > 0:
                bh = bsz * heads
                q_flat = qt_sc.reshape(bh, seqlen, d_h)
                q_cov_blk = seqlen if seqlen <= 512 else 256
                if rank_r >= min(d_h, page_sz - 1):
                    # Exact factors: dv^T @ (dk @ q_s) with ZERO SVD!
                    dk_flat = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                    dv_flat = dv.reshape(bh, n_rem_cap * page_sz, d_h)
                    if q_cov_blk >= seqlen:
                        q_dk = torch.bmm(q_flat, dk_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, page_sz)
                        w_q_dk = (b_c_t.unsqueeze(-1) * q_dk).reshape(bh, seqlen, n_rem_cap * page_sz)
                        cov_sum = torch.bmm(w_q_dk, dv_flat).reshape(bsz, heads, seqlen, d_h)
                    else:
                        cov_chunks: list[torch.Tensor] = []
                        for t0 in range(0, seqlen, q_cov_blk):
                            t1 = min(seqlen, t0 + q_cov_blk)
                            q_dk_c = torch.bmm(q_flat[:, t0:t1, :], dk_flat.transpose(-1, -2)).reshape(
                                bsz, heads, t1 - t0, n_rem_cap, page_sz
                            )
                            w_c = (b_c_t[:, :, t0:t1, :].unsqueeze(-1) * q_dk_c).reshape(bh, t1 - t0, n_rem_cap * page_sz)
                            cov_chunks.append(torch.bmm(w_c, dv_flat).reshape(bsz, heads, t1 - t0, d_h))
                        cov_sum = torch.cat(cov_chunks, dim=2)
                else:
                    # Genuinely truncated rank: unit-scaled thin-QR [P x P] SVD when P < d_h (4096x faster on d=256!)
                    with torch.no_grad():
                        dv_det = dv.detach()
                        dk_det = dk.detach()
                        s_dv = dv_det.abs().amax(dim=(-2, -1))  # [B, H, N_p]
                        s_dk = dk_det.abs().amax(dim=(-2, -1))
                        nz_ok = (
                            pg_kv_fin
                            & torch.isfinite(s_dv)
                            & torch.isfinite(s_dk)
                            & (s_dv > 0.0)
                            & (s_dk > 0.0)
                        )
                        s_dv_s = torch.where(nz_ok, s_dv, torch.ones_like(s_dv))
                        s_dk_s = torch.where(nz_ok, s_dk, torch.ones_like(s_dk))
                        dv_u = torch.where(
                            nz_ok[..., None, None], dv_det / s_dv_s[..., None, None], torch.zeros_like(dv_det)
                        )
                        dk_u = torch.where(
                            nz_ok[..., None, None], dk_det / s_dk_s[..., None, None], torch.zeros_like(dk_det)
                        )
                        if page_sz < d_h and d_h > 64:
                            q_v, r_v = torch.linalg.qr(dv_u.transpose(-1, -2), mode="reduced")
                            q_k, r_k = torch.linalg.qr(dk_u.transpose(-1, -2), mode="reduced")
                            m_sm = r_v @ r_k.transpose(-1, -2)
                            u_sm, s_sm, vh_sm = torch.linalg.svd(m_sm, full_matrices=False)
                            r_eff = min(rank_r, int(s_sm.size(-1)))
                            u_proj = (q_v @ u_sm[..., :, :r_eff]).detach()  # [B, H, N_p, d_h, r_eff]
                            b_fac = (u_proj * s_sm[..., :r_eff].unsqueeze(-2)).detach()
                            a_fac = (q_k @ vh_sm[..., :r_eff, :].transpose(-1, -2)).detach()
                        else:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            cov_fin = nz_ok & torch.isfinite(cov_u).all(dim=(-2, -1))
                            cov_u_s = torch.where(cov_fin[..., None, None], cov_u, torch.zeros_like(cov_u))
                            u_s, s_s, vh_s = torch.linalg.svd(cov_u_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_s.size(-1)))
                            u_proj = u_s[..., :, :r_eff].detach()
                            b_fac = (u_proj * s_s[..., :r_eff].unsqueeze(-2)).detach()
                            a_fac = vh_s[..., :r_eff, :].transpose(-1, -2).detach()
                    if need_kv_grad:
                        dk_flat = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                        dv_up = torch.matmul(dv, u_proj)  # [B, H, N_p, P, r_eff]
                        up_t_flat = u_proj.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        b_c_nz = b_c_t * nz_ok.to(dtype=b_c_t.dtype).unsqueeze(-2)
                        if q_cov_blk >= seqlen:
                            q_dk = torch.bmm(q_flat, dk_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, page_sz)
                            q_dk_b = b_c_nz.unsqueeze(-1) * q_dk
                            proj_r = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_b, dv_up)
                            cov_sum = torch.bmm(proj_r.reshape(bh, seqlen, n_rem_cap * r_eff), up_t_flat).reshape(
                                bsz, heads, seqlen, d_h
                            )
                        else:
                            cov_chunks = []
                            for t0 in range(0, seqlen, q_cov_blk):
                                t1 = min(seqlen, t0 + q_cov_blk)
                                q_dk_c = torch.bmm(q_flat[:, t0:t1, :], dk_flat.transpose(-1, -2)).reshape(
                                    bsz, heads, t1 - t0, n_rem_cap, page_sz
                                )
                                q_dk_bc = b_c_nz[:, :, t0:t1, :].unsqueeze(-1) * q_dk_c
                                proj_rc = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_bc, dv_up)
                                cov_chunks.append(
                                    torch.bmm(proj_rc.reshape(bh, t1 - t0, n_rem_cap * r_eff), up_t_flat).reshape(
                                        bsz, heads, t1 - t0, d_h
                                    )
                                )
                            cov_sum = torch.cat(cov_chunks, dim=2)
                    else:
                        a_t_flat = a_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        b_t_flat = b_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        q_a = torch.bmm(q_flat, a_t_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, r_eff)
                        q_a_sk = q_a * (s_dk * nz_ok.to(dtype=s_dk.dtype)).unsqueeze(-2).unsqueeze(-1)
                        w_qa = ((b_c_t * s_dv.unsqueeze(-2)).unsqueeze(-1) * q_a_sk).reshape(
                            bh, seqlen, n_rem_cap * r_eff
                        )
                        cov_sum = torch.bmm(w_qa, b_t_flat).reshape(bsz, heads, seqlen, d_h)
                num_rem = num_rem + cov_sum

            z_hat = z_vis + z_rem
            z_safe = torch.where(query_ok, z_hat, torch.ones_like(z_hat))
            y_w = torch.where(
                query_ok.unsqueeze(-1),
                ((num_vis + num_rem) / z_safe.unsqueeze(-1)) * v_scale,
                torch.full_like(num_vis, float("nan")),
            )
            out_final = y_w.to(dtype=orig_dtype).permute(0, 2, 1, 3)
        return out_final, {"mode": "paged_secant"}

    def _compute_paged_secant(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
        *,
        need_cert: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Vectorized GPU local exact window + Lean §VI.4 symmetric-ball rank-`r` Secant Page Cache.

        100% vectorized batched GPU tensor operations with ZERO Python `(b, h, t, pg)` loops,
        ZERO `.cpu()` calls, and ZERO `.item()` / `.tolist()` host syncs inside `_compute_paged_secant`.
        Scalar summary fields in the returned `_LazyPagedSecantCert` dict stay on-device until
        explicitly inspected by a caller (e.g. transport certifier or `--self-test`).

        For each unopened remote page `c` with centroid score `m_c = k_bar_c^T q_s` and symmetric ball
        half-width `Delta_c = ||q_s||_2 * R_c`, uses common shift `M >= max(s_vis, s_open, m_c + Delta_c)` and:
          - `E_hi = exp((m_c + Delta_c) - M)`
          - `U_c  = E_hi * (1 + exp(-2*Delta_c)) / 2`          (`= exp(m_c - M) * cosh(Delta_c)`)
          - `b_c  = E_hi * (-expm1(-2*Delta_c)) / (2*Delta_c)` (`= exp(m_c - M) * sinh(Delta_c)/Delta_c`, limit `E_hi` at `0`)
          - `Z_U  = Z_vis + sum_open Z_c + sum_unopen W_c * U_c`
          - `N_U  = N_vis + sum_open N_c + sum_unopen (U_c * V_c + b_c * C_{c,r} q_s)`
          - `y_U  = N_U / Z_U` (unshifted accumulation; zero anchor cancellation!).
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        device = q.device
        if seqlen == 0:
            return torch.empty_like(v), {
                "mode": "paged_secant",
                "eps_r_max": 0.0,
                "eps_r": torch.empty((bsz, 0, heads), device=device, dtype=torch.float64),
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": 0.0,
                "all_certified": True,
                "tol_satisfied": True,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }

        # Ultra-fast FP32 training/eval path when caller discards cert dict (`return_trace=False`),
        # `page_open_tol is None`, and inputs are not FP64.
        if (not need_cert) and (self.page_open_tol is None) and (orig_dtype != torch.float64):
            return self._compute_paged_secant_fast_fp32(q, k, v, seg_ids)

        scale = 1.0 / math.sqrt(float(d_h))
        u64 = 1.1102230246251565e-16
        tiny64 = float(torch.finfo(torch.float64).tiny)
        sqrt_dh = math.sqrt(float(d_h))
        g_dh6 = _gamma_f64(d_h + 6)
        need_kv_grad = bool(k.requires_grad or v.requires_grad)
        page_sz = self.page_size
        win_sz = self.window_size
        rank_r = self.secant_rank
        bh = bsz * heads

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_raw_bh = q.permute(0, 2, 1, 3)  # [B, H, T, d_h]
            k_raw_bh = k.permute(0, 2, 1, 3)
            v_raw_bh = v.permute(0, 2, 1, 3)

            qd = q_raw_bh.to(dtype=torch.float64)
            kd = k_raw_bh.to(dtype=torch.float64)
            vd = v_raw_bh.to(dtype=torch.float64)

            # Clean copies zeroing nonfinite entries prevent 0.0 * inf = NaN cross-token matmul pollution
            # (both forward and backward, Round-3 B1!) while all bad tokens are strictly tracked by raw
            # pre-sanitization bit-masks and fail closed per query.
            qd_fin_el = torch.isfinite(qd.detach())
            kd_fin_el = torch.isfinite(kd.detach())
            vd_fin_el = torch.isfinite(vd.detach())
            qd_raw_sc_det = qd.detach() * scale
            qt_sc_fin_el = qd_fin_el & torch.isfinite(qd_raw_sc_det)
            qd_clean = torch.where(qt_sc_fin_el, qd, torch.zeros_like(qd))
            kd_clean = torch.where(kd_fin_el, kd, torch.zeros_like(kd))
            vd_clean = torch.where(vd_fin_el, vd, torch.zeros_like(vd))

            qt_sc = qd_clean * scale
            q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H, T]

            _, seg_start, doc_pos, _, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask = (
                self._paged_secant_partition(bsz, seqlen, seg_ids, device)
            )

            inf_t = torch.full((bsz, heads, seqlen), float("inf"), device=device, dtype=torch.float64)
            zeros_t = torch.zeros((bsz, heads, seqlen), device=device, dtype=torch.float64)
            neg_inf_0 = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
            inf_0 = torch.tensor(float("inf"), device=device, dtype=torch.float64)
            zero_0 = torch.zeros((), device=device, dtype=torch.float64)

            with torch.no_grad():
                # Flush-independent bit-pattern validation BEFORE float operations (B2!)
                q_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(q_raw_bh).any(dim=-1)  # [B, H, T]
                k_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(k_raw_bh).any(dim=-1)
                v_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(v_raw_bh).any(dim=-1)

                qd_det = qd.detach()
                kd_det = kd.detach()
                vd_det = vd.detach()
                kd_det_clean = kd_clean.detach()
                vd_det_clean = vd_clean.detach()
                qt_sc_det = qd_raw_sc_det
                qt_sc_det_clean = qt_sc.detach()

                k_tok_safe = _safe_normal_mask_f64(kd_det).all(dim=-1)  # [B, H, T]
                v_tok_safe = _safe_normal_mask_f64(vd_det).all(dim=-1)
                v_tok_norms = _scaled_l2_norm(vd_det_clean, dim=-1)  # [B, H, T]

                q_raw_safe = (~q_raw_bad_tok) & _safe_normal_mask_f64(qd_det).all(dim=-1)
                q_sc_safe = _safe_normal_mask_f64(qt_sc_det).all(dim=-1) & (
                    (qd_det == 0.0) == (qt_sc_det == 0.0)
                ).all(dim=-1)
                q_norm_det = q_norm_t.detach()
                q_norm_safe = q_raw_safe & q_sc_safe & _safe_normal_mask_f64(q_norm_det)
                q_norm_ub = torch.where(q_norm_safe, q_norm_det * (1.0 + 2.0 * g_dh6), inf_t)

                # Exact shift-invariant value-difference envelope ||v_j - v_t||_2 at ALL sizes (B2!):
                # Direct 5D tensor for small batches (<= 4M elements), and exact bounded-memory
                # striped local window + exact centroid-shifted remote page norm (<= 4M elements/stripe,
                # ZERO triangle looseness, ZERO cancellation because sum(dv) == 0!) for large workloads.
                exact_v_diff = (bsz * heads * seqlen * seqlen * d_h) <= 4_000_000
                v_diff_all: torch.Tensor | None = None
                v_pad_loc: torch.Tensor | None = None
                l_vis_max = min(seqlen, win_sz + page_sz - 1)
                if exact_v_diff:
                    v_diff_all = _scaled_l2_norm(
                        vd_det_clean.unsqueeze(-3) - vd_det_clean.unsqueeze(-2), dim=-1
                    )  # [B, H, T_q, T_k]
                else:
                    if l_vis_max > 1:
                        v_pad_loc = torch.cat(
                            (
                                torch.zeros((bsz, heads, l_vis_max - 1, d_h), device=device, dtype=torch.float64),
                                vd_det_clean,
                            ),
                            dim=2,
                        )
                    else:
                        v_pad_loc = vd_det_clean

            # 1. Local exact visible window `[rem_end[b, t], t]` (O(B*H*T*(W+P)) linear-memory stripes!)
            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            q_vd_blk = max(1, 4_000_000 // max(1, bsz * heads * l_vis_max * d_h))
            m_vis_chunks: list[torch.Tensor] = []
            z_vis_loc_chunks: list[torch.Tensor] = []
            num_vis_loc_chunks: list[torch.Tensor] = []
            l1_vis_loc_chunks: list[torch.Tensor] = []
            vis_fin_chunks: list[torch.Tensor] = []
            max_adot_vis_chunks: list[torch.Tensor] = []
            max_vn_vis_chunks: list[torch.Tensor] = []
            max_vd_vis_chunks: list[torch.Tensor] = []

            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q_len, K_len]

                s_sub = torch.matmul(qt_sc[:, :, t0:t1, :], kd_clean[:, :, k0:t1, :].transpose(-1, -2))
                with torch.no_grad():
                    s_sub_det = s_sub.detach()
                    s_vis_fin_sub = ((~vis_m) | torch.isfinite(s_sub_det)).all(dim=-1)
                    vis_bad_k = k_raw_bad_tok[:, :, k0:t1].unsqueeze(-2) | v_raw_bad_tok[:, :, k0:t1].unsqueeze(-2)
                    vis_raw_ok_sub = (~(vis_m & vis_bad_k)).all(dim=-1)
                    vis_safe_sub = (
                        (~vis_m) | (k_tok_safe[:, :, k0:t1].unsqueeze(-2) & v_tok_safe[:, :, k0:t1].unsqueeze(-2))
                    ).all(dim=-1)
                    vis_adots = torch.matmul(
                        qt_sc_det_clean[:, :, t0:t1, :].abs(), kd_det_clean[:, :, k0:t1, :].abs().transpose(-1, -2)
                    )
                    max_adot_sub = torch.where(vis_m, vis_adots, zero_0).amax(dim=-1)
                    max_vn_sub = torch.where(vis_m, v_tok_norms[:, :, k0:t1].unsqueeze(-2), zero_0).amax(dim=-1)
                    if exact_v_diff:
                        assert v_diff_all is not None
                        max_vd_sub = torch.where(vis_m, v_diff_all[:, :, t0:t1, k0:t1], zero_0).amax(dim=-1)
                    else:
                        assert v_pad_loc is not None
                        vd_parts: list[torch.Tensor] = []
                        offs_w = torch.arange(l_vis_max, device=device, dtype=torch.long).view(1, 1, l_vis_max)
                        for s0 in range(t0, t1, q_vd_blk):
                            s1 = min(t1, s0 + q_vd_blk)
                            q_s = s1 - s0
                            v_win_s = v_pad_loc[:, :, s0 : s1 + l_vis_max - 1, :].unfold(2, l_vis_max, 1).permute(
                                0, 1, 2, 4, 3
                            )  # [B, H, q_s, l_vis_max, d_h]
                            j_win_s = (
                                torch.arange(s0, s1, device=device, dtype=torch.long).view(1, q_s, 1)
                                - (l_vis_max - 1)
                                + offs_w
                            )
                            w_val_s = ((j_win_s >= rem_end[:, s0:s1].unsqueeze(-1)) & (j_win_s >= 0)).unsqueeze(1)
                            d_win_s = _scaled_l2_norm(
                                v_win_s - vd_det_clean[:, :, s0:s1, :].unsqueeze(-2), dim=-1
                            )
                            vd_parts.append(torch.where(w_val_s, d_win_s, zero_0).amax(dim=-1))
                        max_vd_sub = vd_parts[0] if len(vd_parts) == 1 else torch.cat(vd_parts, dim=2)
                    vis_fin_sub = (
                        q_norm_safe[:, :, t0:t1]
                        & vis_raw_ok_sub
                        & vis_safe_sub
                        & s_vis_fin_sub
                        & _safe_normal_mask_f64(max_adot_sub)
                        & _safe_normal_mask_f64(max_vn_sub)
                        & _safe_normal_mask_f64(max_vd_sub)
                    )
                    m_sub = torch.where(
                        vis_fin_sub,
                        torch.where(vis_m, s_sub_det, neg_inf_0).amax(dim=-1),
                        inf_0,
                    )
                m_sub_safe = torch.where(torch.isfinite(m_sub), m_sub, zero_0).detach()
                vis_eval_m = vis_m & vis_fin_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1)
                s_shift_safe = torch.where(vis_eval_m, s_sub - m_sub_safe.unsqueeze(-1), zero_0)
                w_loc = torch.where(vis_eval_m, torch.exp(s_shift_safe), zero_0)
                m_vis_chunks.append(m_sub)
                z_vis_loc_chunks.append(w_loc.sum(dim=-1))
                num_vis_loc_chunks.append(torch.matmul(w_loc, vd_clean[:, :, k0:t1, :]))
                with torch.no_grad():
                    l1_vis_loc_chunks.append((w_loc.detach() * v_tok_norms[:, :, k0:t1].unsqueeze(-2)).sum(dim=-1))
                    vis_fin_chunks.append(vis_fin_sub)
                    max_adot_vis_chunks.append(max_adot_sub)
                    max_vn_vis_chunks.append(max_vn_sub)
                    max_vd_vis_chunks.append(max_vd_sub)

            if len(m_vis_chunks) == 1:
                m_vis = m_vis_chunks[0]
                z_vis_loc = z_vis_loc_chunks[0]
                num_vis_loc = num_vis_loc_chunks[0]
                l1_vis_loc = l1_vis_loc_chunks[0]
                vis_finite = vis_fin_chunks[0]
                max_abs_dot_vis = max_adot_vis_chunks[0]
                max_v_norm_vis = max_vn_vis_chunks[0]
                max_v_diff_vis = max_vd_vis_chunks[0]
            else:
                m_vis = torch.cat(m_vis_chunks, dim=2)
                z_vis_loc = torch.cat(z_vis_loc_chunks, dim=2)
                num_vis_loc = torch.cat(num_vis_loc_chunks, dim=2)
                l1_vis_loc = torch.cat(l1_vis_loc_chunks, dim=2)
                vis_finite = torch.cat(vis_fin_chunks, dim=2)
                max_abs_dot_vis = torch.cat(max_adot_vis_chunks, dim=2)
                max_v_norm_vis = torch.cat(max_vn_vis_chunks, dim=2)
                max_v_diff_vis = torch.cat(max_vd_vis_chunks, dim=2)

            # Number of causal same-doc tokens for query (b, t) = doc_pos[b, t] + 1 (exact partition!)
            n_ops_t = (doc_pos + 1 + d_h + 24).unsqueeze(1).expand(bsz, heads, seqlen)
            g_den_t = 2.0 * _gamma_f64_tensor(n_ops_t + 8)
            g_num_t = 2.0 * _gamma_f64_tensor(n_ops_t + d_h + 12)
            n_ops_tiny_term = n_ops_t.to(dtype=torch.float64) * tiny64 * sqrt_dh

            def _finalize_eps_and_out(
                *,
                y_hat_d: torch.Tensor,
                z_hat: torch.Tensor,
                n_acc_l1: torch.Tensor,
                shift_ok: torch.Tensor,
                step_finite: torch.Tensor,
                mv_shift_ub: torch.Tensor,
                eps_score: torch.Tensor,
                e_sec_tot: torch.Tensor,
                e_q_eta_sec_tot: torch.Tensor,
                cent_leak_num: torch.Tensor,
                cent_leak_den: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """Compute certified `orig_dtype` output and exact `(eps_r, eps_alg, eps_fp)` grids (ZERO `.item()`)."""
                nan_y = torch.full_like(y_hat_d, float("nan"))
                y_hat_masked = torch.where(shift_ok.unsqueeze(-1), y_hat_d, nan_y)
                y_row_out = y_hat_masked if orig_dtype == torch.float64 else y_hat_masked.to(dtype=orig_dtype)
                with torch.no_grad():
                    z_hat_det = z_hat.detach()
                    z_lb = torch.where(
                        torch.isfinite(z_hat_det) & torch.isfinite(g_den_t),
                        z_hat_det * (1.0 - g_den_t),
                        zeros_t,
                    )
                    y_hat_det = y_hat_masked.detach()
                    y_hat_norm = _scaled_l2_norm(y_hat_det, dim=-1)
                    y_hat_finite = (
                        shift_ok
                        & step_finite
                        & torch.isfinite(z_hat_det)
                        & torch.isfinite(y_hat_det).all(dim=-1)
                        & _safe_normal_mask_f64(y_hat_norm)
                        & _safe_normal_mask_f64(n_acc_l1)
                        & (z_lb > 1.0e-200)
                    )
                    z_lb_safe = torch.where(y_hat_finite, z_lb, torch.ones_like(z_lb))
                    alg_ok = (
                        y_hat_finite
                        & torch.isfinite(mv_shift_ub)
                        & torch.isfinite(e_sec_tot)
                        & torch.isfinite(e_q_eta_sec_tot)
                        & torch.isfinite(cent_leak_num)
                        & torch.isfinite(cent_leak_den)
                    )
                    eps_alg_cand = (
                        2.0 * mv_shift_ub * e_sec_tot
                        + e_q_eta_sec_tot
                        + cent_leak_num
                        + mv_shift_ub * cent_leak_den
                    ) / z_lb_safe
                    eps_alg = torch.where(alg_ok & torch.isfinite(eps_alg_cand), eps_alg_cand, inf_t)

                    fp_pre_ok = y_hat_finite & torch.isfinite(g_num_t) & torch.isfinite(eps_score)
                    eps_fp64_cand = (
                        (g_num_t * n_acc_l1 + y_hat_norm * g_den_t * z_hat_det) / z_lb_safe
                        + 4.0 * u64 * sqrt_dh * y_hat_norm
                        + n_ops_tiny_term
                    )
                    eps_fp64 = torch.where(fp_pre_ok & torch.isfinite(eps_fp64_cand), eps_fp64_cand, inf_t)

                    if orig_dtype != torch.float64:
                        dest_tiny = float(torch.finfo(orig_dtype).tiny)
                        if orig_dtype in (torch.float32, torch.bfloat16):
                            dest_sub = ((y_hat_det != 0.0) & (y_hat_det.abs() < dest_tiny)).any(dim=-1)
                        else:
                            dest_sub = torch.zeros_like(y_hat_finite)
                        y_out_det = y_row_out.detach()
                        cast_bad = (
                            _ieee_subnormal_or_nonfinite_mask(y_hat_det).any(dim=-1)
                            | _ieee_subnormal_or_nonfinite_mask(y_out_det).any(dim=-1)
                            | dest_sub
                            | (~torch.isfinite(y_out_det).all(dim=-1))
                        )
                        y_cast_d = torch.where(
                            (~cast_bad).unsqueeze(-1), y_out_det.to(dtype=torch.float64), torch.zeros_like(y_hat_det)
                        )
                        y_hat_d_ok = torch.where((~cast_bad).unsqueeze(-1), y_hat_det, torch.zeros_like(y_hat_det))
                        cast_diff = _scaled_l2_norm(y_cast_d - y_hat_d_ok, dim=-1)
                        y_cast_norm = _scaled_l2_norm(y_cast_d, dim=-1)
                        eps_cast_cand = cast_diff * (1.0 + 2.0 * g_dh6) + 2.0 * u64 * sqrt_dh * (
                            y_hat_norm + y_cast_norm
                        )
                        eps_cast = torch.where((~cast_bad) & torch.isfinite(eps_cast_cand), eps_cast_cand, inf_t)
                    else:
                        eps_cast = zeros_t

                    fp_ok = fp_pre_ok & torch.isfinite(eps_fp64) & torch.isfinite(eps_cast)
                    eps_fp_cand = (eps_score + eps_fp64 + eps_cast) * (1.0 + 8.0 * u64)
                    eps_fp = torch.where(fp_ok & torch.isfinite(eps_fp_cand), eps_fp_cand, inf_t)

                    tot_ok = torch.isfinite(eps_alg) & torch.isfinite(eps_fp)
                    eps_r_cand = (eps_alg + eps_fp) * (1.0 + 8.0 * u64)
                    eps_r = torch.where(tot_ok & torch.isfinite(eps_r_cand), eps_r_cand, inf_t)

                return y_row_out, eps_r, eps_alg, eps_fp

            # Fast completion when there are ZERO remote-capable pages in the entire sequence
            if n_rem_cap == 0:
                with torch.no_grad():
                    mv_ok = _safe_normal_mask_f64(max_v_norm_vis) & _safe_normal_mask_f64(max_v_diff_vis)
                    mv_shift_ub = torch.where(
                        vis_finite & mv_ok,
                        torch.minimum(max_v_norm_vis, max_v_diff_vis) * (1.0 + 2.0 * g_dh6),
                        inf_t,
                    )
                    delta_s_tot = torch.where(
                        vis_finite & _safe_normal_mask_f64(max_abs_dot_vis),
                        2.0 * g_dh6 * max_abs_dot_vis,
                        inf_t,
                    )
                    eps_score = torch.where(
                        torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_tot),
                        2.0 * mv_shift_ub * torch.tanh(delta_s_tot.clamp(max=100.0) * 0.5),
                        inf_t,
                    )
                    shift_ok = vis_finite & torch.isfinite(m_vis)
                z_safe = torch.where(shift_ok, z_vis_loc, torch.ones_like(z_vis_loc))
                y_hat_d = num_vis_loc / z_safe.unsqueeze(-1)
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh = _finalize_eps_and_out(
                    y_hat_d=y_hat_d,
                    z_hat=z_vis_loc,
                    n_acc_l1=l1_vis_loc,
                    shift_ok=shift_ok,
                    step_finite=vis_finite,
                    mv_shift_ub=mv_shift_ub,
                    eps_score=eps_score,
                    e_sec_tot=zeros_t,
                    e_q_eta_sec_tot=zeros_t,
                    cent_leak_num=zeros_t,
                    cent_leak_den=zeros_t,
                )
                out_final = y_row_out.permute(0, 2, 1, 3)
                eps_r_grid = eps_r_bh.permute(0, 2, 1)
                with torch.no_grad():
                    out_bad = (~torch.isfinite(out_final.detach())).any() | _ieee_subnormal_or_nonfinite_mask(
                        out_final
                    ).any()
                    eps_r_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_r_grid))
                    eps_alg_max_t = _nan_to_inf_max_f64(eps_alg_bh)
                    eps_fp_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_fp_bh))
                    all_cert_t = (~out_bad) & torch.isfinite(eps_r_grid).all()
                    tol_ok_t = all_cert_t if self.page_open_tol is None else (all_cert_t & (eps_r_max_t <= float(self.page_open_tol)))
                    zero_i = torch.zeros((), device=device, dtype=torch.int64)
                return out_final, _LazyPagedSecantCert(
                    eps_r=eps_r_grid,
                    eps_r_max_t=eps_r_max_t,
                    eps_alg_max_t=eps_alg_max_t,
                    eps_fp_max_t=eps_fp_max_t,
                    all_cert_t=all_cert_t,
                    tol_ok_t=tol_ok_t,
                    opened_pages_t=zero_i,
                    total_remote_pages_t=zero_i,
                )

            # 2. Vectorized Remote Page Summaries & Validated Covariance Residuals (ZERO Python loops!)
            assert page_valid is not None and page_tok_idx is not None and rem_mask is not None
            rem_mask_h = rem_mask.unsqueeze(1).expand(bsz, heads, seqlen, n_rem_cap)  # [B, H, T, N_p]
            idx_gather = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz, 1).expand(
                bsz, heads, n_rem_cap * page_sz, d_h
            )
            kp = kd_clean.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)
            vp = vd_clean.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)

            k_bar = kp.mean(dim=-2)  # [B, H, N_p, d_h]
            v_sum = vp.sum(dim=-2)
            v_bar = vp.mean(dim=-2)
            dk = kp - k_bar.unsqueeze(-2)  # [B, H, N_p, P, d_h]
            dv = vp - v_bar.unsqueeze(-2)
            r_k_rad_t = _scaled_l2_norm(dk, dim=-1).amax(dim=-1)  # [B, H, N_p]

            inf_pg = torch.full((bsz, heads, n_rem_cap), float("inf"), device=device, dtype=torch.float64)
            zeros_pg = torch.zeros((bsz, heads, n_rem_cap), device=device, dtype=torch.float64)
            g_m4 = _gamma_f64(page_sz + 4)
            g_m8 = _gamma_f64(page_sz + 8)
            g_dh8 = _gamma_f64(d_h + 8)

            with torch.no_grad():
                tok_idx_bh = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz).expand(
                    bsz, heads, n_rem_cap * page_sz
                )
                k_pg_raw_bad = k_raw_bad_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).any(dim=-1)
                v_pg_raw_bad = v_raw_bad_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).any(dim=-1)
                kp_orig_safe = k_tok_safe.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
                vp_orig_safe = v_tok_safe.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)

                kp_det = kp.detach()
                vp_det = vp.detach()
                dk_det = dk.detach()
                dv_det = dv.detach()
                pg_finite = (
                    page_valid.unsqueeze(1)
                    & (~k_pg_raw_bad)
                    & (~v_pg_raw_bad)
                    & kp_orig_safe
                    & vp_orig_safe
                    & _safe_normal_mask_f64(k_bar.detach()).all(dim=-1)
                    & _safe_normal_mask_f64(v_sum.detach()).all(dim=-1)
                    & _safe_normal_mask_f64(dk_det).all(dim=(-2, -1))
                    & _safe_normal_mask_f64(dv_det).all(dim=(-2, -1))
                    & torch.isfinite(r_k_rad_t.detach())
                )
                k_abs_max = torch.where(pg_finite.unsqueeze(-1), kp_det.abs().amax(dim=-2), inf_0)  # [B, H, N_p, d_h]
                k_abs_max_clean = torch.where(pg_finite.unsqueeze(-1), kp_det.abs().amax(dim=-2), zero_0)
                k_abs_max_norm = torch.where(pg_finite, _scaled_l2_norm(k_abs_max_clean, dim=-1), inf_pg)
                r_k_raw = torch.where(pg_finite, r_k_rad_t.detach(), inf_pg)
                pg_finite = pg_finite & _safe_normal_mask_f64(r_k_raw) & _safe_normal_mask_f64(k_abs_max_norm)

                if page_sz <= 1:
                    r_k_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    cent_res_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                else:
                    r_k_ub_c = r_k_raw * (1.0 + 2.0 * g_dh6) + 2.0 * g_dh6 * k_abs_max_norm
                    cent_sum_err = _scaled_l2_norm(dk_det.sum(dim=-2), dim=-1)
                    max_k_norm = _scaled_l2_norm(kp_det, dim=-1).amax(dim=-1)
                    k_bar_norm = _scaled_l2_norm(k_bar.detach(), dim=-1)
                    cent_res_c = cent_sum_err + float(page_sz) * 2.0 * g_m4 * (max_k_norm + k_bar_norm)
                    pg_finite = (
                        pg_finite
                        & _safe_normal_mask_f64(r_k_ub_c)
                        & _safe_normal_mask_f64(max_k_norm)
                        & _safe_normal_mask_f64(cent_res_c)
                    )
                    r_k_ub = torch.where(pg_finite, r_k_ub_c, inf_pg)
                    cent_res_ub = torch.where(pg_finite, cent_res_c, inf_pg)

                v_norms_p = torch.where(
                    pg_finite.unsqueeze(-1), _scaled_l2_norm(vp_det, dim=-1), inf_0
                )  # [B, H, N_p, P]
                v_norms_p_clean = torch.where(pg_finite.unsqueeze(-1), _scaled_l2_norm(vp_det, dim=-1), zero_0)
                v_norm_max = torch.where(pg_finite, v_norms_p_clean.amax(dim=-1), inf_pg)
                v_norm_sum = torch.where(pg_finite, v_norms_p_clean.sum(dim=-1), inf_pg)
                s_dv = torch.where(pg_finite, dv_det.abs().amax(dim=(-2, -1)), inf_pg)
                s_dk = torch.where(pg_finite, dk_det.abs().amax(dim=(-2, -1)), inf_pg)
                pg_finite = (
                    pg_finite
                    & _safe_normal_mask_f64(v_norm_max)
                    & _safe_normal_mask_f64(v_norm_sum)
                    & _safe_normal_mask_f64(s_dv)
                    & _safe_normal_mask_f64(s_dk)
                )
                r_k_ub = torch.where(pg_finite, r_k_ub, inf_pg)
                cent_res_ub = torch.where(pg_finite, cent_res_ub, inf_pg)
                v_norm_max = torch.where(pg_finite, v_norm_max, inf_pg)
                v_norm_sum = torch.where(pg_finite, v_norm_sum, inf_pg)
                s_dv = torch.where(pg_finite, s_dv, inf_pg)
                s_dk = torch.where(pg_finite, s_dk, inf_pg)

                # Unit-scaled low-rank covariance factorization (ZERO SVD for rank=0 or full rank!)
                u_proj: torch.Tensor | None = None
                b_fac: torch.Tensor | None = None
                a_fac: torch.Tensor | None = None
                r_eff = 0
                if page_sz <= 1:
                    cov_kind = "zero"
                    eta_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    cov_l1_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    nz_cov = torch.zeros_like(pg_finite)
                else:
                    nz_cov = pg_finite & (s_dv > 0.0) & (s_dk > 0.0)
                    s_dv_s = torch.where(nz_cov, s_dv, torch.ones_like(s_dv))
                    s_dk_s = torch.where(nz_cov, s_dk, torch.ones_like(s_dk))
                    dv_u = torch.where(
                        nz_cov[..., None, None], dv_det / s_dv_s[..., None, None], torch.zeros_like(dv_det)
                    )
                    dk_u = torch.where(
                        nz_cov[..., None, None], dk_det / s_dk_s[..., None, None], torch.zeros_like(dk_det)
                    )
                    dv_dk_l1_u = (_scaled_l2_norm(dv_u, dim=-1) * _scaled_l2_norm(dk_u, dim=-1)).sum(dim=-1)

                    if rank_r == 0:
                        cov_kind = "zero"
                        if d_h <= 64 or page_sz >= d_h:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            spec_u_ub = _batched_validated_spectral_ub_f64(cov_u)
                        else:
                            # O(P^2) Gram Frobenius bound (ZERO [d_h, d_h] alloc, ZERO SVD!)
                            g_v = dv_u @ dv_u.transpose(-1, -2)
                            g_k = dk_u @ dk_u.transpose(-1, -2)
                            g_v_abs = dv_u.abs() @ dv_u.abs().transpose(-1, -2)
                            g_k_abs = dk_u.abs() @ dk_u.abs().transpose(-1, -2)
                            tr_val = (g_v * g_k).sum(dim=(-2, -1)).clamp_min(0.0)
                            tr_err = 4.0 * _gamma_f64(d_h + page_sz * page_sz + 16) * (g_v_abs * g_k_abs).sum(
                                dim=(-2, -1)
                            )
                            frob_g = torch.sqrt(tr_val + tr_err) * (1.0 + 2.0 * _gamma_f64(page_sz * page_sz + 8))
                            spec_u_ub = torch.minimum(frob_g, dv_dk_l1_u)
                            spec_u_ub = torch.where(
                                _safe_normal_mask_f64(spec_u_ub), spec_u_ub, inf_pg
                            )
                        eta_nz = torch.where(
                            torch.isfinite(spec_u_ub), spec_u_ub + 2.0 * g_m8 * dv_dk_l1_u, inf_pg
                        )
                        eta_u_ub = torch.where(pg_finite, torch.where(nz_cov, eta_nz, zeros_pg), inf_pg)
                        cov_l1_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    elif rank_r >= min(d_h, page_sz - 1):
                        cov_kind = "exact_factors"
                        eta_u_ub = torch.where(
                            pg_finite, torch.where(nz_cov, 2.0 * g_m8 * dv_dk_l1_u, zeros_pg), inf_pg
                        )
                        cov_l1_u_ub = torch.where(
                            pg_finite, torch.where(nz_cov, dv_dk_l1_u, zeros_pg), inf_pg
                        )
                    else:
                        cov_kind = "svd_proj" if need_kv_grad else "svd_factors"
                        if page_sz < d_h and d_h > 64:
                            # Thin-QR [P x P] SVD: 4096x faster on d_h=256, P=16 with exact validated residual!
                            q_v, r_v = torch.linalg.qr(dv_u.transpose(-1, -2), mode="reduced")
                            q_k, r_k = torch.linalg.qr(dk_u.transpose(-1, -2), mode="reduced")
                            m_sm = r_v @ r_k.transpose(-1, -2)
                            sm_fin = (
                                nz_cov
                                & torch.isfinite(q_v).all(dim=(-2, -1))
                                & torch.isfinite(r_v).all(dim=(-2, -1))
                                & torch.isfinite(q_k).all(dim=(-2, -1))
                                & torch.isfinite(r_k).all(dim=(-2, -1))
                                & torch.isfinite(m_sm).all(dim=(-2, -1))
                            )
                            m_sm_s = torch.where(sm_fin[..., None, None], m_sm, torch.zeros_like(m_sm))
                            u_sm, s_sm, vh_sm = torch.linalg.svd(m_sm_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_sm.size(-1)))
                            u_r_sm = u_sm[..., :, :r_eff]
                            s_r = s_sm[..., :r_eff]
                            vh_r_sm = vh_sm[..., :r_eff, :]
                            u_proj = (q_v @ u_r_sm).detach()  # [B, H, N_p, d_h, r_eff]
                            b_fac = (u_proj * s_r.unsqueeze(-2)).detach()
                            a_fac = (q_k @ vh_r_sm.transpose(-1, -2)).detach()

                            eye_p = torch.eye(page_sz, device=device, dtype=torch.float64)
                            qv_n = torch.sqrt(
                                1.0 + _batched_validated_spectral_ub_f64(q_v.transpose(-1, -2) @ q_v - eye_p)
                            ) * (1.0 + 4.0 * u64)
                            qk_n = torch.sqrt(
                                1.0 + _batched_validated_spectral_ub_f64(q_k.transpose(-1, -2) @ q_k - eye_p)
                            ) * (1.0 + 4.0 * u64)
                            g_dp10 = _gamma_f64(d_h * page_sz + 10)
                            g_pp10 = _gamma_f64(page_sz * page_sz + 10)
                            ev_res = _scaled_l2_norm(
                                (dv_u.transpose(-1, -2) - q_v @ r_v).reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            ek_res = _scaled_l2_norm(
                                (dk_u.transpose(-1, -2) - q_k @ r_k).reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            dk_frob = _scaled_l2_norm(
                                dk_u.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            rv_frob = _scaled_l2_norm(
                                r_v.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_pp10)
                            qr_fact_err = ev_res * dk_frob + qv_n * rv_frob * ek_res
                            g_p6 = _gamma_f64(page_sz + 6)
                            if need_kv_grad:
                                e_sm = m_sm_s - u_r_sm @ (u_r_sm.transpose(-1, -2) @ m_sm_s)
                                spec_sm = _batched_validated_spectral_ub_f64(e_sm)
                                eye_r = torch.eye(r_eff, device=device, dtype=torch.float64)
                                up_n = torch.sqrt(
                                    1.0 + _batched_validated_spectral_ub_f64(u_proj.transpose(-1, -2) @ u_proj - eye_r)
                                ) * (1.0 + 4.0 * u64)
                                proj_mm = _batched_validated_spectral_ub_f64(
                                    u_proj.transpose(-1, -2) @ q_v - u_r_sm.transpose(-1, -2)
                                )
                                ms_frob = _scaled_l2_norm(
                                    m_sm_s.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                                ) * (1.0 + 2.0 * g_pp10)
                                spec_u_ub = (
                                    qv_n * qk_n * spec_sm
                                    + (1.0 + up_n * up_n) * qr_fact_err
                                    + (up_n * proj_mm + 2.0 * g_p6 * math.sqrt(float(page_sz * r_eff)) * qv_n)
                                    * ms_frob
                                    * qk_n
                                ) * (1.0 + 8.0 * u64)
                                cov_l1_cand = (1.0 + float(r_eff)) * dv_dk_l1_u
                            else:
                                e_sm = m_sm_s - (u_r_sm * s_r.unsqueeze(-2)) @ vh_r_sm
                                spec_sm = _batched_validated_spectral_ub_f64(e_sm)
                                s_max_r = s_r.amax(dim=-1)
                                fac_rnd = 4.0 * g_p6 * math.sqrt(float(page_sz * r_eff)) * qv_n * qk_n * s_max_r
                                spec_u_ub = (qv_n * qk_n * spec_sm + qr_fact_err + fac_rnd) * (1.0 + 8.0 * u64)
                                cov_l1_cand = (
                                    _scaled_l2_norm(b_fac, dim=-2) * _scaled_l2_norm(a_fac, dim=-2)
                                ).sum(dim=-1)
                            svd_ok = sm_fin & torch.isfinite(spec_u_ub) & _safe_normal_mask_f64(cov_l1_cand)
                        else:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            cov_fin = nz_cov & torch.isfinite(cov_u).all(dim=(-2, -1))
                            cov_u_s = torch.where(cov_fin[..., None, None], cov_u, torch.zeros_like(cov_u))
                            u_s, s_s_u, vh_s = torch.linalg.svd(cov_u_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_s_u.size(-1)))
                            if need_kv_grad:
                                u_proj = u_s[..., :, :r_eff].detach()  # [B, H, N_p, d_h, r_eff]
                                e_mat_u = cov_u_s - u_proj @ (u_proj.transpose(-1, -2) @ cov_u_s)
                                cov_l1_cand = (1.0 + float(r_eff)) * dv_dk_l1_u
                            else:
                                b_fac = (u_s[..., :, :r_eff] * s_s_u[..., :r_eff].unsqueeze(-2)).detach()
                                a_fac = vh_s[..., :r_eff, :].transpose(-1, -2).detach()
                                e_mat_u = cov_u_s - b_fac @ a_fac.transpose(-1, -2)
                                cov_l1_cand = (
                                    _scaled_l2_norm(b_fac, dim=-2) * _scaled_l2_norm(a_fac, dim=-2)
                                ).sum(dim=-1)
                            spec_u_ub = _batched_validated_spectral_ub_f64(e_mat_u)
                            svd_ok = cov_fin & torch.isfinite(spec_u_ub) & _safe_normal_mask_f64(cov_l1_cand)

                        eta_nz = torch.where(
                            svd_ok,
                            spec_u_ub + 2.0 * g_m8 * dv_dk_l1_u + 2.0 * g_dh8 * cov_l1_cand,
                            inf_pg,
                        )
                        cov_l1_nz = torch.where(svd_ok, cov_l1_cand, inf_pg)
                        eta_u_ub = torch.where(pg_finite, torch.where(nz_cov, eta_nz, zeros_pg), inf_pg)
                        cov_l1_u_ub = torch.where(pg_finite, torch.where(nz_cov, cov_l1_nz, zeros_pg), inf_pg)

            # 3. Vectorized Per-(Query, Remote-Page) Scores, Radii & Sound Bounds `[B, H, T, N_p]`
            s_bar_t = torch.matmul(qt_sc, k_bar.transpose(-1, -2))  # [B, H, T, N_p]
            delta_t = q_norm_t.unsqueeze(-1) * r_k_rad_t.unsqueeze(-2)  # [B, H, T, N_p]

            inf_p = torch.full((bsz, heads, seqlen, n_rem_cap), float("inf"), device=device, dtype=torch.float64)
            zeros_p = torch.zeros((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.float64)
            ones_p = torch.ones((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.float64)

            with torch.no_grad():
                s_bar_f = s_bar_t.detach()
                delta_f = delta_t.detach()
                q_u = q_norm_ub.unsqueeze(-1)  # [B, H, T, 1]
                r_u = r_k_ub.unsqueeze(-2)  # [B, H, 1, N_p]
                zero_d = (q_u == 0.0) | (r_u == 0.0)
                both_fin_d = torch.isfinite(q_u) & torch.isfinite(r_u)
                delta_prod = q_u * r_u * (1.0 + 4.0 * u64)
                delta_ub = torch.where(
                    zero_d,
                    torch.where(both_fin_d, zeros_p, inf_p),
                    torch.where((delta_prod > 0.0) & _safe_normal_mask_f64(delta_prod), delta_prod, inf_p),
                )

                sdv_b = s_dv.unsqueeze(-2)  # [B, H, 1, N_p]
                sdk_b = s_dk.unsqueeze(-2)
                zero_sv = (sdv_b == 0.0) | (sdk_b == 0.0) | (q_u == 0.0)
                fin_sv = torch.isfinite(sdv_b) & torch.isfinite(sdk_b) & torch.isfinite(q_u)
                sk_q = sdk_b * q_u
                sk_q_ok = (sk_q > 0.0) & _safe_normal_mask_f64(sk_q)
                sv_cand = sdv_b * torch.where(sk_q_ok, sk_q, zeros_p)
                sv_ok = sk_q_ok & (sv_cand > 0.0) & _safe_normal_mask_f64(sv_cand)
                sv_sk_q = torch.where(
                    zero_sv,
                    torch.where(fin_sv, zeros_p, inf_p),
                    torch.where(sv_ok, sv_cand, inf_p),
                )

                hi_val = s_bar_f + delta_f
                pg_fin_b = pg_finite.unsqueeze(-2)  # [B, H, 1, N_p]
                pg_raw_ok = pg_fin_b & torch.isfinite(hi_val)

                pg_abs_dot_raw = torch.matmul(qt_sc_det_clean.abs(), k_abs_max_clean.transpose(-1, -2))
                pg_abs_dot = torch.where(pg_raw_ok, pg_abs_dot_raw, inf_p)

                if exact_v_diff:
                    assert v_diff_all is not None
                    # Gather [B, H, T, N_p * P] from v_diff_all [B, H, T, T] -> max over P!
                    g_vd_idx = page_tok_idx.reshape(bsz, 1, 1, n_rem_cap * page_sz).expand(
                        bsz, heads, seqlen, n_rem_cap * page_sz
                    )
                    mv_diff_c_raw = v_diff_all.gather(3, g_vd_idx).reshape(
                        bsz, heads, seqlen, n_rem_cap, page_sz
                    ).amax(dim=-1)
                else:
                    # Exact bounded-memory centroid-shifted remote value-difference norm (B2!):
                    # Because sum_{j in p} (v_j - v_bar_p) == 0, max_j ||(v_j - v_bar_p) - (v_t - v_bar_p)||^2
                    # is guaranteed >= (1/P) * (max_j ||dv_j||^2 + ||v_t - v_bar_p||^2), so ZERO cancellation,
                    # ZERO overflow/underflow via s_ab scaling, and bounded <= 4M-element stripes!
                    v_bar_det = v_bar.detach()  # [B, H, N_p, d_h]
                    s_dv_cl = torch.where(pg_finite, dv_det.abs().amax(dim=(-2, -1)), zero_0)  # [B, H, N_p]
                    s_dv_pos = (s_dv_cl > 0.0) & torch.isfinite(s_dv_cl)
                    s_dv_safe = torch.where(s_dv_pos, s_dv_cl, torch.ones_like(s_dv_cl))
                    dv_u_p = torch.where(
                        s_dv_pos[..., None, None], dv_det / s_dv_safe[..., None, None], zero_0
                    )  # [B, H, N_p, P, d_h]
                    dv_u_sq = (dv_u_p * dv_u_p).sum(dim=-1)  # [B, H, N_p, P]
                    q_rem_blk = max(1, 4_000_000 // max(1, bsz * heads * n_rem_cap * d_h))
                    mv_rem_parts: list[torch.Tensor] = []
                    for s0 in range(0, seqlen, q_rem_blk):
                        s1 = min(seqlen, s0 + q_rem_blk)
                        b_sub = vd_det_clean[:, :, s0:s1, :].unsqueeze(-2) - v_bar_det.unsqueeze(-3)  # [B, H, q_s, N_p, d_h]
                        b_abs_max = b_sub.abs().amax(dim=-1)  # [B, H, q_s, N_p]
                        s_ab = torch.maximum(b_abs_max, s_dv_cl.unsqueeze(-2))
                        s_ab_pos = (s_ab > 0.0) & torch.isfinite(s_ab)
                        s_ab_safe = torch.where(s_ab_pos, s_ab, torch.ones_like(s_ab))
                        b_u = torch.where(s_ab_pos.unsqueeze(-1), b_sub / s_ab_safe.unsqueeze(-1), zero_0)
                        b_u_sq = (b_u * b_u).sum(dim=-1)  # [B, H, q_s, N_p]
                        r_dv = torch.where(s_ab_pos, s_dv_cl.unsqueeze(-2) / s_ab_safe, zero_0)  # in [0, 1]
                        a_u_sq = (r_dv * r_dv).unsqueeze(-1) * dv_u_sq.unsqueeze(-3)  # [B, H, q_s, N_p, P]
                        ba_dot = r_dv.unsqueeze(-1) * torch.einsum("bhqnd,bhnpd->bhqnp", b_u, dv_u_p)
                        d_sq = (b_u_sq.unsqueeze(-1) + a_u_sq - 2.0 * ba_dot).clamp_min(0.0)
                        mv_rem_parts.append(
                            torch.where(s_ab_pos, s_ab_safe * torch.sqrt(d_sq.amax(dim=-1)), zero_0)
                        )
                    mv_diff_c_raw = mv_rem_parts[0] if len(mv_rem_parts) == 1 else torch.cat(mv_rem_parts, dim=2)
                mv_diff_c = torch.where(pg_raw_ok, mv_diff_c_raw, inf_p)

                pg_dot_v_ok = pg_raw_ok & _safe_normal_mask_f64(pg_abs_dot) & _safe_normal_mask_f64(mv_diff_c)
                pg_ok = (
                    pg_dot_v_ok
                    & _safe_normal_mask_f64(s_bar_f)
                    & _safe_normal_mask_f64(delta_f)
                    & _safe_normal_mask_f64(delta_ub)
                    & _safe_normal_mask_f64(sv_sk_q)
                    & _safe_normal_mask_f64(hi_val)
                )

                all_pages_finite = vis_finite & ((~rem_mask_h) | pg_dot_v_ok).all(dim=-1)
                max_abs_dot_rem = torch.where(rem_mask_h, pg_abs_dot, zeros_p).amax(dim=-1)
                max_abs_dot_all = torch.where(
                    all_pages_finite, torch.maximum(max_abs_dot_vis, max_abs_dot_rem), inf_t
                )
                max_cent_dot_err = torch.where(
                    all_pages_finite,
                    (2.0 * g_m4 * torch.where(rem_mask_h, pg_abs_dot, zeros_p)).amax(dim=-1),
                    inf_t,
                )
                max_v_norm_rem = torch.where(rem_mask_h, v_norm_max.unsqueeze(-2), zeros_p).amax(dim=-1)
                max_v_norm_all = torch.where(
                    all_pages_finite, torch.maximum(max_v_norm_vis, max_v_norm_rem), inf_t
                )
                max_v_diff_rem = torch.where(rem_mask_h, mv_diff_c, zeros_p).amax(dim=-1)
                max_v_diff_all = torch.where(
                    all_pages_finite, torch.maximum(max_v_diff_vis, max_v_diff_rem), inf_t
                )

                mv_ok = _safe_normal_mask_f64(max_v_norm_all) & _safe_normal_mask_f64(max_v_diff_all)
                mv_shift_ub = torch.where(
                    mv_ok, torch.minimum(max_v_norm_all, max_v_diff_all) * (1.0 + 2.0 * g_dh6), inf_t
                )
                delta_s_tot = torch.where(
                    _safe_normal_mask_f64(max_abs_dot_all) & torch.isfinite(max_cent_dot_err),
                    2.0 * g_dh6 * max_abs_dot_all + max_cent_dot_err,
                    inf_t,
                )
                eps_score = torch.where(
                    torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_tot),
                    2.0 * mv_shift_ub * torch.tanh(delta_s_tot.clamp(max=100.0) * 0.5),
                    inf_t,
                )

            # Precompute covariance projection operands ONCE (reused across adaptive opening rounds & final pass!)
            q_flat_all = qt_sc.reshape(bh, seqlen, d_h)
            q_flat_det = qt_sc_det_clean.reshape(bh, seqlen, d_h)
            q_dk_diff: torch.Tensor | None = None
            q_dk_det: torch.Tensor | None = None
            dv_flat_all: torch.Tensor | None = None
            dv_up_diff: torch.Tensor | None = None
            dv_up_det: torch.Tensor | None = None
            up_t_flat: torch.Tensor | None = None
            q_a_sk_diff: torch.Tensor | None = None
            q_a_sk_det: torch.Tensor | None = None
            b_t_flat: torch.Tensor | None = None

            if cov_kind == "exact_factors":
                dk_flat_all = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                dv_flat_all = dv.reshape(bh, n_rem_cap * page_sz, d_h)
                q_dk_diff = torch.bmm(q_flat_all, dk_flat_all.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, page_sz
                )
                q_dk_det = q_dk_diff.detach()
            elif cov_kind == "svd_proj":
                assert u_proj is not None
                dk_flat_all = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                q_dk_diff = torch.bmm(q_flat_all, dk_flat_all.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, page_sz
                )
                q_dk_det = q_dk_diff.detach()
                dv_up_diff = torch.matmul(dv, u_proj)  # [B, H, N_p, P, r_eff]
                dv_up_det = dv_up_diff.detach()
                up_t_flat = u_proj.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
            elif cov_kind == "svd_factors":
                assert a_fac is not None and b_fac is not None
                a_t_flat = a_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                b_t_flat = b_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                sdk_clean = torch.where(nz_cov, s_dk, zeros_pg)
                # Multiply s_dk * q_s BEFORE a_fac (immune to dv*dk < 1e-308 underflow, B2.2-v2!)
                q_a_diff = torch.bmm(q_flat_all, a_t_flat.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, r_eff
                )
                q_a_sk_diff = q_a_diff * sdk_clean.unsqueeze(-2).unsqueeze(-1)
                q_a_sk_det = q_a_sk_diff.detach()

            # Precompute exact remote-page scores ONLY when adaptive page opening (`page_open_tol is not None`) is active!
            sp_page_fin: torch.Tensor | None = None
            m_p_ex: torch.Tensor | None = None
            z_p_ex_loc: torch.Tensor | None = None
            l1_p_ex_loc: torch.Tensor | None = None
            sp_full_cache: torch.Tensor | None = None
            kp_flat_all = kp.reshape(bh, n_rem_cap * page_sz, d_h)
            vp_flat_all = vp.reshape(bh, n_rem_cap * page_sz, d_h)
            kp_flat_det = kp_flat_all.detach()
            vp_flat_det = vp_flat_all.detach()

            if self.page_open_tol is not None:
                with torch.no_grad():
                    if seqlen <= 512:
                        sp_det = torch.bmm(q_flat_det, kp_flat_det.transpose(-1, -2)).reshape(
                            bsz, heads, seqlen, n_rem_cap, page_sz
                        )
                        sp_full_cache = sp_det
                        sp_page_fin = torch.isfinite(sp_det).all(dim=-1)
                        sp_s = torch.where(sp_page_fin.unsqueeze(-1), sp_det, zero_0)
                        m_p_ex = sp_s.amax(dim=-1)
                        wp_loc = torch.exp(sp_s - m_p_ex.unsqueeze(-1))
                        z_p_ex_loc = wp_loc.sum(dim=-1)
                        l1_p_ex_loc = (wp_loc * v_norms_p_clean.unsqueeze(-3)).sum(dim=-1)
                    else:
                        sp_fin_l: list[torch.Tensor] = []
                        mp_l: list[torch.Tensor] = []
                        zp_l: list[torch.Tensor] = []
                        l1p_l: list[torch.Tensor] = []
                        for t0 in range(0, seqlen, 256):
                            t1 = min(seqlen, t0 + 256)
                            sp_c = torch.bmm(
                                q_flat_det[:, t0:t1, :], kp_flat_det.transpose(-1, -2)
                            ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                            sfin_c = torch.isfinite(sp_c).all(dim=-1)
                            sp_cs = torch.where(sfin_c.unsqueeze(-1), sp_c, zero_0)
                            mp_c = sp_cs.amax(dim=-1)
                            wp_c = torch.exp(sp_cs - mp_c.unsqueeze(-1))
                            sp_fin_l.append(sfin_c)
                            mp_l.append(mp_c)
                            zp_l.append(wp_c.sum(dim=-1))
                            l1p_l.append((wp_c * v_norms_p_clean.unsqueeze(-3)).sum(dim=-1))
                        sp_page_fin = torch.cat(sp_fin_l, dim=2)
                        m_p_ex = torch.cat(mp_l, dim=2)
                        z_p_ex_loc = torch.cat(zp_l, dim=2)
                        l1_p_ex_loc = torch.cat(l1p_l, dim=2)

            def _eval_state(
                opened_mask: torch.Tensor,
                *,
                has_any_open: bool,
                differentiable: bool,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """Evaluate `(y_row_out, eps_r, eps_alg, eps_fp, c_score, shift_ok)` for a given `opened_mask`."""
                active_unopen = rem_mask_h & (~opened_mask)
                active_unopen_ok = active_unopen & pg_ok

                with torch.no_grad():
                    # Exact common shift M over visible tokens + opened pages + unopened upper endpoints
                    m_shift = torch.where(vis_finite, m_vis, inf_t)
                    if has_any_open:
                        assert sp_page_fin is not None and m_p_ex is not None
                        open_bad = opened_mask & (~sp_page_fin)
                        m_open_cand = torch.where(
                            opened_mask, torch.where(sp_page_fin, m_p_ex, inf_p), neg_inf_0
                        ).amax(dim=-1)
                        m_shift = torch.maximum(m_shift, m_open_cand)
                    else:
                        open_bad = torch.zeros_like(opened_mask)
                    m_unopen_cand = torch.where(
                        active_unopen,
                        torch.where(pg_raw_ok, hi_val, inf_p),
                        neg_inf_0,
                    ).amax(dim=-1)
                    m_shift = torch.maximum(m_shift, m_unopen_cand)
                    shift_ok = vis_finite & torch.isfinite(m_shift)
                    m_shift_safe = torch.where(shift_ok, m_shift, zeros_t)

                # Visible window shifted to m_shift (gated by shift_ok to prevent backward exp overflow on invalid queries!)
                vis_exp_arg = torch.where(
                    shift_ok,
                    m_vis - m_shift_safe,
                    zeros_t,
                )
                scale_vis = torch.where(shift_ok, torch.exp(vis_exp_arg), zeros_t)
                if differentiable:
                    z_vis = scale_vis * z_vis_loc
                    num_vis = scale_vis.unsqueeze(-1) * num_vis_loc
                else:
                    z_vis = scale_vis * z_vis_loc.detach()
                    num_vis = scale_vis.unsqueeze(-1) * num_vis_loc.detach()
                l1_vis = scale_vis.detach() * l1_vis_loc

                # Unopened remote pages: exact Lean §VI.4 symmetric-ball secant weights
                # Gate by shift_ok so invalid queries never evaluate unshifted exp(s_bar + delta) in backward!
                unopen_eval_ok = active_unopen_ok & shift_ok.unsqueeze(-1)
                s_bar_use = s_bar_t if differentiable else s_bar_f
                delta_use = delta_t if differentiable else delta_f
                s_bar_safe = torch.where(unopen_eval_ok, s_bar_use, zeros_p)
                delta_safe = torch.where(unopen_eval_ok, delta_use, zeros_p)
                e_hi_t = torch.where(
                    unopen_eval_ok,
                    torch.exp((s_bar_safe - m_shift_safe.unsqueeze(-1)) + delta_safe),
                    zeros_p,
                )
                u_c_t = e_hi_t * 0.5 * (1.0 + torch.exp(-2.0 * delta_safe))
                two_d = 2.0 * delta_safe
                safe_two_d = torch.where(two_d > 1.0e-7, two_d, ones_p)
                slope_ratio = torch.where(
                    two_d > 1.0e-7,
                    -torch.expm1(-safe_two_d) / safe_two_d,
                    1.0 - delta_safe + (2.0 / 3.0) * (delta_safe * delta_safe),
                )
                b_c_t = e_hi_t * slope_ratio

                z_rem = float(page_sz) * u_c_t.sum(dim=-1)
                v_sum_use = v_sum if differentiable else v_sum.detach()
                num_rem = torch.matmul(u_c_t, v_sum_use)

                if cov_kind == "exact_factors":
                    assert q_dk_diff is not None and q_dk_det is not None and dv_flat_all is not None
                    q_dk_u = q_dk_diff if differentiable else q_dk_det
                    dv_f_u = dv_flat_all if differentiable else dv_flat_all.detach()
                    w_q_dk = (b_c_t.unsqueeze(-1) * q_dk_u).reshape(bh, seqlen, n_rem_cap * page_sz)
                    num_rem = num_rem + torch.bmm(w_q_dk, dv_f_u).reshape(bsz, heads, seqlen, d_h)
                elif cov_kind == "svd_proj":
                    assert q_dk_diff is not None and q_dk_det is not None
                    assert dv_up_diff is not None and dv_up_det is not None and up_t_flat is not None
                    q_dk_u = q_dk_diff if differentiable else q_dk_det
                    dv_up_u = dv_up_diff if differentiable else dv_up_det
                    b_c_nz = b_c_t * nz_cov.to(dtype=torch.float64).unsqueeze(-2)
                    q_dk_b = b_c_nz.unsqueeze(-1) * q_dk_u
                    proj_r = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_b, dv_up_u)
                    num_rem = num_rem + torch.bmm(
                        proj_r.reshape(bh, seqlen, n_rem_cap * r_eff), up_t_flat
                    ).reshape(bsz, heads, seqlen, d_h)
                elif cov_kind == "svd_factors":
                    assert q_a_sk_diff is not None and q_a_sk_det is not None and b_t_flat is not None
                    q_a_u = q_a_sk_diff if differentiable else q_a_sk_det
                    sdv_clean = torch.where(nz_cov, s_dv, zeros_pg)
                    w_qa = ((b_c_t * sdv_clean.unsqueeze(-2)).unsqueeze(-1) * q_a_u).reshape(
                        bh, seqlen, n_rem_cap * r_eff
                    )
                    num_rem = num_rem + torch.bmm(w_qa, b_t_flat).reshape(bsz, heads, seqlen, d_h)

                # Opened remote pages: exact token weights & values
                l1_open = zeros_t
                if has_any_open:
                    assert sp_page_fin is not None and m_p_ex is not None
                    assert z_p_ex_loc is not None and l1_p_ex_loc is not None
                    open_ok = opened_mask & sp_page_fin & shift_ok.unsqueeze(-1)
                    if not differentiable:
                        # Zero-matmul scalar Z & L1 from precomputed local page summaries!
                        sc_open = torch.where(
                            open_ok,
                            torch.exp(torch.where(open_ok, m_p_ex - m_shift_safe.unsqueeze(-1), zeros_p)),
                            zeros_p,
                        )
                        z_rem = z_rem + (sc_open * z_p_ex_loc).sum(dim=-1)
                        l1_open = (sc_open * l1_p_ex_loc).sum(dim=-1)
                        if sp_full_cache is not None:
                            sp_s = torch.where(
                                open_ok.unsqueeze(-1),
                                sp_full_cache - m_shift_safe.unsqueeze(-1).unsqueeze(-1),
                                zero_0,
                            )
                            wp_f = torch.where(open_ok.unsqueeze(-1), torch.exp(sp_s), zero_0).reshape(
                                bh, seqlen, n_rem_cap * page_sz
                            )
                            num_rem = num_rem + torch.bmm(wp_f, vp_flat_det).reshape(bsz, heads, seqlen, d_h)
                        else:
                            num_open_l: list[torch.Tensor] = []
                            for t0 in range(0, seqlen, 256):
                                t1 = min(seqlen, t0 + 256)
                                sp_c = torch.bmm(
                                    q_flat_det[:, t0:t1, :], kp_flat_det.transpose(-1, -2)
                                ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                                ok_c = open_ok[:, :, t0:t1, :].unsqueeze(-1)
                                ms_c = m_shift_safe[:, :, t0:t1].unsqueeze(-1).unsqueeze(-1)
                                wp_c = torch.where(
                                    ok_c, torch.exp(torch.where(ok_c, sp_c - ms_c, zero_0)), zero_0
                                ).reshape(bh, t1 - t0, n_rem_cap * page_sz)
                                num_open_l.append(torch.bmm(wp_c, vp_flat_det).reshape(bsz, heads, t1 - t0, d_h))
                            num_rem = num_rem + torch.cat(num_open_l, dim=2)
                    else:
                        if seqlen <= 512:
                            sp_diff = torch.bmm(q_flat_all, kp_flat_all.transpose(-1, -2)).reshape(
                                bsz, heads, seqlen, n_rem_cap, page_sz
                            )
                            ok_e = open_ok.unsqueeze(-1)
                            sp_s = torch.where(ok_e, sp_diff - m_shift_safe.unsqueeze(-1).unsqueeze(-1), zero_0)
                            wp_d = torch.where(ok_e, torch.exp(sp_s), zero_0)
                            z_rem = z_rem + wp_d.sum(dim=(-2, -1))
                            num_rem = num_rem + torch.bmm(
                                wp_d.reshape(bh, seqlen, n_rem_cap * page_sz), vp_flat_all
                            ).reshape(bsz, heads, seqlen, d_h)
                            with torch.no_grad():
                                l1_open = (wp_d.detach() * v_norms_p_clean.unsqueeze(-3)).sum(dim=(-2, -1))
                        else:
                            z_op_l: list[torch.Tensor] = []
                            n_op_l: list[torch.Tensor] = []
                            l1_op_l: list[torch.Tensor] = []
                            for t0 in range(0, seqlen, 256):
                                t1 = min(seqlen, t0 + 256)
                                sp_c = torch.bmm(
                                    q_flat_all[:, t0:t1, :], kp_flat_all.transpose(-1, -2)
                                ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                                ok_c = open_ok[:, :, t0:t1, :].unsqueeze(-1)
                                ms_c = m_shift_safe[:, :, t0:t1].unsqueeze(-1).unsqueeze(-1)
                                wp_c = torch.where(
                                    ok_c, torch.exp(torch.where(ok_c, sp_c - ms_c, zero_0)), zero_0
                                )
                                z_op_l.append(wp_c.sum(dim=(-2, -1)))
                                n_op_l.append(
                                    torch.bmm(
                                        wp_c.reshape(bh, t1 - t0, n_rem_cap * page_sz), vp_flat_all
                                    ).reshape(bsz, heads, t1 - t0, d_h)
                                )
                                with torch.no_grad():
                                    l1_op_l.append(
                                        (wp_c.detach() * v_norms_p_clean.unsqueeze(-3)).sum(dim=(-2, -1))
                                    )
                            z_rem = z_rem + torch.cat(z_op_l, dim=2)
                            num_rem = num_rem + torch.cat(n_op_l, dim=2)
                            l1_open = torch.cat(l1_op_l, dim=2)

                # Conservative FP64 upper-bound terms for unopened pages (ZERO under-clamping, B2!)
                with torch.no_grad():
                    step_finite = (
                        all_pages_finite
                        & (~(active_unopen & (~pg_ok))).all(dim=-1)
                        & (~open_bad).all(dim=-1)
                    )
                    exp_arg_ub = (s_bar_f - m_shift_safe.unsqueeze(-1)) + delta_ub
                    e_hi_ok = active_unopen_ok & torch.isfinite(exp_arg_ub) & (exp_arg_ub <= 700.0)
                    e_hi_ub = torch.where(
                        e_hi_ok,
                        torch.exp(torch.where(e_hi_ok, exp_arg_ub, zeros_p)),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    em1_d = -torch.expm1(-delta_ub.clamp(max=700.0))
                    e_sec_c = torch.where(
                        e_hi_ok,
                        float(page_sz) * 0.5 * e_hi_ub * em1_d * em1_d * (1.0 + 8.0 * u64),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    d_ub_safe = torch.where(delta_ub > 1.0e-7, delta_ub, ones_p)
                    b_c_small = e_hi_ub * (1.0 - delta_ub + (2.0 / 3.0) * delta_ub * delta_ub)
                    b_c_large = e_hi_ub * (-torch.expm1(-2.0 * d_ub_safe.clamp(max=700.0))) / (2.0 * d_ub_safe)
                    b_c_raw = torch.where(delta_ub <= 1.0e-7, b_c_small, b_c_large)
                    b_c_ok = e_hi_ok & torch.isfinite(b_c_raw)
                    b_c_ub = torch.where(
                        b_c_ok,
                        torch.maximum(b_c_raw, b_c_t.detach()) * (1.0 + 8.0 * u64),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )

                    vn_max_b = v_norm_max.unsqueeze(-2)
                    vn_sum_b = v_norm_sum.unsqueeze(-2)
                    eta_b = eta_u_ub.unsqueeze(-2)
                    cov_l1_b = cov_l1_u_ub.unsqueeze(-2)
                    cent_res_b = cent_res_ub.unsqueeze(-2)

                    dv_cent_ok = b_c_ok & torch.isfinite(delta_ub) & torch.isfinite(vn_max_b)
                    dv_cent_err_c = torch.where(
                        dv_cent_ok,
                        b_c_ub * 2.0 * g_m4 * float(page_sz) * vn_max_b * delta_ub,
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    q_eta_ok = dv_cent_ok & torch.isfinite(sv_sk_q) & torch.isfinite(eta_b) & torch.isfinite(dv_cent_err_c)
                    q_eta_term_c = torch.where(
                        q_eta_ok,
                        b_c_ub * sv_sk_q * eta_b + dv_cent_err_c,
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    cent_zero = cent_res_b == 0.0
                    cent_den_ok = b_c_ok & torch.isfinite(q_u) & torch.isfinite(cent_res_b) & (cent_res_b > 0.0)
                    cent_den_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(
                            ~pg_ok,
                            inf_p,
                            torch.where(
                                cent_zero,
                                zeros_p,
                                torch.where(cent_den_ok, b_c_ub * q_u * cent_res_b, inf_p),
                            ),
                        ),
                    )
                    cent_num_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(torch.isfinite(cent_den_c) & torch.isfinite(vn_max_b), cent_den_c * vn_max_b, inf_p),
                    )
                    n_acc_unopen_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(
                            active_unopen_ok & torch.isfinite(sv_sk_q) & torch.isfinite(cov_l1_b) & torch.isfinite(b_c_ub),
                            u_c_t.detach() * vn_sum_b + b_c_ub * sv_sk_q * cov_l1_b,
                            inf_p,
                        ),
                    )

                    e_sec_tot = e_sec_c.sum(dim=-1)
                    e_q_eta_sec_tot = q_eta_term_c.sum(dim=-1)
                    cent_leak_den = cent_den_c.sum(dim=-1)
                    cent_leak_num = cent_num_c.sum(dim=-1)
                    n_acc_l1 = l1_vis + l1_open + n_acc_unopen_c.sum(dim=-1)

                    c_score_ok = active_unopen_ok & torch.isfinite(mv_shift_ub.unsqueeze(-1)) & torch.isfinite(q_eta_term_c) & torch.isfinite(e_sec_c)
                    c_score = torch.where(
                        ~active_unopen,
                        neg_inf_0,
                        torch.where(c_score_ok, 2.0 * mv_shift_ub.unsqueeze(-1) * e_sec_c + q_eta_term_c, inf_p),
                    )

                z_hat = z_vis + z_rem
                num_tot = num_vis + num_rem
                z_safe = torch.where(shift_ok, z_hat, torch.ones_like(z_hat))
                y_hat_d = num_tot / z_safe.unsqueeze(-1)

                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh = _finalize_eps_and_out(
                    y_hat_d=y_hat_d,
                    z_hat=z_hat,
                    n_acc_l1=n_acc_l1,
                    shift_ok=shift_ok,
                    step_finite=step_finite,
                    mv_shift_ub=mv_shift_ub,
                    eps_score=eps_score,
                    e_sec_tot=e_sec_tot,
                    e_q_eta_sec_tot=e_q_eta_sec_tot,
                    cent_leak_num=cent_leak_num,
                    cent_leak_den=cent_leak_den,
                )
                return y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, c_score, shift_ok

            # 4. Discrete Adaptive Greedy Page Opening (detached `torch.no_grad()`, ZERO `.item()`!)
            opened_mask = torch.zeros((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.bool)
            if self.page_open_tol is None:
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, _, _ = _eval_state(
                    opened_mask, has_any_open=False, differentiable=True
                )
            else:
                tol_f = float(self.page_open_tol)
                with torch.no_grad():
                    for round_idx in range(n_rem_cap):
                        _, eps_r_cur, _, _, c_score_cur, shift_ok_cur = _eval_state(
                            opened_mask, has_any_open=(round_idx > 0), differentiable=False
                        )
                        active_unopen = rem_mask_h & (~opened_mask)
                        need_open = (
                            shift_ok_cur
                            & ((~torch.isfinite(eps_r_cur)) | (eps_r_cur > tol_f))
                            & active_unopen.any(dim=-1)
                        )
                        is_nonfin_cand = active_unopen & (~torch.isfinite(c_score_cur))
                        has_nonfin = is_nonfin_cand.any(dim=-1)
                        first_nonfin_p = is_nonfin_cand.to(dtype=torch.int8).argmax(dim=-1)
                        finite_c = torch.where(
                            active_unopen & torch.isfinite(c_score_cur),
                            c_score_cur,
                            neg_inf_0,
                        )
                        best_fin_p = finite_c.argmax(dim=-1)
                        worst_p = torch.where(has_nonfin, first_nonfin_p, best_fin_p)
                        one_hot_p = F.one_hot(worst_p, num_classes=n_rem_cap).to(dtype=torch.bool)
                        opened_mask = opened_mask | (one_hot_p & need_open.unsqueeze(-1))

                # Single final differentiable forward pass with the finalized discrete `opened_mask`!
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, _, _ = _eval_state(
                    opened_mask, has_any_open=True, differentiable=True
                )

            out_final = y_row_out.permute(0, 2, 1, 3)  # [B, T, H, d_h]
            eps_r_grid = eps_r_bh.permute(0, 2, 1)  # [B, T, H]
            with torch.no_grad():
                out_bad = (~torch.isfinite(out_final.detach())).any() | _ieee_subnormal_or_nonfinite_mask(
                    out_final
                ).any()
                eps_r_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_r_grid))
                eps_alg_max_t = _nan_to_inf_max_f64(eps_alg_bh)
                eps_fp_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_fp_bh))
                all_cert_t = (~out_bad) & torch.isfinite(eps_r_grid).all()
                tol_ok_t = (
                    all_cert_t
                    if self.page_open_tol is None
                    else (all_cert_t & (eps_r_max_t <= float(self.page_open_tol)))
                )
                opened_pages_t = opened_mask.to(dtype=torch.int64).sum()
                total_remote_pages_t = rem_mask_h.to(dtype=torch.int64).sum()

        return out_final, _LazyPagedSecantCert(
            eps_r=eps_r_grid,
            eps_r_max_t=eps_r_max_t,
            eps_alg_max_t=eps_alg_max_t,
            eps_fp_max_t=eps_fp_max_t,
            all_cert_t=all_cert_t,
            tol_ok_t=tol_ok_t,
            opened_pages_t=opened_pages_t,
            total_remote_pages_t=total_remote_pages_t,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        mode: str | None = None,
        return_trace: bool = False,
        _need_cert: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        orig_dtype = x.dtype
        use_mode = self.default_mode if mode is None else str(mode)
        if use_mode not in ("exact", "anchor_exact", "paged_secant"):
            raise ValueError(f"Unsupported attention mode: {use_mode!r}")

        qg = self.q_proj(x).view(bsz, seqlen, self.num_q_heads, self.head_dim * 2)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        k_raw = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v_raw = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q_raw)
        k = self.k_norm(k_raw)
        q = apply_partial_rope(q, self.rotary_dim, rope_theta=self.rope_theta, positions=positions)
        k = apply_partial_rope(k, self.rotary_dim, rope_theta=self.rope_theta, positions=positions)

        rep = self.num_q_heads // self.num_kv_heads
        k_full = k.repeat_interleave(rep, dim=2) if rep > 1 else k
        v_full = v_raw.repeat_interleave(rep, dim=2) if rep > 1 else v_raw
        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None

        if use_mode == "exact":
            attn_dtype = q.dtype
            work_dtype = torch.float64 if attn_dtype == torch.float64 else torch.float32
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                qh = q.permute(0, 2, 1, 3).to(dtype=work_dtype)
                kh = k_full.permute(0, 2, 1, 3).to(dtype=work_dtype)
                vh = v_full.permute(0, 2, 1, 3).to(dtype=work_dtype)
                scores = torch.matmul(qh, kh.transpose(-1, -2)) * (1.0 / math.sqrt(float(self.head_dim)))
                causal = torch.tril(torch.ones((seqlen, seqlen), device=x.device, dtype=torch.bool))
                valid = causal.unsqueeze(0).unsqueeze(0).expand(bsz, self.num_q_heads, seqlen, seqlen)
                if seg_ids is not None:
                    valid = valid & (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)
                scores = scores.masked_fill(~valid, float("-inf"))
                attn_w = torch.softmax(scores, dim=-1)
                out_h = torch.matmul(attn_w, vh)
                out_cast_h = out_h.to(dtype=attn_dtype)
                attn_out = out_cast_h.permute(0, 2, 1, 3)
                eps_fp_max, fp_ok = _exact_attn_fp_bound(
                    qh, kh, vh, valid, out_h, out_cast_h, work_dtype, q_src=q, k_src=k_full, v_src=v_full
                )
            cert: dict[str, Any] = {
                "mode": "exact",
                "eps_r_max": eps_fp_max,
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": eps_fp_max,
                "all_certified": fp_ok,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }
        elif use_mode == "anchor_exact":
            attn_out, cert = self._compute_anchor_exact(q, k_full, v_full, seg_ids)
        else:
            attn_out, cert = self._compute_paged_secant(q, k_full, v_full, seg_ids, need_cert=_need_cert)

        gated = attn_out * torch.sigmoid(gate)
        out = self.o_proj(gated.reshape(bsz, seqlen, self.num_q_heads * self.head_dim))
        if return_trace:
            return out, {
                "q": q,
                "k": k_raw,
                "k_rope": k,
                "v": v_raw,
                "gate": gate,
                "attn_out": attn_out,
                "out": out,
                "cert": cert,
            }
        return out, cert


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


# ============================================================================
# SECTION 5: Chord v7.0 Macro-Block Student (`ChordV70Model`)
# ============================================================================

class ChordV70DeltaBank(nn.Module):
    """Single Chord v7.0 Delta state bank with pre->post-read lift, `conj3` SiLU conv,
    asymmetric `(r_k, r_v)` state projection, optional BIBO oscillatory RoPE scan, and Clos-3 output."""

    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        *,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1.0e-6,
        use_clos3_out: bool = True,
        strict_clos3: bool = False,
        clos_b: int | None = None,
        clos_a_mid: int | None = None,
        use_oscillatory_rope: bool = False,
        osc_rho: float = 0.9,
        osc_pairs: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.qkv_dim = 2 * self.key_dim + self.value_dim
        self.use_oscillatory_rope = bool(use_oscillatory_rope)

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv = SegConjConv4SiLU(self.qkv_dim, kernel_size=conv_kernel_size)
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGatedV70(self.head_v_dim, eps=rms_norm_eps, unit_offset=False)
        self.out_proj = _make_linear_or_clos3(
            self.value_dim,
            self.hidden_size,
            use_clos3=use_clos3_out,
            clos_b=clos_b,
            clos_a_mid=clos_a_mid,
            strict_clos3=strict_clos3,
        )

        if self.use_oscillatory_rope:
            self.osc_in = nn.Linear(self.hidden_size, osc_pairs, bias=False)
            self.osc_scan = OscillatoryRoPEScanV70(osc_pairs, init_rho=osc_rho)
            self.osc_out = nn.Linear(osc_pairs * 2, self.hidden_size, bias=False)
            with torch.no_grad():
                # Zero-init residual so Step 0 preserves exact zero-shot DeltaNet transport!
                self.osc_out.weight.zero_()
        else:
            self.osc_in = None
            self.osc_scan = None
            self.osc_out = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        qkv_pre = self.in_proj_qkv(x)
        qkv = self.conv(qkv_pre, doc_ids=doc_ids)
        q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)

        work_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or self.in_proj_a.weight.dtype == torch.float64)
            else torch.float32
        )
        # Promote operands BEFORE contractions (autocast disabled) so mixed FP32/FP16 & FP16/FP16 never crash or overflow (B6)!
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            a_proj = F.linear(
                xw,
                self.in_proj_a.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=work_dtype),
            )
            a_in = a_proj + self.dt_bias.to(device=x.device, dtype=work_dtype)
            a_scale = torch.exp(self.A_log.to(device=x.device, dtype=work_dtype))
            a = torch.exp(-a_scale * F.softplus(a_in))
            b_proj = F.linear(
                xw,
                self.in_proj_b.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=work_dtype),
            )
            beta = torch.sigmoid(b_proj)

        delta_out, s_final, s_seq = run_gated_delta_recurrence(
            q,
            k,
            v,
            a,
            beta,
            doc_ids=doc_ids,
            l2_norm_qk=True,
            scale_q_by_inv_sqrt_rk=True,
            use_post_read_lift=True,
            return_states=return_trace,
        )
        normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)
        out = self.out_proj(normed)
        osc_r_trace: torch.Tensor | None = None
        if self.use_oscillatory_rope and self.osc_in is not None and self.osc_scan is not None and self.osc_out is not None:
            osc_v = self.osc_in(x)
            osc_r = self.osc_scan(osc_v, doc_ids=doc_ids).reshape(bsz, seqlen, self.osc_scan.n_pairs * 2)
            osc_r_trace = osc_r
            out = out + self.osc_out(osc_r)
        if return_trace:
            tr: dict[str, Any] = {
                "q": q,
                "k": k,
                "v": v,
                "z": z,
                "a": a,
                "beta": beta,
                "S_final": s_final,
                "S_states": s_seq,
                "out": out,
            }
            if osc_r_trace is not None:
                tr["osc_state"] = osc_r_trace
            return out, tr
        return out


class ChordV70DeltaSubLayer(nn.Module):
    """One Delta sub-layer inside a `ChordV70MacroBlock`: pre-norm + Delta bank + post-norm + SwiGLU."""

    def __init__(self, cfg: ChordV70Config, macro_idx: int) -> None:
        super().__init__()
        rk, rv = cfg.macro_delta_dims(macro_idx)
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mixer = ChordV70DeltaBank(
            cfg.hidden_size,
            cfg.delta_num_k_heads,
            cfg.delta_num_v_heads,
            rk,
            rv,
            conv_kernel_size=cfg.conv_kernel_size,
            rms_norm_eps=cfg.rms_norm_eps,
            use_clos3_out=cfg.use_clos3,
            strict_clos3=cfg.strict_clos3,
            clos_b=cfg.clos_b,
            clos_a_mid=cfg.clos_a_mid,
            use_oscillatory_rope=cfg.use_oscillatory_rope,
            osc_rho=cfg.osc_rho,
            osc_pairs=cfg.osc_pairs,
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_res = self.mixer(xn, doc_ids=doc_ids, return_trace=return_trace)
        if return_trace:
            m_out, m_tr = m_res  # type: ignore[misc]
        else:
            m_out = m_res  # type: ignore[assignment]
            m_tr = None
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert m_tr is not None and f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_tr,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out


class ChordV70AttnSubLayer(nn.Module):
    """Boundary intermediate semantic paged-attention sub-layer inside a `ChordV70MacroBlock`."""

    def __init__(self, cfg: ChordV70Config) -> None:
        super().__init__()
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mixer = PositiveNullAnchorPagedAttentionV70(
            cfg.hidden_size,
            cfg.attn_num_q_heads,
            cfg.attn_num_kv_heads,
            cfg.attn_head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            qk_norm_gain_free=False,
            qk_norm_unit_offset=False,
            use_clos3_o_proj=cfg.use_clos3,
            strict_clos3=cfg.strict_clos3,
            clos_b=cfg.clos_b,
            clos_a_mid=cfg.clos_a_mid,
            default_mode=cfg.attn_mode,
            window_size=cfg.window_size,
            page_size=cfg.page_size,
            secant_rank=cfg.secant_rank,
            page_open_tol=cfg.page_open_tol,
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)
        self.use_reversible_rails = bool(cfg.use_reversible_rails)
        if self.use_reversible_rails:
            self.rail_ffn: AlternatingRailSwiGLUV70 | None = AlternatingRailSwiGLUV70(
                cfg.hidden_size,
                cfg.ffn_size,
                n_stages=cfg.ffn_stages_per_rail,
                rms_norm_eps=cfg.rms_norm_eps,
                gain_free=cfg.absorbed_rms_gains,
            )
            with torch.no_grad():
                # Zero-init down_proj of auxiliary reversible stages so Step 0 preserves exact zero-shot transport
                for stg in self.rail_ffn.stages:
                    stg.down_proj.weight.zero_()
        else:
            self.rail_ffn = None

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_out, m_info = self.mixer(
            xn,
            doc_ids=doc_ids,
            positions=positions,
            mode=attn_mode,
            return_trace=return_trace,
            _need_cert=return_trace,
        )
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        rail_traces: list[dict[str, torch.Tensor]] | None = None
        if self.use_reversible_rails and self.rail_ffn is not None:
            if return_trace:
                u_r, v_r, rail_traces = self.rail_ffn.forward_rails(h_out, h_out, return_trace=True)  # type: ignore[misc]
            else:
                u_r, v_r = self.rail_ffn.forward_rails(h_out, h_out)  # type: ignore[misc]
            work_dtype = torch.float64 if h_out.dtype == torch.float64 else torch.float32
            with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
                h_out = (0.5 * u_r.to(dtype=work_dtype) + 0.5 * v_r.to(dtype=work_dtype)).to(dtype=h_out.dtype)
        if return_trace:
            assert f_tr is not None
            tr_a: dict[str, Any] = {
                "h_in": h,
                "x_norm": xn,
                **m_info,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
            if rail_traces is not None:
                tr_a["rail_ffn_traces"] = rail_traces
            return h_out, tr_a
        return h_out


class ChordV70MacroBlock(nn.Module):
    """Qwen3.5/3.8-isomorphic Chord v7.0 Macro-Block: `delta_per_macro` Delta banks + 1 Paged Attn boundary."""

    def __init__(self, cfg: ChordV70Config, macro_idx: int) -> None:
        super().__init__()
        self.macro_idx = int(macro_idx)
        self.deltas = nn.ModuleList([ChordV70DeltaSubLayer(cfg, macro_idx) for _ in range(cfg.delta_per_macro)])
        self.attn = ChordV70AttnSubLayer(cfg)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h_in = h
        delta_traces: list[dict[str, Any]] = []
        for d_layer in self.deltas:
            res = d_layer(h, doc_ids=doc_ids, return_trace=return_trace)
            if return_trace:
                h, d_tr = res  # type: ignore[misc]
                delta_traces.append(d_tr)
            else:
                h = res  # type: ignore[assignment]
        a_res = self.attn(h, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=return_trace)
        if return_trace:
            h, a_tr = a_res  # type: ignore[misc]
            return h, {
                "macro_idx": self.macro_idx,
                "h_in": h_in,
                "delta_traces": delta_traces,
                "attn_trace": a_tr,
                "h_out": h,
            }
        return a_res  # type: ignore[return-value]


class ChordV70Model(nn.Module):
    """Complete Chord v7.0 Macro-Block Student Model (exact Lean `Chord.V70` correspondence)."""

    def __init__(self, cfg: ChordV70Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.macro_blocks = nn.ModuleList([ChordV70MacroBlock(cfg, m) for m in range(cfg.n_macro_blocks)])
        self.final_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
        if doc_ids is not None and tuple(doc_ids.shape) != tuple(input_ids.shape):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {tuple(input_ids.shape)}")
        if positions is not None and tuple(positions.shape) != tuple(input_ids.shape):
            raise ValueError(f"positions shape {tuple(positions.shape)} != input_ids shape {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        h_embed = h
        macro_traces: list[dict[str, Any]] = []
        for blk in self.macro_blocks:
            res = blk(h, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=return_trace)
            if return_trace:
                h, m_tr = res  # type: ignore[misc]
                macro_traces.append(m_tr)
            else:
                h = res  # type: ignore[assignment]
        h_final_pre = h
        h_final_post = self.final_norm(h)
        logits = self.lm_head(h_final_post)
        if return_trace:
            return logits, {
                "h_embed": h_embed,
                "macro_traces": macro_traces,
                "h_final_pre_norm": h_final_pre,
                "h_final_post_norm": h_final_post,
                "logits": logits,
            }
        return logits

    def forward_with_traces(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
    ) -> dict[str, Any]:
        _, trace = self.forward(
            input_ids, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=True
        )
        return trace  # type: ignore[return-value]


# ============================================================================
# SECTION 6: Qwen3.5 / Qwen3.8 Hybrid Teacher Reference (`QwenHybridTeacher`)
# ============================================================================

class QwenGatedDeltaNetMixer(nn.Module):
    """Exact PyTorch reference for HF `Qwen3_5GatedDeltaNet` (`linear_attn`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.delta_num_k_heads
        self.num_v_heads = cfg.delta_num_v_heads
        self.head_k_dim = cfg.delta_head_k_dim
        self.head_v_dim = cfg.delta_head_v_dim
        self.key_dim = cfg.delta_key_dim
        self.value_dim = cfg.delta_value_dim
        self.qkv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = cfg.conv_kernel_size

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.qkv_dim, self.qkv_dim, kernel_size=self.conv_kernel_size, groups=self.qkv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGatedV70(self.head_v_dim, eps=cfg.rms_norm_eps, unit_offset=False)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        qkv_pre = self.in_proj_qkv(x)
        qkv = F.silu(doc_masked_causal_conv1d(qkv_pre, self.conv1d.weight, self.conv1d.bias, doc_ids=doc_ids))
        q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)

        work_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or self.in_proj_a.weight.dtype == torch.float64)
            else torch.float32
        )
        # Promote operands BEFORE contractions (autocast disabled) so mixed FP32/FP16 & FP16/FP16 never crash or overflow (B6)!
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            a_proj = F.linear(
                xw,
                self.in_proj_a.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=work_dtype),
            )
            a_in = a_proj + self.dt_bias.to(device=x.device, dtype=work_dtype)
            a_scale = torch.exp(self.A_log.to(device=x.device, dtype=work_dtype))
            a = torch.exp(-a_scale * F.softplus(a_in))
            b_proj = F.linear(
                xw,
                self.in_proj_b.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=work_dtype),
            )
            beta = torch.sigmoid(b_proj)

        # Direct post-update read `S_post @ q` (matching official Qwen3.5 reference!)
        delta_out, s_final, s_seq = run_gated_delta_recurrence(
            q,
            k,
            v,
            a,
            beta,
            doc_ids=doc_ids,
            l2_norm_qk=True,
            scale_q_by_inv_sqrt_rk=True,
            use_post_read_lift=False,
            return_states=return_trace,
        )
        normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)
        out = self.out_proj(normed)
        if return_trace:
            return out, {
                "q": q,
                "k": k,
                "v": v,
                "z": z,
                "a": a,
                "beta": beta,
                "S_final": s_final,
                "S_states": s_seq,
                "out": out,
            }
        return out


class QwenDeltaSubLayer(nn.Module):
    """Single Qwen3.5/3.8 DeltaNet decoder layer (`1+w` RMSNorm + `linear_attn` + `SwiGLU`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mixer = QwenGatedDeltaNetMixer(cfg)
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_res = self.mixer(xn, doc_ids=doc_ids, return_trace=return_trace)
        if return_trace:
            m_out, m_tr = m_res  # type: ignore[misc]
        else:
            m_out = m_res  # type: ignore[assignment]
            m_tr = None
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert m_tr is not None and f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_tr,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out


class QwenAttnSubLayer(nn.Module):
    """Single Qwen3.5/3.8 Gated Full-Attention decoder layer (`1+w` RMSNorm + partial-RoPE attn + `SwiGLU`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mixer = PositiveNullAnchorPagedAttentionV70(
            cfg.hidden_size,
            cfg.attn_num_q_heads,
            cfg.attn_num_kv_heads,
            cfg.attn_head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            qk_norm_gain_free=False,
            qk_norm_unit_offset=cfg.rmsnorm_unit_offset,
            use_clos3_o_proj=False,
            default_mode="exact",
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_out, m_info = self.mixer(xn, doc_ids=doc_ids, positions=positions, mode="exact", return_trace=return_trace)
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_info,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out


class QwenHybridTeacherBlock(nn.Module):
    """One teacher macro-block: `3x Gated DeltaNet + 1x Partial-RoPE Gated Full Attention`."""

    def __init__(self, cfg: QwenHybridTeacherConfig, macro_idx: int) -> None:
        super().__init__()
        self.macro_idx = int(macro_idx)
        self.deltas = nn.ModuleList([QwenDeltaSubLayer(cfg) for _ in range(cfg.delta_per_macro)])
        self.attn = QwenAttnSubLayer(cfg)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h_in = h
        delta_traces: list[dict[str, Any]] = []
        for d_layer in self.deltas:
            res = d_layer(h, doc_ids=doc_ids, return_trace=return_trace)
            if return_trace:
                h, d_tr = res  # type: ignore[misc]
                delta_traces.append(d_tr)
            else:
                h = res  # type: ignore[assignment]
        a_res = self.attn(h, doc_ids=doc_ids, positions=positions, return_trace=return_trace)
        if return_trace:
            h, a_tr = a_res  # type: ignore[misc]
            return h, {
                "macro_idx": self.macro_idx,
                "h_in": h_in,
                "delta_traces": delta_traces,
                "attn_trace": a_tr,
                "h_out": h,
            }
        return a_res  # type: ignore[return-value]


class QwenHybridTeacher(nn.Module):
    """Clean reference Qwen3.5/3.8 hybrid teacher for Stage 1 (`128->64`) and Stage 2 (`512->256`) validation."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.macro_blocks = nn.ModuleList([QwenHybridTeacherBlock(cfg, m) for m in range(cfg.n_macro_blocks)])
        self.final_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
        if doc_ids is not None and tuple(doc_ids.shape) != tuple(input_ids.shape):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {tuple(input_ids.shape)}")
        if positions is not None and tuple(positions.shape) != tuple(input_ids.shape):
            raise ValueError(f"positions shape {tuple(positions.shape)} != input_ids shape {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        h_embed = h
        macro_traces: list[dict[str, Any]] = []
        for blk in self.macro_blocks:
            res = blk(h, doc_ids=doc_ids, positions=positions, return_trace=return_trace)
            if return_trace:
                h, m_tr = res  # type: ignore[misc]
                macro_traces.append(m_tr)
            else:
                h = res  # type: ignore[assignment]
        h_final_pre = h
        h_final_post = self.final_norm(h)
        logits = self.lm_head(h_final_post)
        if return_trace:
            return logits, {
                "h_embed": h_embed,
                "macro_traces": macro_traces,
                "h_final_pre_norm": h_final_pre,
                "h_final_post_norm": h_final_post,
                "logits": logits,
            }
        return logits

    def forward_with_traces(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _, trace = self.forward(input_ids, doc_ids=doc_ids, positions=positions, return_trace=True)
        return trace  # type: ignore[return-value]


# Alias matching #357
QwenHybridTeacherModel = QwenHybridTeacher


# ============================================================================
# SECTION 7: Canonical Weight Dataclasses & Official HF Qwen3.5/3.8 Adapter
# ============================================================================

@dataclass
class CanonicalDeltaSubLayerWeights:
    """Canonical extracted weights for one Qwen3.5/3.8 Gated DeltaNet decoder layer (`1+w` resolved!)."""

    input_norm_gain: torch.Tensor        # [d_T] effective gain (1 + w already applied!)
    in_proj_qkv: torch.Tensor            # [2*key_dim + value_dim, d_T]
    in_proj_z: torch.Tensor              # [value_dim, d_T]
    in_proj_a: torch.Tensor              # [num_v_heads, d_T]
    in_proj_b: torch.Tensor              # [num_v_heads, d_T]
    conv1d_weight: torch.Tensor          # [2*key_dim + value_dim, 1, conv_kernel_size]
    conv1d_bias: torch.Tensor | None     # optional [2*key_dim + value_dim]
    A_log: torch.Tensor                  # [num_v_heads]
    dt_bias: torch.Tensor                # [num_v_heads]
    norm_weight: torch.Tensor            # [head_v_dim] (RMSNormGated weight)
    out_proj: torch.Tensor               # [d_T, value_dim]
    post_attn_norm_gain: torch.Tensor    # [d_T] effective gain (1 + w already applied!)
    gate_proj: torch.Tensor              # [ffn_size, d_T]
    up_proj: torch.Tensor                # [ffn_size, d_T]
    down_proj: torch.Tensor              # [d_T, ffn_size]


@dataclass
class CanonicalAttnSubLayerWeights:
    """Canonical extracted weights for one Qwen3.5/3.8 Gated Full-Attention layer (`1+w` resolved!)."""

    input_norm_gain: torch.Tensor        # [d_T] effective gain
    q_proj: torch.Tensor                 # [2 * num_q_heads * head_dim, d_T]
    k_proj: torch.Tensor                 # [num_kv_heads * head_dim, d_T]
    v_proj: torch.Tensor                 # [num_kv_heads * head_dim, d_T]
    q_norm_gain: torch.Tensor            # [head_dim] effective gain
    k_norm_gain: torch.Tensor            # [head_dim] effective gain
    o_proj: torch.Tensor                 # [d_T, num_q_heads * head_dim]
    post_attn_norm_gain: torch.Tensor    # [d_T] effective gain
    gate_proj: torch.Tensor              # [ffn_size, d_T]
    up_proj: torch.Tensor                # [ffn_size, d_T]
    down_proj: torch.Tensor              # [d_T, ffn_size]


@dataclass
class CanonicalMacroBlockWeights:
    """Canonical weights for one macro-block (`3x DeltaNet + 1x Gated Full Attention`)."""

    macro_idx: int
    deltas: tuple[CanonicalDeltaSubLayerWeights, ...]
    attn: CanonicalAttnSubLayerWeights


@dataclass
class CanonicalTeacherWeights:
    """Complete canonical teacher weight bundle ready for `atg_transport_v70.py`."""

    config: QwenHybridTeacherConfig
    embed_tokens: torch.Tensor           # [vocab_size, d_T]
    final_norm_gain: torch.Tensor        # [d_T] effective gain (1 + w already applied!)
    lm_head: torch.Tensor                # [vocab_size, d_T]
    macro_blocks: tuple[CanonicalMacroBlockWeights, ...]
    source_format: str                   # "hf_vlm" | "hf_text" | "chord_teacher"


def _resolve_teacher_config(config: QwenHybridTeacherConfig | dict[str, Any]) -> QwenHybridTeacherConfig:
    if isinstance(config, QwenHybridTeacherConfig):
        return config
    if not isinstance(config, dict):
        raise TypeError(f"config must be QwenHybridTeacherConfig or dict, got {type(config).__name__}")
    # Support official HuggingFace Qwen3_5ForConditionalGeneration nested `text_config` dicts!
    tc = dict(config.get("text_config", config))
    if "hidden_act" in tc and tc["hidden_act"] is not None and str(tc["hidden_act"]) != "silu":
        raise ValueError(f"Unsupported hidden_act={tc['hidden_act']!r}; Qwen3.5/3.8 Chord v7.0 requires 'silu'")
    n_layers = int(tc["num_hidden_layers"])
    # Official Qwen3.5/3.8 `full_attention_interval` (default 4 -> 3 DeltaNet + 1 Full Attn)
    interval = int(tc.get("full_attention_interval", 4))
    if interval < 2 or (n_layers % interval != 0):
        raise ValueError(f"num_hidden_layers={n_layers} not divisible by full_attention_interval={interval}")
    if "layer_types" in tc and tc["layer_types"] is not None:
        ltypes = list(tc["layer_types"])
        if len(ltypes) != n_layers:
            raise ValueError(f"layer_types length {len(ltypes)} != num_hidden_layers {n_layers}")
        for idx, lt in enumerate(ltypes):
            exp = "full_attention" if ((idx + 1) % interval == 0) else "linear_attention"
            if lt != exp:
                raise ValueError(f"layer_types[{idx}]={lt!r} != expected {exp!r} for interval={interval}")
    rope_params = tc.get("rope_parameters", {}) if isinstance(tc.get("rope_parameters"), dict) else {}
    return QwenHybridTeacherConfig(
        vocab_size=int(tc["vocab_size"]),
        hidden_size=int(tc["hidden_size"]),
        n_macro_blocks=n_layers // interval,
        delta_per_macro=interval - 1,
        ffn_size=int(tc["intermediate_size"]),
        delta_num_k_heads=int(tc["linear_num_key_heads"]),
        delta_num_v_heads=int(tc["linear_num_value_heads"]),
        delta_head_k_dim=int(tc["linear_key_head_dim"]),
        delta_head_v_dim=int(tc["linear_value_head_dim"]),
        conv_kernel_size=int(tc.get("linear_conv_kernel_dim", 4)),
        attn_num_q_heads=int(tc["num_attention_heads"]),
        attn_num_kv_heads=int(tc["num_key_value_heads"]),
        attn_head_dim=int(tc["head_dim"]),
        partial_rotary_factor=float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
        rope_theta=float(rope_params.get("rope_theta", tc.get("rope_theta", 1.0e7))),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1.0e-6)),
        rmsnorm_unit_offset=bool(tc.get("rmsnorm_unit_offset", True)),
        tie_word_embeddings=bool(tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
    )


def _check_tensor(
    sd: dict[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    if key not in sd:
        raise KeyError(f"Missing required checkpoint tensor {key!r}")
    t = sd[key]
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"Checkpoint entry {key!r} must be a Tensor, got {type(t).__name__}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"Tensor {key!r} has shape {tuple(t.shape)}, expected {expected_shape}")
    if (not t.is_meta) and (not bool(torch.isfinite(t).all().item())):
        raise ValueError(f"Tensor {key!r} contains nonfinite values")
    return t


def _resolve_norm_gain(w: torch.Tensor, unit_offset: bool) -> torch.Tensor:
    """Resolve Qwen3.5/3.8 `1 + w` RMSNorm gain in `>= FP32` (`FP64` if `w.dtype == float64`)."""
    if not unit_offset:
        return w
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    return 1.0 + w.to(dtype=work_dtype)


def _resolve_tied_or_untied_lm_head(
    state_dict: dict[str, torch.Tensor],
    emb: torch.Tensor,
    cfg: QwenHybridTeacherConfig,
) -> torch.Tensor:
    d_t = cfg.hidden_size
    if "lm_head.weight" in state_dict:
        lm_w = _check_tensor(state_dict, "lm_head.weight", (cfg.vocab_size, d_t))
        if cfg.tie_word_embeddings:
            if (not emb.is_meta) and (not lm_w.is_meta):
                if (lm_w.dtype != emb.dtype) or (not bool(torch.equal(lm_w, emb))):
                    raise ValueError(
                        "tie_word_embeddings=True but 'lm_head.weight' does not match 'embed_tokens.weight'"
                    )
            return emb
        return lm_w
    if cfg.tie_word_embeddings:
        return emb
    raise KeyError("Missing 'lm_head.weight' for untied checkpoint (tie_word_embeddings=False)")


def extract_qwen35_or_38_macroblocks(
    state_dict: dict[str, torch.Tensor],
    config: QwenHybridTeacherConfig | dict[str, Any],
) -> CanonicalTeacherWeights:
    """Extract canonical macro-block tensors from EITHER HuggingFace `Qwen3_5ForConditionalGeneration`
    (`Qwen3.5-0.8B` / `Qwen3.8-27B`) OR `QwenHybridTeacher.state_dict()`.

    Resolves Qwen3.5/3.8 `1 + w` RMSNorm gains into explicit multiplicative gains, handles
    tied vs untied `lm_head`, and strictly validates every single tensor shape & finiteness.
    """
    cfg = _resolve_teacher_config(config)
    d_t = cfg.hidden_size
    ffn = cfg.ffn_size
    qkv_dim = 2 * cfg.delta_key_dim + cfg.delta_value_dim
    val_dim = cfg.delta_value_dim
    attn_q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
    attn_kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
    u_off = cfg.rmsnorm_unit_offset

    # Auto-detect checkpoint layout prefix
    if "macro_blocks.0.deltas.0.input_norm.weight" in state_dict:
        src_fmt = "chord_teacher"
        emb = _check_tensor(state_dict, "embed_tokens.weight", (cfg.vocab_size, d_t))
        f_norm = _resolve_norm_gain(_check_tensor(state_dict, "final_norm.weight", (d_t,)), u_off)
        lm_w = _resolve_tied_or_untied_lm_head(state_dict, emb, cfg)
        macros: list[CanonicalMacroBlockWeights] = []
        for m_idx in range(cfg.n_macro_blocks):
            deltas: list[CanonicalDeltaSubLayerWeights] = []
            for j in range(cfg.delta_per_macro):
                pfx = f"macro_blocks.{m_idx}.deltas.{j}"
                cb_key = f"{pfx}.mixer.conv1d.bias"
                cb = _check_tensor(state_dict, cb_key, (qkv_dim,)) if cb_key in state_dict else None
                deltas.append(
                    CanonicalDeltaSubLayerWeights(
                        input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{pfx}.input_norm.weight", (d_t,)), u_off),
                        in_proj_qkv=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_qkv.weight", (qkv_dim, d_t)),
                        in_proj_z=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_z.weight", (val_dim, d_t)),
                        in_proj_a=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_a.weight", (cfg.delta_num_v_heads, d_t)),
                        in_proj_b=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_b.weight", (cfg.delta_num_v_heads, d_t)),
                        conv1d_weight=_check_tensor(state_dict, f"{pfx}.mixer.conv1d.weight", (qkv_dim, 1, cfg.conv_kernel_size)),
                        conv1d_bias=cb,
                        A_log=_check_tensor(state_dict, f"{pfx}.mixer.A_log", (cfg.delta_num_v_heads,)),
                        dt_bias=_check_tensor(state_dict, f"{pfx}.mixer.dt_bias", (cfg.delta_num_v_heads,)),
                        norm_weight=_check_tensor(state_dict, f"{pfx}.mixer.norm.weight", (cfg.delta_head_v_dim,)),
                        out_proj=_check_tensor(state_dict, f"{pfx}.mixer.out_proj.weight", (d_t, val_dim)),
                        post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{pfx}.post_attn_norm.weight", (d_t,)), u_off),
                        gate_proj=_check_tensor(state_dict, f"{pfx}.mlp.gate_proj.weight", (ffn, d_t)),
                        up_proj=_check_tensor(state_dict, f"{pfx}.mlp.up_proj.weight", (ffn, d_t)),
                        down_proj=_check_tensor(state_dict, f"{pfx}.mlp.down_proj.weight", (d_t, ffn)),
                    )
                )
            ap = f"macro_blocks.{m_idx}.attn"
            attn_w = CanonicalAttnSubLayerWeights(
                input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.input_norm.weight", (d_t,)), u_off),
                q_proj=_check_tensor(state_dict, f"{ap}.mixer.q_proj.weight", (2 * attn_q_dim, d_t)),
                k_proj=_check_tensor(state_dict, f"{ap}.mixer.k_proj.weight", (attn_kv_dim, d_t)),
                v_proj=_check_tensor(state_dict, f"{ap}.mixer.v_proj.weight", (attn_kv_dim, d_t)),
                q_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.mixer.q_norm.weight", (cfg.attn_head_dim,)), u_off),
                k_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.mixer.k_norm.weight", (cfg.attn_head_dim,)), u_off),
                o_proj=_check_tensor(state_dict, f"{ap}.mixer.o_proj.weight", (d_t, attn_q_dim)),
                post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.post_attn_norm.weight", (d_t,)), u_off),
                gate_proj=_check_tensor(state_dict, f"{ap}.mlp.gate_proj.weight", (ffn, d_t)),
                up_proj=_check_tensor(state_dict, f"{ap}.mlp.up_proj.weight", (ffn, d_t)),
                down_proj=_check_tensor(state_dict, f"{ap}.mlp.down_proj.weight", (d_t, ffn)),
            )
            macros.append(CanonicalMacroBlockWeights(macro_idx=m_idx, deltas=tuple(deltas), attn=attn_w))
        return CanonicalTeacherWeights(
            config=cfg,
            embed_tokens=emb,
            final_norm_gain=f_norm,
            lm_head=lm_w,
            macro_blocks=tuple(macros),
            source_format=src_fmt,
        )

    # HuggingFace VLM (`model.language_model.*`) or Text (`model.*`) layout
    if "model.language_model.embed_tokens.weight" in state_dict:
        base = "model.language_model"
        src_fmt = "hf_vlm"
    elif "model.embed_tokens.weight" in state_dict:
        base = "model"
        src_fmt = "hf_text"
    else:
        raise KeyError(
            "Unrecognized state_dict layout: expected 'macro_blocks.0.deltas.0.input_norm.weight', "
            "'model.language_model.embed_tokens.weight', or 'model.embed_tokens.weight'"
        )

    # Official HF Qwen3_5RMSNorm ALWAYS uses `1 + w` unit-offset parameterization for ordinary RMSNorms
    # (and direct multiplicative weight for `linear_attn.norm`), matching `export_teacher_to_hf_state_dict` (B9.2)!
    hf_u_off = True
    emb = _check_tensor(state_dict, f"{base}.embed_tokens.weight", (cfg.vocab_size, d_t))
    f_norm = _resolve_norm_gain(_check_tensor(state_dict, f"{base}.norm.weight", (d_t,)), hf_u_off)
    lm_w = _resolve_tied_or_untied_lm_head(state_dict, emb, cfg)

    interval = cfg.delta_per_macro + 1
    macros = []
    for m_idx in range(cfg.n_macro_blocks):
        deltas = []
        for j in range(cfg.delta_per_macro):
            l_idx = m_idx * interval + j
            lp = f"{base}.layers.{l_idx}"
            cb_key = f"{lp}.linear_attn.conv1d.bias"
            cb = _check_tensor(state_dict, cb_key, (qkv_dim,)) if cb_key in state_dict else None
            deltas.append(
                CanonicalDeltaSubLayerWeights(
                    input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{lp}.input_layernorm.weight", (d_t,)), hf_u_off),
                    in_proj_qkv=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_qkv.weight", (qkv_dim, d_t)),
                    in_proj_z=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_z.weight", (val_dim, d_t)),
                    in_proj_a=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_a.weight", (cfg.delta_num_v_heads, d_t)),
                    in_proj_b=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_b.weight", (cfg.delta_num_v_heads, d_t)),
                    conv1d_weight=_check_tensor(state_dict, f"{lp}.linear_attn.conv1d.weight", (qkv_dim, 1, cfg.conv_kernel_size)),
                    conv1d_bias=cb,
                    A_log=_check_tensor(state_dict, f"{lp}.linear_attn.A_log", (cfg.delta_num_v_heads,)),
                    dt_bias=_check_tensor(state_dict, f"{lp}.linear_attn.dt_bias", (cfg.delta_num_v_heads,)),
                    norm_weight=_check_tensor(state_dict, f"{lp}.linear_attn.norm.weight", (cfg.delta_head_v_dim,)),
                    out_proj=_check_tensor(state_dict, f"{lp}.linear_attn.out_proj.weight", (d_t, val_dim)),
                    post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{lp}.post_attention_layernorm.weight", (d_t,)), hf_u_off),
                    gate_proj=_check_tensor(state_dict, f"{lp}.mlp.gate_proj.weight", (ffn, d_t)),
                    up_proj=_check_tensor(state_dict, f"{lp}.mlp.up_proj.weight", (ffn, d_t)),
                    down_proj=_check_tensor(state_dict, f"{lp}.mlp.down_proj.weight", (d_t, ffn)),
                )
            )
        a_idx = m_idx * interval + cfg.delta_per_macro
        ap = f"{base}.layers.{a_idx}"
        attn_w = CanonicalAttnSubLayerWeights(
            input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.input_layernorm.weight", (d_t,)), hf_u_off),
            q_proj=_check_tensor(state_dict, f"{ap}.self_attn.q_proj.weight", (2 * attn_q_dim, d_t)),
            k_proj=_check_tensor(state_dict, f"{ap}.self_attn.k_proj.weight", (attn_kv_dim, d_t)),
            v_proj=_check_tensor(state_dict, f"{ap}.self_attn.v_proj.weight", (attn_kv_dim, d_t)),
            q_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.self_attn.q_norm.weight", (cfg.attn_head_dim,)), hf_u_off),
            k_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.self_attn.k_norm.weight", (cfg.attn_head_dim,)), hf_u_off),
            o_proj=_check_tensor(state_dict, f"{ap}.self_attn.o_proj.weight", (d_t, attn_q_dim)),
            post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.post_attention_layernorm.weight", (d_t,)), hf_u_off),
            gate_proj=_check_tensor(state_dict, f"{ap}.mlp.gate_proj.weight", (ffn, d_t)),
            up_proj=_check_tensor(state_dict, f"{ap}.mlp.up_proj.weight", (ffn, d_t)),
            down_proj=_check_tensor(state_dict, f"{ap}.mlp.down_proj.weight", (d_t, ffn)),
        )
        macros.append(CanonicalMacroBlockWeights(macro_idx=m_idx, deltas=tuple(deltas), attn=attn_w))

    return CanonicalTeacherWeights(
        config=cfg,
        embed_tokens=emb,
        final_norm_gain=f_norm,
        lm_head=lm_w,
        macro_blocks=tuple(macros),
        source_format=src_fmt,
    )


def _export_hf_rmsnorm_weight(norm_mod: RMSNormV70) -> torch.Tensor:
    """Serialize an ordinary RMSNorm into official HF `Qwen3_5RMSNorm` (`1 + w`) convention.

    Official HF `Qwen3_5RMSNorm.forward` always resolves the multiplicative gain in FP32 via
    `(1.0 + self.weight.float())`. For `unit_offset=False` (standard multiplicative gains `g`),
    this helper validates EVERY source dtype (`FP16`/`BF16`/`FP32`/`FP64`) against live HF's
    actual FP32 `1.0 + offset.float()` evaluation, keeping `FP32` offsets when a reduced-precision
    cast would lose gain fidelity, and raising `ValueError` if HF's FP32 `1 + w.float()` would
    erase a nonzero gain or incur > `1e-3` relative error (B9).

    Loading note: when reduced-precision (`FP16`/`BF16`) standard gains are promoted to `FP32`
    offsets, retain `FP32` storage for those norm parameters in the destination HF model; casting
    such offsets back down to `BF16` will round `-0.999` to `-1.0` and erase the effective gain.
    While all `FP16` subnormals (`±k * 2^-24`) widen bit-exactly to `FP32`, `1.0 + w` is asymmetric
    around `-1.0` (`ulp` is `2^-24` just above `-1.0` vs `2^-23` just below `-1.0`), so tiny odd
    negative `FP16` subnormal standard gains whose `1 + (g - 1)` error exceeds `1e-3` are rejected.
    """
    if norm_mod.weight is None:
        return torch.zeros(norm_mod.dim, dtype=torch.float32)
    w = norm_mod.weight.detach()
    if not bool(torch.isfinite(w).all().item()):
        raise ValueError("Cannot export nonfinite RMSNorm weight to HF state_dict")
    if norm_mod.unit_offset:
        return w.clone()
    # Flush-independent IEEE-754 bit check BEFORE float conversion so stored subnormals cannot be erased (B9)!
    if _has_ieee_subnormal_or_nonfinite(w):
        raise ValueError(
            "Standard-gain RMSNorm weight contains flushable IEEE subnormal or nonfinite values "
            "that cannot be losslessly converted to HF FP32 `1 + w.float()` parameterization"
        )

    w_f64 = w.double()
    w_f32 = w.float()
    w_off_f32 = w_f32 - 1.0
    if not bool(torch.isfinite(w_off_f32).all().item()):
        raise ValueError("Standard-gain RMSNorm weight overflows HF FP32 1+w offset conversion")

    if w.dtype in (torch.float16, torch.bfloat16):
        w_off_cast = w_off_f32.to(dtype=w.dtype)
        candidate = w_off_cast if bool(torch.equal(1.0 + w_off_cast.float(), w_f32)) else w_off_f32
    elif w.dtype == torch.float32:
        candidate = w_off_f32
    else:
        candidate = w_f64 - 1.0
        if not bool(torch.isfinite(candidate).all().item()):
            raise ValueError("Standard-gain RMSNorm weight overflows HF 1+w offset conversion")

    # Validate EVERY source dtype against live HF's actual FP32 evaluation `1.0 + candidate.float()` (B9)!
    cand_f32 = candidate.float()
    if not bool(torch.isfinite(cand_f32).all().item()):
        raise ValueError("Exported HF 1+w offset overflows live HF FP32 evaluation")
    hf_eff_gain = (1.0 + cand_f32).double()
    erased_nonzero = bool(((w_f64 != 0.0) & (hf_eff_gain == 0.0)).any().item())
    bad_rel = bool(((hf_eff_gain - w_f64).abs() > 1.0e-3 * w_f64.abs()).any().item())
    if erased_nonzero or bad_rel:
        raise ValueError(
            "Standard-gain RMSNorm weight cannot be converted to HF FP32 `1 + w.float()` "
            "parameterization without erasing nonzero gain or exceeding 1e-3 relative gain error"
        )
    return candidate


def export_teacher_to_hf_state_dict(
    teacher: QwenHybridTeacher,
    *,
    vlm_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    """Export a `QwenHybridTeacher` into the language-backbone + LM-head `state_dict` of official
    HuggingFace `Qwen3_5ForConditionalGeneration` (converting standard-gain ordinary RMSNorms to
    HF's `w_hf = g_effective - 1` parameterization while keeping `linear_attn.norm` direct).

    Note: when exporting reduced-precision (`FP16`/`BF16`) teachers with small standard gains
    (`rmsnorm_unit_offset=False`), converted norm offsets may be stored in `FP32` to preserve
    effective gain fidelity under HF's `1 + w.float()`; load into an `FP32` HF model (or keep
    those norm weights in `FP32`) rather than casting them back down to `BF16`.
    """
    cfg = teacher.cfg
    base = "model.language_model" if vlm_prefix else "model"
    sd: dict[str, torch.Tensor] = {
        f"{base}.embed_tokens.weight": teacher.embed_tokens.weight.detach().clone(),
        f"{base}.norm.weight": _export_hf_rmsnorm_weight(teacher.final_norm),
    }
    if not cfg.tie_word_embeddings:
        sd["lm_head.weight"] = teacher.lm_head.weight.detach().clone()
    interval = cfg.delta_per_macro + 1
    for m_idx, blk in enumerate(teacher.macro_blocks):
        for j, dl in enumerate(blk.deltas):
            lp = f"{base}.layers.{m_idx * interval + j}"
            sd[f"{lp}.input_layernorm.weight"] = _export_hf_rmsnorm_weight(dl.input_norm)
            sd[f"{lp}.linear_attn.in_proj_qkv.weight"] = dl.mixer.in_proj_qkv.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_z.weight"] = dl.mixer.in_proj_z.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_a.weight"] = dl.mixer.in_proj_a.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_b.weight"] = dl.mixer.in_proj_b.weight.detach().clone()
            sd[f"{lp}.linear_attn.conv1d.weight"] = dl.mixer.conv1d.weight.detach().clone()
            if dl.mixer.conv1d.bias is not None:
                sd[f"{lp}.linear_attn.conv1d.bias"] = dl.mixer.conv1d.bias.detach().clone()
            sd[f"{lp}.linear_attn.A_log"] = dl.mixer.A_log.detach().clone()
            sd[f"{lp}.linear_attn.dt_bias"] = dl.mixer.dt_bias.detach().clone()
            sd[f"{lp}.linear_attn.norm.weight"] = dl.mixer.norm.weight.detach().clone()
            sd[f"{lp}.linear_attn.out_proj.weight"] = dl.mixer.out_proj.weight.detach().clone()
            sd[f"{lp}.post_attention_layernorm.weight"] = _export_hf_rmsnorm_weight(dl.post_attn_norm)
            sd[f"{lp}.mlp.gate_proj.weight"] = dl.mlp.gate_proj.weight.detach().clone()
            sd[f"{lp}.mlp.up_proj.weight"] = dl.mlp.up_proj.weight.detach().clone()
            sd[f"{lp}.mlp.down_proj.weight"] = dl.mlp.down_proj.weight.detach().clone()
        ap = f"{base}.layers.{m_idx * interval + cfg.delta_per_macro}"
        al = blk.attn
        sd[f"{ap}.input_layernorm.weight"] = _export_hf_rmsnorm_weight(al.input_norm)
        sd[f"{ap}.self_attn.q_proj.weight"] = al.mixer.q_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.k_proj.weight"] = al.mixer.k_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.v_proj.weight"] = al.mixer.v_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.q_norm.weight"] = _export_hf_rmsnorm_weight(al.mixer.q_norm)
        sd[f"{ap}.self_attn.k_norm.weight"] = _export_hf_rmsnorm_weight(al.mixer.k_norm)
        sd[f"{ap}.self_attn.o_proj.weight"] = al.mixer.o_proj.weight.detach().clone()
        sd[f"{ap}.post_attention_layernorm.weight"] = _export_hf_rmsnorm_weight(al.post_attn_norm)
        sd[f"{ap}.mlp.gate_proj.weight"] = al.mlp.gate_proj.weight.detach().clone()
        sd[f"{ap}.mlp.up_proj.weight"] = al.mlp.up_proj.weight.detach().clone()
        sd[f"{ap}.mlp.down_proj.weight"] = al.mlp.down_proj.weight.detach().clone()
    return sd


def expected_hf_qwen_tensor_shapes(
    config: QwenHybridTeacherConfig | dict[str, Any],
    *,
    vlm_prefix: bool = True,
) -> dict[str, tuple[int, ...]]:
    """Return the exact HuggingFace language-backbone + LM-head serialized `state_dict` key -> shape
    schema for ANY Qwen3.5/3.8 config (excludes vision encoder and MTP auxiliary heads; usable for
    zero-RAM schema verification of full `Qwen3.5-0.8B` and `Qwen3.8-27B` configs!).
    """
    cfg = _resolve_teacher_config(config)
    base = "model.language_model" if vlm_prefix else "model"
    d_t = cfg.hidden_size
    ffn = cfg.ffn_size
    qkv_dim = 2 * cfg.delta_key_dim + cfg.delta_value_dim
    val_dim = cfg.delta_value_dim
    attn_q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
    attn_kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
    shapes: dict[str, tuple[int, ...]] = {
        f"{base}.embed_tokens.weight": (cfg.vocab_size, d_t),
        f"{base}.norm.weight": (d_t,),
    }
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab_size, d_t)
    interval = cfg.delta_per_macro + 1
    for m_idx in range(cfg.n_macro_blocks):
        for j in range(cfg.delta_per_macro):
            lp = f"{base}.layers.{m_idx * interval + j}"
            shapes.update({
                f"{lp}.input_layernorm.weight": (d_t,),
                f"{lp}.linear_attn.in_proj_qkv.weight": (qkv_dim, d_t),
                f"{lp}.linear_attn.in_proj_z.weight": (val_dim, d_t),
                f"{lp}.linear_attn.in_proj_a.weight": (cfg.delta_num_v_heads, d_t),
                f"{lp}.linear_attn.in_proj_b.weight": (cfg.delta_num_v_heads, d_t),
                f"{lp}.linear_attn.conv1d.weight": (qkv_dim, 1, cfg.conv_kernel_size),
                f"{lp}.linear_attn.A_log": (cfg.delta_num_v_heads,),
                f"{lp}.linear_attn.dt_bias": (cfg.delta_num_v_heads,),
                f"{lp}.linear_attn.norm.weight": (cfg.delta_head_v_dim,),
                f"{lp}.linear_attn.out_proj.weight": (d_t, val_dim),
                f"{lp}.post_attention_layernorm.weight": (d_t,),
                f"{lp}.mlp.gate_proj.weight": (ffn, d_t),
                f"{lp}.mlp.up_proj.weight": (ffn, d_t),
                f"{lp}.mlp.down_proj.weight": (d_t, ffn),
            })
        ap = f"{base}.layers.{m_idx * interval + cfg.delta_per_macro}"
        shapes.update({
            f"{ap}.input_layernorm.weight": (d_t,),
            f"{ap}.self_attn.q_proj.weight": (2 * attn_q_dim, d_t),
            f"{ap}.self_attn.k_proj.weight": (attn_kv_dim, d_t),
            f"{ap}.self_attn.v_proj.weight": (attn_kv_dim, d_t),
            f"{ap}.self_attn.q_norm.weight": (cfg.attn_head_dim,),
            f"{ap}.self_attn.k_norm.weight": (cfg.attn_head_dim,),
            f"{ap}.self_attn.o_proj.weight": (d_t, attn_q_dim),
            f"{ap}.post_attention_layernorm.weight": (d_t,),
            f"{ap}.mlp.gate_proj.weight": (ffn, d_t),
            f"{ap}.mlp.up_proj.weight": (ffn, d_t),
            f"{ap}.mlp.down_proj.weight": (d_t, ffn),
        })
    return shapes


def count_parameters(module: nn.Module) -> int:
    """Count unique trainable parameters (handling tied embeddings cleanly)."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += int(p.numel())
    return total


# ============================================================================
# SECTION 8: Comprehensive Self-Test (`-B -Werror`, FP64 Exactness + Schema)
# ============================================================================

def _max_err_nan_prop(a: float, b: float) -> float:
    """NaN-propagating maximum for self-test error aggregation (never swallows NaN, A9!)."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _assert_finite_le(val: float, bound: float, label: str) -> None:
    if (not math.isfinite(val)) or (not math.isfinite(bound)) or (val > bound):
        raise AssertionError(f"{label}: got {val!r}, expected finite <= {bound!r}")


def _assert_raises(exc_type: type[BaseException], fn: Any, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} to be raised")


def self_test() -> dict[str, Any]:
    torch.manual_seed(20260701)

    # 0. Self-test helper sanity: NaN propagation must never be swallowed (A9)
    if not math.isnan(_max_err_nan_prop(0.0, float("nan"))) or not math.isnan(_max_err_nan_prop(float("nan"), 0.0)):
        raise AssertionError("A9 _max_err_nan_prop failed to propagate NaN")
    _assert_raises(AssertionError, lambda: _assert_finite_le(float("nan"), 1.0, "nan-check"), "A9 _assert_finite_le NaN")

    # 1. Exact FP64 Clos-3 Lean `closDense` identity (square & rectangular) + transactional & aliased set_factors (B12)
    clos_max_err = 0.0
    for in_f, out_f, b_fac, a_mid in ((4, 4, 2, 2), (64, 64, 8, 8), (64, 96, 8, 6), (96, 64, 8, 10)):
        c3 = Clos3LinearV70(in_f, out_f, b=b_fac, a_mid=a_mid, bias=True).double()
        x = torch.randn(3, 5, in_f, dtype=torch.float64)
        y_fac = c3(x)
        w_dense = c3.to_dense()
        y_ref = x @ w_dense.T + c3.bias
        err = float((y_fac - y_ref).abs().max().item())
        clos_max_err = _max_err_nan_prop(clos_max_err, err)
        for i in range(b_fac):
            for j in range(b_fac):
                blk = w_dense[i * c3.a_out : (i + 1) * c3.a_out, j * c3.a_in : (j + 1) * c3.a_in]
                blk_ref = c3.b3[i] @ torch.diag(c3.b2[:, i, j]) @ c3.b1[j]
                clos_max_err = _max_err_nan_prop(clos_max_err, float((blk - blk_ref).abs().max().item()))
    _assert_finite_le(clos_max_err, 1.0e-13, "Clos3LinearV70 FP64 mismatch")
    c3_fp16 = Clos3LinearV70(4, 4, b=2, a_mid=2, bias=False).half()
    b1_orig = c3_fp16.b1.detach().clone()
    _assert_raises(
        ValueError,
        lambda: c3_fp16.set_factors(
            torch.ones_like(c3_fp16.b1, dtype=torch.float32),
            torch.full_like(c3_fp16.b2, 1.0e5, dtype=torch.float32),
            torch.ones_like(c3_fp16.b3, dtype=torch.float32),
        ),
        "Clos3LinearV70 transactional FP16 overflow rejection",
    )
    if not torch.equal(c3_fp16.b1, b1_orig):
        raise AssertionError("Clos3LinearV70.set_factors mutated b1 before failing validation")
    # B12: Aliased factor swap `set_factors(b3, b2, b1)` & overlapping transposed view `b2.transpose(0, 1)`
    c3_al = Clos3LinearV70(4, 4, b=2, a_mid=2, bias=False)
    with torch.no_grad():
        c3_al.b1.fill_(1.0)
        c3_al.b2.copy_(torch.arange(8, dtype=torch.float32).view(2, 2, 2))
        c3_al.b3.fill_(3.0)
    b2_before_t = c3_al.b2.detach().clone()
    c3_al.set_factors(c3_al.b3, c3_al.b2, c3_al.b1)
    if not (torch.equal(c3_al.b1, torch.full_like(c3_al.b1, 3.0)) and torch.equal(c3_al.b3, torch.ones_like(c3_al.b3))):
        raise AssertionError("B12 Clos3LinearV70.set_factors(b3, b2, b1) corrupted aliased swap")
    c3_al.set_factors(c3_al.b1, c3_al.b2.transpose(0, 1), c3_al.b3)
    if not torch.equal(c3_al.b2, b2_before_t.transpose(0, 1)):
        raise AssertionError("B12 Clos3LinearV70.set_factors with b2.transpose(0, 1) failed")

    # 2. Exact FP64 pre->post-read Delta lift (asymmetric r_k != r_v) + B5/B6 HF Delta & CPU FP16 autocast checks
    bsz, seqlen, h_k, h_v, r_k, r_v = 2, 12, 2, 4, 7, 11
    q_d = torch.randn(bsz, seqlen, h_k, r_k, dtype=torch.float64)
    k_d = torch.randn(bsz, seqlen, h_k, r_k, dtype=torch.float64)
    v_d = torch.randn(bsz, seqlen, h_v, r_v, dtype=torch.float64)
    a_d = torch.rand(bsz, seqlen, h_v, dtype=torch.float64) * 0.8 + 0.1
    b_d = torch.rand(bsz, seqlen, h_v, dtype=torch.float64) * 0.8 + 0.1
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2], [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
    out_lift, s_lift, _ = run_gated_delta_recurrence(
        q_d, k_d, v_d, a_d, b_d, doc_ids=doc_ids, l2_norm_qk=True, use_post_read_lift=True
    )
    out_direct, s_direct, _ = run_gated_delta_recurrence(
        q_d, k_d, v_d, a_d, b_d, doc_ids=doc_ids, l2_norm_qk=True, use_post_read_lift=False
    )
    delta_lift_err = _max_err_nan_prop(
        float((out_lift - out_direct).abs().max().item()),
        float((s_lift - s_direct).abs().max().item()),
    )
    _assert_finite_le(delta_lift_err, 1.0e-13, "Delta pre->post-read lift FP64 drift")

    # B6: FP64 fixed eps=1e-6, FP16 q=300 overflow immunity, FP16 zero-q finite grad, l2_norm_qk=False scaling,
    #     AND CPU FP16 autocast immunity (q=k=[e1, e2, e1+e2], v=[60000, 60000, 1], beta=0.95 -> ~2008)!
    q_tiny = torch.tensor([[[[1.0e-5, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    v_unit = torch.ones((1, 1, 1, 4), dtype=torch.float64)
    a_one = torch.ones((1, 1, 1), dtype=torch.float64)
    b_half = torch.full((1, 1, 1), 0.5, dtype=torch.float64)
    out_tiny, _, _ = run_gated_delta_recurrence(q_tiny, q_tiny, v_unit, a_one, b_half, l2_norm_qk=True)
    _assert_finite_le(abs(float(out_tiny[0, 0, 0, 0].item()) - 2.4997500249975e-5), 1.0e-12, "B6 FP64 fixed eps=1e-6")
    q_big16 = torch.tensor([[[[300.0, 0.0, 0.0, 0.0]]]], dtype=torch.float16)
    out_big16, _, _ = run_gated_delta_recurrence(
        q_big16, q_big16, v_unit.half(), a_one.half(), b_half.half(), l2_norm_qk=True
    )
    _assert_finite_le(abs(float(out_big16[0, 0, 0, 0].item()) - 0.25), 1.0e-3, "B6 FP16 q=300 overflow immunity")
    q_z16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    out_z16, _, _ = run_gated_delta_recurrence(
        q_z16, torch.ones((1, 1, 1, 4), dtype=torch.float16), v_unit.half(), a_one.half(), b_half.half()
    )
    out_z16.sum().backward()
    if q_z16.grad is None or not bool(torch.isfinite(q_z16.grad).all().item()):
        raise AssertionError("B6 FP16 zero-query Delta backward produced nonfinite grad")
    q_e0 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    out_unnorm, _, _ = run_gated_delta_recurrence(
        q_e0, q_e0, v_unit, a_one, b_half, l2_norm_qk=False, scale_q_by_inv_sqrt_rk=True
    )
    _assert_finite_le(abs(float(out_unnorm[0, 0, 0, 0].item()) - 0.25), 1.0e-14, "B6 l2_norm_qk=False 1/sqrt(r_k) scale")
    # B6 CPU FP16 autocast regression: direct & lifted paths must both produce finite state and ~2008!
    q_ac = torch.tensor(
        [[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[1.0, 1.0, 0.0, 0.0]]]], dtype=torch.float16
    )
    v_ac = torch.tensor(
        [[[[60000.0] * 4], [[60000.0] * 4], [[1.0] * 4]]], dtype=torch.float16
    )
    a_ac = torch.ones((1, 3, 1), dtype=torch.float16)
    b_ac = torch.full((1, 3, 1), 0.95, dtype=torch.float16)
    out_ac_ref, _, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=False)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        out_ac_dir, s_ac_dir, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=False)
        out_ac_lft, s_ac_lft, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=True)
    if not (bool(torch.isfinite(s_ac_dir).all().item()) and bool(torch.isfinite(s_ac_lft).all().item())):
        raise AssertionError("B6 CPU FP16 autocast Delta recurrence produced nonfinite state")
    _assert_finite_le(abs(float(out_ac_dir[0, 2, 0, 0].float().item()) - 2008.0), 4.0, "B6 autocast direct ~2008")
    _assert_finite_le(abs(float(out_ac_lft[0, 2, 0, 0].float().item()) - 2008.0), 4.0, "B6 autocast lifted ~2008")
    _assert_finite_le(
        float((out_ac_dir.float() - out_ac_ref.float()).abs().max().item()), 1.0e-3, "B6 autocast direct vs ref"
    )
    _assert_finite_le(
        float((out_ac_lft.float() - out_ac_ref.float()).abs().max().item()), 1.0e-3, "B6 autocast lifted vs ref"
    )
    # B6.1 & B6.2: Mixed FP32-weight/FP16-or-BF16-act autocast + FP16 in_proj_a overflow + standalone lift FP16 promotion!
    b6_cfg = QwenHybridTeacherConfig(
        vocab_size=16, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=4, delta_head_v_dim=4,
        attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8,
    )
    b6_qwen = QwenGatedDeltaNetMixer(b6_cfg)
    b6_chord = ChordV70DeltaBank(
        hidden_size=16, num_k_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=4,
        use_clos3_out=False, use_oscillatory_rope=False,
    )
    for dt_ac in (torch.float16, torch.bfloat16):
        x_mix = torch.randn(1, 3, 16, dtype=dt_ac)
        with torch.amp.autocast(device_type="cpu", dtype=dt_ac):
            y_qm = b6_qwen(x_mix)
            y_cm = b6_chord(x_mix)
        if not (bool(torch.isfinite(y_qm).all().item()) and bool(torch.isfinite(y_cm).all().item())):
            raise AssertionError(f"B6.1 mixed-dtype autocast {dt_ac} produced nonfinite mixer output")
    exp_b62_decay = math.exp(-math.exp(-12.0) * math.log1p(math.exp(80000.0)) if 80000.0 < 50.0 else -math.exp(-12.0) * 80000.0)
    for mod_b62 in (b6_qwen.half(), b6_chord.half()):
        with torch.no_grad():
            mod_b62.in_proj_a.weight.fill_(5000.0)
            mod_b62.A_log.fill_(-12.0)
            mod_b62.dt_bias.zero_()
        _, tr_b62 = mod_b62(torch.ones((1, 2, 16), dtype=torch.float16), return_trace=True)
        _assert_finite_le(abs(float(tr_b62["a"][0, 0, 0].item()) - exp_b62_decay), 1.0e-4, "B6.2 FP16 in_proj_a overflow")
    # Standalone delta_post_read_from_pre_read FP16 intermediate overflow immunity:
    # s_pre @ k = 40000 + 40000 = 80000 (overflows FP16!), while v - a*b = 40000 - 80000 = -40000 & kq = 0.5 -> finite FP16!
    s_l16 = torch.tensor([[[[40000.0, 40000.0], [0.0, 0.0]]]], dtype=torch.float16)
    k_l16 = torch.tensor([[[1.0, 1.0]]], dtype=torch.float16)
    q_l16 = torch.tensor([[[0.5, 0.0]]], dtype=torch.float16)
    v_l16 = torch.tensor([[[40000.0, 0.0]]], dtype=torch.float16)
    a_l16 = torch.ones((1, 1), dtype=torch.float16)
    b_l16 = torch.full((1, 1), 0.5, dtype=torch.float16)
    r_p16, s_p16, _, _ = delta_post_read_from_pre_read(a_l16, b_l16, k_l16, q_l16, v_l16, s_l16)
    if not (bool(torch.isfinite(r_p16).all().item()) and bool(torch.isfinite(s_p16).all().item())):
        raise AssertionError("B6.2 standalone delta_post_read_from_pre_read overflowed FP16 intermediate")
    _assert_finite_le(abs(float(r_p16[0, 0, 0].float().item()) - 10000.0), 16.0, "B6.2 standalone lift FP16 value")
    # B5: Unclamped A_log=12, dt_bias=-12 decay matches HF exp(-exp(12)*softplus(-12)) = 0.3678805713
    b5_cfg = QwenHybridTeacherConfig(
        vocab_size=16, hidden_size=8, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=4, delta_head_v_dim=4,
        attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8,
    )
    b5_mix = QwenGatedDeltaNetMixer(b5_cfg)
    with torch.no_grad():
        b5_mix.in_proj_a.weight.zero_()
        b5_mix.A_log.fill_(12.0)
        b5_mix.dt_bias.fill_(-12.0)
    _, b5_tr = b5_mix(torch.randn(1, 2, 8), return_trace=True)
    exp_a_hf = math.exp(-math.exp(12.0) * math.log1p(math.exp(-12.0)))
    _assert_finite_le(abs(float(b5_tr["a"][0, 0, 0].item()) - exp_a_hf), 1.0e-5, "B5 unclamped A_log=12 decay")

    # 3. Exact FP64 `conj3` SiLU depthwise conv + B11 FP16/BF16 cancellation immunity + A6 live third branch
    conv_c = 16
    x_c = torch.randn(bsz, seqlen, conv_c, dtype=torch.float64)
    w_c1d = torch.randn(conv_c, 1, 4, dtype=torch.float64)
    b_c1d = torch.randn(conv_c, dtype=torch.float64)
    conj_conv = SegConjConv4SiLU(conv_c, kernel_size=4).double()
    conj_conv.load_from_silu_conv1d(w_c1d, b_c1d)
    y_conj = conj_conv(x_c, doc_ids=doc_ids)
    y_silu = F.silu(doc_masked_causal_conv1d(x_c, w_c1d, b_c1d, doc_ids=doc_ids))
    conj_silu_err = float((y_conj - y_silu).abs().max().item())
    _assert_finite_le(conj_silu_err, 1.0e-13, "SegConjConv4SiLU FP64 drift vs SiLU(conv1d)")
    for dt_c in (torch.float16, torch.bfloat16):
        cc_low = SegConjConv4SiLU(4, kernel_size=4).to(dt_c)
        x_neg = torch.full((1, 2, 4), -10.0, dtype=dt_c, requires_grad=True)
        y_neg = cc_low(x_neg)
        y_ref_neg = F.silu(x_neg.float()).to(dt_c)
        _assert_finite_le(float((y_neg.float() - y_ref_neg.float()).abs().max().item()), 1.0e-4, f"B11 {dt_c} SiLU(-10)")
        y_neg.sum().backward()
        if x_neg.grad is None or not bool(torch.isfinite(x_neg.grad).all().item()) or float(x_neg.grad.abs().max().item()) == 0.0:
            raise AssertionError(f"B11 {dt_c} SegConjConv4SiLU(-10) collapsed or nonfinite grad")
        if cc_low.m3.grad is None or (not bool(torch.isfinite(cc_low.m3.grad).all().item())) or float(cc_low.m3.grad.abs().max().item()) == 0.0:
            raise AssertionError(f"A6/A9 {dt_c} SegConjConv4SiLU default init had nonfinite or zero m3 grad")

    # 4. Exact FP64 Positive-Null Anchor + B7 Autocast/FP-Certs + B1 Reciprocal Secant + B2 Sound FP Certs + B3/B4/A8!
    attn_mod = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="anchor_exact",
        window_size=4, page_size=4, secant_rank=4, page_open_tol=None,
    ).double()
    x_a = torch.randn(2, 16, 32, dtype=torch.float64)
    doc_a = torch.tensor([[0] * 10 + [1] * 6, [0] * 16], dtype=torch.long)
    y_exact, cert_exact_a = attn_mod(x_a, doc_ids=doc_a, mode="exact")
    y_anchor, cert_anchor_a = attn_mod(x_a, doc_ids=doc_a, mode="anchor_exact")
    anchor_exact_err = float((y_exact - y_anchor).abs().max().item())
    _assert_finite_le(anchor_exact_err, 1.0e-13, "Positive-null anchor FP64 drift vs exact softmax")
    for lbl_c, cd_c in (("exact", cert_exact_a), ("anchor_exact", cert_anchor_a)):
        if float(cd_c["eps_r_analytical_max"]) != 0.0 or not bool(cd_c["all_certified"]):
            raise AssertionError(f"B7 {lbl_c} cert fields invalid: {cd_c}")
        if not (math.isfinite(float(cd_c["eps_r_fp_max"])) and float(cd_c["eps_r_fp_max"]) > 0.0):
            raise AssertionError(f"B7 {lbl_c} failed to report positive FP rounding enclosure: {cd_c}")

    # Explicit shift-invariance check for centered page covariance C'_c = C_c
    kp = torch.randn(8, 8, dtype=torch.float64)
    vp = torch.randn(8, 8, dtype=torch.float64)
    v_anc = torch.randn(8, dtype=torch.float64)
    cov_orig = (vp - vp.mean(0, keepdim=True)).T @ (kp - kp.mean(0, keepdim=True))
    vp_shift = vp - v_anc.unsqueeze(0)
    cov_shift = (vp_shift - vp_shift.mean(0, keepdim=True)).T @ (kp - kp.mean(0, keepdim=True))
    cov_shift_err = float((cov_orig - cov_shift).abs().max().item())
    _assert_finite_le(cov_shift_err, 1.0e-13, "Anchor page covariance shift-invariance drift")

    # B7: Anchor-exact cancellation (v=[1, 1e16]) + CPU FP16 autocast public exact/anchor_exact tests
    attn_1d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    ).double()
    q_b7 = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float64)
    k_b7 = torch.tensor([[[[0.0]], [[-100.0]]]], dtype=torch.float64)
    v_b7 = torch.tensor([[[[1.0]], [[1.0e16]]]], dtype=torch.float64)
    r_b7_anc, _ = attn_1d._compute_anchor_exact(q_b7, k_b7, v_b7, None)
    _assert_finite_le(abs(float(r_b7_anc[0, 1, 0, 0].item()) - 1.0), 1.0e-12, "B7 anchor_exact v=[1,1e16] cancellation")
    # CPU FP16 autocast public forward: v=[40000,40000,40000] & v=[40000,1,-40000] (zero scores)
    attn_b7_1d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=1, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="anchor_exact", window_size=1, page_size=2, secant_rank=0,
    )
    with torch.no_grad():
        attn_b7_1d.q_proj.weight.zero_()
        attn_b7_1d.k_proj.weight.zero_()
        attn_b7_1d.v_proj.weight.fill_(1.0)
        attn_b7_1d.o_proj.weight.fill_(1.0)
    x_40k_all = torch.tensor([[[40000.0], [40000.0], [40000.0]]], dtype=torch.float16)
    x_40k_can = torch.tensor([[[40000.0], [1.0], [-40000.0]]], dtype=torch.float16)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        _, tr_40k_ex = attn_b7_1d(x_40k_all, mode="exact", return_trace=True)
        _, tr_40k_an = attn_b7_1d(x_40k_all, mode="anchor_exact", return_trace=True)
        _, tr_can_ex = attn_b7_1d(x_40k_can, mode="exact", return_trace=True)
        _, tr_can_an = attn_b7_1d(x_40k_can, mode="anchor_exact", return_trace=True)
    for lbl_40, tr_40, tgt_40, tol_40 in (
        ("B7 autocast exact 40k", tr_40k_ex, 40000.0, 16.0),
        ("B7 autocast anchor 40k", tr_40k_an, 40000.0, 16.0),
        ("B7 autocast exact 40k/1/-40k", tr_can_ex, 1.0 / 3.0, 1.0e-3),
        ("B7 autocast anchor 40k/1/-40k", tr_can_an, 1.0 / 3.0, 1.0e-3),
    ):
        val_40 = float(tr_40["attn_out"][0, 2, 0, 0].float().item())
        _assert_finite_le(abs(val_40 - tgt_40), tol_40, lbl_40)
        _assert_finite_le(abs(val_40 - tgt_40), float(tr_40["cert"]["eps_r_max"]), f"{lbl_40} fp cert")
        if not bool(tr_40["cert"]["all_certified"]):
            raise AssertionError(f"{lbl_40} unexpectedly uncertified: {tr_40['cert']}")
    # CPU FP16 autocast score-formation counterexample: q_last=(128,1,0,0), k1=(128,1,0,0), k2=(128,-1,0,0)
    attn_b7_4d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="anchor_exact", window_size=1, page_size=1, secant_rank=0,
    )
    q_sc16 = torch.tensor([[[[128.0, 1.0, 0.0, 0.0]], [[128.0, 1.0, 0.0, 0.0]]]], dtype=torch.float16)
    k_sc16 = torch.tensor([[[[128.0, 1.0, 0.0, 0.0]], [[128.0, -1.0, 0.0, 0.0]]]], dtype=torch.float16)
    v_sc16 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float16)
    exact_b7_sc = math.e / (math.e + 1.0)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        r_sc16_an, cert_sc16_an = attn_b7_4d._compute_anchor_exact(q_sc16, k_sc16, v_sc16, None)
    _assert_finite_le(abs(float(r_sc16_an[0, 1, 0, 0].float().item()) - exact_b7_sc), 2.0e-3, "B7 autocast score 128")
    _assert_finite_le(
        abs(float(r_sc16_an[0, 1, 0, 0].double().item()) - exact_b7_sc),
        float(cert_sc16_an["eps_r_max"]),
        "B7 autocast score 128 fp cert",
    )

    # B1: Exact 1D symmetric-ball secant + reciprocal-scaled L=2^650 counterexample (no radius underflow!)
    q_b1 = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float64)
    k_b1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    v_b1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    r_b1_sec, cert_b1 = attn_1d._compute_paged_secant(q_b1, k_b1, v_b1, None)
    r_b1_ex, _ = attn_1d._compute_anchor_exact(q_b1, k_b1, v_b1, None)
    b1_ref_val = (math.e - math.exp(-1.0)) / (math.e + 1.0 + math.exp(-1.0))  # 0.5752103826044414
    secant_b1_err = abs(float(r_b1_sec[0, 2, 0, 0].item()) - b1_ref_val)
    _assert_finite_le(secant_b1_err, 1.0e-15, "B1 Lean symmetric-ball secant 1D exact identity")
    _assert_finite_le(float((r_b1_sec - r_b1_ex).norm(dim=-1).max().item()), float(cert_b1["eps_r_max"]), "B1 cert check")
    # B1 Reciprocal scaling: L = 2**650, q=[0,0,L], k=[-1/L, 1/L, 0], v=[-1,1,0], tol=1e-10
    big_l = 2.0 ** 650
    attn_b1_l = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=1, page_open_tol=1.0e-10,
    ).double()
    q_b1l = torch.tensor([[[[0.0]], [[0.0]], [[big_l]]]], dtype=torch.float64)
    k_b1l = torch.tensor([[[[-1.0 / big_l]], [[1.0 / big_l]], [[0.0]]]], dtype=torch.float64)
    r_b1l, cert_b1l = attn_b1_l._compute_paged_secant(q_b1l, k_b1l, v_b1, None)
    b1l_err = abs(float(r_b1l[0, 2, 0, 0].item()) - b1_ref_val)
    _assert_finite_le(b1l_err, 1.0e-14, "B1 reciprocal L=2^650 secant exactness")
    _assert_finite_le(b1l_err, float(cert_b1l["eps_r_max"]), "B1 reciprocal L=2^650 cert soundness")
    if not (bool(cert_b1l["all_certified"]) and bool(cert_b1l["tol_satisfied"])):
        raise AssertionError(f"B1 reciprocal L=2^650 failed certification/tol: {cert_b1l}")

    # Independent Lean symmetric-ball secant reference across rank=0, 2, 4 + A8 ZERO SVD/svdvals at rank=0!
    q_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    k_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    v_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    secant_indep_ref_err = 0.0
    for rk_test in (0, 2, 4):
        am_rk = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=2, page_size=5, secant_rank=rk_test,
        ).double()
        if rk_test == 0:
            svd_calls = [0, 0]
            orig_svd, orig_svdvals = torch.linalg.svd, torch.linalg.svdvals
            def _cnt_svd(*args: Any, **kwargs: Any) -> Any:
                svd_calls[0] += 1
                return orig_svd(*args, **kwargs)
            def _cnt_svdvals(*args: Any, **kwargs: Any) -> Any:
                svd_calls[1] += 1
                return orig_svdvals(*args, **kwargs)
            torch.linalg.svd = _cnt_svd  # type: ignore[assignment]
            torch.linalg.svdvals = _cnt_svdvals  # type: ignore[assignment]
            try:
                r_rk, c_rk = am_rk._compute_paged_secant(q_ind, k_ind, v_ind, None)
            finally:
                torch.linalg.svd = orig_svd  # type: ignore[assignment]
                torch.linalg.svdvals = orig_svdvals  # type: ignore[assignment]
            if svd_calls != [0, 0]:
                raise AssertionError(f"A8 rank=0 invoked svd/svdvals: {svd_calls}")
        else:
            r_rk, c_rk = am_rk._compute_paged_secant(q_ind, k_ind, v_ind, None)
        qs_i = q_ind[0, 6, 0] / math.sqrt(4.0)
        kp_i, vp_i = k_ind[0, :5, 0], v_ind[0, :5, 0]
        kbar_i, vbar_i = kp_i.mean(0), vp_i.mean(0)
        dk_i, dv_i = kp_i - kbar_i, vp_i - vbar_i
        rc_i = float(_scaled_l2_norm(dk_i, dim=-1).max().item())
        mc_i = float(torch.dot(kbar_i, qs_i).item())
        dc_i = float(_scaled_l2_norm(qs_i, dim=-1).item()) * rc_i
        cov_i = dv_i.T @ dk_i
        if rk_test == 0:
            cov_rk = torch.zeros_like(cov_i)
        elif rk_test >= 4:
            cov_rk = cov_i
        else:
            uu, ss, vvh = torch.linalg.svd(cov_i, full_matrices=False)
            cov_rk = (uu[:, :rk_test] * ss[:rk_test]) @ vvh[:rk_test, :]
        s_loc = k_ind[0, 5:7, 0] @ qs_i
        m_i = max(float(s_loc.max().item()), mc_i + dc_i)
        w_loc = torch.exp(s_loc - m_i)
        uc_i = math.exp(mc_i - m_i) * math.cosh(dc_i)
        bc_i = math.exp(mc_i - m_i) * (1.0 if dc_i == 0.0 else math.sinh(dc_i) / dc_i)
        z_ref_i = float(w_loc.sum().item()) + 5.0 * uc_i
        n_ref_i = (w_loc.unsqueeze(-1) * v_ind[0, 5:7, 0]).sum(0) + uc_i * vp_i.sum(0) + bc_i * (cov_rk @ qs_i)
        y_ref_i = n_ref_i / z_ref_i
        secant_indep_ref_err = _max_err_nan_prop(secant_indep_ref_err, float((r_rk[0, 6, 0] - y_ref_i).abs().max().item()))
        r_ex_i, _ = am_rk._compute_anchor_exact(q_ind, k_ind, v_ind, None)
        per_q_err = _scaled_l2_norm(r_rk - r_ex_i, dim=-1)
        if not (
            bool(c_rk["all_certified"])
            and bool(torch.isfinite(per_q_err).all().item())
            and bool(torch.isfinite(c_rk["eps_r"]).all().item())
            and bool((per_q_err <= c_rk["eps_r"]).all().item())
        ):
            raise AssertionError(f"Per-query secant cert violated or uncertified for rank={rk_test}")
    _assert_finite_le(secant_indep_ref_err, 1.0e-13, "Independent Lean symmetric-ball secant reference mismatch")

    # B2: Exact-rational Counterexample A (1000/3), B (v=[1,1e16]), C (+-2^60), D (cast/nonfinite), E (1e200),
    #     B2.1 (v=1e-200), B2.2 (u=2^-420, w=2^-130), B2.2-v2 (u=2^-550, w=2^-550, dv*dk=2^-1100 underflow!),
    #     AND direct high-Delta (Delta_c = 40, 40.01, 100, 800)!
    # Counterexample A (exact Fraction(1000, 3) oracle — A9!):
    q_ca = torch.zeros((1, 3, 1, 1), dtype=torch.float64)
    v_ca = torch.tensor([[[[0.0]], [[0.0]], [[1000.0]]]], dtype=torch.float64)
    r_ca, cert_ca = attn_1d._compute_paged_secant(q_ca, q_ca, v_ca, None)
    err_ca = float(abs(Fraction.from_float(float(r_ca[0, 2, 0, 0].item())) - Fraction(1000, 3)))
    if not (err_ca > 0.0 and bool(cert_ca["all_certified"])):
        raise AssertionError(f"B2 Counterexample A rational error invalid: err={err_ca}, cert={cert_ca}")
    _assert_finite_le(err_ca, float(cert_ca["eps_r"][0, 2, 0].item()), "B2 Counterexample A (exact 1000/3)")

    # B2.1: Tiny value norm v=[[0,0],[0,0],[1e-200,0]], exact Fraction oracle, tol=1e-250
    attn_2d_b21 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=2,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=0, page_open_tol=1.0e-250,
    ).double()
    q_b21 = torch.zeros((1, 3, 1, 2), dtype=torch.float64)
    v_b21 = torch.tensor([[[[0.0, 0.0]], [[0.0, 0.0]], [[1.0e-200, 0.0]]]], dtype=torch.float64)
    r_b21, cert_b21 = attn_2d_b21._compute_paged_secant(q_b21, q_b21, v_b21, None)
    err_b21 = float(abs(Fraction.from_float(float(r_b21[0, 2, 0, 0].item())) - Fraction.from_float(1.0e-200) / 3))
    if not (err_b21 > 0.0 and bool(cert_b21["all_certified"]) and (not bool(cert_b21["tol_satisfied"]))):
        raise AssertionError(f"B2.1 tiny v=1e-200 cert/tol flags invalid: err={err_b21}, cert={cert_b21}")
    _assert_finite_le(err_b21, float(cert_b21["eps_r"][0, 2, 0].item()), "B2.1 tiny v=1e-200 rational error <= cert")

    # B2.2 & B2.2-v2: Genuinely truncated rank-1 page with tiny covariance residual (u=2^-420,w=2^-130 AND u=w=2^-550!)
    for lbl_b22, u_22, w_22, q_22, tol_22 in (
        ("B2.2 u=2^-420,w=2^-130", 2.0 ** -420, 2.0 ** -130, 2.0 ** 401, 1.0e-50),
        ("B2.2-v2 u=w=2^-550", 2.0 ** -550, 2.0 ** -550, 2.0 ** 521, 1.0e-177),
    ):
        q_22t = torch.tensor(
            [[[[0.0, 0.0, 0.0, 0.0]] for _ in range(4)] + [[[0.0, q_22, 0.0, 0.0]]]], dtype=torch.float64
        )
        k_22t = torch.tensor(
            [[[[-u_22, 0.0, 0.0, 0.0]], [[u_22, 0.0, 0.0, 0.0]], [[0.0, -u_22, 0.0, 0.0]], [[0.0, u_22, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]],
            dtype=torch.float64,
        )
        v_22t = torch.tensor(
            [[[[-2.0 * w_22, 0.0, 0.0, 0.0]], [[2.0 * w_22, 0.0, 0.0, 0.0]], [[0.0, -w_22, 0.0, 0.0]], [[0.0, w_22, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]],
            dtype=torch.float64,
        )
        for need_g22 in (False, True):
            am_22_u = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
                partial_rotary_factor=0.0, default_mode="paged_secant",
                window_size=1, page_size=4, secant_rank=1, page_open_tol=None,
            ).double()
            k_in22 = k_22t.clone().requires_grad_(need_g22)
            v_in22 = v_22t.clone().requires_grad_(need_g22)
            r_22_ex, _ = am_22_u._compute_anchor_exact(q_22t, k_22t, v_22t, None)
            r_22_sc, c_22_sc = am_22_u._compute_paged_secant(q_22t, k_in22, v_in22, None)
            err_22 = float(_scaled_l2_norm(r_22_sc[0, 4, 0].detach() - r_22_ex[0, 4, 0], dim=-1).item())
            if not (err_22 > 0.0 and bool(c_22_sc["all_certified"])):
                raise AssertionError(f"{lbl_b22} grad={need_g22} invalid err={err_22} cert={c_22_sc}")
            _assert_finite_le(err_22, float(c_22_sc["eps_r"][0, 4, 0].item()), f"{lbl_b22} grad={need_g22} unopened cert")
        am_22_open = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=4, secant_rank=1, page_open_tol=tol_22,
        ).double()
        r_22_op, c_22_op = am_22_open._compute_paged_secant(q_22t, k_22t, v_22t, None)
        r_22_ex_op, _ = am_22_open._compute_anchor_exact(q_22t, k_22t, v_22t, None)
        err_22_op = float(_scaled_l2_norm(r_22_op[0, 4, 0] - r_22_ex_op[0, 4, 0], dim=-1).item())
        _assert_finite_le(err_22_op, float(c_22_op["eps_r"][0, 4, 0].item()), f"{lbl_b22} adaptive opened cert")
        if int(c_22_op["opened_pages"]) == 0 or (not bool(c_22_op["tol_satisfied"])):
            raise AssertionError(f"{lbl_b22} failed to open page under tol={tol_22}: {c_22_op}")

    # B2, B7 & B9 under CPU flush-denormal mode (preserving and restoring caller's prior flush state!):
    prior_flush = float(torch.tensor([0x00400000], dtype=torch.int32).view(torch.float32).double().item()) == 0.0
    torch.set_flush_denormal(True)
    try:
        # B2: Flushed query scaling (q_last = 2^-1022, d=4 -> q/2 flushes to 0) MUST fail closed!
        am_fd_b2 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=1, secant_rank=0, page_open_tol=2.0e-14,
        ).double()
        q_fd2 = torch.tensor([[[[0.0, 0.0, 0.0, 0.0]], [[2.0 ** -1022] * 4]]], dtype=torch.float64)
        k_fd2 = torch.tensor([[[[2.0 ** 979, 0.0, 0.0, 0.0]], [[-(2.0 ** 979), 0.0, 0.0, 0.0]]]], dtype=torch.float64)
        v_fd2 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
        _, cert_fd2 = am_fd_b2._compute_paged_secant(q_fd2, k_fd2, v_fd2, None)
        if (not math.isinf(float(cert_fd2["eps_r_max"]))) or bool(cert_fd2["all_certified"]) or bool(cert_fd2["tol_satisfied"]):
            raise AssertionError(f"B2 flush-denormal query scaling did not fail closed: {cert_fd2}")

        # B2 stored subnormal: FP32 v = 2^-127 (0x00400000) under flush_denormal(True) MUST fail closed!
        am_fd_b2_sub = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=1, secant_rank=0, page_open_tol=1.0e-40,
        )
        v_sub32 = torch.zeros((1, 4, 1, 4), dtype=torch.int32)
        v_sub32[0, 2:, 0, :] = 0x00400000  # exact IEEE-754 FP32 2^-127 subnormal bit pattern
        v_sub32_f = v_sub32.view(torch.float32)
        z_sub32 = torch.zeros((1, 4, 1, 4), dtype=torch.float32)
        _, cert_sub32 = am_fd_b2_sub._compute_paged_secant(z_sub32, z_sub32, v_sub32_f, None)
        if (not math.isinf(float(cert_sub32["eps_r_max"]))) or bool(cert_sub32["all_certified"]) or bool(cert_sub32["tol_satisfied"]):
            raise AssertionError(f"B2 stored FP32 subnormal v=2^-127 did not fail closed: {cert_sub32}")

        # B2 destination-subnormal cast (normal v=2^-126 -> y=2^-127 in FP32/BF16) under both worker-flush orders!
        for warm_fl, run_fl in ((False, True), (True, False)):
            torch.set_flush_denormal(warm_fl)
            _ = torch.ones((64, 64), dtype=torch.float32) @ torch.ones((64, 64), dtype=torch.float32)
            torch.set_flush_denormal(run_fl)
            for dt_ds in (torch.float32, torch.bfloat16):
                am_ds = PositiveNullAnchorPagedAttentionV70(
                    hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=64,
                    partial_rotary_factor=0.0, default_mode="paged_secant",
                    window_size=1, page_size=1, secant_rank=0, page_open_tol=1.0e-35,
                ).to(dt_ds)
                z_ds = torch.zeros((2, 2, 1, 64), dtype=dt_ds)
                v_ds = torch.zeros((2, 2, 1, 64), dtype=dt_ds)
                v_ds[:, 0, 0, :] = 2.0 ** -126  # exact normal FP32/BF16 -> mean at t=1 is 2^-127 (subnormal!)
                _, cert_ds = am_ds._compute_paged_secant(z_ds, z_ds, v_ds, None)
                if (
                    (not math.isinf(float(cert_ds["eps_r_max"])))
                    or bool(cert_ds["all_certified"])
                    or bool(cert_ds["tol_satisfied"])
                ):
                    raise AssertionError(
                        f"B2 destination-subnormal cast ({dt_ds}, warm={warm_fl}->run={run_fl}) did not fail closed: {cert_ds}"
                    )
        torch.set_flush_denormal(True)

        # B7: Flushed exact/anchor_exact dot-product bound (d=64, q_last=2^-1020, A=1.5*2^1023, B=1.5*2^976)
        am_fd_b7 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=64, num_q_heads=1, num_kv_heads=1, head_dim=64,
            partial_rotary_factor=0.0, default_mode="anchor_exact",
        ).double()
        q_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        q_fd7[0, 1, 0, :] = 2.0 ** -1020
        a_fd7, b_fd7 = 1.5 * (2.0 ** 1023), 1.5 * (2.0 ** 976)
        k_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        k_fd7[0, 0, 0, :32] = a_fd7
        k_fd7[0, 0, 0, 32:] = b_fd7
        k_fd7[0, 1, 0, :32] = b_fd7
        k_fd7[0, 1, 0, 32:] = a_fd7
        v_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        v_fd7[0, 0, 0, 0] = 1.0
        v_fd7[0, 1, 0, 0] = -1.0
        r_fd7_an, c_fd7_an = am_fd_b7._compute_anchor_exact(q_fd7, k_fd7, v_fd7, None)
        err_fd7_an = float(_scaled_l2_norm(r_fd7_an[0, 1, 0], dim=-1).item())
        _assert_finite_le(err_fd7_an, float(c_fd7_an["eps_r_max"]), "B7 flush-denormal anchor_exact fp cert")
        # Also check exact mode via _exact_attn_fp_bound
        qh_7 = q_fd7.permute(0, 2, 1, 3)
        kh_7 = k_fd7.permute(0, 2, 1, 3)
        vh_7 = v_fd7.permute(0, 2, 1, 3)
        val_7 = torch.tril(torch.ones((2, 2), dtype=torch.bool)).view(1, 1, 2, 2)
        sc_7 = (torch.matmul(qh_7, kh_7.transpose(-1, -2)) * (1.0 / 8.0)).masked_fill(~val_7, float("-inf"))
        out_7 = torch.matmul(torch.softmax(sc_7, dim=-1), vh_7)
        eps_7_ex, ok_7_ex = _exact_attn_fp_bound(qh_7, kh_7, vh_7, val_7, out_7, out_7, torch.float64)
        err_fd7_ex = float(_scaled_l2_norm(out_7[0, 0, 1], dim=-1).item())
        if not ok_7_ex:
            raise AssertionError("B7 flush-denormal exact mode unexpectedly uncertified")
        _assert_finite_le(err_fd7_ex, eps_7_ex, "B7 flush-denormal exact fp cert")

        # B7 stored subnormal: FP32 & BF16 stored q=2^-127 with large k MUST fail closed in both anchor_exact & exact!
        for lbl_q7, q_sub_bits, q_dt in (
            ("FP32 2^-127", torch.tensor([[[[0x00400000]]]], dtype=torch.int32).view(torch.float32), torch.float32),
            ("BF16 2^-127", torch.tensor([[[[0x0040]]]], dtype=torch.int16).view(torch.bfloat16), torch.bfloat16),
        ):
            q_sub7 = torch.cat([torch.zeros((1, 1, 1, 1), dtype=q_dt), q_sub_bits], dim=1)
            k_sub7 = torch.tensor([[[[8.0e37]], [[-8.0e37]]]], dtype=q_dt)
            v_sub7 = torch.tensor([[[[1.0]], [[-1.0]]]], dtype=q_dt)
            am_sub7 = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
                partial_rotary_factor=0.0, default_mode="anchor_exact",
            ).to(q_dt)
            _, c_sub7_an = am_sub7._compute_anchor_exact(q_sub7, k_sub7, v_sub7, None)
            if (not math.isinf(float(c_sub7_an["eps_r_max"]))) or bool(c_sub7_an["all_certified"]):
                raise AssertionError(f"B7 stored subnormal {lbl_q7} anchor_exact did not fail closed: {c_sub7_an}")
            qh_s7 = q_sub7.permute(0, 2, 1, 3).float()
            kh_s7 = k_sub7.permute(0, 2, 1, 3).float()
            vh_s7 = v_sub7.permute(0, 2, 1, 3).float()
            out_s7 = torch.zeros_like(vh_s7)
            eps_s7_ex, ok_s7_ex = _exact_attn_fp_bound(
                qh_s7, kh_s7, vh_s7, val_7, out_s7, out_s7.to(q_dt), torch.float32,
                q_src=q_sub7, k_src=k_sub7, v_src=v_sub7,
            )
            if (not math.isinf(eps_s7_ex)) or ok_s7_ex:
                raise AssertionError(f"B7 stored subnormal {lbl_q7} exact did not fail closed: {eps_s7_ex}, {ok_s7_ex}")

        # B9 stored subnormal: FP32 2^-127, BF16 2^-127, FP64 2^-1023 standard gains MUST raise ValueError under flushing!
        for lbl_b9s, bits_b9s, dt_b9s in (
            ("FP32 2^-127", torch.full((4,), 0x00400000, dtype=torch.int32).view(torch.float32), torch.float32),
            ("BF16 2^-127", torch.full((4,), 0x0040, dtype=torch.int16).view(torch.bfloat16), torch.bfloat16),
            ("FP64 2^-1023", torch.full((4,), 0x0008000000000000, dtype=torch.int64).view(torch.float64), torch.float64),
        ):
            rn_sub = RMSNormV70(4, unit_offset=False).to(dt_b9s)
            with torch.no_grad():
                rn_sub.weight.copy_(bits_b9s)
            _assert_raises(ValueError, lambda m_s=rn_sub: _export_hf_rmsnorm_weight(m_s), f"B9 stored subnormal {lbl_b9s}")
    finally:
        torch.set_flush_denormal(prior_flush)

    # Counterexample B: q=[0,1], k=[0,-100], v=[1, 1e16], W=1, P=1
    attn_1d_p1 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=1,
    ).double()
    r_cb, cert_cb = attn_1d_p1._compute_paged_secant(q_b7, k_b7, v_b7, None)
    err_cb = abs(float(r_cb[0, 1, 0, 0].item()) - 1.0)
    _assert_finite_le(err_cb, 1.0e-12, "B2 Counterexample B output accuracy")
    _assert_finite_le(err_cb, float(cert_cb["eps_r"][0, 1, 0].item()), "B2 Counterexample B cert soundness")

    # Counterexample C: head_dim=4, q=(+-2^60, 2, 0, 0), k1=(1,1,0,0), k2=(1,0,0,0), v1=(1,0,0,0), v2=(0,0,0,0)
    attn_4d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=0,
    ).double()
    exact_cc = math.e / (math.e + 1.0)  # 0.7310585786300049
    for sign_c in (1.0, -1.0):
        for dt_cc in (torch.float64, torch.float32, torch.bfloat16):
            q_cc = torch.tensor([[[[0.0, 0.0, 0.0, 0.0]], [[sign_c * (2.0 ** 60), 2.0, 0.0, 0.0]]]], dtype=dt_cc)
            k_cc = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]], dtype=dt_cc)
            v_cc = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=dt_cc)
            r_cc, cert_cc = attn_4d._compute_paged_secant(q_cc, k_cc, v_cc, None)
            err_cc = abs(float(r_cc[0, 1, 0, 0].double().item()) - exact_cc)
            _assert_finite_le(err_cc, float(cert_cc["eps_r"][0, 1, 0].item()), f"B2 Counterexample C sign={sign_c} {dt_cc}")

    # Counterexample D: k=[3,-3,0], v=[0.75*finfo.max, -0.75*finfo.max, 0], rank=1 across FP32, BF16, FP16
    for dt_cd in (torch.float32, torch.bfloat16, torch.float16):
        mx_cd = 0.75 * float(torch.finfo(dt_cd).max)
        q_cd = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=dt_cd)
        k_cd = torch.tensor([[[[3.0]], [[-3.0]], [[0.0]]]], dtype=dt_cd)
        v_cd = torch.tensor([[[[mx_cd]], [[-mx_cd]], [[0.0]]]], dtype=dt_cd)
        r_cd, cert_cd = attn_1d._compute_paged_secant(q_cd, k_cd, v_cd, None)
        r_cd_ex, _ = attn_1d._compute_anchor_exact(q_cd.double(), k_cd.double(), v_cd.double(), None)
        if not (bool(torch.isfinite(r_cd).all().item()) and bool(cert_cd["all_certified"])):
            raise AssertionError(f"B2 Counterexample D {dt_cd} unexpectedly overflowed under symmetric-ball secant")
        err_cd = float(_scaled_l2_norm(r_cd.double() - r_cd_ex, dim=-1).max().item())
        _assert_finite_le(err_cd, float(cert_cd["eps_r_max"]), f"B2 Counterexample D {dt_cd} cert")
    v_inf_bad = torch.tensor([[[[float("inf")]], [[0.0]]]], dtype=torch.float16)
    _, cert_inf_bad = attn_1d_p1._compute_paged_secant(
        torch.zeros((1, 2, 1, 1), dtype=torch.float16),
        torch.zeros((1, 2, 1, 1), dtype=torch.float16),
        v_inf_bad,
        None,
    )
    if (not math.isinf(float(cert_inf_bad["eps_r_max"]))) or bool(cert_inf_bad["all_certified"]):
        raise AssertionError("B2 nonfinite input did not fail closed to eps_r_max=+inf")

    # Counterexample E: q=k=[0, 1e200], v=[1, 0] -> score overflows -> eps_r_max MUST be +inf, NOT 1e-14!
    q_ce = torch.tensor([[[[0.0]], [[1.0e200]]]], dtype=torch.float64)
    v_ce = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64)
    _, cert_ce = attn_1d_p1._compute_paged_secant(q_ce, q_ce, v_ce, None)
    if (not math.isinf(float(cert_ce["eps_r_max"]))) or bool(cert_ce["all_certified"]):
        raise AssertionError(f"B2 Counterexample E failed to fail closed: cert={cert_ce}")

    # Direct high-Delta regime (Delta_c = 40, 40.01, 100, 800, bypassing q_norm/k_norm!)
    secant_high_delta_err = 0.0
    secant_high_delta_cert = 0.0
    for d_val in (40.0, 40.01, 100.0, 800.0):
        q_hd = torch.tensor([[[[0.0]], [[0.0]], [[d_val]]]], dtype=torch.float64)
        k_hd = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
        v_hd = torch.tensor([[[[-2.0]], [[3.0]], [[0.5]]]], dtype=torch.float64)
        r_hd_s, cert_hd = attn_1d._compute_paged_secant(q_hd, k_hd, v_hd, None)
        r_hd_e, _ = attn_1d._compute_anchor_exact(q_hd, k_hd, v_hd, None)
        err_hd = float(_scaled_l2_norm(r_hd_s - r_hd_e, dim=-1).max().item())
        _assert_finite_le(err_hd, float(cert_hd["eps_r_max"]), f"High-Delta={d_val} secant cert")
        secant_high_delta_err = _max_err_nan_prop(secant_high_delta_err, err_hd)
        secant_high_delta_cert = _max_err_nan_prop(secant_high_delta_cert, float(cert_hd["eps_r_max"]))

    # Standard + adaptive page-opening checks on full PositiveNullAnchorPagedAttentionV70
    y_sec, sec_tr = attn_mod(x_a, doc_ids=doc_a, mode="paged_secant", return_trace=True)
    _, ex_tr = attn_mod(x_a, doc_ids=doc_a, mode="exact", return_trace=True)
    actual_r_err = float(_scaled_l2_norm(ex_tr["attn_out"] - sec_tr["attn_out"], dim=-1).max().item())
    cert_eps_r = float(sec_tr["cert"]["eps_r_max"])
    _assert_finite_le(actual_r_err, cert_eps_r, "Secant page certificate violated")
    attn_open = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=0.1,
    ).double()
    attn_open.load_state_dict(attn_mod.state_dict())
    _, open_tr = attn_open(x_a, doc_ids=doc_a, mode="paged_secant", return_trace=True)
    open_err = float(_scaled_l2_norm(ex_tr["attn_out"] - open_tr["attn_out"], dim=-1).max().item())
    _assert_finite_le(open_err, float(open_tr["cert"]["eps_r_max"]), "Adaptive page opening cert")
    if int(open_tr["cert"]["opened_pages"]) == 0 or (not bool(open_tr["cert"]["tol_satisfied"])):
        raise AssertionError(f"Adaptive page opening failed: cert={open_tr['cert']}")

    # B3: Singleton-page paged_secant gradient matches BOTH analytical derivative AND actual central FD (A9!)
    attn_b3 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=0,
    ).double()
    q_b3 = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float64, requires_grad=True)
    k_b3 = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    v_b3 = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64)
    r_b3, _ = attn_b3._compute_paged_secant(q_b3, k_b3, v_b3, None)
    r_b3[0, 1, 0, 0].backward()
    expected_dq = math.exp(-1.0) / ((1.0 + math.exp(-1.0)) ** 2)  # sigmoid'(1) = 0.19661193324148185
    h_fd = 1.0e-5
    with torch.no_grad():
        rp_q, _ = attn_b3._compute_paged_secant(
            torch.tensor([[[[0.0]], [[1.0 + h_fd]]]], dtype=torch.float64), k_b3.detach(), v_b3, None
        )
        rm_q, _ = attn_b3._compute_paged_secant(
            torch.tensor([[[[0.0]], [[1.0 - h_fd]]]], dtype=torch.float64), k_b3.detach(), v_b3, None
        )
        fd_dq = float((rp_q[0, 1, 0, 0] - rm_q[0, 1, 0, 0]).item()) / (2.0 * h_fd)
        rp_k, _ = attn_b3._compute_paged_secant(
            q_b3.detach(), torch.tensor([[[[1.0 + h_fd]], [[0.0]]]], dtype=torch.float64), v_b3, None
        )
        rm_k, _ = attn_b3._compute_paged_secant(
            q_b3.detach(), torch.tensor([[[[1.0 - h_fd]], [[0.0]]]], dtype=torch.float64), v_b3, None
        )
        fd_dk = float((rp_k[0, 1, 0, 0] - rm_k[0, 1, 0, 0]).item()) / (2.0 * h_fd)
    _assert_finite_le(abs(float(q_b3.grad[0, 1, 0, 0].item()) - expected_dq), 1.0e-12, "B3 singleton q grad analytical")
    _assert_finite_le(abs(float(k_b3.grad[0, 0, 0, 0].item()) - expected_dq), 1.0e-12, "B3 singleton k grad analytical")
    _assert_finite_le(abs(float(q_b3.grad[0, 1, 0, 0].item()) - fd_dq), 1.0e-9, "B3 singleton q grad central FD")
    _assert_finite_le(abs(float(k_b3.grad[0, 0, 0, 0].item()) - fd_dk), 1.0e-9, "B3 singleton k grad central FD")
    # B3 full-rank zero-covariance pages: constant-k (d/dk[0] == -1/3) & constant-v (d/dv[0] == 0.09003057317)!
    am_b3_fr = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    ).double()
    q_fr1 = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float64)
    k_fr1 = torch.tensor([[[[0.0]], [[0.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    v_fr1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    r_fr1, _ = am_b3_fr._compute_paged_secant(q_fr1, k_fr1, v_fr1, None)
    r_fr1[0, 2, 0, 0].backward()
    _assert_finite_le(abs(float(k_fr1.grad[0, 0, 0, 0].item()) - (-1.0 / 3.0)), 1.0e-12, "B3 full-rank zero-k d/dk[0]")
    k_fr2 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    v_fr2 = torch.tensor([[[[1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    r_fr2, _ = am_b3_fr._compute_paged_secant(q_fr1, k_fr2, v_fr2, None)
    r_fr2[0, 2, 0, 0].backward()
    exp_dv0 = (math.cosh(1.0) - math.sinh(1.0)) / (1.0 + 2.0 * math.cosh(1.0))  # 0.09003057317038049
    _assert_finite_le(abs(float(v_fr2.grad[0, 0, 0, 0].item()) - exp_dv0), 1.0e-12, "B3 full-rank zero-v d/dv[0]")

    # B4: Genuinely truncated repeated/zero singular values (page_size=4, head_dim=4, rank=1 < min(4,3)=3 -> svd_proj!)
    for lbl_b4, k_b4_base, v_b4_base in (
        ("constant-zero-sv", torch.ones((1, 5, 1, 4), dtype=torch.float64), torch.ones((1, 5, 1, 4), dtype=torch.float64)),
        (
            "repeated-nonzero-sv",
            torch.tensor(
                [[[[-1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, -1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[0.2, 0.3, 0.0, 0.0]]]],
                dtype=torch.float64,
            ),
            torch.tensor(
                [[[[-1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, -1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[0.5, -0.5, 0.0, 0.0]]]],
                dtype=torch.float64,
            ),
        ),
    ):
        for rk_b4 in (1, 2, 4):
            am_b4 = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
                partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=4, secant_rank=rk_b4,
            ).double()
            q_c4 = torch.ones((1, 5, 1, 4), dtype=torch.float64, requires_grad=True)
            k_c4 = k_b4_base.clone().requires_grad_(True)
            v_c4 = v_b4_base.clone().requires_grad_(True)
            r_c4, _ = am_b4._compute_paged_secant(q_c4, k_c4, v_c4, None)
            r_c4.sum().backward()
            for nm_g, ten_g in (("q", q_c4.grad), ("k", k_c4.grad), ("v", v_c4.grad)):
                if ten_g is None or not bool(torch.isfinite(ten_g).all().item()):
                    raise AssertionError(f"B4 {lbl_b4} rank={rk_b4} nonfinite {nm_g}.grad")
            if lbl_b4 == "constant-zero-sv":
                x_const = torch.ones((1, 5, 4), dtype=torch.float64, requires_grad=True)
                y_const, _ = am_b4(x_const, mode="paged_secant")
                y_const.sum().backward()
                for pn, pp in am_b4.named_parameters():
                    if pp.grad is None or not bool(torch.isfinite(pp.grad).all().item()):
                        raise AssertionError(f"B4 public forward constant input nonfinite grad on {pn}")

    # 5. Exact FP64 Oscillatory RoPE BIBO + B10 (zero pole, BF16, FP32 overflow, FP64 underflow, aliased set_poles!)
    osc = OscillatoryRoPEScanV70(4, init_rho=0.8).double()
    v_osc = torch.randn(2, 16, 4, dtype=torch.float64)
    r_osc = osc(v_osc)
    rho_v = osc.rho()
    th_v = osc.theta
    b_v = osc.b
    r_closed = torch.zeros_like(r_osc)
    for t in range(16):
        acc = torch.zeros((2, 4, 2), dtype=torch.float64)
        for j in range(t + 1):
            ang = float(j) * th_v
            c_a, s_a = torch.cos(ang), torch.sin(ang)
            rb_x = b_v[:, 0] * c_a - b_v[:, 1] * s_a
            rb_y = b_v[:, 0] * s_a + b_v[:, 1] * c_a
            rb = torch.stack((rb_x, rb_y), dim=-1).unsqueeze(0)
            acc = acc + (rho_v ** j).view(1, 4, 1) * v_osc[:, t - j].unsqueeze(-1) * rb
        r_closed[:, t] = acc
    osc_conv_err = float((r_osc - r_closed).abs().max().item())
    v_inf = float(v_osc.abs().max().item())
    bibo_ub = osc.bibo_gain_bound(v_inf)
    r_norms = _scaled_l2_norm(r_osc, dim=-1).amax(dim=(0, 1))
    _assert_finite_le(osc_conv_err, 1.0e-13, "OscillatoryRoPEScanV70 convolution identity")
    if not (
        bool(torch.isfinite(r_norms).all().item())
        and bool(torch.isfinite(bibo_ub).all().item())
        and bool((r_norms <= bibo_ub + 1.0e-12).all().item())
    ):
        raise AssertionError(f"OscillatoryRoPEScanV70 BIBO bound violated or nonfinite: {r_norms} vs {bibo_ub}")
    # B10 checks: exact zero pole, BF16 contraction, FP16 numerical BIBO, B10.1 FP32 overflow, B10.2 FP64 underflow, B10.3 aliased b.T
    osc_zero = OscillatoryRoPEScanV70(2, init_rho=0.0).double()
    if float(osc_zero.rho().abs().max().item()) != 0.0:
        raise AssertionError(f"B10 init_rho=0 not exact 0.0: {osc_zero.rho()}")
    osc_zero.set_poles(torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.ones(2, 2, dtype=torch.float64))
    if float(osc_zero.rho().abs().max().item()) != 0.0:
        raise AssertionError(f"B10 set_poles(rho=0) not exact 0.0: {osc_zero.rho()}")
    osc_bf16 = OscillatoryRoPEScanV70(2, init_rho=0.998).bfloat16()
    if not (bool((osc_bf16.rho() < 1.0).all().item()) and bool(torch.isfinite(osc_bf16.bibo_gain_bound(1.0)).all().item())):
        raise AssertionError(f"B10 BF16 init_rho=0.998 lost contraction: rho={osc_bf16.rho()}")
    osc_fp16 = OscillatoryRoPEScanV70(1, init_rho=0.1).half()
    osc_fp16.set_poles(torch.tensor([0.1]), torch.tensor([0.0]), torch.tensor([[1.0, 0.0]]))
    r_osc16 = osc_fp16(torch.ones((1, 20, 1), dtype=torch.float16))
    obs16 = float(_scaled_l2_norm(r_osc16.double(), dim=-1).max().item())
    num_ub16 = float(osc_fp16.numerical_bibo_bound(1.0, exec_dtype=torch.float16).max().item())
    _assert_finite_le(obs16, num_ub16, "B10 FP16 numerical BIBO bound")
    # B10.1: FP32 work_dtype overflow (b=(2^70, 0), v_max=2^60 -> actual inf => numerical_bibo_bound MUST be +inf!)
    osc_b101 = OscillatoryRoPEScanV70(1, init_rho=0.0)
    osc_b101.set_poles(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([[2.0 ** 70, 0.0]]))
    ub_b101 = float(osc_b101.numerical_bibo_bound(2.0 ** 60, exec_dtype=torch.float32)[0].item())
    if not math.isinf(ub_b101):
        raise AssertionError(f"B10.1 FP32 overflow received finite numerical_bibo_bound={ub_b101}")
    # B10.2: FP64 underflow-prone b=(2^-650, 0), v=2^650 -> actual norm 1.0, analytical=1.0, numerical >= 1.0!
    osc_b102 = OscillatoryRoPEScanV70(1, init_rho=0.0).double()
    osc_b102.set_poles(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([[2.0 ** -650, 0.0]], dtype=torch.float64),
    )
    r_b102 = osc_b102(torch.full((1, 2, 1), 2.0 ** 650, dtype=torch.float64))
    obs_b102 = float(_scaled_l2_norm(r_b102, dim=-1).max().item())
    an_b102 = float(osc_b102.bibo_gain_bound(2.0 ** 650, exec_dtype=torch.float64)[0].item())
    num_b102 = float(osc_b102.numerical_bibo_bound(2.0 ** 650, exec_dtype=torch.float64)[0].item())
    _assert_finite_le(abs(an_b102 - 1.0), 1.0e-14, "B10.2 FP64 analytical BIBO b=2^-650")
    _assert_finite_le(obs_b102, num_b102, "B10.2 FP64 numerical BIBO b=2^-650")
    # B10.3: Aliased set_poles with b=osc.b.T succeeds cleanly without partial commit!
    osc_b103 = OscillatoryRoPEScanV70(2, init_rho=0.5)
    with torch.no_grad():
        osc_b103.b.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    b_t_exp = osc_b103.b.detach().T.clone()
    osc_b103.set_poles(torch.tensor([0.2, 0.3]), torch.tensor([0.4, 0.5]), osc_b103.b.T)
    if not torch.equal(osc_b103.b, b_t_exp):
        raise AssertionError("B10.3 aliased set_poles(b=osc.b.T) failed")
    # B10.4: FP64 theta=2^130 overflows FP32/BF16 execution rotation -> numerical_bibo_bound MUST be +inf!
    osc_b104 = OscillatoryRoPEScanV70(1, init_rho=0.5).double()
    osc_b104.set_poles(
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([2.0 ** 130], dtype=torch.float64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
    )
    for dt_th in (torch.float32, torch.bfloat16):
        ub_th = float(osc_b104.numerical_bibo_bound(1.0, exec_dtype=dt_th)[0].item())
        if not math.isinf(ub_th):
            raise AssertionError(f"B10.4 theta=2^130 in {dt_th} received finite numerical_bibo_bound={ub_th}")
    _assert_raises(
        ValueError,
        lambda: osc_zero.set_poles(torch.tensor([float("nan"), 0.0]), torch.zeros(2), torch.ones(2, 2)),
        "B10 NaN pole rejection",
    )
    _assert_raises(ValueError, lambda: osc_zero.bibo_gain_bound(-1.0), "B10 negative v_max rejection")
    _assert_raises(ValueError, lambda: osc_zero.bibo_gain_bound(float("nan")), "B10 NaN v_max rejection")

    # 6. Exact FP64 Reversible Multi-Stage SwiGLU Rail Inversion + B12 FP16 40000 overflow check
    rail_ffn = AlternatingRailSwiGLUV70(32, 64, n_stages=3, gain_free=True).double()
    u0 = torch.randn(2, 6, 32, dtype=torch.float64)
    v0 = torch.randn(2, 6, 32, dtype=torch.float64)
    u_out, v_out = rail_ffn.forward_rails(u0, v0)
    u_rec, v_rec = rail_ffn.inverse(u_out, v_out)
    rail_inv_err = _max_err_nan_prop(float((u0 - u_rec).abs().max().item()), float((v0 - v_rec).abs().max().item()))
    _assert_finite_le(rail_inv_err, 1.0e-13, "AlternatingRailSwiGLUV70 inversion error")
    rail_fp16 = AlternatingRailSwiGLUV70(4, 8, n_stages=2, gain_free=True).half()
    with torch.no_grad():
        for stg in rail_fp16.stages:
            stg.down_proj.weight.zero_()
    y_rail16 = rail_fp16(torch.full((1, 2, 4), 40000.0, dtype=torch.float16))
    _assert_finite_le(float((y_rail16.float() - 40000.0).abs().max().item()), 1.0, "B12 FP16 rail 40000 overflow")

    # 7. Exact Width-Reduction RMSNorm Identity + B12 FP32 1e20 + B8 BF16 1+0.001 & Mixed-Precision RMSNormGatedV70
    d_t_w, d_s_w = 16, 8
    eps_t_w, eps_s_w = 1.0e-6, 1.0e-6
    q_orth, _ = torch.linalg.qr(torch.randn(d_t_w, d_t_w, dtype=torch.float64))
    u_iso = q_orth[:, :d_s_w]
    y_sub = torch.randn(4, d_s_w, dtype=torch.float64)
    x_ret = y_sub @ u_iso.T
    lam = math.sqrt((d_s_w * eps_s_w) / (d_t_w * eps_t_w))
    lhs_rn = rms_norm_v70(lam * (x_ret @ u_iso), eps=eps_s_w)
    rhs_rn = math.sqrt(d_s_w / d_t_w) * (rms_norm_v70(x_ret, eps=eps_t_w) @ u_iso)
    width_rn_err = float((lhs_rn - rhs_rn).abs().max().item())
    _assert_finite_le(width_rn_err, 1.0e-13, "RMSNorm width-reduction transport identity drift")
    y_1e20 = rms_norm_v70(torch.tensor([[1.0e20]], dtype=torch.float32), eps=1.0e-6)
    _assert_finite_le(abs(float(y_1e20.item()) - 1.0), 1.0e-5, "B12 rms_norm_v70 FP32 1e20 overflow")
    w_bf16 = torch.tensor([0.001], dtype=torch.bfloat16)
    g_bf16 = _resolve_norm_gain(w_bf16, unit_offset=True)
    _assert_finite_le(abs(float(g_bf16.item()) - (1.0 + float(w_bf16.float().item()))), 1.0e-7, "B8 BF16 1+0.001 gain")
    if float(g_bf16.item()) == 1.0:
        raise AssertionError("B8 BF16 1+0.001 collapsed to 1.0")
    rn_g = RMSNormGatedV70(4).to(torch.bfloat16)
    xg_b = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    zg_b = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    yg_b = rn_g(xg_b, zg_b)
    hg_ref = (xg_b.float() * torch.rsqrt(xg_b.float().pow(2).mean(-1, keepdim=True) + 1.0e-6)).to(torch.bfloat16)
    hg_ref = (rn_g.weight * hg_ref * F.silu(zg_b.float())).to(torch.bfloat16)
    if not torch.equal(yg_b, hg_ref):
        raise AssertionError("B8 RMSNormGatedV70 BF16 cast order mismatch vs HF Qwen3_5RMSNormGated")
    # B8 mixed-precision: FP32 weight=50000 with FP16 x=[1,0], z=[0.5,0.5] -> finite ~22000 (NOT inf!)
    rn_g_mix = RMSNormGatedV70(2)  # FP32 weight!
    with torch.no_grad():
        rn_g_mix.weight.fill_(50000.0)
    yg_mix = rn_g_mix(
        torch.tensor([[1.0, 0.0]], dtype=torch.float16),
        torch.tensor([[0.5, 0.5]], dtype=torch.float16),
    )
    _assert_finite_le(abs(float(yg_mix[0, 0].float().item()) - 22000.0), 256.0, "B8 mixed-precision RMSNormGatedV70")

    # 8. Forward/Backward Finiteness, Parameter Budgets & Traces for Teacher + Student (including paged_secant backward!)
    t_cfg = planted_128_teacher_config()
    teacher = QwenHybridTeacher(t_cfg)
    s_cfg = ChordV70Config(
        vocab_size=t_cfg.vocab_size,
        hidden_size=64,
        n_macro_blocks=t_cfg.n_macro_blocks,
        delta_per_macro=t_cfg.delta_per_macro,
        ffn_size=128,
        delta_num_k_heads=4,
        delta_num_v_heads=4,
        delta_head_k_dim=(10, 12),
        delta_head_v_dim=(16, 16),
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=16,
        use_clos3=True,
        clos_b=8,
        use_oscillatory_rope=True,
        osc_pairs=8,
        attn_mode="paged_secant",
        window_size=4,
        page_size=4,
        secant_rank=2,
        use_reversible_rails=True,
        ffn_stages_per_rail=2,
    )
    student = ChordV70Model(s_cfg)
    toks = torch.randint(0, t_cfg.vocab_size, (2, 12))
    t_logits, t_tr = teacher(toks, doc_ids=doc_ids, return_trace=True)
    s_logits, s_tr = student(toks, doc_ids=doc_ids, return_trace=True)
    if not (bool(torch.isfinite(t_logits).all().item()) and bool(torch.isfinite(s_logits).all().item())):
        raise AssertionError("Nonfinite teacher or student logits")
    loss = t_logits.pow(2).mean() + s_logits.pow(2).mean()
    loss.backward()
    for lbl, mod in (("teacher", teacher), ("student", student)):
        for n, p in mod.named_parameters():
            if p.grad is None or (not bool(torch.isfinite(p.grad).all().item())):
                raise AssertionError(f"Missing or nonfinite grad on {lbl}.{n}")
    if len(t_tr["macro_traces"]) != t_cfg.n_macro_blocks or len(s_tr["macro_traces"]) != s_cfg.n_macro_blocks:
        raise AssertionError("Macro-block trace length mismatch")

    # 9. HF Adapter Round-Trip + B9.1/B9.2 BF16 & Same-Config Export/Extract + B13 Tied + Full 0.8B & 27B Schema Checks!
    with torch.no_grad():
        teacher.final_norm.weight.fill_(0.25)  # type: ignore[union-attr]
        teacher.macro_blocks[0].deltas[0].input_norm.weight.fill_(-0.1)  # type: ignore[union-attr]
    canon_internal = extract_qwen35_or_38_macroblocks(teacher.state_dict(), t_cfg)
    hf_vlm_sd = export_teacher_to_hf_state_dict(teacher, vlm_prefix=True)
    hf_txt_sd = export_teacher_to_hf_state_dict(teacher, vlm_prefix=False)
    hf_cfg_dict = {
        "tie_word_embeddings": t_cfg.tie_word_embeddings,
        "text_config": {
            "vocab_size": t_cfg.vocab_size,
            "hidden_size": t_cfg.hidden_size,
            "num_hidden_layers": t_cfg.num_hidden_layers,
            "full_attention_interval": t_cfg.delta_per_macro + 1,
            "layer_types": [
                "full_attention" if ((i + 1) % (t_cfg.delta_per_macro + 1) == 0) else "linear_attention"
                for i in range(t_cfg.num_hidden_layers)
            ],
            "intermediate_size": t_cfg.ffn_size,
            "linear_num_key_heads": t_cfg.delta_num_k_heads,
            "linear_num_value_heads": t_cfg.delta_num_v_heads,
            "linear_key_head_dim": t_cfg.delta_head_k_dim,
            "linear_value_head_dim": t_cfg.delta_head_v_dim,
            "linear_conv_kernel_dim": t_cfg.conv_kernel_size,
            "num_attention_heads": t_cfg.attn_num_q_heads,
            "num_key_value_heads": t_cfg.attn_num_kv_heads,
            "head_dim": t_cfg.attn_head_dim,
            "rope_parameters": {
                "partial_rotary_factor": t_cfg.partial_rotary_factor,
                "rope_theta": t_cfg.rope_theta,
            },
            "rms_norm_eps": t_cfg.rms_norm_eps,
        },
    }
    canon_vlm = extract_qwen35_or_38_macroblocks(hf_vlm_sd, hf_cfg_dict)
    canon_txt = extract_qwen35_or_38_macroblocks(hf_txt_sd, hf_cfg_dict)
    if canon_vlm.source_format != "hf_vlm" or canon_txt.source_format != "hf_text":
        raise AssertionError("HF source_format detection failed")
    if not torch.allclose(canon_vlm.final_norm_gain, torch.full((t_cfg.hidden_size,), 1.25)):
        raise AssertionError("HF 1+w final_norm_gain resolution failed")
    if not torch.allclose(canon_vlm.macro_blocks[0].deltas[0].input_norm_gain, torch.full((t_cfg.hidden_size,), 0.9)):
        raise AssertionError("HF 1+w input_norm_gain resolution failed")
    if not torch.equal(canon_internal.lm_head, canon_vlm.lm_head):
        raise AssertionError("HF VLM round-trip lm_head mismatch")
    if not torch.equal(canon_internal.macro_blocks[1].attn.q_proj, canon_txt.macro_blocks[1].attn.q_proj):
        raise AssertionError("HF Text round-trip attn.q_proj mismatch")

    # B9.1 & B9.2: Standard-gain FP32 + BF16 (gain=0.001) export + SAME-CONFIG extraction round-trip (VLM & text!)
    cfg_std_gain = planted_128_teacher_config()
    cfg_std_gain.rmsnorm_unit_offset = False
    t_std = QwenHybridTeacher(cfg_std_gain)
    with torch.no_grad():
        t_std.final_norm.weight.fill_(1.35)  # type: ignore[union-attr]
        t_std.macro_blocks[0].attn.mixer.q_norm.weight.fill_(0.8)  # type: ignore[union-attr]
    for vlm_p in (True, False):
        hf_std_sd = export_teacher_to_hf_state_dict(t_std, vlm_prefix=vlm_p)
        # Same config (rmsnorm_unit_offset=False!) MUST recover exact gains (B9.2)!
        canon_std_rt = extract_qwen35_or_38_macroblocks(hf_std_sd, cfg_std_gain)
        _assert_finite_le(float((canon_std_rt.final_norm_gain - 1.35).abs().max().item()), 1.0e-6, f"B9.2 vlm={vlm_p} final")
        _assert_finite_le(
            float((canon_std_rt.macro_blocks[0].attn.q_norm_gain - 0.8).abs().max().item()), 1.0e-6, f"B9.2 vlm={vlm_p} q_norm"
        )
    # B9.1: BF16 teacher with standard gain=0.001 preserves exact effective gain 0.00099945068359375!
    t_std_bf16 = QwenHybridTeacher(cfg_std_gain).to(torch.bfloat16)
    with torch.no_grad():
        t_std_bf16.final_norm.weight.fill_(0.001)  # type: ignore[union-attr]
    expected_bf16_gain = float(torch.tensor(0.001, dtype=torch.bfloat16).float().item())
    for vlm_p in (True, False):
        hf_bf16_sd = export_teacher_to_hf_state_dict(t_std_bf16, vlm_prefix=vlm_p)
        canon_bf16_rt = extract_qwen35_or_38_macroblocks(hf_bf16_sd, cfg_std_gain)
        _assert_finite_le(
            float((canon_bf16_rt.final_norm_gain - expected_bf16_gain).abs().max().item()),
            1.0e-7,
            f"B9.1 BF16 gain=0.001 round-trip vlm={vlm_p}",
        )
    # B9.1: Explicitly reject unrepresentable standard gains across BF16, FP32, and FP64 under HF FP32 `1 + w.float()`
    for lbl_er, dt_er, val_er in (
        ("BF16 1e-20", torch.bfloat16, 1.0e-20),
        ("FP32 3.1665e-8 (+88.2% drift)", torch.float32, 3.166496753692627e-08),
        ("FP64 2^-30 (HF FP32 erasure)", torch.float64, 2.0 ** -30),
    ):
        rn_er = RMSNormV70(4, unit_offset=False).to(dt_er)
        with torch.no_grad():
            rn_er.weight.fill_(val_er)
        _assert_raises(ValueError, lambda m_er=rn_er: _export_hf_rmsnorm_weight(m_er), f"B9.1 reject {lbl_er}")

    # B13: Tied-embedding extraction validates equality if lm_head.weight is present & rejects mismatch!
    cfg_tied = planted_128_teacher_config()
    cfg_tied.tie_word_embeddings = True
    t_tied = QwenHybridTeacher(cfg_tied)
    hf_tied_sd = export_teacher_to_hf_state_dict(t_tied, vlm_prefix=True)
    if "lm_head.weight" in hf_tied_sd:
        raise AssertionError("Tied HF export should omit separate lm_head.weight")
    canon_tied = extract_qwen35_or_38_macroblocks(hf_tied_sd, cfg_tied)
    if not torch.equal(canon_tied.embed_tokens, canon_tied.lm_head):
        raise AssertionError("Tied HF extraction did not link lm_head to embed_tokens")
    hf_tied_bad = dict(hf_tied_sd)
    hf_tied_bad["lm_head.weight"] = hf_tied_sd["model.language_model.embed_tokens.weight"] + 1.0
    _assert_raises(ValueError, lambda: extract_qwen35_or_38_macroblocks(hf_tied_bad, cfg_tied), "B13 tied mismatch")
    hf_tied_dup = dict(hf_tied_sd)
    hf_tied_dup["lm_head.weight"] = hf_tied_sd["model.language_model.embed_tokens.weight"].clone()
    canon_tied_dup = extract_qwen35_or_38_macroblocks(hf_tied_dup, cfg_tied)
    if canon_tied_dup.lm_head is not canon_tied_dup.embed_tokens:
        raise AssertionError("B13 tied duplicate lm_head was not canonicalized to embed_tokens")

    # Full-scale schema checks for official Qwen3.5-0.8B & Qwen3.8-27B configs (zero RAM via meta tensors!)
    cfg_08b = qwen35_0p8b_config()
    cfg_27b = qwen38_27b_config()
    schema_08b = expected_hf_qwen_tensor_shapes(cfg_08b, vlm_prefix=True)
    schema_27b = expected_hf_qwen_tensor_shapes(cfg_27b, vlm_prefix=True)
    if len(schema_08b) != 2 + 18 * 14 + 6 * 11:
        raise AssertionError(f"Unexpected Qwen3.5-0.8B tensor count: {len(schema_08b)}")
    if len(schema_27b) != 3 + 48 * 14 + 16 * 11:
        raise AssertionError(f"Unexpected Qwen3.8-27B tensor count: {len(schema_27b)}")
    meta_08b = {k: torch.empty(sh, device="meta") for k, sh in schema_08b.items()}
    meta_27b = {k: torch.empty(sh, device="meta") for k, sh in schema_27b.items()}
    c_meta_08b = extract_qwen35_or_38_macroblocks(meta_08b, cfg_08b)
    c_meta_27b = extract_qwen35_or_38_macroblocks(meta_27b, cfg_27b)
    if len(c_meta_08b.macro_blocks) != 6 or len(c_meta_27b.macro_blocks) != 16:
        raise AssertionError("Meta-tensor HF extraction macro-block count mismatch")

    # 10. End-to-End Exact FP64 Zero-Shot Equivalence: `QwenHybridTeacher` -> `extract_qwen35_or_38_macroblocks`
    #     -> Matched-Width `ChordV70Model` -> Logit Diff MUST be < 1e-13!
    eq_t_cfg = QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=3, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8, partial_rotary_factor=0.25,
        rmsnorm_unit_offset=True, tie_word_embeddings=False,
    )
    eq_teacher = QwenHybridTeacher(eq_t_cfg).double()
    with torch.no_grad():
        for n, p in eq_teacher.named_parameters():
            if n.endswith("norm.weight"):
                p.uniform_(-0.2, 0.2)
    eq_canon = extract_qwen35_or_38_macroblocks(export_teacher_to_hf_state_dict(eq_teacher, vlm_prefix=True), eq_t_cfg)
    eq_s_cfg = ChordV70Config(
        vocab_size=eq_t_cfg.vocab_size, hidden_size=eq_t_cfg.hidden_size,
        n_macro_blocks=eq_t_cfg.n_macro_blocks, delta_per_macro=eq_t_cfg.delta_per_macro,
        ffn_size=eq_t_cfg.ffn_size, delta_num_k_heads=eq_t_cfg.delta_num_k_heads,
        delta_num_v_heads=eq_t_cfg.delta_num_v_heads, delta_head_k_dim=eq_t_cfg.delta_head_k_dim,
        delta_head_v_dim=eq_t_cfg.delta_head_v_dim, attn_num_q_heads=eq_t_cfg.attn_num_q_heads,
        attn_num_kv_heads=eq_t_cfg.attn_num_kv_heads, attn_head_dim=eq_t_cfg.attn_head_dim,
        partial_rotary_factor=eq_t_cfg.partial_rotary_factor, rope_theta=eq_t_cfg.rope_theta,
        rms_norm_eps=eq_t_cfg.rms_norm_eps, use_clos3=False, use_oscillatory_rope=True, osc_pairs=4,
        attn_mode="anchor_exact", use_reversible_rails=True, ffn_stages_per_rail=2, absorbed_rms_gains=True,
    )
    eq_student = ChordV70Model(eq_s_cfg).double()
    with torch.no_grad():
        eq_student.embed_tokens.weight.copy_(eq_canon.embed_tokens)
        eq_student.lm_head.weight.copy_(eq_canon.lm_head * eq_canon.final_norm_gain.unsqueeze(0))
        for m_i, mb_w in enumerate(eq_canon.macro_blocks):
            sb = eq_student.macro_blocks[m_i]
            for j, dw in enumerate(mb_w.deltas):
                sd = sb.deltas[j]
                g_in = dw.input_norm_gain.unsqueeze(0)
                sd.mixer.in_proj_qkv.weight.copy_(dw.in_proj_qkv * g_in)
                sd.mixer.in_proj_z.weight.copy_(dw.in_proj_z * g_in)
                sd.mixer.in_proj_a.weight.copy_(dw.in_proj_a * g_in)
                sd.mixer.in_proj_b.weight.copy_(dw.in_proj_b * g_in)
                sd.mixer.conv.load_from_silu_conv1d(dw.conv1d_weight, dw.conv1d_bias)
                sd.mixer.A_log.copy_(dw.A_log)
                sd.mixer.dt_bias.copy_(dw.dt_bias)
                sd.mixer.norm.weight.copy_(dw.norm_weight)
                sd.mixer.out_proj.weight.copy_(dw.out_proj)
                g_post = dw.post_attn_norm_gain.unsqueeze(0)
                sd.mlp.gate_proj.weight.copy_(dw.gate_proj * g_post)
                sd.mlp.up_proj.weight.copy_(dw.up_proj * g_post)
                sd.mlp.down_proj.weight.copy_(dw.down_proj)
            aw = mb_w.attn
            sa = sb.attn
            g_in = aw.input_norm_gain.unsqueeze(0)
            sa.mixer.q_proj.weight.copy_(aw.q_proj * g_in)
            sa.mixer.k_proj.weight.copy_(aw.k_proj * g_in)
            sa.mixer.v_proj.weight.copy_(aw.v_proj * g_in)
            sa.mixer.q_norm.weight.copy_(aw.q_norm_gain)
            sa.mixer.k_norm.weight.copy_(aw.k_norm_gain)
            sa.mixer.o_proj.weight.copy_(aw.o_proj)
            g_post = aw.post_attn_norm_gain.unsqueeze(0)
            sa.mlp.gate_proj.weight.copy_(aw.gate_proj * g_post)
            sa.mlp.up_proj.weight.copy_(aw.up_proj * g_post)
            sa.mlp.down_proj.weight.copy_(aw.down_proj)
    eq_toks = torch.randint(0, eq_t_cfg.vocab_size, (2, 12))
    eq_logits_t = eq_teacher(eq_toks, doc_ids=doc_ids)
    eq_logits_s = eq_student(eq_toks, doc_ids=doc_ids)
    e2e_exact_transport_err = float((eq_logits_t - eq_logits_s).abs().max().item())
    _assert_finite_le(e2e_exact_transport_err, 1.0e-13, "E2E matched-width exact Teacher->Student transport drift")

    # 11. Empty-sequence (`T = 0`) & FP32/FP16/BF16 secant certificate rounding soundness checks (A9 finiteness-guarded!)
    empty_ids = torch.empty((2, 0), dtype=torch.long)
    empty_doc = torch.empty((2, 0), dtype=torch.long)
    for mod_chk in (teacher, student, eq_student):
        out_empty = mod_chk(empty_ids, doc_ids=empty_doc)
        if tuple(out_empty.shape) != (2, 0, mod_chk.cfg.vocab_size):
            raise AssertionError(f"Empty-sequence shape mismatch: {tuple(out_empty.shape)}")
    for dt_chk in (torch.float32, torch.float16, torch.bfloat16):
        attn_dt = PositiveNullAnchorPagedAttentionV70(
            hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=4, page_size=4, secant_rank=2, page_open_tol=None,
        ).to(dt_chk)
        q_dt = (torch.randn(2, 12, 4, 8) * 3.0).to(dt_chk)
        k_dt = (torch.randn(2, 12, 4, 8) * 3.0).to(dt_chk)
        v_dt = (torch.randn(2, 12, 4, 8) * 50.0).to(dt_chk)
        r_ex_dt, _ = attn_dt._compute_anchor_exact(q_dt.double(), k_dt.double(), v_dt.double(), None)
        r_sc_dt, cert_dt = attn_dt._compute_paged_secant(q_dt, k_dt, v_dt, None)
        per_q_dt = _scaled_l2_norm(r_sc_dt.double() - r_ex_dt, dim=-1)
        if not (
            bool(cert_dt["all_certified"])
            and bool(torch.isfinite(per_q_dt).all().item())
            and bool(torch.isfinite(cert_dt["eps_r"]).all().item())
            and bool((per_q_dt <= cert_dt["eps_r"]).all().item())
        ):
            raise AssertionError(f"Per-query secant cert violated or uncertified for {dt_chk}")

    # 12. `#698`/`#666` Vectorized GPU `paged_secant` Oracle Parity, AST Purity & Live Runtime Sync Trap!
    def _paged_secant_scalar_oracle(
        attn_m: PositiveNullAnchorPagedAttentionV70,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        seg_in: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reference scalar Lean §VI.4 oracle retained strictly inside `--self-test` for parity audits."""
        b_o, t_o, h_o, dh_o = q_in.shape
        orig_dt_o = q_in.dtype
        sc_o = 1.0 / math.sqrt(float(dh_o))
        u64_o = 1.1102230246251565e-16
        tiny64_o = float(torch.finfo(torch.float64).tiny)
        need_kv_o = bool(k_in.requires_grad or v_in.requires_grad)
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            qd_o, kd_o, vd_o = q_in.double(), k_in.double(), v_in.double()
            out_r_o: list[list[list[torch.Tensor]]] = [
                [[torch.zeros((dh_o,), device=q_in.device, dtype=orig_dt_o) for _ in range(h_o)] for _ in range(t_o)]
                for _ in range(b_o)
            ]
            eps_grid_o = torch.zeros((b_o, t_o, h_o), device=q_in.device, dtype=torch.float64)
            max_er_o, max_ea_o, max_ef_o = 0.0, 0.0, 0.0
            all_cert_o = True
            tot_rem_o, open_o = 0, 0
            pg_sz_o, win_sz_o, rk_o = attn_m.page_size, attn_m.window_size, attn_m.secant_rank
            for bi in range(b_o):
                for hi in range(h_o):
                    kr_bh, vr_bh, qr_bh = k_in[bi, :, hi, :], v_in[bi, :, hi, :], q_in[bi, :, hi, :]
                    kb_bh, vb_bh, qb_bh = kd_o[bi, :, hi, :], vd_o[bi, :, hi, :], qd_o[bi, :, hi, :]
                    pages_o: list[dict[str, Any]] = []
                    ps = 0
                    while ps < t_o:
                        pe_idx = min(t_o, ps + pg_sz_o)
                        if seg_in is not None:
                            s0 = int(seg_in[bi, ps].item())
                            while pe_idx > ps + 1 and int(seg_in[bi, pe_idx - 1].item()) != s0:
                                pe_idx -= 1
                            sval = s0
                        else:
                            sval = 0
                        kp_o, vp_o = kb_bh[ps:pe_idx], vb_bh[ps:pe_idx]
                        ml = pe_idx - ps
                        kbar_o, vsum_o, vbar_o = kp_o.mean(dim=0), vp_o.sum(dim=0), vp_o.mean(dim=0)
                        dk_o, dv_o = kp_o - kbar_o.unsqueeze(0), vp_o - vbar_o.unsqueeze(0)
                        r_rad_o = _scaled_l2_norm(dk_o, dim=-1).max()
                        with torch.no_grad():
                            pg_fin_o = bool(
                                (not _has_ieee_subnormal_or_nonfinite(kr_bh[ps:pe_idx]))
                                and (not _has_ieee_subnormal_or_nonfinite(vr_bh[ps:pe_idx]))
                                and _all_safe_normal_or_zero_f64(kp_o.detach())
                                and _all_safe_normal_or_zero_f64(vp_o.detach())
                                and _all_safe_normal_or_zero_f64(kbar_o.detach())
                                and _all_safe_normal_or_zero_f64(vsum_o.detach())
                                and _all_safe_normal_or_zero_f64(dk_o.detach())
                                and _all_safe_normal_or_zero_f64(dv_o.detach())
                                and torch.isfinite(r_rad_o.detach()).all().item()
                            )
                            kam = kp_o.detach().abs().max(dim=0).values if pg_fin_o else torch.full((dh_o,), float("inf"), dtype=torch.float64)
                            kam_n = float(_scaled_l2_norm(kam, dim=-1).item()) if pg_fin_o else float("inf")
                            rk_raw = float(r_rad_o.detach().item()) if pg_fin_o else float("inf")
                            if not (pg_fin_o and _is_safe_normal_f64(rk_raw) and _is_safe_normal_f64(kam_n)):
                                pg_fin_o, rk_ub_o, cr_ub_o = False, float("inf"), float("inf")
                            elif ml <= 1:
                                rk_ub_o, cr_ub_o = 0.0, 0.0
                            else:
                                rk_ub_o = rk_raw * (1.0 + 2.0 * _gamma_f64(dh_o + 6)) + 2.0 * _gamma_f64(dh_o + 6) * kam_n
                                cr_ub_o = float(_scaled_l2_norm(dk_o.detach().sum(dim=0), dim=-1).item()) + float(ml) * 2.0 * _gamma_f64(ml + 4) * (
                                    float(_scaled_l2_norm(kp_o.detach(), dim=-1).max().item()) + float(_scaled_l2_norm(kbar_o.detach(), dim=-1).item())
                                )
                            vnp = _scaled_l2_norm(vp_o.detach(), dim=-1) if pg_fin_o else torch.full((ml,), float("inf"), dtype=torch.float64)
                            vn_max_o = float(vnp.max().item()) if pg_fin_o else float("inf")
                            vn_sum_o = float(vnp.sum().item()) if pg_fin_o else float("inf")
                            sdv_o = float(dv_o.detach().abs().max().item()) if pg_fin_o else float("inf")
                            sdk_o = float(dk_o.detach().abs().max().item()) if pg_fin_o else float("inf")
                        ck_o, bf_o, af_o, up_o = "zero", None, None, None
                        eta_o, cl1_o = float("inf"), float("inf")
                        if pg_fin_o:
                            if ml <= 1:
                                eta_o, cl1_o = 0.0, 0.0
                            elif sdv_o == 0.0 or sdk_o == 0.0:
                                ck_o = "exact_factors" if rk_o >= min(dh_o, ml - 1) else "zero"
                                eta_o, cl1_o = 0.0, 0.0
                            else:
                                with torch.no_grad():
                                    dvu_o, dku_o = dv_o.detach() / sdv_o, dk_o.detach() / sdk_o
                                    dd_l1_o = float((_scaled_l2_norm(dvu_o, dim=-1) * _scaled_l2_norm(dku_o, dim=-1)).sum().item())
                                    covu_o = dvu_o.T @ dku_o
                                if rk_o == 0:
                                    cl1_o = 0.0
                                    eta_o = _validated_spectral_ub_f64(covu_o) + 2.0 * _gamma_f64(ml + 8) * dd_l1_o
                                elif rk_o >= min(dh_o, ml - 1):
                                    ck_o, eta_o, cl1_o = "exact_factors", 2.0 * _gamma_f64(ml + 8) * dd_l1_o, dd_l1_o
                                else:
                                    with torch.no_grad():
                                        uu_o, ss_o, vh_o = torch.linalg.svd(covu_o, full_matrices=False)
                                        re_o = min(rk_o, int(ss_o.numel()))
                                        if need_kv_o:
                                            ck_o = "svd_proj"
                                            up_o = uu_o[:, :re_o].detach()
                                            em_o = covu_o - up_o @ (up_o.T @ covu_o)
                                            cl1_o = (1.0 + float(re_o)) * dd_l1_o
                                        else:
                                            ck_o = "svd_factors"
                                            bf_o = (uu_o[:, :re_o] * ss_o[:re_o]).detach()
                                            af_o = vh_o[:re_o, :].T.detach()
                                            em_o = covu_o - bf_o @ af_o.T
                                            cl1_o = float((_scaled_l2_norm(bf_o, dim=0) * _scaled_l2_norm(af_o, dim=0)).sum().item())
                                        eta_o = _validated_spectral_ub_f64(em_o) + 2.0 * _gamma_f64(ml + 8) * dd_l1_o + 2.0 * _gamma_f64(dh_o + 8) * cl1_o
                        pages_o.append({
                            "start": ps, "end": pe_idx, "seg": sval, "m_len": ml, "W": float(ml),
                            "k_bar": kbar_o, "v_sum": vsum_o, "dk": dk_o, "dv": dv_o,
                            "s_dv": sdv_o, "s_dk": sdk_o, "R_k_t": r_rad_o, "R_k_ub": rk_ub_o,
                            "k_abs_max": kam, "cent_res_ub": cr_ub_o, "v_norm_max": vn_max_o,
                            "v_norm_sum": vn_sum_o, "v_norms_p": vnp, "cov_kind": ck_o,
                            "b_fac": bf_o, "a_fac": af_o, "u_proj": up_o, "eta_u_ub": eta_o,
                            "cov_l1_u_ub": cl1_o, "pg_finite": pg_fin_o, "kp": kp_o, "vp": vp_o,
                        })
                        ps = pe_idx
                    for ti in range(t_o):
                        st = int(seg_in[bi, ti].item()) if seg_in is not None else 0
                        wlo = max(0, ti - win_sz_o + 1)
                        if seg_in is not None:
                            while wlo < ti and int(seg_in[bi, wlo].item()) != st:
                                wlo += 1
                        qt_o = qb_bh[ti]
                        qsc_o = qt_o * sc_o
                        vt_o = vb_bh[ti]
                        qn_o = _scaled_l2_norm(qsc_o, dim=-1)
                        qn_f = float(qn_o.detach().item())
                        qn_ub_o = qn_f * (1.0 + 2.0 * _gamma_f64(dh_o + 6))
                        qabs_o = qsc_o.detach().abs()
                        kw_o, vw_o = kb_bh[wlo : ti + 1], vb_bh[wlo : ti + 1]
                        rem_o: list[dict[str, Any]] = []
                        ext_o: list[tuple[int, int]] = []
                        for pg_i in pages_o:
                            if pg_i["seg"] != st:
                                continue
                            if pg_i["end"] <= wlo:
                                rem_o.append(pg_i)
                            elif pg_i["start"] < wlo < pg_i["end"]:
                                ext_o.append((pg_i["start"], wlo))
                        exk_o = torch.cat([kb_bh[s:e] for s, e in ext_o] + [kw_o], dim=0) if ext_o else kw_o
                        exv_o = torch.cat([vb_bh[s:e] for s, e in ext_o] + [vw_o], dim=0) if ext_o else vw_o
                        svis_o = torch.matmul(exk_o, qsc_o)
                        tot_rem_o += len(rem_o)
                        ex_vn_o = _scaled_l2_norm(exv_o.detach(), dim=-1)
                        ex_vd_o = _scaled_l2_norm(exv_o.detach() - vt_o.detach().unsqueeze(0), dim=-1)
                        mad_o = float((exk_o.detach().abs() @ qabs_o).max().item())
                        mvn_o = float(ex_vn_o.max().item())
                        mvd_o = float(ex_vd_o.max().item())
                        mcde_o = 0.0
                        pevs_o: list[dict[str, Any]] = []
                        for pg_i in rem_o:
                            sb_t = torch.dot(pg_i["k_bar"], qsc_o)
                            dl_t = qn_o * pg_i["R_k_t"]
                            sb_f, dl_f = float(sb_t.detach().item()), float(dl_t.detach().item())
                            dl_ub = 0.0 if (qn_ub_o == 0.0 or pg_i["R_k_ub"] == 0.0) else qn_ub_o * pg_i["R_k_ub"] * (1.0 + 4.0 * u64_o)
                            svsq = 0.0 if (pg_i["s_dv"] == 0.0 or pg_i["s_dk"] == 0.0 or qn_ub_o == 0.0) else pg_i["s_dv"] * (pg_i["s_dk"] * qn_ub_o)
                            pad_o = float(torch.dot(pg_i["k_abs_max"], qabs_o).item())
                            mad_o = max(mad_o, pad_o)
                            mcde_o = max(mcde_o, 2.0 * _gamma_f64(pg_i["m_len"] + 4) * pad_o)
                            mvn_o = max(mvn_o, pg_i["v_norm_max"])
                            mvd_o = max(mvd_o, float(_scaled_l2_norm(pg_i["vp"].detach() - vt_o.detach().unsqueeze(0), dim=-1).max().item()))
                            pevs_o.append({"pg": pg_i, "s_bar_t": sb_t, "delta_t": dl_t, "s_bar_f": sb_f, "delta_f": dl_f, "delta_ub": dl_ub, "sv_sk_q": svsq, "opened": False})
                        mv_ub_o = min(mvn_o, mvd_o) * (1.0 + 2.0 * _gamma_f64(dh_o + 6))
                        ds_o = 2.0 * _gamma_f64(dh_o + 6) * mad_o + mcde_o
                        esc_o = 2.0 * mv_ub_o * math.tanh(min(ds_o, 100.0) * 0.5)
                        while True:
                            ms_o = float(svis_o.detach().max().item())
                            for pev in pevs_o:
                                if pev["opened"]:
                                    ms_o = max(ms_o, float(torch.matmul(pev["pg"]["kp"].detach(), qsc_o.detach()).max().item()))
                                else:
                                    ms_o = max(ms_o, pev["s_bar_f"] + pev["delta_f"])
                            vw_e = torch.exp(svis_o - ms_o)
                            zv_o = vw_e.sum()
                            nv_o = (vw_e.unsqueeze(-1) * exv_o).sum(dim=0)
                            zr_o = torch.zeros((), device=q_in.device, dtype=torch.float64)
                            nr_o = torch.zeros((dh_o,), device=q_in.device, dtype=torch.float64)
                            l1_o = float((vw_e.detach() * ex_vn_o).sum().item())
                            ntok_o = int(exv_o.size(0))
                            es_tot_o, eq_tot_o, cln_o, cld_o = 0.0, 0.0, 0.0, 0.0
                            unop_o: list[tuple[float, dict[str, Any]]] = []
                            for pev in pevs_o:
                                pg_i = pev["pg"]
                                ntok_o += pg_i["m_len"]
                                if pev["opened"]:
                                    sp_o = torch.matmul(pg_i["kp"], qsc_o)
                                    wp_o = torch.exp(sp_o - ms_o)
                                    zr_o = zr_o + wp_o.sum()
                                    nr_o = nr_o + (wp_o.unsqueeze(-1) * pg_i["vp"]).sum(dim=0)
                                    l1_o += float((wp_o.detach() * pg_i["v_norms_p"]).sum().item())
                                else:
                                    eh_t = torch.exp((pev["s_bar_t"] - ms_o) + pev["delta_t"])
                                    uc_t = eh_t * 0.5 * (1.0 + torch.exp(-2.0 * pev["delta_t"]))
                                    td_o = 2.0 * pev["delta_t"]
                                    std_o = torch.where(td_o > 1.0e-7, td_o, torch.ones_like(td_o))
                                    bc_t = eh_t * torch.where(td_o > 1.0e-7, -torch.expm1(-std_o) / std_o, 1.0 - pev["delta_t"] + (2.0 / 3.0) * pev["delta_t"] * pev["delta_t"])
                                    zr_o = zr_o + pg_i["W"] * uc_t
                                    ck_i = pg_i["cov_kind"]
                                    if ck_i == "zero":
                                        cq_o = torch.zeros((dh_o,), device=q_in.device, dtype=torch.float64)
                                    elif ck_i == "exact_factors":
                                        cq_o = pg_i["dv"].T @ (pg_i["dk"] @ qsc_o)
                                    elif ck_i == "svd_factors":
                                        cq_o = pg_i["s_dv"] * (pg_i["b_fac"] @ (pg_i["a_fac"].T @ (pg_i["s_dk"] * qsc_o)))
                                    else:
                                        cq_o = pg_i["u_proj"] @ (pg_i["u_proj"].T @ (pg_i["dv"].T @ (pg_i["dk"] @ qsc_o)))
                                    nr_o = nr_o + uc_t * pg_i["v_sum"] + bc_t * cq_o
                                    dub_o = pev["delta_ub"]
                                    ea_ub = (pev["s_bar_f"] - ms_o) + dub_o
                                    eh_ub = math.exp(ea_ub) if ea_ub <= 700.0 else float("inf")
                                    em1_o = -math.expm1(-dub_o)
                                    es_c = pg_i["W"] * 0.5 * eh_ub * em1_o * em1_o * (1.0 + 8.0 * u64_o)
                                    bc_ub = eh_ub * (1.0 - dub_o + (2.0 / 3.0) * dub_o * dub_o) if dub_o <= 1.0e-7 else eh_ub * (-math.expm1(-2.0 * dub_o)) / (2.0 * dub_o)
                                    bc_ub = max(bc_ub, float(bc_t.detach().item())) * (1.0 + 8.0 * u64_o)
                                    dvc_o = bc_ub * 2.0 * _gamma_f64(pg_i["m_len"] + 4) * pg_i["W"] * pg_i["v_norm_max"] * dub_o
                                    qet_o = bc_ub * pev["sv_sk_q"] * pg_i["eta_u_ub"] + dvc_o
                                    cd_o = bc_ub * qn_ub_o * pg_i["cent_res_ub"] if pg_i["cent_res_ub"] > 0.0 else 0.0
                                    cn_o = cd_o * pg_i["v_norm_max"]
                                    es_tot_o += es_c
                                    eq_tot_o += qet_o
                                    cld_o += cd_o
                                    cln_o += cn_o
                                    l1_o += float(uc_t.detach().item()) * pg_i["v_norm_sum"] + bc_ub * pev["sv_sk_q"] * pg_i["cov_l1_u_ub"]
                                    unop_o.append((2.0 * mv_ub_o * es_c + qet_o, pev))
                            zh_o = zv_o + zr_o
                            yh_o = (nv_o + nr_o) / zh_o
                            zh_f = float(zh_o.detach().item())
                            no_o = ntok_o + dh_o + 24
                            gd_o, gn_o = 2.0 * _gamma_f64(no_o + 8), 2.0 * _gamma_f64(no_o + dh_o + 12)
                            zlb_o = zh_f * (1.0 - gd_o)
                            yhn_o = float(_scaled_l2_norm(yh_o.detach(), dim=-1).item())
                            ea_o = (2.0 * mv_ub_o * es_tot_o + eq_tot_o + cln_o + mv_ub_o * cld_o) / zlb_o
                            yr_o = yh_o if orig_dt_o == torch.float64 else yh_o.to(dtype=orig_dt_o)
                            ef64_o = (gn_o * l1_o + yhn_o * gd_o * zh_f) / zlb_o + 4.0 * u64_o * math.sqrt(float(dh_o)) * yhn_o + float(no_o) * tiny64_o * math.sqrt(float(dh_o))
                            if orig_dt_o != torch.float64:
                                ycd_o = yr_o.detach().double()
                                ec_o = float(_scaled_l2_norm(ycd_o - yh_o.detach(), dim=-1).item()) * (1.0 + 2.0 * _gamma_f64(dh_o + 6)) + 2.0 * u64_o * math.sqrt(float(dh_o)) * (yhn_o + float(_scaled_l2_norm(ycd_o, dim=-1).item()))
                            else:
                                ec_o = 0.0
                            ef_o = (esc_o + ef64_o + ec_o) * (1.0 + 8.0 * u64_o)
                            er_o = (ea_o + ef_o) * (1.0 + 8.0 * u64_o)
                            if attn_m.page_open_tol is not None and ((not math.isfinite(er_o)) or er_o > attn_m.page_open_tol) and len(unop_o) > 0:
                                wsc_o, wpe_o = -1.0, unop_o[0][1]
                                for sv_i, cp_i in unop_o:
                                    if not math.isfinite(sv_i):
                                        wpe_o = cp_i
                                        break
                                    if sv_i > wsc_o:
                                        wsc_o, wpe_o = sv_i, cp_i
                                wpe_o["opened"] = True
                                open_o += 1
                                continue
                            out_r_o[bi][ti][hi] = yr_o
                            eps_grid_o[bi, ti, hi] = er_o
                            max_er_o = _max_cert_f64(max_er_o, er_o)
                            max_ea_o = _max_cert_f64(max_ea_o, ea_o)
                            max_ef_o = _max_cert_f64(max_ef_o, ef_o)
                            if not math.isfinite(er_o):
                                all_cert_o = False
                            break
            out_f_o = torch.stack([torch.stack([torch.stack(out_r_o[bi][ti], dim=0) for ti in range(t_o)], dim=0) for bi in range(b_o)], dim=0)
            tol_ok_o = all_cert_o and (attn_m.page_open_tol is None or max_er_o <= attn_m.page_open_tol)
        return out_f_o, {
            "mode": "paged_secant", "eps_r_max": max_er_o, "eps_r": eps_grid_o,
            "eps_r_analytical_max": max_ea_o, "eps_r_fp_max": max_ef_o,
            "all_certified": all_cert_o, "tol_satisfied": tol_ok_o,
            "opened_pages": open_o, "total_remote_pages": tot_rem_o,
        }

    # 12a. Exact oracle parity sweep: FP64 (< 1e-11) & FP32 (< 1e-5) across tol=None, finite tol partial opens,
    #      multi-doc doc_ids (singleton + short + partial + multi-page), GQA, odd seq_len, ranks 0/2/4, and grads!
    oracle_fp64_out_max_diff = 0.0
    oracle_fp64_eps_max_diff = 0.0
    oracle_fp64_grad_max_diff = 0.0
    oracle_fp32_out_max_diff = 0.0
    oracle_fp32_eps_max_diff = 0.0
    parity_cases = [
        # (label, bsz, seqlen, heads, d_h, win, page, rank, tol, doc_pattern, dtype, check_grad)
        ("fp64_odd_multidoc_tol_none_r0", 2, 19, 4, 8, 5, 4, 0, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_none_r2", 2, 19, 4, 8, 5, 4, 2, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_none_r4", 2, 19, 4, 8, 5, 4, 4, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_partial", 2, 19, 4, 8, 4, 4, 2, 0.25, "mixed", torch.float64, True),
        ("fp64_odd7_single_tol_partial", 2, 23, 2, 8, 3, 7, 2, 0.15, "none", torch.float64, False),
        ("fp32_odd_multidoc_tol_none", 2, 19, 4, 8, 4, 4, 2, None, "mixed", torch.float32, False),
        ("fp32_odd_multidoc_tol_partial", 2, 19, 4, 8, 4, 4, 2, 0.25, "mixed", torch.float32, False),
    ]
    for lbl_p, b_p, t_p, h_p, dh_p, w_p, pg_p, rk_p, tol_p, dp_p, dt_p, chk_g in parity_cases:
        torch.manual_seed(7000 + len(lbl_p) + rk_p)
        am_p = PositiveNullAnchorPagedAttentionV70(
            hidden_size=h_p * dh_p, num_q_heads=h_p, num_kv_heads=max(1, h_p // 2), head_dim=dh_p,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=w_p, page_size=pg_p, secant_rank=rk_p, page_open_tol=tol_p,
        ).to(dt_p)
        q_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.4).to(dt_p)
        k_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.4).to(dt_p)
        v_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.5).to(dt_p)
        if dp_p == "mixed":
            doc_p = torch.zeros((b_p, t_p), dtype=torch.long)
            # Row 0: singleton doc [0], short doc [1..3], long doc [4..18]; Row 1: two medium docs [0..9], [10..18]
            doc_p[0, 0] = 0
            doc_p[0, 1:4] = 1
            doc_p[0, 4:] = 2
            doc_p[1, :10] = 10
            doc_p[1, 10:] = 11
            seg_p = _compute_doc_segment_ids(doc_p)
        else:
            seg_p = None
        qv = q_p.clone().requires_grad_(chk_g)
        kv = k_p.clone().requires_grad_(chk_g)
        vv = v_p.clone().requires_grad_(chk_g)
        qo = q_p.clone().requires_grad_(chk_g)
        ko = k_p.clone().requires_grad_(chk_g)
        vo = v_p.clone().requires_grad_(chk_g)

        out_v, cert_v = am_p._compute_paged_secant(qv, kv, vv, seg_p)
        out_o, cert_o = _paged_secant_scalar_oracle(am_p, qo, ko, vo, seg_p)
        out_diff = float((out_v.double() - out_o.double()).abs().max().item())
        eps_diff = float((cert_v["eps_r"] - cert_o["eps_r"]).abs().max().item())
        if int(cert_v["opened_pages"]) != int(cert_o["opened_pages"]):
            raise AssertionError(f"{lbl_p}: opened_pages mismatch vec={cert_v['opened_pages']} vs oracle={cert_o['opened_pages']}")
        if int(cert_v["total_remote_pages"]) != int(cert_o["total_remote_pages"]):
            raise AssertionError(f"{lbl_p}: total_remote_pages mismatch vec={cert_v['total_remote_pages']} vs oracle={cert_o['total_remote_pages']}")
        if bool(cert_v["all_certified"]) != bool(cert_o["all_certified"]) or bool(cert_v["tol_satisfied"]) != bool(cert_o["tol_satisfied"]):
            raise AssertionError(f"{lbl_p}: cert flags mismatch vec={cert_v} vs oracle={cert_o}")
        if dt_p == torch.float64:
            oracle_fp64_out_max_diff = _max_err_nan_prop(oracle_fp64_out_max_diff, out_diff)
            oracle_fp64_eps_max_diff = _max_err_nan_prop(oracle_fp64_eps_max_diff, eps_diff)
            _assert_finite_le(out_diff, 1.0e-11, f"{lbl_p} FP64 output parity")
            _assert_finite_le(eps_diff, 1.0e-11, f"{lbl_p} FP64 eps_r parity")
            if chk_g:
                g_w = torch.randn_like(out_v)
                (out_v * g_w).sum().backward()
                (out_o * g_w).sum().backward()
                for nm_pg, gv_t, go_t in (("q", qv.grad, qo.grad), ("k", kv.grad, ko.grad), ("v", vv.grad, vo.grad)):
                    assert gv_t is not None and go_t is not None
                    gd_err = float((gv_t - go_t).abs().max().item())
                    oracle_fp64_grad_max_diff = _max_err_nan_prop(oracle_fp64_grad_max_diff, gd_err)
                    _assert_finite_le(gd_err, 1.0e-11, f"{lbl_p} FP64 {nm_pg}.grad parity")
        else:
            oracle_fp32_out_max_diff = _max_err_nan_prop(oracle_fp32_out_max_diff, out_diff)
            oracle_fp32_eps_max_diff = _max_err_nan_prop(oracle_fp32_eps_max_diff, eps_diff)
            _assert_finite_le(out_diff, 1.0e-5, f"{lbl_p} FP32 output parity")
            _assert_finite_le(eps_diff, 1.0e-5, f"{lbl_p} FP32 eps_r parity")

    # 12b. Thin-QR [P x P] SVD high-d_h (`d_h = 80 > 64, P = 6 < d_h`) parity & cert soundness (ranks 0, 2, 5)!
    torch.manual_seed(7080)
    q_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.25
    k_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.25
    v_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.5
    thin_qr_out_max_diff = 0.0
    for rk_qr in (0, 2, 5):
        for nkg_qr in (False, True):
            am_qr = PositiveNullAnchorPagedAttentionV70(
                hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
                partial_rotary_factor=0.25, default_mode="paged_secant",
                window_size=3, page_size=6, secant_rank=rk_qr, page_open_tol=None,
            ).double()
            qv_qr = q_qr.clone().requires_grad_(nkg_qr)
            kv_qr = k_qr.clone().requires_grad_(nkg_qr)
            vv_qr = v_qr.clone().requires_grad_(nkg_qr)
            out_qr_v, cert_qr_v = am_qr._compute_paged_secant(qv_qr, kv_qr, vv_qr, None)
            out_qr_o, _ = _paged_secant_scalar_oracle(am_qr, q_qr, k_qr.clone().requires_grad_(nkg_qr), v_qr.clone().requires_grad_(nkg_qr), None)
            out_qr_ex, _ = am_qr._compute_anchor_exact(q_qr, k_qr, v_qr, None)
            qr_diff = float((out_qr_v.detach() - out_qr_o.detach()).abs().max().item())
            thin_qr_out_max_diff = _max_err_nan_prop(thin_qr_out_max_diff, qr_diff)
            _assert_finite_le(qr_diff, 1.0e-11, f"Thin-QR d_h=80 rank={rk_qr} grad={nkg_qr} output parity")
            per_q_qr = _scaled_l2_norm(out_qr_v.detach() - out_qr_ex, dim=-1)
            if not (bool(cert_qr_v["all_certified"]) and bool((per_q_qr <= cert_qr_v["eps_r"]).all().item())):
                raise AssertionError(f"Thin-QR d_h=80 rank={rk_qr} grad={nkg_qr} cert violated")
            if nkg_qr:
                out_qr_v.sum().backward()
                for g_t in (qv_qr.grad, kv_qr.grad, vv_qr.grad):
                    if g_t is None or not bool(torch.isfinite(g_t).all().item()):
                        raise AssertionError(f"Thin-QR d_h=80 rank={rk_qr} nonfinite grad")

    # 12c. Fast FP32 training path (`need_cert=False, tol=None`) parity + extreme value overflow immunity + causal inf isolation!
    am_fast = PositiveNullAnchorPagedAttentionV70(
        hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=3, page_size=6, secant_rank=2, page_open_tol=None,
    )
    q_f32 = q_qr.float().clone().requires_grad_(True)
    k_f32 = k_qr.float().clone().requires_grad_(True)
    v_f32 = v_qr.float().clone().requires_grad_(True)
    out_fast, _ = am_fast._compute_paged_secant(q_f32, k_f32, v_f32, None, need_cert=False)
    out_cert_f32, _ = am_fast._compute_paged_secant(q_f32.detach(), k_f32.detach(), v_f32.detach(), None, need_cert=True)
    fast_fp32_diff = float((out_fast.detach() - out_cert_f32).abs().max().item())
    _assert_finite_le(fast_fp32_diff, 1.0e-5, "Fast FP32 path vs certified FP64 parity (d_h=80 thin-QR)")
    out_fast.sum().backward()
    for g_t in (q_f32.grad, k_f32.grad, v_f32.grad):
        if g_t is None or not bool(torch.isfinite(g_t).all().item()):
            raise AssertionError("Fast FP32 path produced nonfinite gradients")
    # Extreme 0.75 * finfo(fp32).max overflow immunity in fast FP32 path
    mx_f32 = 0.75 * float(torch.finfo(torch.float32).max)
    am_fast1 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    )
    r_ext_f32, _ = am_fast1._compute_paged_secant(
        torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float32),
        torch.tensor([[[[3.0]], [[-3.0]], [[0.0]]]], dtype=torch.float32),
        torch.tensor([[[[mx_f32]], [[-mx_f32]], [[0.0]]]], dtype=torch.float32),
        None,
        need_cert=False,
    )
    if not bool(torch.isfinite(r_ext_f32).all().item()):
        raise AssertionError(f"Fast FP32 path overflowed on 0.75*finfo.max: {r_ext_f32}")
    # Causal isolation against future-token +inf and cross-doc NaN on BOTH certified FP64 AND fast FP32/BF16 paths (B1!)
    r_iso, cert_iso = am_fast1._compute_paged_secant(
        torch.zeros((1, 2, 1, 1), dtype=torch.float64),
        torch.zeros((1, 2, 1, 1), dtype=torch.float64),
        torch.tensor([[[[1.0]], [[float("inf")]]]], dtype=torch.float64),
        None,
    )
    _assert_finite_le(abs(float(r_iso[0, 0, 0, 0].item()) - 1.0), 1.0e-14, "Causal isolation t=0 contaminated by future inf")
    if (not math.isfinite(float(cert_iso["eps_r"][0, 0, 0].item()))) or (not math.isinf(float(cert_iso["eps_r"][0, 1, 0].item()))):
        raise AssertionError(f"Causal isolation per-query eps_r invalid: {cert_iso['eps_r']}")
    for dt_b1 in (torch.float32, torch.bfloat16):
        am_b1_f = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=2, page_size=2, secant_rank=1, page_open_tol=None,
        ).to(dt_b1)
        # 6 tokens: doc 0 = [0..3] (remote page [0:2], local [2:4]), doc 1 = [4..5] with inf k & NaN v!
        q_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        k_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        v_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 2.0
        k_b1f[0, 4, 0, 0] = float("inf")
        v_b1f[0, 5, 0, 0] = float("nan")
        seg_b1f = _compute_doc_segment_ids(torch.tensor([[0, 0, 0, 0, 1, 1]], dtype=torch.long))
        # Also test future inf inside the SAME doc (t=3 has v=+inf -> t=0,1,2 MUST stay exact 2.0!)
        r_b1_cross, _ = am_b1_f._compute_paged_secant(q_b1f, k_b1f, v_b1f, seg_b1f, need_cert=False)
        _assert_finite_le(float((r_b1_cross[0, :4, 0].float() - 2.0).abs().max().item()), 1.0e-2, f"B1 fast {dt_b1} cross-doc inf/NaN isolation")
        if not bool(torch.isnan(r_b1_cross[0, 4:, 0]).all().item()):
            raise AssertionError(f"B1 fast {dt_b1} failed to propagate NaN on affected doc 1: {r_b1_cross[0, 4:, 0]}")
        v_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 2.0
        v_b1_fut[0, 3, 0, 0] = float("inf")
        q_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        k_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        r_b1_fut, _ = am_b1_f._compute_paged_secant(q_b1_fut, k_b1_fut, v_b1_fut, None, need_cert=False)
        _assert_finite_le(float((r_b1_fut[0, :3, 0].float() - 2.0).abs().max().item()), 1.0e-2, f"B1 fast {dt_b1} future-inf causal isolation")
        if not bool(torch.isnan(r_b1_fut[0, 3:, 0]).all().item()):
            raise AssertionError(f"B1 fast {dt_b1} failed to propagate NaN for t>=3: {r_b1_fut[0, 3:, 0]}")

    # 12c1. Round-2 B1 Backward Isolation Regression (invalid query with large remote scores s_rem ~ 99):
    # Reproduces B=2, H=2, T=256, d=256, W=P=16, r=7, q=k=1.5 (every 16th key negated), final v = inf/NaN,
    # loss = out[:, 0].sum() -> token-0 q/k/v grads MUST stay finite & match clean reference in FP32 & BF16!
    am_b1_bwd = PositiveNullAnchorPagedAttentionV70(
        hidden_size=512, num_q_heads=2, num_kv_heads=1, head_dim=256,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=16, page_size=16, secant_rank=7, page_open_tol=None,
    )
    for dt_b1b in (torch.float32, torch.bfloat16):
        q_cln = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b, requires_grad=True)
        k_cln_base = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b)
        k_cln_base[:, ::16, :, :] = -1.5
        k_cln = k_cln_base.clone().requires_grad_(True)
        v_cln = torch.ones((2, 256, 2, 256), dtype=dt_b1b, requires_grad=True)
        out_cln, _ = am_b1_bwd._compute_paged_secant(q_cln, k_cln, v_cln, None, need_cert=False)
        out_cln[:, 0].float().sum().backward()
        for bad_val in (float("inf"), float("nan")):
            q_bad = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b, requires_grad=True)
            k_bad = k_cln_base.clone().requires_grad_(True)
            v_bad_base = torch.ones((2, 256, 2, 256), dtype=dt_b1b)
            v_bad_base[:, -1, :, :] = bad_val
            v_bad = v_bad_base.clone().requires_grad_(True)
            out_bad, _ = am_b1_bwd._compute_paged_secant(q_bad, k_bad, v_bad, None, need_cert=False)
            out_bad[:, 0].float().sum().backward()
            for nm_g, g_b, g_c in (
                ("q", q_bad.grad, q_cln.grad),
                ("k", k_bad.grad, k_cln.grad),
                ("v", v_bad.grad, v_cln.grad),
            ):
                assert g_b is not None and g_c is not None
                if not bool(torch.isfinite(g_b[:, 0]).all().item()):
                    raise AssertionError(f"Round-2 B1 {dt_b1b} bad={bad_val}: nonfinite token-0 {nm_g}.grad")
                _assert_finite_le(
                    float((g_b[:, 0].float() - g_c[:, 0].float()).abs().max().item()),
                    1.0e-5,
                    f"Round-2 B1 {dt_b1b} bad={bad_val} token-0 {nm_g}.grad parity",
                )
    # Also verify certified FP64 backward isolation when invalid query has s_rem > 709 (FP64 exp overflow threshold!)
    am_b1_f64 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=1, page_open_tol=None,
    ).double()
    q_f64b = torch.full((1, 4, 1, 4), 25.0, dtype=torch.float64, requires_grad=True)
    k_f64b = torch.tensor([[[[25.0] * 4], [[-25.0] * 4], [[25.0] * 4], [[25.0] * 4]]], dtype=torch.float64, requires_grad=True)
    v_f64b = torch.tensor([[[[1.0] * 4], [[2.0] * 4], [[3.0] * 4], [[float("inf")] * 4]]], dtype=torch.float64, requires_grad=True)
    out_f64b, _ = am_b1_f64._compute_paged_secant(q_f64b, k_f64b, v_f64b, None, need_cert=True)
    out_f64b[:, 0].sum().backward()
    for nm_g, g_b in (("q", q_f64b.grad), ("k", k_f64b.grad), ("v", v_f64b.grad)):
        if g_b is None or not bool(torch.isfinite(g_b[:, 0]).all().item()):
            raise AssertionError(f"Round-2 B1 certified FP64 s_rem>709: nonfinite token-0 {nm_g}.grad")
    # Round-3 B1: certified FP64 intermediate nonfinite query q[t] (`T=16` & `T=256`, `inf` and `nan`)
    # MUST NOT contaminate token-0 q.grad / k.grad / v.grad via 0 * Inf/NaN in backward!
    for t_r3, wp_r3 in ((16, 4), (256, 16)):
        am_r3 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=wp_r3, page_size=wp_r3, secant_rank=2, page_open_tol=None,
        ).double()
        torch.manual_seed(7300 + t_r3)
        q_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        k_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        v_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        q_r3_c = q_r3_base.clone().requires_grad_(True)
        k_r3_c = k_r3_base.clone().requires_grad_(True)
        v_r3_c = v_r3_base.clone().requires_grad_(True)
        o_r3_c, _ = am_r3._compute_paged_secant(q_r3_c, k_r3_c, v_r3_c, None, need_cert=True)
        o_r3_c[:, 0].sum().backward()
        mid_t = t_r3 // 2
        for bad_q_val in (float("inf"), float("nan")):
            q_r3_b = q_r3_base.clone()
            q_r3_b[:, mid_t, 0, 0] = bad_q_val
            q_r3_b.requires_grad_(True)
            k_r3_b = k_r3_base.clone().requires_grad_(True)
            v_r3_b = v_r3_base.clone().requires_grad_(True)
            o_r3_b, cert_r3_b = am_r3._compute_paged_secant(q_r3_b, k_r3_b, v_r3_b, None, need_cert=True)
            if bool(cert_r3_b["all_certified"]) or (not math.isinf(float(cert_r3_b["eps_r"][0, mid_t, 0].item()))):
                raise AssertionError(f"Round-3 B1 T={t_r3} bad_q={bad_q_val}: failed to fail closed at mid_t")
            o_r3_b[:, 0].sum().backward()
            for nm_g, g_b, g_c in (
                ("q", q_r3_b.grad, q_r3_c.grad),
                ("k", k_r3_b.grad, k_r3_c.grad),
                ("v", v_r3_b.grad, v_r3_c.grad),
            ):
                assert g_b is not None and g_c is not None
                if not bool(torch.isfinite(g_b[:, 0]).all().item()):
                    raise AssertionError(f"Round-3 B1 T={t_r3} bad_q={bad_q_val}: nonfinite token-0 {nm_g}.grad")
                _assert_finite_le(
                    float((g_b[:, 0] - g_c[:, 0]).abs().max().item()),
                    1.0e-12,
                    f"Round-3 B1 T={t_r3} bad_q={bad_q_val} token-0 {nm_g}.grad parity",
                )

    # 12c2. B2 Large-workload exact value-difference & adaptive-opening parity counterexample!
    # Exact analytical construction (`B=8, H=8, d=256, W=P=16, r=4, tol=0.6`, 32-tok doc + singleton docs,
    # total B*H*T*T*d_h = 8*8*34*34*256 = 18.9M > 4M forcing the bounded-memory striped/centroid-shifted path!):
    am_b2_lg = PositiveNullAnchorPagedAttentionV70(
        hidden_size=2048, num_q_heads=8, num_kv_heads=2, head_dim=256,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=16, page_size=16, secant_rank=4, page_open_tol=0.6,
    ).double()
    t_b2_lg = 34  # 32-token doc [0..31] + 2 singleton docs [32], [33] -> B*H*T*T*d_h = 18.9M > 4M!
    q_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    k_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    v_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    k_b2_lg[:, 0, :, 0] = 1.0
    k_b2_lg[:, 1, :, 0] = -1.0
    v_b2_lg[:, :16, :, 0] = 3.0
    v_b2_lg[:, 16:32, :, 0] = 2.0
    q_b2_lg[:, 31, :, 0] = 16.0  # q_s = 16 / sqrt(256) = 1.0 -> Delta_c = 1.0!
    doc_b2_lg = torch.zeros((8, t_b2_lg), dtype=torch.long)
    doc_b2_lg[:, 32] = 1
    doc_b2_lg[:, 33] = 2
    seg_b2_lg = _compute_doc_segment_ids(doc_b2_lg)
    out_b2_lg, cert_b2_lg = am_b2_lg._compute_paged_secant(q_b2_lg, k_b2_lg, v_b2_lg, seg_b2_lg)
    # Oracle on slice [0:1, :, 0:1, :] (all 8x8 batch/head slices are identical!)
    out_b2_o, cert_b2_o = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_lg[:1, :, :1, :], k_b2_lg[:1, :, :1, :], v_b2_lg[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    b2_lg_out_diff = float((out_b2_lg[0, :, 0, :] - out_b2_o[0, :, 0, :]).abs().max().item())
    b2_lg_eps_diff = float((cert_b2_lg["eps_r"][0, :, 0] - cert_b2_o["eps_r"][0, :, 0]).abs().max().item())
    _assert_finite_le(b2_lg_out_diff, 1.0e-11, "B2 large-workload exact value-diff output parity")
    _assert_finite_le(b2_lg_eps_diff, 1.0e-11, "B2 large-workload exact value-diff eps_r parity")
    if int(cert_b2_lg["opened_pages"]) != 64 * int(cert_b2_o["opened_pages"]) or int(cert_b2_lg["opened_pages"]) != 0:
        raise AssertionError(
            f"B2 large-workload spurious page opening: vec={cert_b2_lg['opened_pages']} vs 64*oracle={64 * int(cert_b2_o['opened_pages'])}"
        )
    # Also verify non-constant remote page values on large-workload striped path (B=8, H=8, T=34, d=256),
    # BOTH unit scale (abs <= 1e-11) AND huge common offset=1e6 (rel <= 1e-13, immune to offset cancellation!)
    torch.manual_seed(7256)
    q_b2_r = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.2
    k_b2_r = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.2
    v_b2_r0 = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.5
    out_b2_r0v, cert_b2_r0v = am_b2_lg._compute_paged_secant(q_b2_r, k_b2_r, v_b2_r0, seg_b2_lg)
    out_b2_r0o, cert_b2_r0o = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_r[:1, :, :1, :], k_b2_r[:1, :, :1, :], v_b2_r0[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    _assert_finite_le(
        float((out_b2_r0v[0, :, 0, :] - out_b2_r0o[0, :, 0, :]).abs().max().item()),
        1.0e-11,
        "B2 large-workload non-constant unit-scale output parity",
    )
    _assert_finite_le(
        float((cert_b2_r0v["eps_r"][0, :, 0] - cert_b2_r0o["eps_r"][0, :, 0]).abs().max().item()),
        1.0e-11,
        "B2 large-workload non-constant unit-scale eps_r parity",
    )
    v_b2_r = v_b2_r0 + 1.0e6  # huge common offset (1 FP64 ULP ~ 1.16e-10; tests offset-cancellation immunity!)
    out_b2_rv, cert_b2_rv = am_b2_lg._compute_paged_secant(q_b2_r, k_b2_r, v_b2_r, seg_b2_lg)
    out_b2_ro, cert_b2_ro = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_r[:1, :, :1, :], k_b2_r[:1, :, :1, :], v_b2_r[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    _assert_finite_le(
        float((out_b2_rv[0, :, 0, :] - out_b2_ro[0, :, 0, :]).abs().max().item()) / 1.0e6,
        1.0e-13,
        "B2 large-workload non-constant offset=1e6 rel output parity",
    )
    _assert_finite_le(
        float((cert_b2_rv["eps_r"][0, :, 0] - cert_b2_ro["eps_r"][0, :, 0]).abs().max().item()),
        1.0e-9,
        "B2 large-workload non-constant offset=1e6 eps_r parity",
    )

    # 12d. Long-context striped path (`seq_len = 544 > 512`, O(B*H*T*(W+P+N_p)) linear memory!)
    torch.manual_seed(7544)
    q_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.25
    k_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.25
    v_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.5
    doc_lc = torch.zeros((1, 544), dtype=torch.long)
    doc_lc[:, 270:] = 1
    seg_lc = _compute_doc_segment_ids(doc_lc)
    for tol_lc in (None, 0.5):
        am_lc = PositiveNullAnchorPagedAttentionV70(
            hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=16, page_size=16, secant_rank=2, page_open_tol=tol_lc,
        ).double()
        out_lc, cert_lc = am_lc._compute_paged_secant(q_lc, k_lc, v_lc, seg_lc)
        out_lc_ex, _ = am_lc._compute_anchor_exact(q_lc, k_lc, v_lc, seg_lc)
        err_lc = _scaled_l2_norm(out_lc - out_lc_ex, dim=-1)
        if not (bool(cert_lc["all_certified"]) and bool(cert_lc["tol_satisfied"]) and bool((err_lc <= cert_lc["eps_r"]).all().item())):
            raise AssertionError(f"Long-context T=544 tol={tol_lc} cert violated: {cert_lc}")

    # 12e. AST Purity Audit (`#666`/`#698`): STRICTLY 0 `.cpu()`, `.item()`, `.tolist()`, `.numpy()`, `while` loops!
    forbidden_attrs = {"cpu", "item", "tolist", "numpy"}
    for meth_obj in (
        PositiveNullAnchorPagedAttentionV70._compute_paged_secant,
        PositiveNullAnchorPagedAttentionV70._compute_paged_secant_fast_fp32,
        PositiveNullAnchorPagedAttentionV70._paged_secant_partition,
    ):
        tree_m = ast.parse(textwrap.dedent(inspect.getsource(meth_obj)))
        for node_m in ast.walk(tree_m):
            if isinstance(node_m, ast.While):
                raise AssertionError(f"AST purity violation: while-loop found in {meth_obj.__name__}")
            if isinstance(node_m, ast.Call) and isinstance(node_m.func, ast.Attribute) and node_m.func.attr in forbidden_attrs:
                raise AssertionError(f"AST purity violation: .{node_m.func.attr}() found in {meth_obj.__name__}")

    # 12f. Live Runtime Host-Sync Trap (`#666`/`#698`): monkeypatch Tensor.{cpu,item,tolist,numpy} -> 0 calls allowed!
    orig_t_cpu = torch.Tensor.cpu
    orig_t_item = torch.Tensor.item
    orig_t_tolist = torch.Tensor.tolist
    orig_t_numpy = torch.Tensor.numpy
    sync_calls: list[str] = []

    def _make_sync_trap(name_s: str):
        def _trapped(self_t: Any, *args_t: Any, **kwargs_t: Any) -> Any:
            sync_calls.append(name_s)
            raise AssertionError(f"Runtime host-sync trap triggered: Tensor.{name_s}() called inside _compute_paged_secant!")
        return _trapped

    am_trap_none = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=None,
    ).double()
    am_trap_tol = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=0.25,
    ).double()
    am_trap_bf16 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=3, page_size=6, secant_rank=2, page_open_tol=None,
    ).to(torch.bfloat16)
    am_trap_r0 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=0, page_open_tol=None,
    )
    q_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    k_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    v_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    seg_tr = _compute_doc_segment_ids(torch.cat([torch.zeros((2, 11), dtype=torch.long), torch.ones((2, 8), dtype=torch.long)], dim=1))
    q_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    k_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    v_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    mdl_trap_cfg = ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.25, use_clos3=False, attn_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=None, tie_word_embeddings=True,
    )
    mdl_trap = ChordV70Model(mdl_trap_cfg).to(torch.bfloat16)
    ids_trap = torch.randint(0, 64, (2, 19), dtype=torch.long)

    torch.Tensor.cpu = _make_sync_trap("cpu")  # type: ignore[method-assign]
    torch.Tensor.item = _make_sync_trap("item")  # type: ignore[method-assign]
    torch.Tensor.tolist = _make_sync_trap("tolist")  # type: ignore[method-assign]
    torch.Tensor.numpy = _make_sync_trap("numpy")  # type: ignore[method-assign]
    try:
        o_t1, c_t1 = am_trap_none._compute_paged_secant(q_tr, k_tr, v_tr, seg_tr)
        o_t1.sum().backward()
        o_t2, c_t2 = am_trap_tol._compute_paged_secant(q_tr.detach().requires_grad_(True), k_tr.detach().requires_grad_(True), v_tr.detach().requires_grad_(True), seg_tr)
        o_t2.sum().backward()
        o_t3, _ = am_trap_bf16._compute_paged_secant(q_tr_bf, k_tr_bf, v_tr_bf, None, need_cert=False)
        o_t3.float().sum().backward()
        o_t4, _ = am_trap_r0._compute_paged_secant(q_tr.detach().float(), k_tr.detach().float(), v_tr.detach().float(), seg_tr)
        o_mdl = mdl_trap(ids_trap, doc_ids=seg_tr, attn_mode="paged_secant", return_trace=False)
        o_mdl.float().sum().backward()
    finally:
        torch.Tensor.cpu = orig_t_cpu  # type: ignore[method-assign]
        torch.Tensor.item = orig_t_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_t_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_t_numpy  # type: ignore[method-assign]

    if sync_calls:
        raise AssertionError(f"Runtime host-sync trap recorded calls: {sync_calls}")
    # Verify _LazyPagedSecantCert materializes exact Python float/bool/int types AFTER exiting trap!
    if not (
        isinstance(c_t2, dict)
        and isinstance(c_t2["all_certified"], bool)
        and isinstance(c_t2["tol_satisfied"], bool)
        and isinstance(c_t2["eps_r_max"], float)
        and isinstance(c_t2["opened_pages"], int)
        and isinstance(c_t2["total_remote_pages"], int)
        and bool(c_t2["all_certified"])
        and bool(c_t2["tol_satisfied"])
        and int(c_t2["opened_pages"]) > 0
        and c_t2.copy()["opened_pages"] == c_t2["opened_pages"]
    ):
        raise AssertionError(f"_LazyPagedSecantCert post-trap materialization failed: {c_t2}")

    return {
        "clos3_fp64_max_err": clos_max_err,
        "delta_pre_to_post_read_fp64_err": delta_lift_err,
        "conj3_silu_conv_fp64_err": conj_silu_err,
        "positive_null_anchor_fp64_err": anchor_exact_err,
        "anchor_page_cov_shift_err": cov_shift_err,
        "secant_b1_1d_exact_err": secant_b1_err,
        "secant_b1_reciprocal_l2_650_err": b1l_err,
        "secant_indep_ref_err": secant_indep_ref_err,
        "secant_actual_r_err": actual_r_err,
        "secant_cert_eps_r": cert_eps_r,
        "secant_high_delta_actual_err": secant_high_delta_err,
        "secant_high_delta_cert_eps_r": secant_high_delta_cert,
        "secant_adaptive_opened_pages": int(open_tr["cert"]["opened_pages"]),
        "secant_vec_oracle_fp64_out_max_diff": oracle_fp64_out_max_diff,
        "secant_vec_oracle_fp64_eps_max_diff": oracle_fp64_eps_max_diff,
        "secant_vec_oracle_fp64_grad_max_diff": oracle_fp64_grad_max_diff,
        "secant_vec_oracle_fp32_out_max_diff": oracle_fp32_out_max_diff,
        "secant_vec_oracle_fp32_eps_max_diff": oracle_fp32_eps_max_diff,
        "secant_thin_qr_dh80_out_max_diff": thin_qr_out_max_diff,
        "secant_fast_fp32_vs_cert_max_diff": fast_fp32_diff,
        "secant_ast_and_runtime_zero_sync_ok": True,
        "oscillatory_rope_conv_fp64_err": osc_conv_err,
        "reversible_rail_inv_fp64_err": rail_inv_err,
        "width_rmsnorm_transport_fp64_err": width_rn_err,
        "e2e_hf_teacher_to_student_exact_fp64_err": e2e_exact_transport_err,
        "teacher_128_params": count_parameters(teacher),
        "student_64_params": count_parameters(student),
        "hf_vlm_and_text_adapter_ok": True,
        "hf_tied_0p8b_schema_tensors": len(schema_08b),
        "hf_untied_27b_schema_tensors": len(schema_27b),
        "round6_all_b1_to_b13_a8_a9_ok": True,
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 Macro-Block Student & Qwen3.5/3.8 Hybrid Teacher")
    parser.add_argument("--self-test", action="store_true", help="Run full FP64 Lean-identity & HF schema self-test")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        print("Use --self-test to run Chord v7.0 macro-block & HF adapter verification.")


if __name__ == "__main__":
    main()
