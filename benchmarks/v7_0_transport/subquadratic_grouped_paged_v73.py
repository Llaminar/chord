# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Subquadratic Static Dyadic Grouped-Paged Attention Pyramid (`O(T log T)` / `O(T)`).

Clean, standalone, modular implementation of Candidate C from Astra `#829` and
`Chord/SubquadraticGroupedPagedV73.lean`:

  - **Direct `O(S)` per-document sinks:** `seg_start[b, t] + 0..S-1` (ZERO `[B, T, N_s]` `sink_mask`).
  - **Exact local sliding window:** `[rem_end[b, t], t]` of width `W .. W + P - 1` (default `W = 256, P = 16`).
  - **Zero-prefix-sum binary dyadic tree:** `slot(a, w) = off_l + a // w` with `<= 2 * (T // P)` total slots,
    bottom-up `O(T)` construction via exact associative `K`-channel promotion (`K_dir` directional maxima:
    `4` RoPE-invariant + `4` full post-RoPE, plus `1` leaf-centered FP64 reference-shifted outlier = `9` exact
    tokens + `1` residual centroid = `10` groups/node; also supports Arm A `K_dir = 0, K_out = 1`) and `O(1)`
    `residual_merge` (zero descendant scans, exact real-arithmetic `V`-linearity).
  - **Per-(head, level) calibration buffers:** `dyadic_beta [H_q, L_max]` (init `1.0`) and
    `dyadic_bias [H_q, L_max]` (init `0.0`), protected `>= FP32`, applied with pre-calibration sanitization
    and post-max-shift multiplicity weighting `n_g * exp(beta * m + b - m_shift)`.
  - **On-the-fly dyadic query kernel:** `O(T log T)` compute and `O(T)` memory (ZERO `[B, T, N_p]` `rem_mask`,
    ZERO `.cpu()` / `.item()` / `aten::nonzero` / bool-mask indexing / `svd` / `qr` in forward/backward,
    100% static-shape `CUDAGraph`-capturable), supporting native GQA `(H_q, H_k, H_v)` and arbitrary `d_v`.
  - **Offline `C(8, 4)^2` directional basis selector:** 100% device-native zero-backprop selector choosing the
    globally optimal `(num_dir_inv, num_dir_full)` direction bank from calibration query clusters.
  - **Certified FP64 mode (`need_cert=True`):** Composes directly with Lean 4's `closedPages` (`closed_bridge`)
    and `ratioCert` (`ratio_bridge`) plus Higham FP64 + output-cast rounding enclosures (`eps_fp`), also in
    `O(T log T)` time and `O(T)` memory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import struct
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn


_U64: float = 1.1102230246251565e-16
_TINY64: float = float(torch.finfo(torch.float64).tiny)
_SAFE_F64_MAX: float = 1.0e140
_SAFE_F64_MIN: float = 1.0e-140


# ============================================================================
# SECTION 1: Configuration & Exact Dyadic Tree Layout
# ============================================================================


@dataclass(frozen=True)
class SubquadraticDyadicConfig:
    """Configuration for Chord v7.3 Subquadratic Static Dyadic Grouped-Paged Attention."""

    sink_tokens: int = 4
    window_size: int = 256
    page_size: int = 16
    num_dir_inv: int = 4
    num_dir_full: int = 4
    use_centered_outlier: bool = True
    rotary_dim: int = 64
    max_levels: int = 16
    query_chunk_size: int = 64
    routing_mode: Literal["static_dyadic", "beam_dyadic"] = "static_dyadic"
    beam_width: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.sink_tokens, bool) or self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be int >= 0, got {self.sink_tokens!r}")
        if isinstance(self.window_size, bool) or self.window_size < 1:
            raise ValueError(f"window_size must be int >= 1, got {self.window_size!r}")
        if isinstance(self.page_size, bool) or self.page_size < 2:
            raise ValueError(f"page_size must be int >= 2, got {self.page_size!r}")
        if isinstance(self.num_dir_inv, bool) or self.num_dir_inv < 0:
            raise ValueError(f"num_dir_inv must be int >= 0, got {self.num_dir_inv!r}")
        if isinstance(self.num_dir_full, bool) or self.num_dir_full < 0:
            raise ValueError(f"num_dir_full must be int >= 0, got {self.num_dir_full!r}")
        if not isinstance(self.use_centered_outlier, bool):
            raise ValueError(f"use_centered_outlier must be bool, got {self.use_centered_outlier!r}")
        if isinstance(self.rotary_dim, bool) or self.rotary_dim < 0:
            raise ValueError(f"rotary_dim must be int >= 0, got {self.rotary_dim!r}")
        if isinstance(self.max_levels, bool) or self.max_levels < 1:
            raise ValueError(f"max_levels must be int >= 1, got {self.max_levels!r}")
        if isinstance(self.query_chunk_size, bool) or self.query_chunk_size < 1:
            raise ValueError(f"query_chunk_size must be int >= 1, got {self.query_chunk_size!r}")
        if self.routing_mode not in ("static_dyadic", "beam_dyadic"):
            raise ValueError(f"routing_mode must be 'static_dyadic' or 'beam_dyadic', got {self.routing_mode!r}")
        if isinstance(self.beam_width, bool) or self.beam_width < 0:
            raise ValueError(f"beam_width must be int >= 0, got {self.beam_width!r}")
        if self.k_total >= self.page_size:
            raise ValueError(
                f"k_total ({self.k_total}) must be strictly < page_size ({self.page_size}) "
                f"so every leaf residual group is nonempty"
            )

    @property
    def k_dir(self) -> int:
        return int(self.num_dir_inv) + int(self.num_dir_full)

    @property
    def k_out(self) -> int:
        return 1 if self.use_centered_outlier else 0

    @property
    def k_total(self) -> int:
        return self.k_out + self.k_dir

    @property
    def groups_per_node(self) -> int:
        return self.k_total + 1


@dataclass(frozen=True)
class DyadicTreeLayout:
    """Static shape-only layout of the zero-prefix-sum binary dyadic tree for sequence length `T`."""

    seqlen: int
    n_levels: int
    level_widths: tuple[int, ...]
    level_caps: tuple[int, ...]
    level_offsets: tuple[int, ...]
    total_slots: int
    max_groups_per_query: int


def dyadic_tree_layout(seqlen: int, cfg: SubquadraticDyadicConfig) -> DyadicTreeLayout:
    """Compute the exact static binary dyadic tree layout (`slot(a, w) = off_l + a // w`) purely
    from `(seqlen, cfg)` with zero tensor inspection (`slots <= 2 * (seqlen // P)`)."""
    t_len = int(seqlen)
    if t_len < 0:
        raise ValueError(f"seqlen must be >= 0, got {t_len}")
    n_pages_max = max(0, t_len - cfg.window_size - cfg.sink_tokens) // cfg.page_size
    n_levels = 0
    n_tmp = n_pages_max
    while n_tmp > 0:
        n_levels += 1
        n_tmp = max(0, n_tmp - 2) // 2
    if n_levels > cfg.max_levels:
        raise ValueError(
            f"Sequence length {t_len} requires {n_levels} dyadic levels > cfg.max_levels={cfg.max_levels}"
        )
    widths: list[int] = []
    caps: list[int] = []
    offsets: list[int] = []
    off = 0
    for lvl in range(n_levels):
        w = cfg.page_size << lvl
        cap = t_len // w
        widths.append(w)
        caps.append(cap)
        offsets.append(off)
        off += cap
    max_exact = min(t_len, cfg.sink_tokens + cfg.window_size + cfg.page_size - 1)
    max_nodes = 3 * n_levels + (cfg.beam_width * max(0, n_levels - 1) if cfg.routing_mode == "beam_dyadic" else 0)
    max_groups = max_exact + cfg.groups_per_node * max_nodes
    return DyadicTreeLayout(
        seqlen=t_len,
        n_levels=n_levels,
        level_widths=tuple(widths),
        level_caps=tuple(caps),
        level_offsets=tuple(offsets),
        total_slots=off,
        max_groups_per_query=max_groups,
    )


# ============================================================================
# SECTION 2: Numerics, GQA, & O(T) Packed-Document Segment Helpers
# ============================================================================


def _gamma_f64(n: int) -> float:
    nu = float(n) * _U64
    if nu >= 0.5:
        return float("inf")
    return nu / (1.0 - nu)


def _gamma_f64_tensor(n: torch.Tensor) -> torch.Tensor:
    nu = n.to(dtype=torch.float64) * _U64
    return torch.where(nu < 0.5, nu / (1.0 - nu), torch.full_like(nu, float("inf")))


def _scaled_l2_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Overflow/underflow-safe Euclidean norm `||x||_2` with zero NaN on zero or extreme vectors."""
    x_abs = x.abs()
    m = x_abs.amax(dim=dim, keepdim=True)
    m_pos = (m > 0.0) & torch.isfinite(m)
    m_safe = torch.where(m_pos, m, torch.ones_like(m))
    scaled = torch.where(m_pos, x / m_safe, torch.zeros_like(x))
    nrm = m.squeeze(dim) * torch.sqrt((scaled * scaled).sum(dim=dim))
    all_fin = torch.isfinite(x).all(dim=dim)
    return torch.where(all_fin, torch.where(m.squeeze(dim) > 0.0, nrm, torch.zeros_like(nrm)), torch.full_like(nrm, float("inf")))


def _ieee_subnormal_or_nonfinite_mask(tensor: torch.Tensor) -> torch.Tensor:
    """Flush-independent elementwise bit-level check for IEEE subnormals, Inf, or NaN."""
    dt = tensor.dtype
    t = tensor.detach().contiguous()
    if dt == torch.float64:
        bits = t.view(torch.int64)
        exp = (bits >> 52) & 0x7FF
        mant = bits & 0xFFFFFFFFFFFFF
        return ((exp == 0) & (mant != 0)) | (exp == 0x7FF)
    if dt == torch.float32:
        bits = t.view(torch.int32)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        return ((exp == 0) & (mant != 0)) | (exp == 0xFF)
    if dt == torch.bfloat16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 7) & 0xFF
        mant = bits & 0x7F
        return ((exp == 0) & (mant != 0)) | (exp == 0xFF)
    if dt == torch.float16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 10) & 0x1F
        mant = bits & 0x3FF
        return ((exp == 0) & (mant != 0)) | (exp == 0x1F)
    return ~torch.isfinite(t)


def _safe_normal_mask_f64(t: torch.Tensor) -> torch.Tensor:
    a = t.abs()
    return torch.isfinite(t) & ((t == 0.0) | ((a >= _SAFE_F64_MIN) & (a <= _SAFE_F64_MAX)))


def _safe_bound_mask_f64(t: torch.Tensor) -> torch.Tensor:
    """Upper-bound safety check: finite, non-negative, and bounded above by `_SAFE_F64_MAX`.

    Unlike `_safe_normal_mask_f64` (used for raw inputs), non-negative error upper bounds
    may legitimately be `0.0`, `_TINY64`, or `< 1e-140` whenever inputs match or cancel;
    additive `+ _TINY64` terms absorb any IEEE gradual underflow soundly."""
    return torch.isfinite(t) & (t >= 0.0) & (t <= _SAFE_F64_MAX)


def _expand_heads(x: torch.Tensor, target_heads: int, *, dim: int = 1) -> torch.Tensor:
    """Broadcast/repeat GQA head dimension `dim` from `h_src` to `target_heads` (`target_heads % h_src == 0`)."""
    h_src = int(x.size(dim))
    if h_src == target_heads:
        return x
    if h_src <= 0 or (target_heads % h_src) != 0:
        raise ValueError(f"Cannot expand head count {h_src} to {target_heads}")
    rep = target_heads // h_src
    return x.repeat_interleave(rep, dim=dim)


def _gqa_qk_matmul(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """GQA-aware `[B, H_q, Q, d_k] @ [B, H_k, K, d_k]^T -> [B, H_q, Q, K]` without copying `k`."""
    bsz, h_q, q_len, d_k = q.shape
    h_k = int(k.size(1))
    k_len = int(k.size(2))
    if h_q == h_k:
        return torch.matmul(q, k.transpose(-1, -2))
    rep = h_q // h_k
    return torch.matmul(q.reshape(bsz, h_k, rep * q_len, d_k), k.transpose(-1, -2)).reshape(bsz, h_q, q_len, k_len)


def _gqa_wv_matmul(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """GQA-aware `[B, H_q, Q, K] @ [B, H_v, K, d_v] -> [B, H_q, Q, d_v]` without copying `v`."""
    bsz, h_q, q_len, k_len = w.shape
    h_v = int(v.size(1))
    d_v = int(v.size(3))
    if h_q == h_v:
        return torch.matmul(w, v)
    rep = h_q // h_v
    return torch.matmul(w.reshape(bsz, h_v, rep * q_len, k_len), v).reshape(bsz, h_q, q_len, d_v)


def compute_segment_bounds(
    doc_ids: torch.Tensor | None,
    bsz: int,
    seqlen: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(seg_start, seg_end, seg_ids)` all of shape `[B, T]` (`torch.long`) in strictly
    `O(T)` time and `O(T)` memory with ZERO `.item()`, ZERO `nonzero`, and ZERO bool-mask indexing.

    Handles arbitrarily packed documents including reused document labels (e.g. `[7, 7, 3, 7]`
    maps to contiguous runs `[0, 2)`, `[2, 3)`, `[3, 4)` with `seg_ids = [0, 0, 1, 2]`).
    """
    if seqlen == 0:
        empty = torch.empty((bsz, 0), device=device, dtype=torch.long)
        return empty, empty, empty
    if doc_ids is None:
        seg_start = torch.zeros((bsz, seqlen), device=device, dtype=torch.long)
        seg_end = torch.full((bsz, seqlen), seqlen, device=device, dtype=torch.long)
        seg_ids = torch.zeros((bsz, seqlen), device=device, dtype=torch.long)
        return seg_start, seg_end, seg_ids
    if doc_ids.ndim != 2 or int(doc_ids.size(0)) != bsz or int(doc_ids.size(1)) != seqlen:
        raise ValueError(f"doc_ids must have shape ({bsz}, {seqlen}), got {tuple(doc_ids.shape)}")
    d_dev = doc_ids.to(device=device)
    pos = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
    is_start = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
    is_last = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
    if seqlen > 1:
        diff = d_dev[:, 1:].ne(d_dev[:, :-1])
        is_start[:, 1:] = diff
        is_last[:, :-1] = diff
    seg_ids = is_start.to(dtype=torch.long).cumsum(dim=1) - 1
    seg_start = torch.where(is_start, pos, torch.zeros_like(pos)).cummax(dim=1).values
    neg_end = torch.where(is_last, -(pos + 1), torch.full_like(pos, -(seqlen + 1)))
    seg_end = -neg_end.flip(1).cummax(dim=1).values.flip(1)
    return seg_start, seg_end, seg_ids


def _default_direction_bank(
    num_kv_heads: int,
    head_dim: int,
    cfg: SubquadraticDyadicConfig,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build deterministic unit-norm default direction bank `[H_k, K_dir, d_k]` (`>= FP32`),
    with the first `num_dir_inv` directions strictly zero on `[0 : rotary_dim]` — 100% vectorized
    on `device` with ZERO `.item()` / `_local_scalar_dense` syncs (`B9`)."""
    k_dir = cfg.k_dir
    if k_dir == 0:
        return torch.zeros((num_kv_heads, 0, head_dim), device=device, dtype=dtype)
    inv_start = min(cfg.rotary_dim, head_dim)
    inv_dim = head_dim - inv_start
    if cfg.num_dir_inv > 0 and inv_dim <= 0:
        raise ValueError(
            f"num_dir_inv={cfg.num_dir_inv} requires head_dim ({head_dim}) > rotary_dim ({cfg.rotary_dim})"
        )
    parts: list[torch.Tensor] = []
    h_ar = torch.arange(num_kv_heads, device=device, dtype=torch.float64)
    one64 = torch.ones((), device=device, dtype=torch.float64)
    if cfg.num_dir_inv > 0:
        c_ar = torch.arange(cfg.num_dir_inv, device=device, dtype=torch.float64)
        d_ar = torch.arange(inv_dim, device=device, dtype=torch.float64)
        phase = ((c_ar.view(1, cfg.num_dir_inv, 1) + 1.0) + 0.37 * h_ar.view(num_kv_heads, 1, 1)) * (
            math.pi / float(max(inv_dim, 1))
        )
        vec = torch.cos(phase * (d_ar.view(1, 1, inv_dim) + 0.5))
        nrm = _scaled_l2_norm(vec, dim=-1)
        ok = nrm > 1.0e-12
        fb_idx = torch.arange(cfg.num_dir_inv, device=device, dtype=torch.long) % inv_dim
        fb = (torch.arange(inv_dim, device=device, dtype=torch.long).view(1, 1, inv_dim) == fb_idx.view(1, cfg.num_dir_inv, 1)).to(
            dtype=torch.float64
        ).expand(num_kv_heads, cfg.num_dir_inv, inv_dim)
        vec_u = torch.where(ok.unsqueeze(-1), vec / torch.where(ok, nrm, one64).unsqueeze(-1), fb)
        if inv_start > 0:
            zeros_rot = torch.zeros((num_kv_heads, cfg.num_dir_inv, inv_start), device=device, dtype=torch.float64)
            parts.append(torch.cat((zeros_rot, vec_u), dim=-1))
        else:
            parts.append(vec_u)
    if cfg.num_dir_full > 0:
        c_ar = torch.arange(cfg.num_dir_full, device=device, dtype=torch.float64)
        d_ar = torch.arange(head_dim, device=device, dtype=torch.float64)
        phase = ((c_ar.view(1, cfg.num_dir_full, 1) + 1.0) + 0.53 * h_ar.view(num_kv_heads, 1, 1) + 0.19) * (
            math.pi / float(max(head_dim, 1))
        )
        vec = torch.sin(phase * (d_ar.view(1, 1, head_dim) + 0.5))
        nrm = _scaled_l2_norm(vec, dim=-1)
        ok = nrm > 1.0e-12
        fb_idx = torch.arange(cfg.num_dir_full, device=device, dtype=torch.long) % head_dim
        fb = (torch.arange(head_dim, device=device, dtype=torch.long).view(1, 1, head_dim) == fb_idx.view(1, cfg.num_dir_full, 1)).to(
            dtype=torch.float64
        ).expand(num_kv_heads, cfg.num_dir_full, head_dim)
        vec_u = torch.where(ok.unsqueeze(-1), vec / torch.where(ok, nrm, one64).unsqueeze(-1), fb)
        parts.append(vec_u)
    bank = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    return bank.to(dtype=dtype)


def _fixed_tree_sum_last(x: torch.Tensor) -> torch.Tensor:
    """Exact deterministic pairwise binary-tree reduction along `dim=-1` (`B2`).

    Uses pure elementwise `aten::add` on fixed adjacent coordinate pairs, guaranteeing bit-identical
    FP64 inner products across arbitrary batch size, node count `cap`, sequence length `T`, and
    BLAS/cuBLAS GEMM tiling.
    """
    cur = x
    while int(cur.size(-1)) > 1:
        n = int(cur.size(-1))
        half = n // 2
        s = cur[..., : 2 * half : 2] + cur[..., 1 : 2 * half : 2]
        if (n & 1) == 1:
            cur = torch.cat((s, cur[..., -1:]), dim=-1)
        else:
            cur = s
    return cur.squeeze(-1)


def _inward_f32_bounds(lo: float, hi: float, *, bracket: float, name: str) -> tuple[float, float]:
    """Validate finite bounds bracketing `bracket` and compute exact inward-rounded IEEE-754
    `float32`-representable bounds (`lo <= lo_f32 <= hi_f32 <= hi`) with ZERO torch ops (`B8`)."""
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"{name} must be finite floats, got ({lo!r}, {hi!r})")
    lo_f = float(lo)
    hi_f = float(hi)
    if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f:
        raise ValueError(f"{name} must be finite with lo <= hi, got ({lo!r}, {hi!r})")
    if lo_f > bracket or hi_f < bracket:
        raise ValueError(f"{name} must bracket {bracket}, got ({lo!r}, {hi!r})")

    def _f32_up(x: float) -> float:
        try:
            r = struct.unpack(">f", struct.pack(">f", x))[0]
        except OverflowError as exc:
            raise ValueError(f"{name} lower bound {x!r} overflows float32") from exc
        if r < x:
            bits = struct.unpack(">I", struct.pack(">f", r))[0]
            if r == 0.0:
                bits = 1
            elif r > 0.0:
                bits += 1
            else:
                bits -= 1
            r = struct.unpack(">f", struct.pack(">I", bits))[0]
        if not math.isfinite(r):
            raise ValueError(f"{name} lower bound {x!r} cannot be represented finitely in float32")
        return float(r)

    def _f32_down(x: float) -> float:
        try:
            r = struct.unpack(">f", struct.pack(">f", x))[0]
        except OverflowError as exc:
            raise ValueError(f"{name} upper bound {x!r} overflows float32") from exc
        if r > x:
            bits = struct.unpack(">I", struct.pack(">f", r))[0]
            if r == 0.0:
                bits = 0x80000001
            elif r > 0.0:
                bits -= 1
            else:
                bits += 1
            r = struct.unpack(">f", struct.pack(">I", bits))[0]
        if not math.isfinite(r):
            raise ValueError(f"{name} upper bound {x!r} cannot be represented finitely in float32")
        return float(r)

    lo_r = _f32_up(lo_f)
    hi_r = _f32_down(hi_f)
    if lo_r > hi_r:
        raise ValueError(f"{name} ({lo!r}, {hi!r}) contains no representable float32 value")
    return lo_r, hi_r


def _device_combinations_table(n: int, k: int, device: torch.device) -> torch.Tensor:
    """Build exact `[C(n, k), k]` combination index table 100% natively on `device` with
    ZERO `aten::nonzero`, ZERO H2D copies, and ZERO `.item()` syncs (`B9`)."""
    if k == 0:
        return torch.empty((1, 0), device=device, dtype=torch.long)
    if k == 1:
        return torch.arange(n, device=device, dtype=torch.long).unsqueeze(1)
    if k == n:
        return torch.arange(n, device=device, dtype=torch.long).unsqueeze(0)
    parts: list[torch.Tensor] = []
    for first in range(n - k + 1):
        tail = _device_combinations_table(n - first - 1, k - 1, device) + (first + 1)
        head = torch.full((int(tail.size(0)), 1), first, device=device, dtype=torch.long)
        parts.append(torch.cat((head, tail), dim=1))
    return torch.cat(parts, dim=0)


def _sample_even_indices(length: int, steps: int, device: torch.device) -> torch.Tensor:
    """Pure int64 evenly-spaced sampling indices in `[0, length - 1]` — immune to global BF16/FP16
    default dtype (`R2-B5`), fixed shape `[steps]`, zero host syncs, zero H2D copies."""
    if length <= 0 or steps <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    if steps == 1 or length == 1:
        return torch.zeros((steps,), device=device, dtype=torch.long)
    idx = torch.arange(steps, device=device, dtype=torch.long)
    num = idx * (length - 1) + ((steps - 1) // 2)
    return (num // (steps - 1)).clamp(min=0, max=length - 1)


def _validate_dest_bounds(
    lo: float,
    hi: float,
    *,
    bracket: float,
    dtype: torch.dtype,
    name: str,
) -> tuple[float, float]:
    """Validate finite non-bool bounds bracketing `bracket` in destination precision (`float32` uses
    bit-exact inward rounding `_inward_f32_bounds`; `float64` preserves exact FP64 endpoints, `B8` & `R2-B3`)."""
    if dtype == torch.float32:
        return _inward_f32_bounds(lo, hi, bracket=bracket, name=name)
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"{name} must be finite floats, got ({lo!r}, {hi!r})")
    lo_f = float(lo)
    hi_f = float(hi)
    if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f:
        raise ValueError(f"{name} must be finite with lo <= hi, got ({lo!r}, {hi!r})")
    if lo_f > bracket or hi_f < bracket:
        raise ValueError(f"{name} must bracket {bracket}, got ({lo!r}, {hi!r})")
    return lo_f, hi_f


def diagnostics_to_python(obj: Any) -> Any:
    """Explicit reporting helper converting tensor-valued diagnostics returned by graph-pure
    functions (`subquadratic_dyadic_attention`, `select_dyadic_direction_bank`,
    `fit_dyadic_level_calibration`) into native Python scalars/lists for logging or JSON (`B9`)."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if t.ndim == 0:
            v = t.item()
            return bool(v) if t.dtype == torch.bool else (int(v) if not t.is_floating_point() else float(v))
        return t.tolist()
    if isinstance(obj, dict):
        return {str(k): diagnostics_to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [diagnostics_to_python(v) for v in obj]
    return obj


# ============================================================================
# SECTION 3: Zero-Prefix-Sum O(T) Binary Dyadic Tree Builder & residual_merge
# ============================================================================


@torch.no_grad()
def _select_k_promoted_deterministic(
    scores: torch.Tensor,
    k_total: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select EXACTLY `k_total` distinct candidate indices in `[0, M)` from `scores: [B, H_k, N, M, K]`
    (candidates ordered in strictly ascending token-position order), returning:
      - `chosen_local: [B, H_k, N, K]` (`torch.long`, strictly ascending order),
      - `is_promoted: [B, H_k, N, M]` (`torch.bool`, exactly `K` True entries per row).

    Guarantees exact lowest-position tie-breaking on both CPU and CUDA (via integer `amin`, never
    relying on warp-nondeterministic `argmax`), protects every channel winner (`Protect`, whose
    channel-wise maxima compose associatively across merges), and backfills duplicates in
    lowest-position order (`fill_nine`, which depends on the fixed binary merge hierarchy when
    channels collide, matching `Chord/SubquadraticGroupedPagedV73.lean`, `N4`) with ZERO `nonzero`,
    ZERO `.item()`, and ZERO sorting!
    """
    bsz, h_k, n_nodes, m_cand, k_ch = scores.shape
    assert k_ch == k_total
    dev = scores.device
    if k_total == 0:
        return (
            torch.empty((bsz, h_k, n_nodes, 0), device=dev, dtype=torch.long),
            torch.zeros((bsz, h_k, n_nodes, m_cand), device=dev, dtype=torch.bool),
        )
    idx_m = torch.arange(m_cand, device=dev, dtype=torch.long)
    # 1. Exact smallest-index winner per channel `c in 0..K-1`
    mx = scores.amax(dim=-2, keepdim=True)  # [B, H_k, N, 1, K]
    is_max = scores == mx  # [B, H_k, N, M, K]
    win_m = torch.where(is_max, idx_m.view(1, 1, 1, m_cand, 1), m_cand).amin(dim=-2)  # [B, H_k, N, K]
    win_m = win_m.clamp(min=0, max=m_cand - 1)

    # 2. Deduplicated winner membership mask
    is_winner = torch.zeros((bsz, h_k, n_nodes, m_cand), device=dev, dtype=torch.bool)
    is_winner.scatter_(-1, win_m, True)

    # 3. Lowest-position backfill among non-winners to reach exact cardinality K
    n_win = is_winner.sum(dim=-1, keepdim=True)  # [B, H_k, N, 1]
    non_win = ~is_winner
    non_win_rank = non_win.to(dtype=torch.long).cumsum(dim=-1)
    is_fill = non_win & (non_win_rank <= (k_total - n_win))
    is_promoted = is_winner | is_fill

    # 4. Pack the K promoted local indices in strictly ascending position order via dummy slot K
    prom_slot = is_promoted.to(dtype=torch.long).cumsum(dim=-1) - 1
    dst_slot = torch.where(is_promoted, prom_slot, k_total)
    chosen_buf = torch.zeros((bsz, h_k, n_nodes, k_total + 1), device=dev, dtype=torch.long)
    chosen_buf.scatter_(-1, dst_slot, idx_m.view(1, 1, 1, m_cand).expand(bsz, h_k, n_nodes, m_cand))
    chosen_local = chosen_buf[..., :k_total]
    return chosen_local, is_promoted


def build_dyadic_tree(
    k: torch.Tensor,
    v: torch.Tensor,
    seg_start: torch.Tensor,
    seg_end: torch.Tensor,
    dir_bank: torch.Tensor,
    cfg: SubquadraticDyadicConfig,
    *,
    k_tok_safe: torch.Tensor | None = None,
    v_tok_safe: torch.Tensor | None = None,
    compute_cert_radii: bool = False,
    require_bank_normal_f64: bool = False,
) -> dict[str, Any]:
    """Build the complete static zero-prefix-sum binary dyadic pyramid bottom-up in `O(T)` work
    and `O(T)` memory (`slot(a, w) = off_l + a // w`), preserving autograd through `k` and `v`,
    exact `residual_merge` without descendant scans, exact `V`-linearity, independent GQA
    (`H_eff = lcm(H_k, H_v)`, `B1`), packing-independent fixed-order FP64 projections (`B2`),
    fail-closed per-KV-head `dir_bank` validity (`B4`), and sound exact-centroid FP64 radii (`B5`).

    Args:
      k: `[B, H_k, T, d_k]` sanitized (finite) keys (preserving autograd to original `k`).
      v: `[B, H_v, T, d_v]` sanitized (finite) values (preserving autograd to original `v`).
      seg_start, seg_end: `[B, T]` inclusive start / exclusive end of each contiguous document.
      dir_bank: `[H_k, K_dir, d_k]` frozen directional prototype bank.
      k_tok_safe: optional `[B, H_k, T]` bool validity mask (True = finite / safe).
      v_tok_safe: optional `[B, H_v, T]` bool validity mask (True = finite / safe).
      compute_cert_radii: if True, enforce FP64 residual working sums and recursively propagate
        exact-centroid conservative FP64 certificate radii (`r_k_ub`, `k_cent_res_ub`, `r_v_ub`,
        `v_cent_res_ub`, `k_abs_max`, `res_v_max_norm`, `node_v_max_norm`).
      require_bank_normal_f64: if True (certified mode), reject subnormal/non-normal or `< FP32`
        `dir_bank` entries per KV head in `node_kv_safe` (`B4`).
    """
    bsz, h_k, seqlen, d_k = k.shape
    h_v = int(v.size(1))
    d_v = int(v.size(3))
    dev = k.device
    # B5: Enforce FP64 working sums whenever certificate radii are requested!
    if compute_cert_radii:
        k = k.to(dtype=torch.float64)
        v = v.to(dtype=torch.float64)
    work_dt = k.dtype
    layout = dyadic_tree_layout(seqlen, cfg)
    n_levels = layout.n_levels
    k_tot = cfg.k_total
    k_dir = cfg.k_dir
    # B1: Independent GQA uses lcm(H_k, H_v) matching chord_v70_macroblock.py:3970!
    h_eff = math.lcm(h_k, h_v)

    if n_levels == 0 or layout.total_slots == 0:
        return {
            "layout": layout,
            "node_k": torch.empty((bsz, h_k, 0, k_tot + 1, d_k), device=dev, dtype=work_dt),
            "node_v": torch.empty((bsz, h_eff, 0, k_tot + 1, d_v), device=dev, dtype=work_dt),
            "node_valid": torch.empty((bsz, 0), device=dev, dtype=torch.bool),
            "node_start": torch.empty((bsz, 0), device=dev, dtype=torch.long),
            "node_left_child": torch.empty((bsz, 0), device=dev, dtype=torch.long),
            "node_right_child": torch.empty((bsz, 0), device=dev, dtype=torch.long),
            "node_prom_pos": torch.empty((bsz, h_k, 0, k_tot), device=dev, dtype=torch.long),
            "node_chosen_loc": torch.empty((bsz, h_k, 0, k_tot), device=dev, dtype=torch.long),
            "node_kv_safe": torch.empty((bsz, h_eff, 0), device=dev, dtype=torch.bool),
            "node_res_mult": torch.empty((0,), device=dev, dtype=torch.long),
            "cert_radii": None,
        }

    v_eff = _expand_heads(v, h_eff, dim=1)  # [B, H_eff, T, d_v]
    if k_tok_safe is not None:
        k_safe_eff = _expand_heads(k_tok_safe, h_eff, dim=1)
    else:
        k_safe_eff = torch.ones((bsz, h_eff, seqlen), device=dev, dtype=torch.bool)
    if v_tok_safe is not None:
        v_safe_eff = _expand_heads(v_tok_safe, h_eff, dim=1)
    else:
        v_safe_eff = torch.ones((bsz, h_eff, seqlen), device=dev, dtype=torch.bool)
    kv_safe_eff = k_safe_eff & v_safe_eff  # [B, H_eff, T]

    # Detached FP64 keys & fail-closed direction bank validation (B4!)
    with torch.no_grad():
        k_det64 = k.detach().to(dtype=torch.float64)
        v_det64 = v_eff.detach().to(dtype=torch.float64) if compute_cert_radii else None
        dir_src = dir_bank.detach().to(device=dev)
        dir64_raw = dir_src.to(dtype=torch.float64)
        if k_dir > 0:
            bank_fin_h = torch.isfinite(dir64_raw).all(dim=(-2, -1))  # [H_k]
            if require_bank_normal_f64:
                bank_dt_ok = bool(dir_src.is_floating_point() and dir_src.element_size() >= 4)
                bank_sub_bad = _ieee_subnormal_or_nonfinite_mask(dir_src).any(dim=(-2, -1))
                bank_norm_ok = _safe_normal_mask_f64(dir64_raw).all(dim=(-2, -1))
                bank_ok_h = bank_fin_h & (~bank_sub_bad) & bank_norm_ok
                if not bank_dt_ok:
                    bank_ok_h = torch.zeros_like(bank_ok_h)
            else:
                bank_ok_h = bank_fin_h
            # B4: Replace non-finite entries AND zero rotary band via torch.where (NEVER NaN * 0)!
            zero_d = torch.zeros_like(dir64_raw)
            dir64 = torch.where(torch.isfinite(dir64_raw), dir64_raw, zero_d)
            if cfg.num_dir_inv > 0 and cfg.rotary_dim > 0:
                rot_end = min(cfg.rotary_dim, d_k)
                c_idx = torch.arange(k_dir, device=dev, dtype=torch.long).view(1, k_dir, 1)
                d_idx = torch.arange(d_k, device=dev, dtype=torch.long).view(1, 1, d_k)
                in_rot_inv = (c_idx < cfg.num_dir_inv) & (d_idx < rot_end)
                dir64 = torch.where(in_rot_inv, zero_d, dir64)
        else:
            bank_ok_h = torch.ones((h_k,), device=dev, dtype=torch.bool)
            dir64 = dir64_raw
        bank_ok_eff = _expand_heads(bank_ok_h.view(1, h_k, 1), h_eff, dim=1)  # [1, H_eff, 1]

    # Per-level outputs collected then concatenated once across levels (N_total <= 2 * (T // P))
    lvl_node_k: list[torch.Tensor] = []
    lvl_node_v: list[torch.Tensor] = []
    lvl_node_valid: list[torch.Tensor] = []
    lvl_node_start: list[torch.Tensor] = []
    lvl_left_child: list[torch.Tensor] = []
    lvl_right_child: list[torch.Tensor] = []
    lvl_node_prom_pos: list[torch.Tensor] = []
    lvl_node_chosen_loc: list[torch.Tensor] = []
    lvl_node_kv_safe: list[torch.Tensor] = []
    lvl_res_mult: list[torch.Tensor] = []

    # Recursive certificate states per level (when compute_cert_radii=True)
    lvl_rk_ub: list[torch.Tensor] = []
    lvl_kcent_ub: list[torch.Tensor] = []
    lvl_rv_ub: list[torch.Tensor] = []
    lvl_vcent_ub: list[torch.Tensor] = []
    lvl_k_abs_max: list[torch.Tensor] = []
    lvl_res_vmax: list[torch.Tensor] = []
    lvl_node_v_max: list[torch.Tensor] = []

    # Active previous-level tensors carried upward to build level l from level l-1
    prev_prom_k: torch.Tensor | None = None
    prev_prom_v: torch.Tensor | None = None
    prev_prom_pos: torch.Tensor | None = None
    prev_prom_prio: torch.Tensor | None = None
    prev_res_k_sum: torch.Tensor | None = None
    prev_res_v_sum: torch.Tensor | None = None
    prev_kv_safe: torch.Tensor | None = None

    # Certificate carry states from level l-1 (FP64, detached, stored-centroid radii + exact sum error!)
    prev_rk_stored: torch.Tensor | None = None
    prev_ksum_err_ub: torch.Tensor | None = None
    prev_res_k_mean64: torch.Tensor | None = None
    prev_rv_stored: torch.Tensor | None = None
    prev_vsum_err_ub: torch.Tensor | None = None
    prev_res_v_mean64: torch.Tensor | None = None
    prev_k_abs_max: torch.Tensor | None = None
    prev_res_vmax: torch.Tensor | None = None
    prev_node_v_max: torch.Tensor | None = None

    g_dk6 = _gamma_f64(d_k + 6)
    g_dv6 = _gamma_f64(d_v + 6)
    g_leaf = _gamma_f64(cfg.page_size + 4)
    g_merge = _gamma_f64(k_tot + 6)
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)
    inf64 = torch.full((), float("inf"), device=dev, dtype=torch.float64)

    for lvl in range(n_levels):
        w = layout.level_widths[lvl]
        cap = layout.level_caps[lvl]
        n_res_int = w - k_tot
        inv_n_res = 1.0 / float(n_res_int)
        j_bins = torch.arange(cap, device=dev, dtype=torch.long)  # [cap]
        x_probe = (j_bins + 1) * w - 1  # [cap], guaranteed < seqlen

        # Exact zero-prefix-sum ownership check (Astra §4.3)
        s_x = seg_start[:, x_probe]  # [B, cap]
        e_x = seg_end[:, x_probe]  # [B, cap]
        x_b = x_probe.unsqueeze(0).expand(bsz, cap)
        x_ge_sink = x_b >= (s_x + cfg.sink_tokens)
        rel_x = (x_b - s_x - cfg.sink_tokens).clamp(min=0)
        a_start = s_x + cfg.sink_tokens + (rel_x // w) * w  # [B, cap]
        node_valid = x_ge_sink & (a_start >= j_bins.unsqueeze(0) * w) & ((a_start + w + cfg.window_size) <= e_x)
        a_safe = torch.where(node_valid, a_start, torch.zeros_like(a_start)).clamp(min=0, max=max(0, seqlen - w))

        if lvl == 0:
            # --- Leaf level (width = P): gather P consecutive tokens ---
            offs_p = torch.arange(w, device=dev, dtype=torch.long).view(1, 1, w)
            tok_idx = (a_safe.unsqueeze(-1) + offs_p).clamp(min=0, max=seqlen - 1)  # [B, cap, P]
            tok_flat = tok_idx.reshape(bsz, cap * w)

            k_leaf = k.gather(
                2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_k, cap * w, d_k)
            ).reshape(bsz, h_k, cap, w, d_k)
            v_leaf = v_eff.gather(
                2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_eff, cap * w, d_v)
            ).reshape(bsz, h_eff, cap, w, d_v)

            nv_k = node_valid.view(bsz, 1, cap, 1, 1)
            nv_v = node_valid.view(bsz, 1, cap, 1, 1)
            k_leaf = torch.where(nv_k, k_leaf, torch.zeros_like(k_leaf))
            v_leaf = torch.where(nv_v, v_leaf, torch.zeros_like(v_leaf))

            leaf_kv_safe = (
                kv_safe_eff.gather(2, tok_flat.view(bsz, 1, cap * w).expand(bsz, h_eff, cap * w))
                .reshape(bsz, h_eff, cap, w)
                .all(dim=-1)
                & node_valid.unsqueeze(1)
                & bank_ok_eff
            )  # [B, H_eff, cap]

            with torch.no_grad():
                k_leaf64 = k_det64.gather(
                    2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_k, cap * w, d_k)
                ).reshape(bsz, h_k, cap, w, d_k)
                k_leaf64 = torch.where(nv_k, k_leaf64, zero64)

                prio_parts: list[torch.Tensor] = []
                if cfg.use_centered_outlier:
                    # Exact packing-independent FP64 ref-shifted squared distance to leaf centroid (B2!)
                    k_ref = k_leaf64[:, :, :, :1, :]
                    d_ref = k_leaf64 - k_ref
                    d_ref_mean = _fixed_tree_sum_last(d_ref.transpose(-2, -1)).unsqueeze(-2) / float(w)
                    d_cent = d_ref - d_ref_mean
                    f0 = _fixed_tree_sum_last(d_cent * d_cent).unsqueeze(-1)  # [B, H_k, cap, P, 1]
                    prio_parts.append(f0)
                if k_dir > 0:
                    # Exact packing/shape-independent FP64 directional inner products `<u_j, k_i>` (B2!)
                    f_dir = _fixed_tree_sum_last(
                        k_leaf64.unsqueeze(-2) * dir64.view(1, h_k, 1, 1, k_dir, d_k)
                    )  # [B, H_k, cap, P, K_dir]
                    prio_parts.append(f_dir)
                prio_leaf = (
                    torch.cat(prio_parts, dim=-1)
                    if prio_parts
                    else torch.empty((bsz, h_k, cap, w, 0), device=dev, dtype=torch.float64)
                )
                prio_leaf = torch.where(torch.isfinite(prio_leaf), prio_leaf, torch.full_like(prio_leaf, -1.0e300))

                chosen_loc, is_prom = _select_k_promoted_deterministic(prio_leaf, k_tot)
                is_res = ~is_prom  # [B, H_k, cap, P]

            # Gather promoted singletons & compute exact additive residual sums
            prom_k = k_leaf.gather(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, d_k))
            chosen_loc_v = _expand_heads(chosen_loc, h_eff, dim=1)
            prom_v = v_leaf.gather(3, chosen_loc_v.unsqueeze(-1).expand(bsz, h_eff, cap, k_tot, d_v))
            prom_pos = tok_idx.unsqueeze(1).expand(bsz, h_k, cap, w).gather(3, chosen_loc)
            prom_prio = prio_leaf.gather(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, k_tot))

            is_res_k_f = is_res.unsqueeze(-1).to(dtype=work_dt)
            is_res_v_f = _expand_heads(is_res, h_eff, dim=1).unsqueeze(-1).to(dtype=work_dt)
            res_k_sum = (k_leaf * is_res_k_f).sum(dim=3)  # [B, H_k, cap, d_k]
            res_v_sum = (v_leaf * is_res_v_f).sum(dim=3)  # [B, H_eff, cap, d_v]
            res_k_mean = res_k_sum * inv_n_res
            res_v_mean = res_v_sum * inv_n_res

            node_k_l = torch.cat((prom_k, res_k_mean.unsqueeze(3)), dim=3)  # [B, H_k, cap, K+1, d_k]
            node_v_l = torch.cat((prom_v, res_v_mean.unsqueeze(3)), dim=3)  # [B, H_eff, cap, K+1, d_v]
            cur_kv_safe = leaf_kv_safe

            if compute_cert_radii:
                with torch.no_grad():
                    assert v_det64 is not None
                    v_leaf64 = v_det64.gather(
                        2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_eff, cap * w, d_v)
                    ).reshape(bsz, h_eff, cap, w, d_v)
                    v_leaf64 = torch.where(nv_v, v_leaf64, zero64)

                    is_res_v_m = _expand_heads(is_res, h_eff, dim=1)
                    res_k_mean64 = res_k_mean.detach()
                    res_v_mean64 = res_v_mean.detach()

                    # B5: Stored-centroid radius + exact-mean centroid error -> sound exact-centroid radius!
                    kp_norms = _scaled_l2_norm(k_leaf64, dim=-1)  # [B, H_k, cap, P]
                    k_res_max_n = torch.where(is_res, kp_norms, zero64).amax(dim=-1)
                    k_mean_n = _scaled_l2_norm(res_k_mean64, dim=-1)
                    kp_diff = torch.where(is_res.unsqueeze(-1), k_leaf64 - res_k_mean64.unsqueeze(-2), zero64)
                    rk_raw = _scaled_l2_norm(kp_diff, dim=-1).amax(dim=-1)
                    rk_stored_c = (
                        rk_raw + 4.0 * _U64 * (k_res_max_n + k_mean_n)
                    ) * (1.0 + 2.0 * g_dk6) + _TINY64
                    kcent_raw = _scaled_l2_norm(kp_diff.sum(dim=-2), dim=-1) * inv_n_res
                    kcent_c = (
                        (kcent_raw + 2.0 * g_leaf * k_res_max_n) * (1.0 + 2.0 * g_dk6)
                        + 4.0 * _U64 * (k_res_max_n + k_mean_n)
                    ) * (1.0 + 4.0 * _U64) + _TINY64
                    rk_exact_c = (rk_stored_c + kcent_c) * (1.0 + 4.0 * _U64) + _TINY64
                    ksum_err_c = kcent_c * float(n_res_int) * (1.0 + 4.0 * _U64) + _TINY64
                    rk_ok = (
                        (~_ieee_subnormal_or_nonfinite_mask(res_k_mean64)).all(dim=-1)
                        & (res_k_mean64.abs() <= _SAFE_F64_MAX).all(dim=-1)
                        & _safe_bound_mask_f64(k_res_max_n)
                        & _safe_bound_mask_f64(rk_stored_c)
                        & _safe_bound_mask_f64(kcent_c)
                        & _safe_bound_mask_f64(rk_exact_c)
                        & _safe_bound_mask_f64(ksum_err_c)
                    )
                    rk_stored_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rk_ok, rk_stored_c, inf64), zero64)
                    kcent_ub_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rk_ok, kcent_c, inf64), zero64)
                    rk_ub_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rk_ok, rk_exact_c, inf64), zero64)
                    ksum_err_ub_l = torch.where(
                        node_valid.unsqueeze(1) & (n_res_int > 1),
                        torch.where(rk_ok, ksum_err_c, inf64),
                        zero64,
                    )

                    # Leaf value stored-centroid & exact-centroid radius + centroid error bound
                    vp_norms = _scaled_l2_norm(v_leaf64, dim=-1)  # [B, H_eff, cap, P]
                    v_res_max_n = torch.where(is_res_v_m, vp_norms, zero64).amax(dim=-1)
                    v_mean_n = _scaled_l2_norm(res_v_mean64, dim=-1)
                    vp_diff = torch.where(is_res_v_m.unsqueeze(-1), v_leaf64 - res_v_mean64.unsqueeze(-2), zero64)
                    rv_raw = _scaled_l2_norm(vp_diff, dim=-1).amax(dim=-1)
                    rv_stored_c = (
                        rv_raw + 4.0 * _U64 * (v_res_max_n + v_mean_n)
                    ) * (1.0 + 2.0 * g_dv6) + _TINY64
                    vcent_raw = _scaled_l2_norm(vp_diff.sum(dim=-2), dim=-1) * inv_n_res
                    vcent_c = (
                        (vcent_raw + 2.0 * g_leaf * v_res_max_n) * (1.0 + 2.0 * g_dv6)
                        + 4.0 * _U64 * (v_res_max_n + v_mean_n)
                    ) * (1.0 + 4.0 * _U64) + _TINY64
                    rv_exact_c = (rv_stored_c + vcent_c) * (1.0 + 4.0 * _U64) + _TINY64
                    vsum_err_c = vcent_c * float(n_res_int) * (1.0 + 4.0 * _U64) + _TINY64
                    rv_ok = (
                        (~_ieee_subnormal_or_nonfinite_mask(res_v_mean64)).all(dim=-1)
                        & (res_v_mean64.abs() <= _SAFE_F64_MAX).all(dim=-1)
                        & _safe_bound_mask_f64(v_res_max_n)
                        & _safe_bound_mask_f64(rv_stored_c)
                        & _safe_bound_mask_f64(vcent_c)
                        & _safe_bound_mask_f64(rv_exact_c)
                        & _safe_bound_mask_f64(vsum_err_c)
                    )
                    rv_stored_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rv_ok, rv_stored_c, inf64), zero64)
                    vcent_ub_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rv_ok, vcent_c, inf64), zero64)
                    rv_ub_l = torch.where(node_valid.unsqueeze(1) & (n_res_int > 1), torch.where(rv_ok, rv_exact_c, inf64), zero64)
                    vsum_err_ub_l = torch.where(
                        node_valid.unsqueeze(1) & (n_res_int > 1),
                        torch.where(rv_ok, vsum_err_c, inf64),
                        zero64,
                    )

                    k_abs_max_l = k_leaf64.abs().amax(dim=-2)  # [B, H_k, cap, d_k]
                    node_v_max_l = vp_norms.amax(dim=-1)  # [B, H_eff, cap]

                    prev_rk_stored = rk_stored_l
                    prev_ksum_err_ub = ksum_err_ub_l
                    prev_res_k_mean64 = res_k_mean64
                    prev_rv_stored = rv_stored_l
                    prev_vsum_err_ub = vsum_err_ub_l
                    prev_res_v_mean64 = res_v_mean64
                    prev_k_abs_max = k_abs_max_l
                    prev_res_vmax = v_res_max_n
                    prev_node_v_max = node_v_max_l

                    lvl_rk_ub.append(rk_ub_l)
                    lvl_kcent_ub.append(kcent_ub_l)
                    lvl_rv_ub.append(rv_ub_l)
                    lvl_vcent_ub.append(vcent_ub_l)
                    lvl_k_abs_max.append(k_abs_max_l)
                    lvl_res_vmax.append(v_res_max_n)
                    lvl_node_v_max.append(node_v_max_l)

            prev_prom_k = prom_k
            prev_prom_v = prom_v
            prev_prom_pos = prom_pos
            prev_prom_prio = prom_prio
            prev_res_k_sum = res_k_sum
            prev_res_v_sum = res_v_sum
            prev_kv_safe = cur_kv_safe
            lvl_left_child.append(torch.zeros((bsz, cap), device=dev, dtype=torch.long))
            lvl_right_child.append(torch.zeros((bsz, cap), device=dev, dtype=torch.long))
        else:
            # --- Internal parent level `lvl >= 1`: O(1) merge of 2 aligned children (`residual_merge`) ---
            assert prev_prom_k is not None and prev_prom_v is not None and prev_prom_pos is not None
            assert prev_prom_prio is not None and prev_res_k_sum is not None and prev_res_v_sum is not None
            assert prev_kv_safe is not None
            w_child = w >> 1
            cap_prev = layout.level_caps[lvl - 1]
            off_prev = layout.level_offsets[lvl - 1]
            c_left = (a_safe // w_child).clamp(min=0, max=max(0, cap_prev - 1))  # [B, cap]
            c_right = ((a_safe + w_child) // w_child).clamp(min=0, max=max(0, cap_prev - 1))  # [B, cap]
            lvl_left_child.append(torch.where(node_valid, off_prev + c_left, torch.zeros_like(c_left)))
            lvl_right_child.append(torch.where(node_valid, off_prev + c_right, torch.zeros_like(c_right)))

            def _g_child(t_prev: torch.Tensor, idx_bc: torch.Tensor) -> torch.Tensor:
                # Gather along dim=2 from [B, H, cap_prev, ...]
                ex_shape = list(t_prev.shape)
                ex_shape[2] = cap
                idx_v = idx_bc.view(bsz, 1, cap, *([1] * (t_prev.ndim - 3))).expand(*ex_shape)
                return t_prev.gather(2, idx_v)

            lk = _g_child(prev_prom_k, c_left)
            rk = _g_child(prev_prom_k, c_right)
            lv = _g_child(prev_prom_v, c_left)
            rv = _g_child(prev_prom_v, c_right)
            lpos = _g_child(prev_prom_pos, c_left)
            rpos = _g_child(prev_prom_pos, c_right)
            lprio = _g_child(prev_prom_prio, c_left)
            rprio = _g_child(prev_prom_prio, c_right)
            l_res_k = _g_child(prev_res_k_sum, c_left)
            r_res_k = _g_child(prev_res_k_sum, c_right)
            l_res_v = _g_child(prev_res_v_sum, c_left)
            r_res_v = _g_child(prev_res_v_sum, c_right)

            cur_kv_safe = _g_child(prev_kv_safe, c_left) & _g_child(prev_kv_safe, c_right) & node_valid.unsqueeze(1) & bank_ok_eff

            # Left positions are strictly < right positions -> concatenated 2*K candidates are strictly ascending!
            cand_k = torch.cat((lk, rk), dim=3)  # [B, H_k, cap, 2*K, d_k]
            cand_v = torch.cat((lv, rv), dim=3)  # [B, H_eff, cap, 2*K, d_v]
            cand_pos = torch.cat((lpos, rpos), dim=3)  # [B, H_k, cap, 2*K]
            cand_prio = torch.cat((lprio, rprio), dim=3)  # [B, H_k, cap, 2*K, K]

            with torch.no_grad():
                chosen_loc, is_prom = _select_k_promoted_deterministic(cand_prio, k_tot)
                is_dem = ~is_prom  # [B, H_k, cap, 2*K]

            prom_k = cand_k.gather(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, d_k))
            chosen_loc_v = _expand_heads(chosen_loc, h_eff, dim=1)
            prom_v = cand_v.gather(3, chosen_loc_v.unsqueeze(-1).expand(bsz, h_eff, cap, k_tot, d_v))
            prom_pos = cand_pos.gather(3, chosen_loc)
            prom_prio = cand_prio.gather(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, k_tot))

            # Exact O(1) `residual_merge` (pure addition of child residual sums + demoted representatives!)
            is_dem_k_f = is_dem.unsqueeze(-1).to(dtype=work_dt)
            is_dem_v_f = _expand_heads(is_dem, h_eff, dim=1).unsqueeze(-1).to(dtype=work_dt)
            res_k_sum = l_res_k + r_res_k + (cand_k * is_dem_k_f).sum(dim=3)
            res_v_sum = l_res_v + r_res_v + (cand_v * is_dem_v_f).sum(dim=3)

            nv_k = node_valid.view(bsz, 1, cap, 1, 1)
            nv_v = node_valid.view(bsz, 1, cap, 1, 1)
            nv_k3 = node_valid.view(bsz, 1, cap, 1)
            prom_k = torch.where(nv_k, prom_k, torch.zeros_like(prom_k))
            prom_v = torch.where(nv_v, prom_v, torch.zeros_like(prom_v))
            res_k_sum = torch.where(nv_k3, res_k_sum, torch.zeros_like(res_k_sum))
            res_v_sum = torch.where(nv_k3, res_v_sum, torch.zeros_like(res_v_sum))

            res_k_mean = res_k_sum * inv_n_res
            res_v_mean = res_v_sum * inv_n_res

            node_k_l = torch.cat((prom_k, res_k_mean.unsqueeze(3)), dim=3)
            node_v_l = torch.cat((prom_v, res_v_mean.unsqueeze(3)), dim=3)

            if compute_cert_radii:
                with torch.no_grad():
                    assert prev_rk_stored is not None and prev_ksum_err_ub is not None and prev_res_k_mean64 is not None
                    assert prev_rv_stored is not None and prev_vsum_err_ub is not None and prev_res_v_mean64 is not None
                    assert prev_k_abs_max is not None and prev_res_vmax is not None and prev_node_v_max is not None

                    n_res_child_f = float(w_child - k_tot)
                    l_rk_st = _g_child(prev_rk_stored, c_left)
                    r_rk_st = _g_child(prev_rk_stored, c_right)
                    l_ck64 = _g_child(prev_res_k_mean64, c_left)
                    r_ck64 = _g_child(prev_res_k_mean64, c_right)
                    l_kserr = _g_child(prev_ksum_err_ub, c_left)
                    r_kserr = _g_child(prev_ksum_err_ub, c_right)

                    cand_k64 = cand_k.detach().to(dtype=torch.float64)
                    cand_v64 = cand_v.detach().to(dtype=torch.float64)
                    res_k_mean64 = res_k_mean.detach()
                    res_v_mean64 = res_v_mean.detach()

                    # B5: Sound stored-centroid triangle propagation with explicit FP64 subtraction rounding
                    # + exact-mean centroid error added when converting stored-centroid -> exact-centroid radius!
                    l_ck_n = _scaled_l2_norm(l_ck64, dim=-1)
                    r_ck_n = _scaled_l2_norm(r_ck64, dim=-1)
                    par_ck_n = _scaled_l2_norm(res_k_mean64, dim=-1)
                    dl_ck = (_scaled_l2_norm(l_ck64 - res_k_mean64, dim=-1) + 4.0 * _U64 * (l_ck_n + par_ck_n)) * (1.0 + 2.0 * g_dk6) + _TINY64
                    dr_ck = (_scaled_l2_norm(r_ck64 - res_k_mean64, dim=-1) + 4.0 * _U64 * (r_ck_n + par_ck_n)) * (1.0 + 2.0 * g_dk6) + _TINY64
                    if k_tot > 0:
                        cand_k_n = _scaled_l2_norm(cand_k64, dim=-1)
                        dem_k_d = (
                            _scaled_l2_norm(cand_k64 - res_k_mean64.unsqueeze(3), dim=-1)
                            + 4.0 * _U64 * (cand_k_n + par_ck_n.unsqueeze(3))
                        ) * (1.0 + 2.0 * g_dk6) + _TINY64
                        dem_k_max = torch.where(is_dem, dem_k_d, zero64).amax(dim=-1)
                        dem_k_l1 = torch.where(is_dem, cand_k_n, zero64).sum(dim=-1)
                    else:
                        dem_k_max = torch.zeros_like(dl_ck)
                        dem_k_l1 = torch.zeros_like(dl_ck)
                    rk_stored_c = torch.maximum(torch.maximum(l_rk_st + dl_ck, r_rk_st + dr_ck), dem_k_max) * (1.0 + 4.0 * _U64) + _TINY64
                    k_sum_l1 = n_res_child_f * (l_ck_n + r_ck_n) + l_kserr + r_kserr + dem_k_l1
                    ksum_err_c = (l_kserr + r_kserr + 2.0 * g_merge * k_sum_l1) * (1.0 + 4.0 * _U64) + _TINY64
                    kcent_par_c = (ksum_err_c * inv_n_res + 4.0 * _U64 * par_ck_n) * (1.0 + 4.0 * _U64) + _TINY64
                    rk_exact_c = (rk_stored_c + kcent_par_c) * (1.0 + 4.0 * _U64) + _TINY64
                    rk_ok = (
                        (~_ieee_subnormal_or_nonfinite_mask(res_k_mean64)).all(dim=-1)
                        & (res_k_mean64.abs() <= _SAFE_F64_MAX).all(dim=-1)
                        & _safe_bound_mask_f64(rk_stored_c)
                        & _safe_bound_mask_f64(kcent_par_c)
                        & _safe_bound_mask_f64(rk_exact_c)
                        & _safe_bound_mask_f64(ksum_err_c)
                    )
                    rk_stored_l = torch.where(node_valid.unsqueeze(1), torch.where(rk_ok, rk_stored_c, inf64), zero64)
                    rk_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rk_ok, rk_exact_c, inf64), zero64)
                    kcent_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rk_ok, kcent_par_c, inf64), zero64)
                    ksum_err_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rk_ok, ksum_err_c, inf64), zero64)

                    # Sound recursive exact-centroid value radius bound (B5!)
                    l_rv_st = _g_child(prev_rv_stored, c_left)
                    r_rv_st = _g_child(prev_rv_stored, c_right)
                    l_cv64 = _g_child(prev_res_v_mean64, c_left)
                    r_cv64 = _g_child(prev_res_v_mean64, c_right)
                    l_vserr = _g_child(prev_vsum_err_ub, c_left)
                    r_vserr = _g_child(prev_vsum_err_ub, c_right)
                    is_dem_v = _expand_heads(is_dem, h_eff, dim=1)

                    l_cv_n = _scaled_l2_norm(l_cv64, dim=-1)
                    r_cv_n = _scaled_l2_norm(r_cv64, dim=-1)
                    par_cv_n = _scaled_l2_norm(res_v_mean64, dim=-1)
                    dl_cv = (_scaled_l2_norm(l_cv64 - res_v_mean64, dim=-1) + 4.0 * _U64 * (l_cv_n + par_cv_n)) * (1.0 + 2.0 * g_dv6) + _TINY64
                    dr_cv = (_scaled_l2_norm(r_cv64 - res_v_mean64, dim=-1) + 4.0 * _U64 * (r_cv_n + par_cv_n)) * (1.0 + 2.0 * g_dv6) + _TINY64
                    if k_tot > 0:
                        dem_v_norms = _scaled_l2_norm(cand_v64, dim=-1)
                        dem_v_d = (
                            _scaled_l2_norm(cand_v64 - res_v_mean64.unsqueeze(3), dim=-1)
                            + 4.0 * _U64 * (dem_v_norms + par_cv_n.unsqueeze(3))
                        ) * (1.0 + 2.0 * g_dv6) + _TINY64
                        dem_v_max = torch.where(is_dem_v, dem_v_d, zero64).amax(dim=-1)
                        dem_v_l1 = torch.where(is_dem_v, dem_v_norms, zero64).sum(dim=-1)
                        dem_v_max_n = torch.where(is_dem_v, dem_v_norms, zero64).amax(dim=-1)
                    else:
                        dem_v_max = torch.zeros_like(dl_cv)
                        dem_v_l1 = torch.zeros_like(dl_cv)
                        dem_v_max_n = torch.zeros_like(dl_cv)
                    rv_stored_c = torch.maximum(torch.maximum(l_rv_st + dl_cv, r_rv_st + dr_cv), dem_v_max) * (1.0 + 4.0 * _U64) + _TINY64
                    v_sum_l1 = n_res_child_f * (l_cv_n + r_cv_n) + l_vserr + r_vserr + dem_v_l1
                    vsum_err_c = (l_vserr + r_vserr + 2.0 * g_merge * v_sum_l1) * (1.0 + 4.0 * _U64) + _TINY64
                    vcent_par_c = (vsum_err_c * inv_n_res + 4.0 * _U64 * par_cv_n) * (1.0 + 4.0 * _U64) + _TINY64
                    rv_exact_c = (rv_stored_c + vcent_par_c) * (1.0 + 4.0 * _U64) + _TINY64
                    rv_ok = (
                        (~_ieee_subnormal_or_nonfinite_mask(res_v_mean64)).all(dim=-1)
                        & (res_v_mean64.abs() <= _SAFE_F64_MAX).all(dim=-1)
                        & _safe_bound_mask_f64(rv_stored_c)
                        & _safe_bound_mask_f64(vcent_par_c)
                        & _safe_bound_mask_f64(rv_exact_c)
                        & _safe_bound_mask_f64(vsum_err_c)
                    )
                    rv_stored_l = torch.where(node_valid.unsqueeze(1), torch.where(rv_ok, rv_stored_c, inf64), zero64)
                    rv_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rv_ok, rv_exact_c, inf64), zero64)
                    vcent_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rv_ok, vcent_par_c, inf64), zero64)
                    vsum_err_ub_l = torch.where(node_valid.unsqueeze(1), torch.where(rv_ok, vsum_err_c, inf64), zero64)

                    k_abs_max_l = torch.maximum(_g_child(prev_k_abs_max, c_left), _g_child(prev_k_abs_max, c_right))
                    v_res_max_n = torch.maximum(
                        torch.maximum(_g_child(prev_res_vmax, c_left), _g_child(prev_res_vmax, c_right)),
                        dem_v_max_n,
                    )
                    node_v_max_l = torch.maximum(_g_child(prev_node_v_max, c_left), _g_child(prev_node_v_max, c_right))

                    prev_rk_stored = rk_stored_l
                    prev_ksum_err_ub = ksum_err_ub_l
                    prev_res_k_mean64 = res_k_mean64
                    prev_rv_stored = rv_stored_l
                    prev_vsum_err_ub = vsum_err_ub_l
                    prev_res_v_mean64 = res_v_mean64
                    prev_k_abs_max = k_abs_max_l
                    prev_res_vmax = v_res_max_n
                    prev_node_v_max = node_v_max_l

                    lvl_rk_ub.append(rk_ub_l)
                    lvl_kcent_ub.append(kcent_ub_l)
                    lvl_rv_ub.append(rv_ub_l)
                    lvl_vcent_ub.append(vcent_ub_l)
                    lvl_k_abs_max.append(k_abs_max_l)
                    lvl_res_vmax.append(v_res_max_n)
                    lvl_node_v_max.append(node_v_max_l)

            prev_prom_k = prom_k
            prev_prom_v = prom_v
            prev_prom_pos = prom_pos
            prev_prom_prio = prom_prio
            prev_res_k_sum = res_k_sum
            prev_res_v_sum = res_v_sum
            prev_kv_safe = cur_kv_safe

        lvl_node_k.append(node_k_l)
        lvl_node_v.append(node_v_l)
        lvl_node_valid.append(node_valid)
        lvl_node_start.append(a_safe)
        lvl_node_prom_pos.append(prom_pos)
        lvl_node_chosen_loc.append(chosen_loc)
        lvl_node_kv_safe.append(cur_kv_safe)
        lvl_res_mult.append(torch.full((cap,), n_res_int, device=dev, dtype=torch.long))

    cert_radii: dict[str, torch.Tensor] | None = None
    if compute_cert_radii:
        cert_radii = {
            "r_k_ub": torch.cat(lvl_rk_ub, dim=2),
            "k_cent_res_ub": torch.cat(lvl_kcent_ub, dim=2),
            "r_v_ub": torch.cat(lvl_rv_ub, dim=2),
            "v_cent_res_ub": torch.cat(lvl_vcent_ub, dim=2),
            "k_abs_max": torch.cat(lvl_k_abs_max, dim=2),
            "res_v_max_norm": torch.cat(lvl_res_vmax, dim=2),
            "node_v_max_norm": torch.cat(lvl_node_v_max, dim=2),
        }

    return {
        "layout": layout,
        "node_k": torch.cat(lvl_node_k, dim=2),  # [B, H_k, N_nodes, K+1, d_k]
        "node_v": torch.cat(lvl_node_v, dim=2),  # [B, H_eff, N_nodes, K+1, d_v]
        "node_valid": torch.cat(lvl_node_valid, dim=1),  # [B, N_nodes]
        "node_start": torch.cat(lvl_node_start, dim=1),  # [B, N_nodes]
        "node_left_child": torch.cat(lvl_left_child, dim=1),  # [B, N_nodes]
        "node_right_child": torch.cat(lvl_right_child, dim=1),  # [B, N_nodes]
        "node_prom_pos": torch.cat(lvl_node_prom_pos, dim=2),  # [B, H_k, N_nodes, K]
        "node_chosen_loc": torch.cat(lvl_node_chosen_loc, dim=2),  # [B, H_k, N_nodes, K]
        "node_kv_safe": torch.cat(lvl_node_kv_safe, dim=2),  # [B, H_eff, N_nodes]
        "node_res_mult": torch.cat(lvl_res_mult, dim=0),  # [N_nodes]
        "cert_radii": cert_radii,
    }


# ============================================================================
# SECTION 4: On-the-Fly O(T log T) / O(T) Query Attention (Fast & Certified FP64)
# ============================================================================


def _compute_query_dyadic_nodes_for_chunk(
    seg_start_sub: torch.Tensor,
    n_pages_sub: torch.Tensor,
    layout: DyadicTreeLayout,
    cfg: SubquadraticDyadicConfig,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute on-the-fly dyadic node slot indices `[B, Q, 3]` and visibility masks `[B, Q, 3]`
    for each level `l = 0 .. n_levels - 1` directly from `(seg_start, n_pages)` — ZERO `[B, T, N_p]`
    `rem_mask`, 100% static-shape!"""
    dev = seg_start_sub.device
    slot_r = torch.arange(3, device=dev, dtype=torch.long).view(1, 1, 3)
    max_slot = max(0, layout.total_slots - 1)
    lvl_idx: list[torch.Tensor] = []
    lvl_vis: list[torch.Tensor] = []
    n_cur = n_pages_sub
    for lvl in range(layout.n_levels):
        w = layout.level_widths[lvl]
        off = layout.level_offsets[lvl]
        older = (n_cur - 2).clamp(min=0) // 2
        keep = n_cur - 2 * older
        vis = slot_r < keep.unsqueeze(-1)  # [B, Q, 3]
        j_blk = 2 * older.unsqueeze(-1) + slot_r
        block_start = seg_start_sub.unsqueeze(-1) + cfg.sink_tokens + j_blk * w
        n_idx = torch.where(vis, off + (block_start // w), torch.zeros_like(block_start)).clamp(min=0, max=max_slot)
        lvl_idx.append(n_idx)
        lvl_vis.append(vis)
        n_cur = older
    return lvl_idx, lvl_vis


def _gather_node_kv_for_level(
    node_t: torch.Tensor,
    n_idx: torch.Tensor,
) -> torch.Tensor:
    """Gather `[B, H, Q, 3, K+1, D]` from `node_t: [B, H, N_nodes, K+1, D]` using `n_idx: [B, Q, 3]`."""
    bsz, h_cnt, _n_nodes, g_cnt, dim = node_t.shape
    q_len = int(n_idx.size(1))
    flat_idx = n_idx.reshape(bsz, 1, q_len * 3, 1, 1).expand(bsz, h_cnt, q_len * 3, g_cnt, dim)
    return node_t.gather(2, flat_idx).reshape(bsz, h_cnt, q_len, 3, g_cnt, dim)


def _gather_node_scalar_for_level(
    node_s: torch.Tensor,
    n_idx: torch.Tensor,
) -> torch.Tensor:
    """Gather `[B, H, Q, 3]` from `node_s: [B, H, N_nodes]` using `n_idx: [B, Q, 3]`."""
    bsz, h_cnt, _n_nodes = node_s.shape
    q_len = int(n_idx.size(1))
    flat_idx = n_idx.reshape(bsz, 1, q_len * 3).expand(bsz, h_cnt, q_len * 3)
    return node_s.gather(2, flat_idx).reshape(bsz, h_cnt, q_len, 3)


def _gather_node_kv_hq(
    node_t: torch.Tensor,
    n_idx_hq: torch.Tensor,
) -> torch.Tensor:
    """GQA-native gather `[B, H_q, Q, C, K+1, D]` from `node_t: [B, H_src, N_nodes, K+1, D]`
    using per-query-head slot indices `n_idx_hq: [B, H_q, Q, C]` (zero KV head copy!)."""
    bsz, h_src, _n_nodes, g_cnt, dim = node_t.shape
    _, h_q, q_len, c_cnt = n_idx_hq.shape
    rep = h_q // h_src
    flat_idx = n_idx_hq.reshape(bsz, h_src, rep * q_len * c_cnt, 1, 1).expand(
        bsz, h_src, rep * q_len * c_cnt, g_cnt, dim
    )
    return node_t.gather(2, flat_idx).reshape(bsz, h_q, q_len, c_cnt, g_cnt, dim)


def _gather_node_scalar_hq(
    node_s: torch.Tensor,
    n_idx_hq: torch.Tensor,
) -> torch.Tensor:
    """GQA-native gather `[B, H_q, Q, C]` from `node_s: [B, H_src, N_nodes]` using `n_idx_hq: [B, H_q, Q, C]`."""
    bsz, h_src, _n_nodes = node_s.shape
    _, h_q, q_len, c_cnt = n_idx_hq.shape
    rep = h_q // h_src
    flat_idx = n_idx_hq.reshape(bsz, h_src, rep * q_len * c_cnt)
    return node_s.gather(2, flat_idx).reshape(bsz, h_q, q_len, c_cnt)


def _gather_node_vec_hq(
    node_x: torch.Tensor,
    n_idx_hq: torch.Tensor,
) -> torch.Tensor:
    """GQA-native gather `[B, H_q, Q, C, D]` from `node_x: [B, H_src, N_nodes, D]` using `n_idx_hq: [B, H_q, Q, C]`."""
    bsz, h_src, _n_nodes, dim = node_x.shape
    _, h_q, q_len, c_cnt = n_idx_hq.shape
    rep = h_q // h_src
    flat_idx = n_idx_hq.reshape(bsz, h_src, rep * q_len * c_cnt, 1).expand(bsz, h_src, rep * q_len * c_cnt, dim)
    return node_x.gather(2, flat_idx).reshape(bsz, h_q, q_len, c_cnt, dim)


@torch.no_grad()
def _compute_beam_dyadic_nodes_for_chunk(
    q_sub: torch.Tensor,
    node_k: torch.Tensor,
    node_left_child: torch.Tensor,
    node_right_child: torch.Tensor,
    static_idx: list[torch.Tensor],
    static_vis: list[torch.Tensor],
    layout: DyadicTreeLayout,
    cfg: SubquadraticDyadicConfig,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Top-down query-adaptive beam-dyadic frontier routing (`routing_mode='beam_dyadic'`, `#845`)
    over the SAME `O(T)` binary dyadic tree:
      - At each level `l = n_levels - 1 .. 0`, maintains a static-shape frontier of width
        `C_f = 2 * beam_width + 3` (`2 * B` child slots from level `l + 1` splits + `3` static cut slots).
      - For `l >= 1`, scores each valid frontier node purely by its residual-centroid logit
        `m_res = <q_sc, k_res>` (100% `V`-linear, calibration-independent, targeting approximation error!)
        and deterministically splits up to `beam_width` highest-scoring valid nodes via exact `amax` +
        lowest-slot `amin` tie-break (`0` `nonzero`, `0` `.item()`, `0` `topk`, `0` raw-page opens).
      - Non-split valid nodes are emitted at level `l`; split nodes are replaced by their two exact
        aligned children at level `l - 1`, preserving exact disjoint coverage of all remote tokens!
      - At `beam_width == 0`, emits the exact static dyadic cut (bit-identical to `static_dyadic`).
    """
    bsz, h_q, q_len, _d_k = q_sub.shape
    n_levels = layout.n_levels
    bw = int(cfg.beam_width)
    c_f = 2 * bw + 3
    dev = q_sub.device
    k_tot = cfg.k_total
    q_det = q_sub.detach()
    nk_res_det = node_k[:, :, :, k_tot, :].detach()  # [B, H_k, N_nodes, d_k]
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=q_det.dtype)
    slot_ar = torch.arange(c_f, device=dev, dtype=torch.long).view(1, 1, 1, c_f)

    emit_idx: list[torch.Tensor | None] = [None] * n_levels
    emit_vis: list[torch.Tensor | None] = [None] * n_levels
    carry_idx = torch.zeros((bsz, h_q, q_len, 2 * bw), device=dev, dtype=torch.long)
    carry_vis = torch.zeros((bsz, h_q, q_len, 2 * bw), device=dev, dtype=torch.bool)

    for lvl in range(n_levels - 1, -1, -1):
        st_idx_hq = static_idx[lvl].unsqueeze(1).expand(bsz, h_q, q_len, 3)
        st_vis_hq = static_vis[lvl].unsqueeze(1).expand(bsz, h_q, q_len, 3)
        if bw > 0:
            f_idx = torch.cat((carry_idx, st_idx_hq), dim=-1)  # [B, H_q, Q, C_f]
            f_vis = torch.cat((carry_vis, st_vis_hq), dim=-1)  # [B, H_q, Q, C_f]
        else:
            f_idx = st_idx_hq
            f_vis = st_vis_hq

        if lvl == 0 or bw == 0:
            emit_idx[lvl] = f_idx
            emit_vis[lvl] = f_vis
            continue

        # Score valid frontier nodes by residual-centroid logit `<q_sc, k_res>` (V-linear & beta/bias-independent!)
        rk_f = _gather_node_vec_hq(nk_res_det, f_idx)  # [B, H_q, Q, C_f, d_k]
        r_sc = (q_det.unsqueeze(-2) * rk_f).sum(dim=-1)  # [B, H_q, Q, C_f]
        cand_sc = torch.where(f_vis & torch.isfinite(r_sc), r_sc, neg_inf)

        rem_valid = f_vis.clone()
        is_split = torch.zeros_like(f_vis)
        chosen_slots: list[torch.Tensor] = []
        chosen_valid: list[torch.Tensor] = []
        for _ in range(bw):
            sc_cur = torch.where(rem_valid, cand_sc, neg_inf)
            mx_cur = sc_cur.amax(dim=-1, keepdim=True)
            has_any = rem_valid.any(dim=-1)  # [B, H_q, Q]
            is_mx = rem_valid & (sc_cur == mx_cur)
            pick_s = torch.where(is_mx, slot_ar, c_f).amin(dim=-1).clamp(min=0, max=c_f - 1)
            pick_mask = has_any.unsqueeze(-1) & (slot_ar == pick_s.unsqueeze(-1))
            is_split = is_split | pick_mask
            rem_valid = rem_valid & (~pick_mask)
            chosen_slots.append(pick_s)
            chosen_valid.append(has_any)

        emit_idx[lvl] = f_idx
        emit_vis[lvl] = f_vis & (~is_split)

        split_slot_t = torch.stack(chosen_slots, dim=-1)  # [B, H_q, Q, B]
        split_val_t = torch.stack(chosen_valid, dim=-1)  # [B, H_q, Q, B]
        split_node_idx = f_idx.gather(-1, split_slot_t)  # [B, H_q, Q, B]
        flat_sn = split_node_idx.reshape(bsz, h_q * q_len * bw)
        lc = node_left_child.gather(1, flat_sn).reshape(bsz, h_q, q_len, bw)
        rc = node_right_child.gather(1, flat_sn).reshape(bsz, h_q, q_len, bw)
        carry_idx = torch.cat((lc, rc), dim=-1)
        carry_vis = torch.cat((split_val_t, split_val_t), dim=-1)

    return [t for t in emit_idx if t is not None], [t for t in emit_vis if t is not None]


class _SubquadraticDyadicFastFn(torch.autograd.Function):
    """Memory-linear (`O(T)` saved state) and subquadratic-backward (`O(T log T)` compute,
    SINGLE shared tree-gradient accumulation buffer + SINGLE `O(T)` top-down tree adjoint pass)
    custom autograd function for BOTH `static_dyadic` and `beam_dyadic` (`B10`, `B1`, `B4`, `N2`, `N5`, `N7`).

    Supports exact first-order gradients on all 5 differentiable inputs `(q, k, v, dyadic_beta, dyadic_bias)`;
    because the recomputing backward runs under `torch.no_grad()`, higher-order (`create_graph=True`)
    differentiation is not supported."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dyadic_beta: torch.Tensor,
        dyadic_bias: torch.Tensor,
        dir_bank: torch.Tensor,
        seg_start: torch.Tensor,
        seg_end: torch.Tensor,
        cfg: SubquadraticDyadicConfig,
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        work_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
        dev = q.device
        bsz, seqlen, h_q, d_k = q.shape
        h_k = int(k.size(2))
        h_v = int(v.size(2))
        d_v = int(v.size(3))
        h_eff = math.lcm(h_k, h_v)
        k_tot = cfg.k_total
        g_node = cfg.groups_per_node
        scale = 1.0 / math.sqrt(float(d_k))
        use_beam = (cfg.routing_mode == "beam_dyadic") and (cfg.beam_width > 0)
        c_slots = (2 * cfg.beam_width + 3) if use_beam else 3

        if seqlen == 0 or bsz == 0:
            ctx.cfg = cfg
            ctx.layout = dyadic_tree_layout(0, cfg)
            ctx.orig_dtype = orig_dtype
            ctx.work_dt = work_dt
            ctx.use_beam = use_beam
            ctx.seqlen = 0
            empty_t = torch.empty((0,), device=dev, dtype=work_dt)
            ctx.save_for_backward(
                q, k, v, dyadic_beta.detach().clone(), dyadic_bias.detach().clone(), seg_start, seg_end,
                empty_t, empty_t, empty_t, empty_t, empty_t, empty_t, empty_t,
                empty_t, empty_t, empty_t, empty_t,
            )
            return torch.empty((bsz, seqlen, h_q, d_v), device=dev, dtype=orig_dtype)

        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            qf = q.permute(0, 2, 1, 3).to(dtype=work_dt)  # [B, H_q, T, d_k]
            kf = k.permute(0, 2, 1, 3).to(dtype=work_dt)  # [B, H_k, T, d_k]
            vf = v.permute(0, 2, 1, 3).to(dtype=work_dt)  # [B, H_v, T, d_v]
            beta_f = dyadic_beta.to(device=dev, dtype=work_dt)  # [H_q, L_max]
            bias_f = dyadic_bias.to(device=dev, dtype=work_dt)  # [H_q, L_max]

            q_fin_el = torch.isfinite(qf)
            k_fin_el = torch.isfinite(kf)
            v_fin_el = torch.isfinite(vf)
            q_tok_fin = q_fin_el.all(dim=-1)
            k_tok_fin = k_fin_el.all(dim=-1)
            v_tok_fin = v_fin_el.all(dim=-1)
            kv_tok_fin_q = _expand_heads(k_tok_fin, h_q) & _expand_heads(v_tok_fin, h_q)

            qf_clean = torch.where(q_fin_el, qf, torch.zeros_like(qf)) * scale
            kf_clean = torch.where(k_fin_el, kf, torch.zeros_like(kf))
            vf_clean = torch.where(v_fin_el, vf, torch.zeros_like(vf))

            beta_fin = torch.isfinite(beta_f)
            bias_fin = torch.isfinite(bias_f)
            cal_fin = beta_fin & bias_fin
            beta_clean = torch.where(beta_fin, beta_f, torch.ones_like(beta_f))
            bias_clean = torch.where(bias_fin, bias_f, torch.zeros_like(bias_f))

            tree = build_dyadic_tree(
                kf_clean,
                vf_clean,
                seg_start,
                seg_end,
                dir_bank,
                cfg,
                k_tok_safe=k_tok_fin,
                v_tok_safe=v_tok_fin,
                compute_cert_radii=False,
                require_bank_normal_f64=False,
            )
            layout: DyadicTreeLayout = tree["layout"]
            n_levels = layout.n_levels
            node_k: torch.Tensor = tree["node_k"]  # [B, H_k, N_nodes, K+1, d_k]
            node_v: torch.Tensor = tree["node_v"]  # [B, H_eff, N_nodes, K+1, d_v]
            node_valid: torch.Tensor = tree["node_valid"]  # [B, N_nodes]
            node_start: torch.Tensor = tree["node_start"]  # [B, N_nodes]
            node_left_child: torch.Tensor = tree["node_left_child"]  # [B, N_nodes]
            node_right_child: torch.Tensor = tree["node_right_child"]  # [B, N_nodes]
            node_chosen_loc: torch.Tensor = tree["node_chosen_loc"]  # [B, H_k, N_nodes, K]
            node_kv_safe_q = (
                _expand_heads(tree["node_kv_safe"], h_q)
                if n_levels > 0
                else torch.empty((bsz, h_q, 0), device=dev, dtype=torch.bool)
            )

            pos_all = torch.arange(seqlen, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
            doc_len_all = pos_all - seg_start + 1
            n_sinks_all = (doc_len_all - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
            n_pages_all = (doc_len_all - (cfg.window_size + cfg.sink_tokens)).clamp(min=0) // cfg.page_size
            rem_end_all = seg_start + n_sinks_all + cfg.page_size * n_pages_all

            neg_inf = torch.full((), float("-inf"), device=dev, dtype=work_dt)
            zero_f = torch.zeros((), device=dev, dtype=work_dt)
            one_f = torch.ones((), device=dev, dtype=work_dt)
            nan_f = torch.full((), float("nan"), device=dev, dtype=work_dt)
            sink_offs = torch.arange(cfg.sink_tokens, device=dev, dtype=torch.long).view(1, 1, cfg.sink_tokens)
            rep_qk = h_q // h_k
            rep_qv = h_q // h_v
            rep_qeff = h_q // h_eff

            q_blk = min(seqlen, cfg.query_chunk_size)
            y_out_all = torch.empty((bsz, h_q, seqlen, d_v), device=dev, dtype=work_dt)
            y_safe_all = torch.empty((bsz, h_q, seqlen, d_v), device=dev, dtype=work_dt)
            m_safe_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=work_dt)
            z_safe_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=work_dt)
            shift_ok_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=torch.bool)

            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                q_len = t1 - t0
                k0 = max(0, t0 - (cfg.window_size + cfg.page_size - 2))
                k_len = t1 - k0

                q_sub = qf_clean[:, :, t0:t1, :]
                s_sub = seg_start[:, t0:t1]
                n_sk_sub = n_sinks_all[:, t0:t1]
                n_pg_sub = n_pages_all[:, t0:t1]
                rem_end_sub = rem_end_all[:, t0:t1]

                # 1. Exact local window `[rem_end[b, t], t]`
                j_loc = torch.arange(k0, t1, device=dev, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=dev, dtype=torch.long)
                vis_loc = (
                    (j_loc.view(1, 1, k_len) >= rem_end_sub.unsqueeze(-1))
                    & (j_loc.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)
                s_loc = _gqa_qk_matmul(q_sub, kf_clean[:, :, k0:t1, :])
                loc_ok = ((~vis_loc) | (kv_tok_fin_q[:, :, k0:t1].unsqueeze(-2) & torch.isfinite(s_loc))).all(dim=-1)
                row_ok = q_tok_fin[:, :, t0:t1] & loc_ok
                m_shift = torch.where(vis_loc, s_loc, neg_inf).amax(dim=-1)

                # 2. Direct O(S) sinks
                vis_sink: torch.Tensor | None = None
                s_sink: torch.Tensor | None = None
                v_sink_g: torch.Tensor | None = None
                if cfg.sink_tokens > 0:
                    vis_sink_bq = sink_offs < n_sk_sub.unsqueeze(-1)
                    j_sink = torch.where(vis_sink_bq, s_sub.unsqueeze(-1) + sink_offs, torch.zeros_like(sink_offs)).clamp(
                        min=0, max=seqlen - 1
                    )
                    flat_js = j_sink.reshape(bsz, 1, q_len * cfg.sink_tokens, 1)
                    k_sink_g = kf_clean.gather(2, flat_js.expand(bsz, h_k, q_len * cfg.sink_tokens, d_k)).reshape(
                        bsz, h_k, q_len, cfg.sink_tokens, d_k
                    )
                    v_sink_g = vf_clean.gather(2, flat_js.expand(bsz, h_v, q_len * cfg.sink_tokens, d_v)).reshape(
                        bsz, h_v, q_len, cfg.sink_tokens, d_v
                    )
                    q_rk = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, d_k)
                    s_sink = (q_rk * k_sink_g.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    vis_sink = vis_sink_bq.unsqueeze(1)
                    sink_kv_ok = kv_tok_fin_q.gather(
                        2, j_sink.reshape(bsz, 1, q_len * cfg.sink_tokens).expand(bsz, h_q, q_len * cfg.sink_tokens)
                    ).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    sink_ok = ((~vis_sink) | (sink_kv_ok & torch.isfinite(s_sink))).all(dim=-1)
                    row_ok = row_ok & sink_ok
                    m_shift = torch.maximum(m_shift, torch.where(vis_sink, s_sink, neg_inf).amax(dim=-1))

                # 3. On-the-fly dyadic remote nodes (chunk-local scratch only, discarded after chunk!)
                lvl_vis_list: list[torch.Tensor] = []
                lvl_scores_list: list[torch.Tensor] = []
                lvl_v_list: list[torch.Tensor] = []
                if n_levels > 0:
                    st_idx_list, st_vis_list = _compute_query_dyadic_nodes_for_chunk(s_sub, n_pg_sub, layout, cfg)
                    if use_beam:
                        lvl_idx_list, lvl_vis_list = _compute_beam_dyadic_nodes_for_chunk(
                            q_sub, node_k, node_left_child, node_right_child, st_idx_list, st_vis_list, layout, cfg
                        )
                    else:
                        lvl_idx_list, lvl_vis_list = st_idx_list, st_vis_list
                    q_rk_n = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, 1, d_k)
                    q_hq_n = q_sub.view(bsz, h_q, q_len, 1, 1, d_k)
                    for lvl in range(n_levels):
                        n_idx = lvl_idx_list[lvl]
                        n_vis = lvl_vis_list[lvl]
                        n_res_int = layout.level_widths[lvl] - k_tot
                        is_comp_lvl = n_res_int > 1

                        if use_beam:
                            nk_l = _gather_node_kv_hq(node_k, n_idx)
                            nv_l = _gather_node_kv_hq(node_v, n_idx)
                            raw_sc = (q_hq_n * nk_l).sum(dim=-1)
                            n_vis_hq4 = n_vis
                            n_safe_l = _gather_node_scalar_hq(node_kv_safe_q, n_idx)
                        else:
                            nk_l = _gather_node_kv_for_level(node_k, n_idx)
                            nv_l = _gather_node_kv_for_level(node_v, n_idx)
                            raw_sc = (q_rk_n * nk_l.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, 3, g_node)
                            n_vis_hq4 = n_vis.unsqueeze(1)
                            n_safe_l = _gather_node_scalar_for_level(node_kv_safe_q, n_idx)
                        raw_fin = torch.isfinite(raw_sc)
                        n_vis_hq5 = n_vis_hq4.unsqueeze(-1)

                        if is_comp_lvl:
                            b_l = beta_clean[:, lvl].view(1, h_q, 1, 1)
                            o_l = bias_clean[:, lvl].view(1, h_q, 1, 1)
                            m_res_safe = torch.where(n_vis_hq4 & raw_fin[..., k_tot], raw_sc[..., k_tot], zero_f)
                            a_res = b_l * m_res_safe + o_l
                            if k_tot > 0:
                                s_prom = torch.where(n_vis_hq5 & raw_fin[..., :k_tot], raw_sc[..., :k_tot], zero_f)
                                sc_l = torch.cat((s_prom, a_res.unsqueeze(-1)), dim=-1)
                            else:
                                sc_l = a_res.unsqueeze(-1)
                            cal_ok_l = (~n_vis_hq4) | cal_fin[:, lvl].view(1, h_q, 1, 1)
                        else:
                            sc_l = torch.where(n_vis_hq5 & raw_fin, raw_sc, zero_f)
                            cal_ok_l = torch.ones((bsz, h_q, q_len, c_slots), device=dev, dtype=torch.bool)

                        lvl_ok = (
                            (~n_vis_hq4)
                            | (n_safe_l & cal_ok_l & raw_fin.all(dim=-1) & torch.isfinite(sc_l).all(dim=-1))
                        ).all(dim=-1)
                        row_ok = row_ok & lvl_ok
                        m_shift = torch.maximum(m_shift, torch.where(n_vis_hq5, sc_l, neg_inf).amax(dim=(-2, -1)))
                        lvl_scores_list.append(sc_l)
                        lvl_v_list.append(nv_l)

                shift_ok = row_ok & torch.isfinite(m_shift)
                m_safe = torch.where(shift_ok, m_shift, zero_f)
                s_ok_e = shift_ok.unsqueeze(-1)
                ms_e = m_safe.unsqueeze(-1)

                # 4. Multiplicity-aware softmax accumulation
                loc_eval = vis_loc & s_ok_e
                w_loc = torch.where(loc_eval, torch.exp(torch.where(loc_eval, s_loc - ms_e, zero_f)), zero_f)
                z_tot = w_loc.sum(dim=-1)
                num_tot = _gqa_wv_matmul(w_loc, vf_clean[:, :, k0:t1, :])

                if cfg.sink_tokens > 0:
                    assert vis_sink is not None and s_sink is not None and v_sink_g is not None
                    sk_eval = vis_sink & s_ok_e
                    w_sk = torch.where(sk_eval, torch.exp(torch.where(sk_eval, s_sink - ms_e, zero_f)), zero_f)
                    z_tot = z_tot + w_sk.sum(dim=-1)
                    w_sk_r = w_sk.reshape(bsz, h_v, rep_qv, q_len, cfg.sink_tokens, 1)
                    num_tot = num_tot + (w_sk_r * v_sink_g.unsqueeze(2)).sum(dim=-2).reshape(bsz, h_q, q_len, d_v)

                for lvl in range(n_levels):
                    n_vis = lvl_vis_list[lvl]
                    sc_l = lvl_scores_list[lvl]
                    nv_l = lvl_v_list[lvl]
                    n_res_f = float(layout.level_widths[lvl] - k_tot)
                    n_vis_hq5 = n_vis.unsqueeze(-1) if use_beam else n_vis.view(bsz, 1, q_len, 3, 1)
                    n_eval = n_vis_hq5 & shift_ok.view(bsz, h_q, q_len, 1, 1)
                    w_base = torch.where(
                        n_eval,
                        torch.exp(torch.where(n_eval, sc_l - m_safe.view(bsz, h_q, q_len, 1, 1), zero_f)),
                        zero_f,
                    )
                    if k_tot > 0:
                        mult_vec = torch.ones((1, 1, 1, 1, g_node), device=dev, dtype=work_dt)
                        mult_vec[..., k_tot] = n_res_f
                        w_l = w_base * mult_vec
                    else:
                        w_l = w_base * n_res_f
                    z_tot = z_tot + w_l.sum(dim=(-2, -1))
                    if use_beam:
                        num_tot = num_tot + (w_l.unsqueeze(-1) * nv_l).sum(dim=(-3, -2))
                    else:
                        w_l_r = w_l.reshape(bsz, h_eff, rep_qeff, q_len, 3, g_node, 1)
                        num_tot = num_tot + (w_l_r * nv_l.unsqueeze(2)).sum(dim=(-3, -2)).reshape(bsz, h_q, q_len, d_v)

                z_ok = shift_ok & torch.isfinite(z_tot) & (z_tot > 0.0)
                z_safe = torch.where(z_ok, z_tot, one_f)
                y_raw = num_tot / z_safe.unsqueeze(-1)
                y_ok = z_ok & torch.isfinite(y_raw).all(dim=-1)
                y_out_all[:, :, t0:t1, :] = torch.where(y_ok.unsqueeze(-1), y_raw, nan_f)
                y_safe_all[:, :, t0:t1, :] = torch.where(y_ok.unsqueeze(-1), y_raw, zero_f)
                m_safe_all[:, :, t0:t1] = m_safe
                z_safe_all[:, :, t0:t1] = z_safe
                shift_ok_all[:, :, t0:t1] = y_ok

            # Return non-view contiguous output so downstream in-place residual ops (`y += x`) work cleanly!
            out = y_out_all.to(dtype=orig_dtype).permute(0, 2, 1, 3).contiguous()

        ctx.cfg = cfg
        ctx.layout = layout
        ctx.orig_dtype = orig_dtype
        ctx.work_dt = work_dt
        ctx.use_beam = use_beam
        ctx.seqlen = seqlen
        # Strictly O(T) saved state (18 tensors; detached O(1) calibration snapshots so offline refits
        # never bump saved version counters and break pending backward, R3-B3!)
        ctx.save_for_backward(
            q, k, v, dyadic_beta.detach().clone(), dyadic_bias.detach().clone(), seg_start, seg_end,
            node_k, node_v, node_valid, node_start, node_left_child, node_right_child,
            node_chosen_loc, y_safe_all, m_safe_all, z_safe_all, shift_ok_all,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        dq, dk, dv, db, do = _subquadratic_dyadic_backward_impl(ctx, grad_output)
        return dq, dk, dv, db, do, None, None, None, None


def _subquadratic_dyadic_backward_impl(
    ctx: Any,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Shared `O(T)`-memory, `O(T log T)`-compute recomputing first-order backward engine used by BOTH
    `_SubquadraticDyadicFastFn` (`need_cert=False`) and `_SubquadraticDyadicCertifiedAttachGradFn`
    (`need_cert=True`, `R2-B6`)."""
    (
        q, k, v, dyadic_beta, dyadic_bias, seg_start, seg_end,
        node_k, node_v, node_valid, node_start, node_left_child, node_right_child,
        node_chosen_loc, y_safe_all, m_safe_all, z_safe_all, shift_ok_all,
    ) = ctx.saved_tensors
    cfg: SubquadraticDyadicConfig = ctx.cfg
    layout: DyadicTreeLayout = ctx.layout
    work_dt: torch.dtype = ctx.work_dt
    use_beam: bool = ctx.use_beam
    seqlen: int = ctx.seqlen
    need_q, need_k, need_v, need_beta, need_bias = ctx.needs_input_grad[:5]

    if seqlen == 0:
        return (
            torch.zeros_like(q) if need_q else None,
            torch.zeros_like(k) if need_k else None,
            torch.zeros_like(v) if need_v else None,
            torch.zeros_like(dyadic_beta) if need_beta else None,
            torch.zeros_like(dyadic_bias) if need_bias else None,
        )

    dev = q.device
    bsz, _t, h_q, d_k = q.shape
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    h_eff = math.lcm(h_k, h_v)
    n_levels = layout.n_levels
    k_tot = cfg.k_total
    g_node = cfg.groups_per_node
    scale = 1.0 / math.sqrt(float(d_k))
    rep_qk = h_q // h_k
    rep_qv = h_q // h_v
    rep_qeff = h_q // h_eff

    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            zero_f = torch.zeros((), device=dev, dtype=work_dt)
            one_f = torch.ones((), device=dev, dtype=work_dt)

            qf = q.permute(0, 2, 1, 3).to(dtype=work_dt)
            kf = k.permute(0, 2, 1, 3).to(dtype=work_dt)
            vf = v.permute(0, 2, 1, 3).to(dtype=work_dt)
            beta_f = dyadic_beta.to(device=dev, dtype=work_dt)
            bias_f = dyadic_bias.to(device=dev, dtype=work_dt)

            q_fin_el = torch.isfinite(qf)
            k_fin_el = torch.isfinite(kf)
            v_fin_el = torch.isfinite(vf)
            qf_clean = torch.where(q_fin_el, qf, zero_f) * scale
            kf_clean = torch.where(k_fin_el, kf, zero_f)
            vf_clean = torch.where(v_fin_el, vf, zero_f)

            beta_fin = torch.isfinite(beta_f)
            bias_fin = torch.isfinite(bias_f)
            beta_clean = torch.where(beta_fin, beta_f, one_f)
            bias_clean = torch.where(bias_fin, bias_f, zero_f)

            dy_all = grad_output.permute(0, 2, 1, 3).to(dtype=work_dt)
            dy_eff_all = torch.where(shift_ok_all.unsqueeze(-1), dy_all, zero_f)
            d_row_all = (dy_eff_all * y_safe_all).sum(dim=-1)  # [B, H_q, T]

            # SINGLE shared gradient accumulation buffers (0 per-chunk-level full-tree new_zeros!)
            dq_sc = torch.zeros((bsz, h_q, seqlen, d_k), device=dev, dtype=work_dt) if need_q else None
            dk_tok = torch.zeros((bsz, h_k, seqlen, d_k), device=dev, dtype=work_dt) if need_k else None
            dv_tok = torch.zeros((bsz, h_v, seqlen, d_v), device=dev, dtype=work_dt) if need_v else None
            d_node_k = torch.zeros_like(node_k) if (need_k and n_levels > 0) else None
            d_node_v = torch.zeros_like(node_v) if (need_v and n_levels > 0) else None
            d_beta = torch.zeros_like(beta_f) if need_beta else None
            d_bias = torch.zeros_like(bias_f) if need_bias else None

            pos_all = torch.arange(seqlen, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
            doc_len_all = pos_all - seg_start + 1
            n_sinks_all = (doc_len_all - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
            n_pages_all = (doc_len_all - (cfg.window_size + cfg.sink_tokens)).clamp(min=0) // cfg.page_size
            rem_end_all = seg_start + n_sinks_all + cfg.page_size * n_pages_all
            sink_offs = torch.arange(cfg.sink_tokens, device=dev, dtype=torch.long).view(1, 1, cfg.sink_tokens)

            q_blk = min(seqlen, cfg.query_chunk_size)
            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                q_len = t1 - t0
                k0 = max(0, t0 - (cfg.window_size + cfg.page_size - 2))
                k_len = t1 - k0

                q_sub = qf_clean[:, :, t0:t1, :]
                dy_sub = dy_eff_all[:, :, t0:t1, :]
                d_sub = d_row_all[:, :, t0:t1]
                m_safe = m_safe_all[:, :, t0:t1]
                z_safe = z_safe_all[:, :, t0:t1]
                shift_ok = shift_ok_all[:, :, t0:t1]
                inv_z = torch.where(shift_ok, one_f / z_safe, zero_f)
                s_ok_e = shift_ok.unsqueeze(-1)
                ms_e = m_safe.unsqueeze(-1)
                iz_e = inv_z.unsqueeze(-1)

                s_sub = seg_start[:, t0:t1]
                n_sk_sub = n_sinks_all[:, t0:t1]
                n_pg_sub = n_pages_all[:, t0:t1]
                rem_end_sub = rem_end_all[:, t0:t1]

                dq_sub = torch.zeros((bsz, h_q, q_len, d_k), device=dev, dtype=work_dt) if need_q else None

                # 1. Local window `[k0:t1]` backward
                j_loc = torch.arange(k0, t1, device=dev, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=dev, dtype=torch.long)
                vis_loc = (
                    (j_loc.view(1, 1, k_len) >= rem_end_sub.unsqueeze(-1))
                    & (j_loc.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)
                k_loc = kf_clean[:, :, k0:t1, :]
                v_loc = vf_clean[:, :, k0:t1, :]
                s_loc = _gqa_qk_matmul(q_sub, k_loc)
                loc_eval = vis_loc & s_ok_e
                p_loc = torch.where(loc_eval, torch.exp(torch.where(loc_eval, s_loc - ms_e, zero_f)) * iz_e, zero_f)
                dp_loc = _gqa_qk_matmul(dy_sub, v_loc)
                ds_loc = torch.where(loc_eval, p_loc * (dp_loc - d_sub.unsqueeze(-1)), zero_f)

                if dq_sub is not None:
                    dq_sub = dq_sub + _gqa_wv_matmul(ds_loc, k_loc)
                if dk_tok is not None:
                    dk_loc = torch.matmul(
                        ds_loc.reshape(bsz, h_k, rep_qk * q_len, k_len).transpose(-1, -2),
                        q_sub.reshape(bsz, h_k, rep_qk * q_len, d_k),
                    )
                    dk_tok[:, :, k0:t1, :].add_(dk_loc)
                if dv_tok is not None:
                    dv_loc = torch.matmul(
                        p_loc.reshape(bsz, h_v, rep_qv * q_len, k_len).transpose(-1, -2),
                        dy_sub.reshape(bsz, h_v, rep_qv * q_len, d_v),
                    )
                    dv_tok[:, :, k0:t1, :].add_(dv_loc)

                # 2. Direct O(S) sinks backward
                if cfg.sink_tokens > 0:
                    vis_sink_bq = sink_offs < n_sk_sub.unsqueeze(-1)
                    j_sink = torch.where(vis_sink_bq, s_sub.unsqueeze(-1) + sink_offs, torch.zeros_like(sink_offs)).clamp(
                        min=0, max=seqlen - 1
                    )
                    flat_js = j_sink.reshape(bsz, 1, q_len * cfg.sink_tokens, 1)
                    k_sk = kf_clean.gather(2, flat_js.expand(bsz, h_k, q_len * cfg.sink_tokens, d_k)).reshape(
                        bsz, h_k, q_len, cfg.sink_tokens, d_k
                    )
                    v_sk = vf_clean.gather(2, flat_js.expand(bsz, h_v, q_len * cfg.sink_tokens, d_v)).reshape(
                        bsz, h_v, q_len, cfg.sink_tokens, d_v
                    )
                    q_rk = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, d_k)
                    dy_rv = dy_sub.reshape(bsz, h_v, rep_qv, q_len, 1, d_v)
                    s_sk = (q_rk * k_sk.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    sk_eval = vis_sink_bq.unsqueeze(1) & s_ok_e
                    p_sk = torch.where(sk_eval, torch.exp(torch.where(sk_eval, s_sk - ms_e, zero_f)) * iz_e, zero_f)
                    dp_sk = (dy_rv * v_sk.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    ds_sk = torch.where(sk_eval, p_sk * (dp_sk - d_sub.unsqueeze(-1)), zero_f)

                    if dq_sub is not None:
                        ds_sk_rk = ds_sk.reshape(bsz, h_k, rep_qk, q_len, cfg.sink_tokens, 1)
                        dq_sub = dq_sub + (ds_sk_rk * k_sk.unsqueeze(2)).sum(dim=-2).reshape(bsz, h_q, q_len, d_k)
                    if dk_tok is not None:
                        dk_sk = (ds_sk.reshape(bsz, h_k, rep_qk, q_len, cfg.sink_tokens, 1) * q_rk).sum(dim=2).reshape(
                            bsz, h_k, q_len * cfg.sink_tokens, d_k
                        )
                        dk_tok.scatter_add_(2, flat_js.expand(bsz, h_k, q_len * cfg.sink_tokens, d_k), dk_sk)
                    if dv_tok is not None:
                        dv_sk = (p_sk.reshape(bsz, h_v, rep_qv, q_len, cfg.sink_tokens, 1) * dy_rv).sum(dim=2).reshape(
                            bsz, h_v, q_len * cfg.sink_tokens, d_v
                        )
                        dv_tok.scatter_add_(2, flat_js.expand(bsz, h_v, q_len * cfg.sink_tokens, d_v), dv_sk)

                # 3. Recomputed dyadic remote levels backward -> in-place scatter_add_ into shared d_node_k / d_node_v!
                if n_levels > 0:
                    st_idx_list, st_vis_list = _compute_query_dyadic_nodes_for_chunk(s_sub, n_pg_sub, layout, cfg)
                    if use_beam:
                        lvl_idx_list, lvl_vis_list = _compute_beam_dyadic_nodes_for_chunk(
                            q_sub, node_k, node_left_child, node_right_child, st_idx_list, st_vis_list, layout, cfg
                        )
                    else:
                        lvl_idx_list, lvl_vis_list = st_idx_list, st_vis_list

                    q_rk_n = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, 1, d_k)
                    q_hq_n = q_sub.view(bsz, h_q, q_len, 1, 1, d_k)
                    dy_reff_n = dy_sub.reshape(bsz, h_eff, rep_qeff, q_len, 1, 1, d_v)
                    dy_hq_n = dy_sub.view(bsz, h_q, q_len, 1, 1, d_v)

                    for lvl in range(n_levels):
                        n_idx = lvl_idx_list[lvl]
                        n_vis = lvl_vis_list[lvl]
                        n_res_int = layout.level_widths[lvl] - k_tot
                        n_res_f = float(n_res_int)
                        is_comp_lvl = n_res_int > 1

                        if use_beam:
                            nk_l = _gather_node_kv_hq(node_k, n_idx)  # [B, H_q, Q, C, K+1, d_k]
                            nv_l = _gather_node_kv_hq(node_v, n_idx)  # [B, H_q, Q, C, K+1, d_v]
                            raw_sc = (q_hq_n * nk_l).sum(dim=-1)
                            dp_l = (dy_hq_n * nv_l).sum(dim=-1)
                            n_vis_hq4 = n_vis
                        else:
                            nk_l = _gather_node_kv_for_level(node_k, n_idx)  # [B, H_k, Q, 3, K+1, d_k]
                            nv_l = _gather_node_kv_for_level(node_v, n_idx)  # [B, H_eff, Q, 3, K+1, d_v]
                            raw_sc = (q_rk_n * nk_l.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, 3, g_node)
                            dp_l = (dy_reff_n * nv_l.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, 3, g_node)
                            n_vis_hq4 = n_vis.unsqueeze(1)
                        raw_fin = torch.isfinite(raw_sc)
                        n_vis_hq5 = n_vis_hq4.unsqueeze(-1)
                        n_eval = n_vis_hq5 & shift_ok.view(bsz, h_q, q_len, 1, 1)

                        m_res_safe = torch.where(n_vis_hq4 & raw_fin[..., k_tot], raw_sc[..., k_tot], zero_f)
                        if is_comp_lvl:
                            b_l = beta_clean[:, lvl].view(1, h_q, 1, 1)
                            o_l = bias_clean[:, lvl].view(1, h_q, 1, 1)
                            a_res = b_l * m_res_safe + o_l
                            if k_tot > 0:
                                s_prom = torch.where(n_vis_hq5 & raw_fin[..., :k_tot], raw_sc[..., :k_tot], zero_f)
                                sc_l = torch.cat((s_prom, a_res.unsqueeze(-1)), dim=-1)
                            else:
                                sc_l = a_res.unsqueeze(-1)
                        else:
                            sc_l = torch.where(n_vis_hq5 & raw_fin, raw_sc, zero_f)

                        w_base = torch.where(
                            n_eval,
                            torch.exp(torch.where(n_eval, sc_l - m_safe.view(bsz, h_q, q_len, 1, 1), zero_f)),
                            zero_f,
                        )
                        if k_tot > 0:
                            mult_vec = torch.ones((1, 1, 1, 1, g_node), device=dev, dtype=work_dt)
                            mult_vec[..., k_tot] = n_res_f
                            p_l = w_base * mult_vec * inv_z.view(bsz, h_q, q_len, 1, 1)
                        else:
                            p_l = w_base * (n_res_f * inv_z.view(bsz, h_q, q_len, 1, 1))
                        ds_l = torch.where(n_eval, p_l * (dp_l - d_sub.view(bsz, h_q, q_len, 1, 1)), zero_f)

                        if is_comp_lvl:
                            ds_res = ds_l[..., k_tot]  # [B, H_q, Q, C]
                            if d_beta is not None:
                                d_beta[:, lvl].add_((ds_res * m_res_safe).sum(dim=(0, 2, 3)))
                            if d_bias is not None:
                                d_bias[:, lvl].add_(ds_res.sum(dim=(0, 2, 3)))
                            dm_res = ds_res * beta_clean[:, lvl].view(1, h_q, 1, 1)
                            if k_tot > 0:
                                dm_l = torch.cat((ds_l[..., :k_tot], dm_res.unsqueeze(-1)), dim=-1)
                            else:
                                dm_l = dm_res.unsqueeze(-1)
                        else:
                            dm_l = ds_l

                        if use_beam:
                            c_cnt = int(n_idx.size(-1))
                            if dq_sub is not None:
                                dq_sub = dq_sub + (dm_l.unsqueeze(-1) * nk_l).sum(dim=(-3, -2))
                            if d_node_k is not None:
                                dk_l = (dm_l.unsqueeze(-1) * q_hq_n).reshape(bsz, h_k, rep_qk * q_len * c_cnt, g_node, d_k)
                                idx_k = n_idx.reshape(bsz, h_k, rep_qk * q_len * c_cnt, 1, 1).expand(
                                    bsz, h_k, rep_qk * q_len * c_cnt, g_node, d_k
                                )
                                d_node_k.scatter_add_(2, idx_k, dk_l)
                            if d_node_v is not None:
                                dv_l = (p_l.unsqueeze(-1) * dy_hq_n).reshape(
                                    bsz, h_eff, rep_qeff * q_len * c_cnt, g_node, d_v
                                )
                                idx_v = n_idx.reshape(bsz, h_eff, rep_qeff * q_len * c_cnt, 1, 1).expand(
                                    bsz, h_eff, rep_qeff * q_len * c_cnt, g_node, d_v
                                )
                                d_node_v.scatter_add_(2, idx_v, dv_l)
                        else:
                            if dq_sub is not None:
                                dm_rk = dm_l.reshape(bsz, h_k, rep_qk, q_len, 3, g_node, 1)
                                dq_sub = dq_sub + (dm_rk * nk_l.unsqueeze(2)).sum(dim=(-3, -2)).reshape(bsz, h_q, q_len, d_k)
                            if d_node_k is not None:
                                dk_l = (dm_l.reshape(bsz, h_k, rep_qk, q_len, 3, g_node, 1) * q_rk_n).sum(dim=2).reshape(
                                    bsz, h_k, q_len * 3, g_node, d_k
                                )
                                idx_k = n_idx.reshape(bsz, 1, q_len * 3, 1, 1).expand(bsz, h_k, q_len * 3, g_node, d_k)
                                d_node_k.scatter_add_(2, idx_k, dk_l)
                            if d_node_v is not None:
                                dv_l = (
                                    p_l.reshape(bsz, h_eff, rep_qeff, q_len, 3, g_node, 1) * dy_reff_n
                                ).sum(dim=2).reshape(bsz, h_eff, q_len * 3, g_node, d_v)
                                idx_v = n_idx.reshape(bsz, 1, q_len * 3, 1, 1).expand(bsz, h_eff, q_len * 3, g_node, d_v)
                                d_node_v.scatter_add_(2, idx_v, dv_l)

                if dq_sc is not None and dq_sub is not None:
                    dq_sc[:, :, t0:t1, :] = dq_sub

            # 4. SINGLE O(T) top-down tree adjoint pass from lvl = n_levels - 1 down to 0!
            if n_levels > 0 and (d_node_k is not None or d_node_v is not None):
                carry_g_prom_k: torch.Tensor | None = None
                carry_g_res_k: torch.Tensor | None = None
                carry_g_prom_v: torch.Tensor | None = None
                carry_g_res_v: torch.Tensor | None = None

                for lvl in range(n_levels - 1, -1, -1):
                    w = layout.level_widths[lvl]
                    cap = layout.level_caps[lvl]
                    off = layout.level_offsets[lvl]
                    inv_n_res = 1.0 / float(w - k_tot)
                    nv = node_valid[:, off : off + cap]  # [B, cap]
                    nv5 = nv.view(bsz, 1, cap, 1, 1)
                    nv4 = nv.view(bsz, 1, cap, 1)
                    chosen_loc = node_chosen_loc[:, :, off : off + cap]  # [B, H_k, cap, K]

                    g_prom_k: torch.Tensor | None = None
                    g_res_k: torch.Tensor | None = None
                    if d_node_k is not None:
                        gnk = d_node_k[:, :, off : off + cap]
                        g_prom_k = gnk[..., :k_tot, :] if carry_g_prom_k is None else (gnk[..., :k_tot, :] + carry_g_prom_k)
                        g_res_k = gnk[..., k_tot, :] * inv_n_res
                        if carry_g_res_k is not None:
                            g_res_k = g_res_k + carry_g_res_k
                        g_prom_k = torch.where(nv5, g_prom_k, zero_f)
                        g_res_k = torch.where(nv4, g_res_k, zero_f)

                    g_prom_v: torch.Tensor | None = None
                    g_res_v: torch.Tensor | None = None
                    if d_node_v is not None:
                        gnv = d_node_v[:, :, off : off + cap]
                        g_prom_v = gnv[..., :k_tot, :] if carry_g_prom_v is None else (gnv[..., :k_tot, :] + carry_g_prom_v)
                        g_res_v = gnv[..., k_tot, :] * inv_n_res
                        if carry_g_res_v is not None:
                            g_res_v = g_res_v + carry_g_res_v
                        g_prom_v = torch.where(nv5, g_prom_v, zero_f)
                        g_res_v = torch.where(nv4, g_res_v, zero_f)

                    if lvl >= 1:
                        cap_prev = layout.level_caps[lvl - 1]
                        off_prev = layout.level_offsets[lvl - 1]
                        c_left = (node_left_child[:, off : off + cap] - off_prev).clamp(min=0, max=max(0, cap_prev - 1))
                        c_right = (node_right_child[:, off : off + cap] - off_prev).clamp(min=0, max=max(0, cap_prev - 1))
                        if k_tot > 0:
                            is_prom = torch.zeros((bsz, h_k, cap, 2 * k_tot), device=dev, dtype=torch.bool)
                            is_prom.scatter_(-1, chosen_loc, True)
                            is_dem = ~is_prom
                        else:
                            is_dem = torch.empty((bsz, h_k, cap, 0), device=dev, dtype=torch.bool)

                        if g_prom_k is not None and g_res_k is not None:
                            carry_g_prom_k = torch.zeros((bsz, h_k, cap_prev, k_tot, d_k), device=dev, dtype=work_dt)
                            carry_g_res_k = torch.zeros((bsz, h_k, cap_prev, d_k), device=dev, dtype=work_dt)
                            cl4 = c_left.view(bsz, 1, cap, 1).expand(bsz, h_k, cap, d_k)
                            cr4 = c_right.view(bsz, 1, cap, 1).expand(bsz, h_k, cap, d_k)
                            carry_g_res_k.scatter_add_(2, cl4, g_res_k)
                            carry_g_res_k.scatter_add_(2, cr4, g_res_k)
                            if k_tot > 0:
                                g_cand_k = torch.where(is_dem.unsqueeze(-1), g_res_k.unsqueeze(3), zero_f)
                                g_cand_k.scatter_add_(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, d_k), g_prom_k)
                                cl5 = c_left.view(bsz, 1, cap, 1, 1).expand(bsz, h_k, cap, k_tot, d_k)
                                cr5 = c_right.view(bsz, 1, cap, 1, 1).expand(bsz, h_k, cap, k_tot, d_k)
                                carry_g_prom_k.scatter_add_(2, cl5, g_cand_k[:, :, :, :k_tot, :])
                                carry_g_prom_k.scatter_add_(2, cr5, g_cand_k[:, :, :, k_tot:, :])

                        if g_prom_v is not None and g_res_v is not None:
                            carry_g_prom_v = torch.zeros((bsz, h_eff, cap_prev, k_tot, d_v), device=dev, dtype=work_dt)
                            carry_g_res_v = torch.zeros((bsz, h_eff, cap_prev, d_v), device=dev, dtype=work_dt)
                            cl4v = c_left.view(bsz, 1, cap, 1).expand(bsz, h_eff, cap, d_v)
                            cr4v = c_right.view(bsz, 1, cap, 1).expand(bsz, h_eff, cap, d_v)
                            carry_g_res_v.scatter_add_(2, cl4v, g_res_v)
                            carry_g_res_v.scatter_add_(2, cr4v, g_res_v)
                            if k_tot > 0:
                                is_dem_v = _expand_heads(is_dem, h_eff, dim=1)
                                chosen_loc_v = _expand_heads(chosen_loc, h_eff, dim=1)
                                g_cand_v = torch.where(is_dem_v.unsqueeze(-1), g_res_v.unsqueeze(3), zero_f)
                                g_cand_v.scatter_add_(
                                    3, chosen_loc_v.unsqueeze(-1).expand(bsz, h_eff, cap, k_tot, d_v), g_prom_v
                                )
                                cl5v = c_left.view(bsz, 1, cap, 1, 1).expand(bsz, h_eff, cap, k_tot, d_v)
                                cr5v = c_right.view(bsz, 1, cap, 1, 1).expand(bsz, h_eff, cap, k_tot, d_v)
                                carry_g_prom_v.scatter_add_(2, cl5v, g_cand_v[:, :, :, :k_tot, :])
                                carry_g_prom_v.scatter_add_(2, cr5v, g_cand_v[:, :, :, k_tot:, :])
                    else:
                        # Leaf level `lvl == 0`: scatter directly into `dk_tok` and `dv_tok`!
                        a_safe = node_start[:, off : off + cap]  # [B, cap]
                        offs_p = torch.arange(w, device=dev, dtype=torch.long).view(1, 1, w)
                        tok_flat = (a_safe.unsqueeze(-1) + offs_p).clamp(min=0, max=seqlen - 1).reshape(bsz, cap * w)
                        if k_tot > 0:
                            is_prom_0 = torch.zeros((bsz, h_k, cap, w), device=dev, dtype=torch.bool)
                            is_prom_0.scatter_(-1, chosen_loc, True)
                            is_res_0 = ~is_prom_0
                        else:
                            is_res_0 = torch.ones((bsz, h_k, cap, w), device=dev, dtype=torch.bool)

                        if dk_tok is not None and g_prom_k is not None and g_res_k is not None:
                            g_k_leaf = torch.where(is_res_0.unsqueeze(-1), g_res_k.unsqueeze(3), zero_f)
                            if k_tot > 0:
                                g_k_leaf.scatter_add_(3, chosen_loc.unsqueeze(-1).expand(bsz, h_k, cap, k_tot, d_k), g_prom_k)
                            g_k_leaf = torch.where(nv5, g_k_leaf, zero_f).reshape(bsz, h_k, cap * w, d_k)
                            dk_tok.scatter_add_(2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_k, cap * w, d_k), g_k_leaf)

                        if dv_tok is not None and g_prom_v is not None and g_res_v is not None:
                            is_res_v0 = _expand_heads(is_res_0, h_eff, dim=1)
                            g_v_leaf = torch.where(is_res_v0.unsqueeze(-1), g_res_v.unsqueeze(3), zero_f)
                            if k_tot > 0:
                                chosen_loc_v = _expand_heads(chosen_loc, h_eff, dim=1)
                                g_v_leaf.scatter_add_(
                                    3, chosen_loc_v.unsqueeze(-1).expand(bsz, h_eff, cap, k_tot, d_v), g_prom_v
                                )
                            g_v_leaf = torch.where(nv5, g_v_leaf, zero_f)
                            rep_effv = h_eff // h_v
                            g_v_hv = g_v_leaf.reshape(bsz, h_v, rep_effv, cap * w, d_v).sum(dim=2)
                            dv_tok.scatter_add_(2, tok_flat.view(bsz, 1, cap * w, 1).expand(bsz, h_v, cap * w, d_v), g_v_hv)

            out_dq = (
                torch.where(q_fin_el, dq_sc * scale, zero_f).permute(0, 2, 1, 3).to(dtype=q.dtype)
                if dq_sc is not None
                else None
            )
            out_dk = (
                torch.where(k_fin_el, dk_tok, zero_f).permute(0, 2, 1, 3).to(dtype=k.dtype)
                if dk_tok is not None
                else None
            )
            out_dv = (
                torch.where(v_fin_el, dv_tok, zero_f).permute(0, 2, 1, 3).to(dtype=v.dtype)
                if dv_tok is not None
                else None
            )
            out_dbeta = (
                torch.where(beta_fin, d_beta, zero_f).to(device=dyadic_beta.device, dtype=dyadic_beta.dtype)
                if d_beta is not None
                else None
            )
            out_dbias = (
                torch.where(bias_fin, d_bias, zero_f).to(device=dyadic_bias.device, dtype=dyadic_bias.dtype)
                if d_bias is not None
                else None
            )
            return out_dq, out_dk, out_dv, out_dbeta, out_dbias


class _SubquadraticDyadicCertifiedAttachGradFn(torch.autograd.Function):
    """Zero-recomputation-forward, `O(T)`-saved-state, `O(T log T)`-recomputing-backward autograd wrapper
    for `need_cert=True` (`R2-B6` & short-sequence `N5`). Saves ONLY the 18 `O(T)` FP64 tree/row tensors
    computed under `torch.no_grad()` during certification — eliminating eager chunk/level graph retention
    and sharing the exact 2-buffer top-down adjoint backward with `_SubquadraticDyadicFastFn`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dyadic_beta: torch.Tensor,
        dyadic_bias: torch.Tensor,
        seg_start: torch.Tensor,
        seg_end: torch.Tensor,
        out_cert: torch.Tensor,
        node_k: torch.Tensor,
        node_v: torch.Tensor,
        node_valid: torch.Tensor,
        node_start: torch.Tensor,
        node_left_child: torch.Tensor,
        node_right_child: torch.Tensor,
        node_chosen_loc: torch.Tensor,
        y_safe_all: torch.Tensor,
        m_safe_all: torch.Tensor,
        z_safe_all: torch.Tensor,
        shift_ok_all: torch.Tensor,
        cfg: SubquadraticDyadicConfig,
        layout: DyadicTreeLayout,
    ) -> torch.Tensor:
        ctx.cfg = cfg
        ctx.layout = layout
        ctx.work_dt = torch.float64
        ctx.use_beam = (cfg.routing_mode == "beam_dyadic") and (cfg.beam_width > 0)
        ctx.seqlen = int(q.size(1))
        ctx.save_for_backward(
            q, k, v, dyadic_beta.detach().clone(), dyadic_bias.detach().clone(), seg_start, seg_end,
            node_k, node_v, node_valid, node_start, node_left_child, node_right_child,
            node_chosen_loc, y_safe_all, m_safe_all, z_safe_all, shift_ok_all,
        )
        # Return fresh non-view tensor so downstream in-place residual ops (`y += x`) work cleanly!
        return out_cert.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        dq, dk, dv, db, do = _subquadratic_dyadic_backward_impl(ctx, grad_output)
        return (
            dq, dk, dv, db, do,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def _subquadratic_dyadic_fast_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dyadic_beta: torch.Tensor,
    dyadic_bias: torch.Tensor,
    dir_bank: torch.Tensor,
    seg_start: torch.Tensor,
    seg_end: torch.Tensor,
    cfg: SubquadraticDyadicConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """100% static-shape, `O(T log T)` compute, `O(T)` memory deployed forward & backward path
    (`_SubquadraticDyadicFastFn`), using FP32 accumulation for FP16/BF16/FP32 inputs and FP64
    accumulation for FP64 inputs (`N7`), ZERO `.cpu()` / `.item()` / `nonzero` / bool-mask!"""
    layout = dyadic_tree_layout(int(q.size(1)), cfg)
    out = _SubquadraticDyadicFastFn.apply(
        q, k, v, dyadic_beta, dyadic_bias, dir_bank, seg_start, seg_end, cfg
    )
    assert isinstance(out, torch.Tensor)
    return out, {
        "mode": "subquadratic_dyadic",
        "routing_mode": str(cfg.routing_mode),
        "beam_width": int(cfg.beam_width),
        "n_levels": int(layout.n_levels),
        "total_slots": int(layout.total_slots),
        "opened_pages": 0,
    }


def _subquadratic_dyadic_certified_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dyadic_beta: torch.Tensor,
    dyadic_bias: torch.Tensor,
    dir_bank: torch.Tensor,
    seg_start: torch.Tensor,
    seg_end: torch.Tensor,
    cfg: SubquadraticDyadicConfig,
    *,
    page_open_tol: float | None = None,
    sync_diagnostics: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Certified FP64 execution in `O(T log T)` time and `O(T)` memory computing BOTH Lean 4
    sound bounds from `Chord/SubquadraticGroupedPagedV73.lean`:
      - `eps_r_closed_pages` (`closed_bridge` -> `closedPages`),
      - `eps_r_ratio_cert` (`ratio_bridge` -> `ratioCert_grouped_page` with `cancel_grouped` +
        exact `eps_y_ideal_safe` ideal-output displacement, `B6`),
    plus Higham FP64 & output-cast rounding enclosures (`eps_fp`), with ZERO `[B, T, N_p]` /
    `[B, T, N_s]` / `[B, H, T, T]` allocations and ZERO host syncs by default (`sync_diagnostics=False`,
    returning device-native 0D tensors convertible via `diagnostics_to_python`, `B9`).

    Note: Certified mode fails closed (`NaN` output row, `eps_r = +inf`) on any active IEEE subnormal
    input or output coordinate (including small-magnitude FP16 values) so flush-to-zero hardware cannot
    produce false finite certificates."""
    orig_dtype = q.dtype
    dev = q.device
    bsz, seqlen, h_q, d_k = q.shape
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    h_eff = math.lcm(h_k, h_v)
    k_tot = cfg.k_total
    g_node = cfg.groups_per_node
    scale = 1.0 / math.sqrt(float(d_k))

    if seqlen == 0 or bsz == 0:
        empty_eps = torch.empty((bsz, seqlen, h_q), device=dev, dtype=torch.float64)
        # Preserve autograd connection cleanly on empty sequence or empty batch (`N5`)
        out_empty = _SubquadraticDyadicFastFn.apply(
            q, k, v, dyadic_beta, dyadic_bias, dir_bank, seg_start, seg_end, cfg
        )
        assert isinstance(out_empty, torch.Tensor)
        info_empty: dict[str, Any] = {
            "mode": "subquadratic_dyadic",
            "routing_mode": str(cfg.routing_mode),
            "beam_width": int(cfg.beam_width),
            "eps_r": empty_eps,
            "eps_r_closed_pages": empty_eps,
            "eps_r_ratio_cert": empty_eps,
            "eps_r_max": 0.0 if sync_diagnostics else torch.zeros((), device=dev, dtype=torch.float64),
            "eps_r_analytical_max": 0.0 if sync_diagnostics else torch.zeros((), device=dev, dtype=torch.float64),
            "eps_r_fp_max": 0.0 if sync_diagnostics else torch.zeros((), device=dev, dtype=torch.float64),
            "all_certified": True if sync_diagnostics else torch.ones((), device=dev, dtype=torch.bool),
            "tol_satisfied": True if sync_diagnostics else torch.ones((), device=dev, dtype=torch.bool),
            "opened_pages": 0,
            "total_remote_pages": 0 if sync_diagnostics else torch.zeros((), device=dev, dtype=torch.int64),
            "n_levels": 0,
            "total_slots": 0,
        }
        return out_empty, info_empty

    sqrt_dv = math.sqrt(float(d_v))
    g_dk6 = _gamma_f64(d_k + 6)
    g_dv6 = _gamma_f64(d_v + 6)
    rep_qk = h_q // h_k
    rep_qv = h_q // h_v
    rep_qeff = h_q // h_eff

    need_autograd = bool(
        torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, dyadic_beta, dyadic_bias))
    )
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
        q_raw_bh = q.permute(0, 2, 1, 3)
        k_raw_bh = k.permute(0, 2, 1, 3)
        v_raw_bh = v.permute(0, 2, 1, 3)

        qd = q_raw_bh.to(dtype=torch.float64)
        kd = k_raw_bh.to(dtype=torch.float64)
        vd = v_raw_bh.to(dtype=torch.float64)
        beta_src = dyadic_beta.to(device=dev)
        bias_src = dyadic_bias.to(device=dev)
        beta_d = beta_src.to(dtype=torch.float64)
        bias_d = bias_src.to(dtype=torch.float64)

        qd_fin_el = torch.isfinite(qd.detach())
        kd_fin_el = torch.isfinite(kd.detach())
        vd_fin_el = torch.isfinite(vd.detach())
        qd_raw_sc_det = qd.detach() * scale
        qt_sc_fin_el = qd_fin_el & torch.isfinite(qd_raw_sc_det)

        qd_clean = torch.where(qt_sc_fin_el, qd, torch.zeros_like(qd))
        kd_clean = torch.where(kd_fin_el, kd, torch.zeros_like(kd))
        vd_clean = torch.where(vd_fin_el, vd, torch.zeros_like(vd))
        beta_clean = torch.where(torch.isfinite(beta_d.detach()), beta_d, torch.ones_like(beta_d))
        bias_clean = torch.where(torch.isfinite(bias_d.detach()), bias_d, torch.zeros_like(bias_d))

        qt_sc = qd_clean * scale
        q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H_q, T]

        inf_0 = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        neg_inf_0 = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
        zero_0 = torch.zeros((), device=dev, dtype=torch.float64)
        one_0 = torch.ones((), device=dev, dtype=torch.float64)
        nan_0 = torch.full((), float("nan"), device=dev, dtype=torch.float64)

        with torch.no_grad():
            q_raw_bad = _ieee_subnormal_or_nonfinite_mask(q_raw_bh).any(dim=-1)
            k_raw_bad = _ieee_subnormal_or_nonfinite_mask(k_raw_bh).any(dim=-1)
            v_raw_bad = _ieee_subnormal_or_nonfinite_mask(v_raw_bh).any(dim=-1)
            beta_raw_bad = _ieee_subnormal_or_nonfinite_mask(beta_src)
            bias_raw_bad = _ieee_subnormal_or_nonfinite_mask(bias_src)
            cal_dt_ok = bool(
                beta_src.is_floating_point()
                and beta_src.element_size() >= 4
                and bias_src.is_floating_point()
                and bias_src.element_size() >= 4
            )

            qd_det = qd.detach()
            kd_det = kd.detach()
            vd_det = vd.detach()
            kd_det_clean = kd_clean.detach()
            vd_det_clean = vd_clean.detach()
            qt_sc_det = qt_sc.detach()

            k_tok_safe = (~k_raw_bad) & _safe_normal_mask_f64(kd_det).all(dim=-1)  # [B, H_k, T]
            v_tok_safe = (~v_raw_bad) & _safe_normal_mask_f64(vd_det).all(dim=-1)  # [B, H_v, T]
            kv_tok_safe_q = _expand_heads(k_tok_safe, h_q) & _expand_heads(v_tok_safe, h_q)  # [B, H_q, T]
            v_tok_norms = _scaled_l2_norm(vd_det_clean, dim=-1)  # [B, H_v, T]
            v_tok_norms_q = _expand_heads(v_tok_norms, h_q)

            q_raw_safe = (~q_raw_bad) & _safe_normal_mask_f64(qd_det).all(dim=-1)
            q_sc_safe = _safe_normal_mask_f64(qd_raw_sc_det).all(dim=-1) & (
                (qd_det == 0.0) == (qd_raw_sc_det == 0.0)
            ).all(dim=-1)
            q_norm_det = q_norm_t.detach()
            q_norm_safe = q_raw_safe & q_sc_safe & _safe_normal_mask_f64(q_norm_det)
            q_norm_ub = torch.where(q_norm_safe, q_norm_det * (1.0 + 2.0 * g_dk6), inf_0)  # [B, H_q, T]

            beta_det = beta_d.detach()
            bias_det = bias_d.detach()
            cal_safe = (
                (~beta_raw_bad)
                & (~bias_raw_bad)
                & _safe_normal_mask_f64(beta_det)
                & _safe_normal_mask_f64(bias_det)
            )
            if not cal_dt_ok:
                cal_safe = torch.zeros_like(cal_safe)

        tree = build_dyadic_tree(
            kd_clean,
            vd_clean,
            seg_start,
            seg_end,
            dir_bank,
            cfg,
            k_tok_safe=k_tok_safe,
            v_tok_safe=v_tok_safe,
            compute_cert_radii=True,
            require_bank_normal_f64=True,
        )
        layout: DyadicTreeLayout = tree["layout"]
        n_levels = layout.n_levels
        node_k: torch.Tensor = tree["node_k"]
        node_v: torch.Tensor = tree["node_v"]
        node_valid: torch.Tensor = tree["node_valid"]
        node_start: torch.Tensor = tree["node_start"]
        node_left_child: torch.Tensor = tree["node_left_child"]
        node_right_child: torch.Tensor = tree["node_right_child"]
        node_chosen_loc: torch.Tensor = tree["node_chosen_loc"]
        node_kv_safe_q = _expand_heads(tree["node_kv_safe"], h_q) if n_levels > 0 else None
        cr: dict[str, torch.Tensor] | None = tree["cert_radii"]
        # N2: Dispatch beam_width == 0 directly through the static implementation!
        is_beam = (cfg.routing_mode == "beam_dyadic") and (cfg.beam_width > 0)
        c_slots = (2 * cfg.beam_width + 3) if is_beam else 3

        rk_ub_q: torch.Tensor | None = None
        kcent_ub_q: torch.Tensor | None = None
        rv_ub_q: torch.Tensor | None = None
        vcent_ub_q: torch.Tensor | None = None
        k_abs_max_n: torch.Tensor | None = None
        node_v_max_q: torch.Tensor | None = None
        node_v_norms_q: torch.Tensor | None = None
        if n_levels > 0:
            assert cr is not None
            rk_ub_q = _expand_heads(cr["r_k_ub"], h_q)
            kcent_ub_q = _expand_heads(cr["k_cent_res_ub"], h_q)
            rv_ub_q = _expand_heads(cr["r_v_ub"], h_q)
            vcent_ub_q = _expand_heads(cr["v_cent_res_ub"], h_q)
            k_abs_max_n = cr["k_abs_max"]  # [B, H_k, N_nodes, d_k]
            node_v_max_q = _expand_heads(cr["node_v_max_norm"], h_q)  # [B, H_q, N_nodes]
            node_v_norms_q = _expand_heads(_scaled_l2_norm(node_v.detach(), dim=-1), h_q)  # [B, H_q, N_nodes, K+1]

        pos_all = torch.arange(seqlen, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        doc_len_all = pos_all - seg_start + 1
        n_sinks_all = (doc_len_all - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
        n_pages_all = (doc_len_all - (cfg.window_size + cfg.sink_tokens)).clamp(min=0) // cfg.page_size
        rem_end_all = seg_start + n_sinks_all + cfg.page_size * n_pages_all

        n_ops_all = (doc_len_all + d_v + 24).unsqueeze(1).expand(bsz, h_q, seqlen)
        g_den_all = 2.0 * _gamma_f64_tensor(n_ops_all + 8)
        g_num_all = 2.0 * _gamma_f64_tensor(n_ops_all + d_v + 12)
        n_ops_tiny_all = n_ops_all.to(dtype=torch.float64) * _TINY64 * sqrt_dv

        sink_offs = torch.arange(cfg.sink_tokens, device=dev, dtype=torch.long).view(1, 1, cfg.sink_tokens)
        q_blk = min(seqlen, cfg.query_chunk_size)

        y_chunks: list[torch.Tensor] = []
        eps_r_chunks: list[torch.Tensor] = []
        eps_alg_chunks: list[torch.Tensor] = []
        eps_fp_chunks: list[torch.Tensor] = []
        eps_closed_chunks: list[torch.Tensor] = []
        eps_ratio_chunks: list[torch.Tensor] = []
        total_remote_nodes_t = torch.zeros((), device=dev, dtype=torch.int64)
        y_safe_all = torch.empty((bsz, h_q, seqlen, d_v), device=dev, dtype=torch.float64) if need_autograd else None
        m_safe_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=torch.float64) if need_autograd else None
        z_safe_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=torch.float64) if need_autograd else None
        shift_ok_all = torch.empty((bsz, h_q, seqlen), device=dev, dtype=torch.bool) if need_autograd else None

        for t0 in range(0, seqlen, q_blk):
            t1 = min(seqlen, t0 + q_blk)
            q_len = t1 - t0
            k0 = max(0, t0 - (cfg.window_size + cfg.page_size - 2))
            k_len = t1 - k0

            q_sub = qt_sc[:, :, t0:t1, :]  # [B, H_q, Q, d_k]
            q_sub_abs = qt_sc_det[:, :, t0:t1, :].abs()
            qn_ub_sub = q_norm_ub[:, :, t0:t1]
            s_sub = seg_start[:, t0:t1]
            n_sk_sub = n_sinks_all[:, t0:t1]
            n_pg_sub = n_pages_all[:, t0:t1]
            rem_end_sub = rem_end_all[:, t0:t1]

            # 1. Exact local window `[rem_end[b, t], t]`
            j_loc = torch.arange(k0, t1, device=dev, dtype=torch.long)
            t_sub = torch.arange(t0, t1, device=dev, dtype=torch.long)
            vis_loc = (
                (j_loc.view(1, 1, k_len) >= rem_end_sub.unsqueeze(-1))
                & (j_loc.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
            ).unsqueeze(1)  # [B, 1, Q, k_len]
            s_loc = _gqa_qk_matmul(q_sub, kd_clean[:, :, k0:t1, :])
            with torch.no_grad():
                s_loc_det = s_loc.detach()
                loc_ok = ((~vis_loc) | (kv_tok_safe_q[:, :, k0:t1].unsqueeze(-2) & torch.isfinite(s_loc_det))).all(dim=-1)
                m_shift = torch.where(vis_loc, s_loc_det, neg_inf_0).amax(dim=-1)
                adot_loc = _gqa_qk_matmul(q_sub_abs, kd_det_clean[:, :, k0:t1, :].abs())
                max_abs_dot = torch.where(vis_loc, adot_loc, zero_0).amax(dim=-1)
                max_v_norm = torch.where(vis_loc, v_tok_norms_q[:, :, k0:t1].unsqueeze(-2), zero_0).amax(dim=-1)
                # Shift-invariant ||v_j - v_t||_2 over local window (bounded Q_blk x k_len!)
                v_loc_diff = _scaled_l2_norm(
                    vd_det_clean[:, :, k0:t1, :].unsqueeze(2) - vd_det_clean[:, :, t0:t1, :].unsqueeze(3), dim=-1
                )  # [B, H_v, Q, k_len]
                max_v_diff = _expand_heads(torch.where(vis_loc, v_loc_diff, zero_0).amax(dim=-1), h_q)
                step_ok = q_norm_safe[:, :, t0:t1] & loc_ok

            # 2. Direct O(S) sinks
            vis_sink: torch.Tensor | None = None
            s_sink: torch.Tensor | None = None
            v_sink_g: torch.Tensor | None = None
            sink_v_norms_sub: torch.Tensor | None = None
            if cfg.sink_tokens > 0:
                vis_sink_bq = sink_offs < n_sk_sub.unsqueeze(-1)  # [B, Q, S]
                j_sink = torch.where(vis_sink_bq, s_sub.unsqueeze(-1) + sink_offs, torch.zeros_like(sink_offs)).clamp(
                    min=0, max=seqlen - 1
                )
                flat_js = j_sink.reshape(bsz, 1, q_len * cfg.sink_tokens, 1)
                k_sink_g = kd_clean.gather(2, flat_js.expand(bsz, h_k, q_len * cfg.sink_tokens, d_k)).reshape(
                    bsz, h_k, q_len, cfg.sink_tokens, d_k
                )
                v_sink_g = vd_clean.gather(2, flat_js.expand(bsz, h_v, q_len * cfg.sink_tokens, d_v)).reshape(
                    bsz, h_v, q_len, cfg.sink_tokens, d_v
                )
                q_rk = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, d_k)
                s_sink = (q_rk * k_sink_g.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                vis_sink = vis_sink_bq.unsqueeze(1)
                with torch.no_grad():
                    s_sink_det = s_sink.detach()
                    sink_safe = kv_tok_safe_q.gather(
                        2, j_sink.reshape(bsz, 1, q_len * cfg.sink_tokens).expand(bsz, h_q, q_len * cfg.sink_tokens)
                    ).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    sink_ok = ((~vis_sink) | (sink_safe & torch.isfinite(s_sink_det))).all(dim=-1)
                    step_ok = step_ok & sink_ok
                    m_shift = torch.maximum(m_shift, torch.where(vis_sink, s_sink_det, neg_inf_0).amax(dim=-1))
                    adot_sk = (q_sub_abs.reshape(bsz, h_k, rep_qk, q_len, 1, d_k) * k_sink_g.detach().abs().unsqueeze(2)).sum(
                        dim=-1
                    ).reshape(bsz, h_q, q_len, cfg.sink_tokens)
                    max_abs_dot = torch.maximum(max_abs_dot, torch.where(vis_sink, adot_sk, zero_0).amax(dim=-1))
                    sink_v_norms_sub = _expand_heads(_scaled_l2_norm(v_sink_g.detach(), dim=-1), h_q)
                    max_v_norm = torch.maximum(max_v_norm, torch.where(vis_sink, sink_v_norms_sub, zero_0).amax(dim=-1))
                    vd_sk = _scaled_l2_norm(v_sink_g.detach() - vd_det_clean[:, :, t0:t1, :].unsqueeze(3), dim=-1)
                    max_v_diff = torch.maximum(max_v_diff, _expand_heads(torch.where(vis_sink, vd_sk, zero_0).amax(dim=-1), h_q))

            # 3. On-the-fly dyadic remote nodes (per level, bounded O(Q_blk * 3 * (K+1)))
            lvl_idx_list: list[torch.Tensor] = []
            lvl_vis_list: list[torch.Tensor] = []
            lvl_sc_list: list[torch.Tensor] = []
            lvl_mres_safe_list: list[torch.Tensor] = []
            lvl_adot_res_list: list[torch.Tensor] = []
            lvl_nv_list: list[torch.Tensor] = []
            lvl_nv_norms_list: list[torch.Tensor] = []
            lvl_rk_list: list[torch.Tensor] = []
            lvl_kcent_list: list[torch.Tensor] = []
            lvl_rv_list: list[torch.Tensor] = []
            lvl_vcent_list: list[torch.Tensor] = []

            if n_levels > 0:
                assert node_kv_safe_q is not None and rk_ub_q is not None and kcent_ub_q is not None
                assert rv_ub_q is not None and vcent_ub_q is not None and k_abs_max_n is not None
                assert node_v_max_q is not None and node_v_norms_q is not None
                st_idx_list, st_vis_list = _compute_query_dyadic_nodes_for_chunk(s_sub, n_pg_sub, layout, cfg)
                if is_beam:
                    lvl_idx_list, lvl_vis_list = _compute_beam_dyadic_nodes_for_chunk(
                        q_sub, node_k, node_left_child, node_right_child, st_idx_list, st_vis_list, layout, cfg
                    )
                else:
                    lvl_idx_list, lvl_vis_list = st_idx_list, st_vis_list
                q_rk_n = q_sub.reshape(bsz, h_k, rep_qk, q_len, 1, 1, d_k)
                q_hq_n = q_sub.view(bsz, h_q, q_len, 1, 1, d_k)
                q_abs_rk_n = q_sub_abs.reshape(bsz, h_k, rep_qk, q_len, 1, 1, d_k)
                vd_q_cur = _expand_heads(vd_det_clean[:, :, t0:t1, :], h_q)  # [B, H_q, Q, d_v]

                for lvl in range(n_levels):
                    n_idx = lvl_idx_list[lvl]
                    n_vis = lvl_vis_list[lvl]
                    total_remote_nodes_t = total_remote_nodes_t + n_vis.to(dtype=torch.int64).sum()
                    n_res_int = layout.level_widths[lvl] - k_tot
                    is_comp_lvl = n_res_int > 1

                    if is_beam:
                        nk_l = _gather_node_kv_hq(node_k, n_idx)  # [B, H_q, Q, C, K+1, d_k]
                        nv_l = _gather_node_kv_hq(node_v, n_idx)  # [B, H_q, Q, C, K+1, d_v]
                        raw_sc = (q_hq_n * nk_l).sum(dim=-1)  # [B, H_q, Q, C, K+1]
                        n_vis_hq4 = n_vis
                    else:
                        nk_l = _gather_node_kv_for_level(node_k, n_idx)  # [B, H_k, Q, 3, K+1, d_k]
                        nv_l = _gather_node_kv_for_level(node_v, n_idx)  # [B, H_eff, Q, 3, K+1, d_v]
                        raw_sc = (q_rk_n * nk_l.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, 3, g_node)
                        n_vis_hq4 = n_vis.unsqueeze(1)
                    raw_fin = torch.isfinite(raw_sc.detach())
                    n_vis_hq5 = n_vis_hq4.unsqueeze(-1)

                    m_res_safe = torch.where(n_vis_hq4 & raw_fin[..., k_tot], raw_sc[..., k_tot], zero_0)
                    if is_comp_lvl:
                        b_l = beta_clean[:, lvl].view(1, h_q, 1, 1)
                        o_l = bias_clean[:, lvl].view(1, h_q, 1, 1)
                        a_res = b_l * m_res_safe + o_l
                        if k_tot > 0:
                            s_prom = torch.where(n_vis_hq5 & raw_fin[..., :k_tot], raw_sc[..., :k_tot], zero_0)
                            sc_l = torch.cat((s_prom, a_res.unsqueeze(-1)), dim=-1)
                        else:
                            sc_l = a_res.unsqueeze(-1)
                        cal_ok_l = (~n_vis_hq4) | cal_safe[:, lvl].view(1, h_q, 1, 1)
                    else:
                        sc_l = torch.where(n_vis_hq5 & raw_fin, raw_sc, zero_0)
                        cal_ok_l = torch.ones((bsz, h_q, q_len, c_slots), device=dev, dtype=torch.bool)

                    with torch.no_grad():
                        sc_l_det = sc_l.detach()
                        if is_beam:
                            n_safe_l = _gather_node_scalar_hq(node_kv_safe_q, n_idx)
                            rk_l = _gather_node_scalar_hq(rk_ub_q, n_idx)
                            kcent_l = _gather_node_scalar_hq(kcent_ub_q, n_idx)
                            rv_l = _gather_node_scalar_hq(rv_ub_q, n_idx)
                            vcent_l = _gather_node_scalar_hq(vcent_ub_q, n_idx)
                            k_abs_l = _gather_node_vec_hq(k_abs_max_n, n_idx)  # [B, H_q, Q, C, d_k]
                            adot_cand_l = (q_sub_abs.unsqueeze(-2) * k_abs_l).sum(dim=-1)
                            adot_res_l = (q_sub_abs.unsqueeze(-2) * nk_l[..., k_tot, :].detach().abs()).sum(dim=-1)
                            nv_max_l = _gather_node_scalar_hq(node_v_max_q, n_idx)
                            nv_q_det = nv_l.detach()
                            nv_norms_l = _gather_node_vec_hq(node_v_norms_q, n_idx)
                        else:
                            n_safe_l = _gather_node_scalar_for_level(node_kv_safe_q, n_idx)
                            rk_l = _gather_node_scalar_for_level(rk_ub_q, n_idx)
                            kcent_l = _gather_node_scalar_for_level(kcent_ub_q, n_idx)
                            rv_l = _gather_node_scalar_for_level(rv_ub_q, n_idx)
                            vcent_l = _gather_node_scalar_for_level(vcent_ub_q, n_idx)
                            k_abs_l = k_abs_max_n.gather(
                                2, n_idx.reshape(bsz, 1, q_len * 3, 1).expand(bsz, h_k, q_len * 3, d_k)
                            ).reshape(bsz, h_k, q_len, 3, d_k)
                            adot_cand_l = (
                                q_sub_abs.reshape(bsz, h_k, rep_qk, q_len, 1, d_k) * k_abs_l.unsqueeze(2)
                            ).sum(dim=-1).reshape(bsz, h_q, q_len, 3)
                            adot_res_l = (
                                q_abs_rk_n.squeeze(-2) * nk_l[..., k_tot, :].detach().abs().unsqueeze(2)
                            ).sum(dim=-1).reshape(bsz, h_q, q_len, 3)
                            nv_max_l = _gather_node_scalar_for_level(node_v_max_q, n_idx)
                            nv_q_det = _expand_heads(nv_l.detach(), h_q)
                            nv_norms_l = node_v_norms_q.gather(
                                2, n_idx.reshape(bsz, 1, q_len * 3, 1).expand(bsz, h_q, q_len * 3, g_node)
                            ).reshape(bsz, h_q, q_len, 3, g_node)

                        radii_fin = (
                            torch.isfinite(rk_l) & torch.isfinite(kcent_l) & torch.isfinite(rv_l) & torch.isfinite(vcent_l)
                        )
                        lvl_ok = (
                            (~n_vis_hq4)
                            | (n_safe_l & cal_ok_l & radii_fin & raw_fin.all(dim=-1) & torch.isfinite(sc_l_det).all(dim=-1))
                        ).all(dim=-1)
                        step_ok = step_ok & lvl_ok
                        m_shift = torch.maximum(
                            m_shift, torch.where(n_vis_hq5, sc_l_det, neg_inf_0).amax(dim=(-2, -1))
                        )
                        max_abs_dot = torch.maximum(
                            max_abs_dot, torch.where(n_vis_hq4, adot_cand_l, zero_0).amax(dim=-1)
                        )
                        max_v_norm = torch.maximum(
                            max_v_norm, torch.where(n_vis_hq4, nv_max_l, zero_0).amax(dim=-1)
                        )
                        # Shift-invariant ||v_j - v_t||_2 bound across promoted singletons & residual balls
                        dv_all = _scaled_l2_norm(nv_q_det - vd_q_cur.view(bsz, h_q, q_len, 1, 1, d_v), dim=-1)
                        if k_tot > 0:
                            dv_prom = dv_all[..., :k_tot].amax(dim=-1)
                            dv_res = dv_all[..., k_tot] + rv_l
                            dv_node = torch.maximum(dv_prom, dv_res)
                        else:
                            dv_node = dv_all[..., 0] + rv_l
                        max_v_diff = torch.maximum(
                            max_v_diff, torch.where(n_vis_hq4, dv_node, zero_0).amax(dim=-1)
                        )

                    lvl_sc_list.append(sc_l)
                    lvl_mres_safe_list.append(m_res_safe)
                    lvl_adot_res_list.append(adot_res_l)
                    lvl_nv_list.append(nv_l)
                    lvl_nv_norms_list.append(nv_norms_l)
                    lvl_rk_list.append(rk_l)
                    lvl_kcent_list.append(kcent_l)
                    lvl_rv_list.append(rv_l)
                    lvl_vcent_list.append(vcent_l)

            shift_ok = step_ok & torch.isfinite(m_shift)
            m_shift_safe = torch.where(shift_ok, m_shift, zero_0).detach()
            s_ok_e = shift_ok.unsqueeze(-1)
            ms_e = m_shift_safe.unsqueeze(-1)

            # 4. Differentiable FP64 softmax accumulation across local, sinks, and dyadic levels
            loc_eval = vis_loc & s_ok_e
            w_loc = torch.where(loc_eval, torch.exp(torch.where(loc_eval, s_loc - ms_e, zero_0)), zero_0)
            z_sing_loc = w_loc.sum(dim=-1)
            z_tot = z_sing_loc
            num_tot = _gqa_wv_matmul(w_loc, vd_clean[:, :, k0:t1, :])
            with torch.no_grad():
                n_acc_l1 = (w_loc.detach() * v_tok_norms_q[:, :, k0:t1].unsqueeze(-2)).sum(dim=-1)

            if cfg.sink_tokens > 0:
                assert vis_sink is not None and s_sink is not None and v_sink_g is not None and sink_v_norms_sub is not None
                sk_eval = vis_sink & s_ok_e
                w_sk = torch.where(sk_eval, torch.exp(torch.where(sk_eval, s_sink - ms_e, zero_0)), zero_0)
                z_sk = w_sk.sum(dim=-1)
                z_sing_loc = z_sing_loc + z_sk
                z_tot = z_tot + z_sk
                w_sk_r = w_sk.reshape(bsz, h_v, rep_qv, q_len, cfg.sink_tokens, 1)
                num_tot = num_tot + (w_sk_r * v_sink_g.unsqueeze(2)).sum(dim=-2).reshape(bsz, h_q, q_len, d_v)
                with torch.no_grad():
                    n_acc_l1 = n_acc_l1 + (w_sk.detach() * sink_v_norms_sub).sum(dim=-1)

            lvl_wres_det_list: list[torch.Tensor] = []
            for lvl in range(n_levels):
                n_vis = lvl_vis_list[lvl]
                sc_l = lvl_sc_list[lvl]
                nv_l = lvl_nv_list[lvl]
                nv_norms_l = lvl_nv_norms_list[lvl]
                n_res_int = layout.level_widths[lvl] - k_tot
                n_res_f = float(n_res_int)
                is_comp_lvl = n_res_int > 1

                n_vis_hq5 = n_vis.unsqueeze(-1) if is_beam else n_vis.view(bsz, 1, q_len, 3, 1)
                n_eval = n_vis_hq5 & shift_ok.view(bsz, h_q, q_len, 1, 1)
                w_base = torch.where(
                    n_eval,
                    torch.exp(torch.where(n_eval, sc_l - m_shift_safe.view(bsz, h_q, q_len, 1, 1), zero_0)),
                    zero_0,
                )
                if k_tot > 0:
                    mult_vec = torch.ones((1, 1, 1, 1, g_node), device=dev, dtype=torch.float64)
                    mult_vec[..., k_tot] = n_res_f
                    w_l = w_base * mult_vec
                    z_sing_loc = z_sing_loc + w_l[..., :k_tot].sum(dim=(-2, -1))
                else:
                    w_l = w_base * n_res_f
                if not is_comp_lvl:
                    z_sing_loc = z_sing_loc + w_l[..., k_tot].sum(dim=-1)
                z_tot = z_tot + w_l.sum(dim=(-2, -1))
                if is_beam:
                    num_tot = num_tot + (w_l.unsqueeze(-1) * nv_l).sum(dim=(-3, -2))
                else:
                    w_l_r = w_l.reshape(bsz, h_eff, rep_qeff, q_len, 3, g_node, 1)
                    num_tot = num_tot + (w_l_r * nv_l.unsqueeze(2)).sum(dim=(-3, -2)).reshape(bsz, h_q, q_len, d_v)
                with torch.no_grad():
                    w_l_det = w_l.detach()
                    n_acc_l1 = n_acc_l1 + (w_l_det * nv_norms_l).sum(dim=(-2, -1))
                    lvl_wres_det_list.append(w_l_det[..., k_tot])

            z_safe = torch.where(shift_ok & (z_tot.detach() > 0.0), z_tot, one_0)
            y_hat_d = num_tot / z_safe.unsqueeze(-1)
            y_hat_masked = torch.where(shift_ok.unsqueeze(-1), y_hat_d, nan_0)
            y_row_out = y_hat_masked if orig_dtype == torch.float64 else y_hat_masked.to(dtype=orig_dtype)
            if y_safe_all is not None and m_safe_all is not None and z_safe_all is not None and shift_ok_all is not None:
                y_safe_all[:, :, t0:t1, :] = torch.where(shift_ok.unsqueeze(-1), y_hat_d, zero_0)
                m_safe_all[:, :, t0:t1] = m_shift_safe
                z_safe_all[:, :, t0:t1] = z_safe
                shift_ok_all[:, :, t0:t1] = shift_ok

            # 5. Dual Lean 4 Certificates (`closedPages` + `ratioCert`) + Higham FP64 & cast enclosure
            with torch.no_grad():
                g_den_sub = g_den_all[:, :, t0:t1]
                g_num_sub = g_num_all[:, :, t0:t1]
                n_tiny_sub = n_ops_tiny_all[:, :, t0:t1]

                z_hat_det = z_tot.detach()
                z_lb = torch.where(
                    torch.isfinite(z_hat_det) & torch.isfinite(g_den_sub),
                    z_hat_det * (1.0 - g_den_sub),
                    zero_0,
                )
                y_hat_det = y_hat_masked.detach()
                y_hat_norm = _scaled_l2_norm(y_hat_det, dim=-1)
                mv_ok = _safe_bound_mask_f64(max_v_norm) & _safe_bound_mask_f64(max_v_diff)
                mv_shift_ub = torch.where(
                    shift_ok & mv_ok,
                    torch.minimum(max_v_norm, max_v_diff) * (1.0 + 2.0 * g_dv6),
                    inf_0,
                )
                y_hat_finite = (
                    shift_ok
                    & torch.isfinite(mv_shift_ub)
                    & torch.isfinite(z_hat_det)
                    & torch.isfinite(y_hat_det).all(dim=-1)
                    & _safe_bound_mask_f64(y_hat_norm)
                    & _safe_bound_mask_f64(n_acc_l1)
                    & (z_lb > 1.0e-200)
                )
                z_lb_safe = torch.where(y_hat_finite, z_lb, one_0)

                delta_s_dense = torch.where(
                    y_hat_finite & _safe_bound_mask_f64(max_abs_dot),
                    2.0 * g_dk6 * max_abs_dot,
                    inf_0,
                )
                max_da = torch.zeros_like(delta_s_dense)
                v_cent_fp_num = torch.zeros_like(n_acc_l1)
                has_comp = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.bool)
                d_max = torch.zeros_like(delta_s_dense)
                hi_comp = torch.full_like(m_shift_safe, float("-inf"))
                d_ball_all_ok = torch.ones((bsz, h_q, q_len), device=dev, dtype=torch.bool)

                lvl_dball_list: list[torch.Tensor] = []
                lvl_dcent_list: list[torch.Tensor] = []

                for lvl in range(n_levels):
                    n_res_int = layout.level_widths[lvl] - k_tot
                    is_comp_lvl = n_res_int > 1
                    n_vis_hq3 = (
                        lvl_vis_list[lvl]
                        if is_beam
                        else lvl_vis_list[lvl].unsqueeze(1).expand(bsz, h_q, q_len, 3)
                    )
                    m_res_det = lvl_mres_safe_list[lvl].detach()
                    adot_res_l = lvl_adot_res_list[lvl]
                    rk_l = lvl_rk_list[lvl]
                    kcent_l = lvl_kcent_list[lvl]
                    vcent_l = lvl_vcent_list[lvl]
                    wres_det = lvl_wres_det_list[lvl]
                    if not is_comp_lvl:
                        lvl_dball_list.append(torch.zeros_like(rk_l))
                        lvl_dcent_list.append(torch.zeros_like(rk_l))
                        continue

                    has_comp = has_comp | n_vis_hq3.any(dim=-1)
                    b_det = beta_clean[:, lvl].detach().view(1, h_q, 1, 1)
                    o_det = bias_clean[:, lvl].detach().view(1, h_q, 1, 1)

                    # N3: Mask inactive centroid-error terms BEFORE multiplying so 0 * Inf = NaN never contaminates other docs!
                    vcent_safe = torch.where(n_vis_hq3, vcent_l, zero_0)
                    kcent_safe = torch.where(n_vis_hq3, kcent_l, zero_0)
                    rk_safe = torch.where(n_vis_hq3, rk_l, zero_0)
                    cent_amp_l = b_det.abs() * qn_ub_sub.unsqueeze(-1) * kcent_safe * (1.0 + 4.0 * _U64)
                    delta_a_l = (
                        2.0 * g_dk6 * b_det.abs() * adot_res_l
                        + cent_amp_l
                        + 8.0 * _U64 * ((b_det * m_res_det).abs() + o_det.abs())
                    )
                    max_da = torch.maximum(max_da, torch.where(n_vis_hq3, delta_a_l, zero_0).amax(dim=-1))
                    v_cent_fp_num = v_cent_fp_num + (torch.where(n_vis_hq3, wres_det, zero_0) * vcent_safe).sum(dim=-1)

                    # Key-ball logit radius D_g and centroid dot error d_cent
                    delta_m_l = 2.0 * g_dk6 * adot_res_l
                    d_cent_raw = qn_ub_sub.unsqueeze(-1) * kcent_safe * (1.0 + 4.0 * _U64) + delta_m_l
                    d_ball_raw = qn_ub_sub.unsqueeze(-1) * rk_safe * (1.0 + 4.0 * _U64) + delta_m_l
                    ok_l = (
                        (~n_vis_hq3)
                        | (
                            torch.isfinite(qn_ub_sub.unsqueeze(-1))
                            & torch.isfinite(rk_l)
                            & torch.isfinite(kcent_l)
                            & torch.isfinite(d_ball_raw)
                            & torch.isfinite(d_cent_raw)
                        )
                    )
                    d_ball_all_ok = d_ball_all_ok & ok_l.all(dim=-1)
                    d_ball_l = torch.where(n_vis_hq3, torch.where(ok_l, d_ball_raw, inf_0), zero_0)
                    d_cent_l = torch.where(n_vis_hq3, torch.where(ok_l, d_cent_raw, inf_0), zero_0)
                    lvl_dball_list.append(d_ball_l)
                    lvl_dcent_list.append(d_cent_l)

                    # Certificate 1 (`closedPages`) discrepancy `d_g = |a_g - <q_s, c_g>| + D_g`
                    bm1 = b_det - 1.0
                    discrep_l = (
                        (bm1 * m_res_det + o_det).abs()
                        + 2.0 * g_dk6 * bm1.abs() * adot_res_l
                        + 8.0 * _U64 * ((bm1 * m_res_det).abs() + o_det.abs())
                    )
                    d_g_l = torch.where(n_vis_hq3, discrep_l + d_ball_l, zero_0)
                    d_max = torch.maximum(d_max, d_g_l.amax(dim=-1))
                    hi_comp = torch.maximum(
                        hi_comp, torch.where(n_vis_hq3, m_res_det + d_cent_l + d_ball_l, neg_inf_0).amax(dim=-1)
                    )

                delta_s_grp = torch.where(
                    y_hat_finite & _safe_bound_mask_f64(max_da),
                    torch.maximum(delta_s_dense, max_da),
                    inf_0,
                )
                eps_score = torch.where(
                    torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_dense) & torch.isfinite(delta_s_grp),
                    2.0 * mv_shift_ub * torch.tanh(delta_s_dense.clamp(max=100.0) * 0.5)
                    + 2.0 * mv_shift_ub * torch.tanh(delta_s_grp.clamp(max=100.0) * 0.5),
                    inf_0,
                )
                fp_pre_ok = (
                    y_hat_finite
                    & torch.isfinite(g_num_sub)
                    & torch.isfinite(eps_score)
                    & torch.isfinite(v_cent_fp_num)
                )
                eps_fp64_cand = (
                    (g_num_sub * n_acc_l1 + y_hat_norm * g_den_sub * z_hat_det + v_cent_fp_num) / z_lb_safe
                    + 4.0 * _U64 * sqrt_dv * y_hat_norm
                    + n_tiny_sub
                )
                eps_fp64 = torch.where(fp_pre_ok & torch.isfinite(eps_fp64_cand), eps_fp64_cand, inf_0)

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
                    y_cast_d = torch.where((~cast_bad).unsqueeze(-1), y_out_det.to(dtype=torch.float64), zero_0)
                    y_hat_d_ok = torch.where((~cast_bad).unsqueeze(-1), y_hat_det, zero_0)
                    cast_diff = _scaled_l2_norm(y_cast_d - y_hat_d_ok, dim=-1)
                    y_cast_norm = _scaled_l2_norm(y_cast_d, dim=-1)
                    eps_cast_cand = cast_diff * (1.0 + 2.0 * g_dv6) + 2.0 * _U64 * sqrt_dv * (y_hat_norm + y_cast_norm)
                    eps_cast = torch.where((~cast_bad) & torch.isfinite(eps_cast_cand), eps_cast_cand, inf_0)
                else:
                    eps_cast = torch.zeros_like(eps_fp64)

                fp_ok = fp_pre_ok & torch.isfinite(eps_fp64) & torch.isfinite(eps_cast)
                eps_fp_cand = (eps_score + eps_fp64 + eps_cast) * (1.0 + 8.0 * _U64)
                eps_fp = torch.where(fp_ok & torch.isfinite(eps_fp_cand), eps_fp_cand, inf_0)

                # Analytical Certificate 1 (`closedPages`)
                if n_levels == 0:
                    eps_closed_alg = torch.where(fp_ok, zero_0, inf_0)
                    eps_ratio_alg = torch.where(fp_ok, zero_0, inf_0)
                else:
                    eps_closed_cand = 2.0 * mv_shift_ub * torch.tanh(d_max.clamp(max=100.0) * 0.5) * (1.0 + 4.0 * _U64)
                    eps_closed_alg = torch.where(
                        ~fp_ok,
                        inf_0,
                        torch.where(
                            ~has_comp,
                            zero_0,
                            torch.where(torch.isfinite(d_max) & torch.isfinite(eps_closed_cand), eps_closed_cand, inf_0),
                        ),
                    )

                    # Analytical Certificate 2 (`ratioCert` with exact exp(m + d_cent + D - M_ratio) shift!)
                    m_ratio = torch.maximum(m_shift_safe, hi_comp)
                    m_ratio_ok = fp_ok & torch.isfinite(m_ratio) & d_ball_all_ok
                    m_ratio_safe = torch.where(m_ratio_ok, m_ratio, zero_0)
                    mr_e = m_ratio_safe.unsqueeze(-1)
                    l_tot = torch.exp(torch.where(m_ratio_ok, m_shift_safe - m_ratio_safe, zero_0)) * z_sing_loc.detach()
                    e_tot = torch.zeros_like(l_tot)
                    y_hat_ok_sub = torch.where(y_hat_finite.unsqueeze(-1), y_hat_det, zero_0)

                    for lvl in range(n_levels):
                        n_res_int = layout.level_widths[lvl] - k_tot
                        if n_res_int <= 1:
                            continue
                        n_res_f = float(n_res_int)
                        n_vis_base = (
                            lvl_vis_list[lvl]
                            if is_beam
                            else lvl_vis_list[lvl].unsqueeze(1).expand(bsz, h_q, q_len, 3)
                        )
                        n_vis_hq3 = n_vis_base & m_ratio_ok.unsqueeze(-1)
                        m_res_det = lvl_mres_safe_list[lvl].detach()
                        a_res_det = lvl_sc_list[lvl][..., k_tot].detach()
                        d_ball_l = lvl_dball_list[lvl]
                        d_cent_l = lvl_dcent_list[lvl]
                        rv_l = lvl_rv_list[lvl]
                        vcent_l = lvl_vcent_list[lvl]

                        l_arg = torch.where(n_vis_hq3, (m_res_det - d_cent_l) - mr_e, zero_0)
                        l_g = torch.where(
                            n_vis_hq3 & torch.isfinite(l_arg),
                            n_res_f * torch.exp(l_arg.clamp(max=0.0)) * (1.0 - 8.0 * _U64),
                            zero_0,
                        )
                        hi_arg = torch.where(n_vis_hq3, (m_res_det + d_cent_l + d_ball_l) - mr_e, zero_0)
                        e_hi = torch.where(n_vis_hq3 & torch.isfinite(hi_arg), torch.exp(hi_arg.clamp(max=0.0)), zero_0)
                        two_d_cl = (2.0 * d_ball_l).clamp(max=700.0)
                        u_g = torch.where(
                            n_vis_hq3,
                            0.5 * n_res_f * e_hi * (1.0 + torch.exp(-two_d_cl)) * (1.0 + 16.0 * _U64) + n_res_f * _TINY64,
                            zero_0,
                        )
                        z_hat_arg = torch.where(n_vis_hq3, a_res_det - mr_e, zero_0)
                        z_hat_g = torch.where(
                            n_vis_hq3 & torch.isfinite(z_hat_arg),
                            n_res_f * torch.exp(z_hat_arg.clamp(max=0.0)),
                            zero_0,
                        )
                        e_z_g = torch.where(
                            n_vis_hq3,
                            torch.maximum((l_g - z_hat_g).abs(), (u_g - z_hat_g).abs()) * (1.0 + 16.0 * _U64)
                            + 8.0 * _U64 * z_hat_g
                            + n_res_f * _TINY64,
                            zero_0,
                        )
                        # B6 + N3: Exact ||u_g - y_ideal||_2 enclosure including `eps_y_ideal_safe` & masked `vcent_l`
                        # (matching chord_v70_macroblock.py:5270-5281)!
                        res_v_raw = lvl_nv_list[lvl][..., k_tot, :].detach()
                        res_v_q = res_v_raw if is_beam else _expand_heads(res_v_raw, h_q)
                        vcent_safe = torch.where(n_vis_hq3, vcent_l, zero_0)
                        rv_safe = torch.where(n_vis_hq3, rv_l, zero_0)
                        eps_y_ideal_safe = torch.where(fp_ok, eps_fp64 + eps_score, zero_0).unsqueeze(-1)
                        u_y_dist = _scaled_l2_norm(res_v_q - y_hat_ok_sub.unsqueeze(3), dim=-1)
                        v_gap = torch.where(
                            n_vis_hq3,
                            u_y_dist * (1.0 + 2.0 * g_dv6) + eps_y_ideal_safe + vcent_safe,
                            zero_0,
                        )
                        vcent_term_g = torch.where(n_vis_hq3, u_g * vcent_safe, zero_0)
                        # Exact upper bound on L_g * sinh(D) * r_v with zero cancellation at D=0!
                        one_m_e2d = -torch.expm1(-two_d_cl)
                        e_v_g = torch.where(
                            n_vis_hq3,
                            0.5 * n_res_f * e_hi * one_m_e2d * rv_safe * (1.0 + 16.0 * _U64) + n_res_f * _TINY64 * rv_safe,
                            zero_0,
                        )
                        l_tot = l_tot + l_g.sum(dim=-1)
                        e_tot = e_tot + (e_z_g * v_gap + e_v_g + vcent_term_g).sum(dim=-1)

                    l_tot_lb = l_tot * (1.0 - g_den_sub)
                    ratio_ok = m_ratio_ok & (l_tot_lb > 1.0e-200) & torch.isfinite(e_tot) & torch.isfinite(l_tot_lb)
                    ratio_cand = (e_tot / torch.where(ratio_ok, l_tot_lb, one_0)) * (1.0 + 16.0 * _U64)
                    eps_ratio_alg = torch.where(
                        ~fp_ok,
                        inf_0,
                        torch.where(~has_comp, zero_0, torch.where(ratio_ok & torch.isfinite(ratio_cand), ratio_cand, inf_0)),
                    )

                eps_closed_tot = torch.where(
                    torch.isfinite(eps_closed_alg) & torch.isfinite(eps_fp),
                    (eps_closed_alg + eps_fp) * (1.0 + 4.0 * _U64),
                    inf_0,
                )
                eps_ratio_tot = torch.where(
                    torch.isfinite(eps_ratio_alg) & torch.isfinite(eps_fp),
                    (eps_ratio_alg + eps_fp) * (1.0 + 4.0 * _U64),
                    inf_0,
                )
                eps_r_sub = torch.minimum(eps_closed_tot, eps_ratio_tot)
                eps_alg_sub = torch.minimum(eps_closed_alg, eps_ratio_alg)

                y_chunks.append(y_row_out)
                eps_r_chunks.append(eps_r_sub)
                eps_alg_chunks.append(eps_alg_sub)
                eps_fp_chunks.append(eps_fp)
                eps_closed_chunks.append(eps_closed_tot)
                eps_ratio_chunks.append(eps_ratio_tot)

        y_all = y_chunks[0] if len(y_chunks) == 1 else torch.cat(y_chunks, dim=2)
        eps_r = (eps_r_chunks[0] if len(eps_r_chunks) == 1 else torch.cat(eps_r_chunks, dim=2)).permute(0, 2, 1)
        eps_alg = (eps_alg_chunks[0] if len(eps_alg_chunks) == 1 else torch.cat(eps_alg_chunks, dim=2)).permute(0, 2, 1)
        eps_fp_all = (eps_fp_chunks[0] if len(eps_fp_chunks) == 1 else torch.cat(eps_fp_chunks, dim=2)).permute(0, 2, 1)
        eps_closed = (eps_closed_chunks[0] if len(eps_closed_chunks) == 1 else torch.cat(eps_closed_chunks, dim=2)).permute(0, 2, 1)
        eps_ratio = (eps_ratio_chunks[0] if len(eps_ratio_chunks) == 1 else torch.cat(eps_ratio_chunks, dim=2)).permute(0, 2, 1)

        out = y_all.permute(0, 2, 1, 3)

        # B9: Device-native tensor summaries by default (ZERO `.tolist()` / ZERO host syncs -> FakeTensorMode &
        # CUDAGraph clean!); pass `sync_diagnostics=True` or call `diagnostics_to_python(cert)` for Python scalars.
        with torch.no_grad():
            all_cert_t = torch.isfinite(eps_r).all()
            eps_r_max_t = eps_r.amax()
            eps_alg_max_t = eps_alg.amax()
            eps_fp_max_t = eps_fp_all.amax()
            tol_ok_t = (
                all_cert_t & (eps_r_max_t <= float(page_open_tol))
                if page_open_tol is not None
                else all_cert_t
            )
            if sync_diagnostics:
                vals = torch.stack([
                    eps_r_max_t,
                    eps_alg_max_t,
                    eps_fp_max_t,
                    all_cert_t.to(dtype=torch.float64),
                    tol_ok_t.to(dtype=torch.float64),
                    total_remote_nodes_t.to(dtype=torch.float64),
                ]).tolist()
                eps_r_max_out: Any = float(vals[0])
                eps_alg_max_out: Any = float(vals[1])
                eps_fp_max_out: Any = float(vals[2])
                all_cert_out: Any = bool(vals[3] != 0.0)
                tol_ok_out: Any = bool(vals[4] != 0.0)
                tot_rem_out: Any = int(round(vals[5]))
            else:
                eps_r_max_out = eps_r_max_t
                eps_alg_max_out = eps_alg_max_t
                eps_fp_max_out = eps_fp_max_t
                all_cert_out = all_cert_t
                tol_ok_out = tol_ok_t
                tot_rem_out = total_remote_nodes_t

    if need_autograd:
        assert (
            y_safe_all is not None
            and m_safe_all is not None
            and z_safe_all is not None
            and shift_ok_all is not None
        )
        out_attached = _SubquadraticDyadicCertifiedAttachGradFn.apply(
            q,
            k,
            v,
            dyadic_beta,
            dyadic_bias,
            seg_start,
            seg_end,
            out,
            node_k,
            node_v,
            node_valid,
            node_start,
            node_left_child,
            node_right_child,
            node_chosen_loc,
            y_safe_all,
            m_safe_all,
            z_safe_all,
            shift_ok_all,
            cfg,
            layout,
        )
        assert isinstance(out_attached, torch.Tensor)
        out = out_attached

    return out, {
        "mode": "subquadratic_dyadic",
        "routing_mode": str(cfg.routing_mode),
        "beam_width": int(cfg.beam_width),
        "eps_r": eps_r,
        "eps_r_closed_pages": eps_closed,
        "eps_r_ratio_cert": eps_ratio,
        "eps_r_max": eps_r_max_out,
        "eps_r_analytical_max": eps_alg_max_out,
        "eps_r_fp_max": eps_fp_max_out,
        "all_certified": all_cert_out,
        "tol_satisfied": tol_ok_out,
        "opened_pages": 0,
        "total_remote_pages": tot_rem_out,
        "n_levels": int(n_levels),
        "total_slots": int(layout.total_slots),
    }


def subquadratic_dyadic_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dyadic_beta: torch.Tensor,
    dyadic_bias: torch.Tensor,
    dir_bank: torch.Tensor,
    cfg: SubquadraticDyadicConfig,
    *,
    doc_ids: torch.Tensor | None = None,
    seg_ids: torch.Tensor | None = None,
    need_cert: bool = False,
    page_open_tol: float | None = None,
    sync_diagnostics: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Functional entry point for Chord v7.3 Subquadratic Dyadic Grouped-Paged Attention.

    Supports independent GQA (`H_q % H_k == 0`, `H_q % H_v == 0`, `H_eff = lcm(H_k, H_v)`, `B1`)
    and arbitrary `d_v`. Compute precision (`FP32` for FP16/BF16/FP32 inputs, `FP64` for FP64 inputs)
    is decoupled from certification (`need_cert=True`, `N7`). BOTH `need_cert=False` and `need_cert=True`
    use the `O(T)`-saved-state, `O(T log T)`-compute recomputing first-order custom backward engine
    (`_SubquadraticDyadicFastFn` / `_SubquadraticDyadicCertifiedAttachGradFn`, `B10` & `R2-B6`;
    higher-order `create_graph=True` differentiation is not supported) with zero host syncs by default.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (q, k, v) tensors [B, T, H, d], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    bsz, seqlen, h_q, d_k = q.shape
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    if k.shape[:2] != (bsz, seqlen) or int(k.size(3)) != d_k:
        raise ValueError(f"k shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
    if v.shape[:2] != (bsz, seqlen) or d_v <= 0 or d_k <= 0:
        raise ValueError(f"v shape {tuple(v.shape)} incompatible with q shape {tuple(q.shape)}")
    if h_k <= 0 or h_v <= 0 or (h_q % h_k) != 0 or (h_q % h_v) != 0:
        raise ValueError(f"Incompatible GQA head counts: H_q={h_q}, H_k={h_k}, H_v={h_v}")
    if dyadic_beta.ndim != 2 or dyadic_bias.ndim != 2:
        raise ValueError(
            f"dyadic_beta/dyadic_bias must be 2D [H_q, L_max], got {tuple(dyadic_beta.shape)}, {tuple(dyadic_bias.shape)}"
        )
    if int(dyadic_beta.size(0)) != h_q or int(dyadic_bias.size(0)) != h_q:
        raise ValueError(f"dyadic_beta/dyadic_bias dim 0 must equal H_q={h_q}")
    if int(dyadic_beta.size(1)) < cfg.max_levels or int(dyadic_bias.size(1)) < cfg.max_levels:
        raise ValueError(
            f"dyadic_beta/dyadic_bias dim 1 must be >= cfg.max_levels ({cfg.max_levels}), "
            f"got {dyadic_beta.size(1)}, {dyadic_bias.size(1)}"
        )
    if tuple(dir_bank.shape) != (h_k, cfg.k_dir, d_k):
        raise ValueError(
            f"dir_bank must have shape ({h_k}, {cfg.k_dir}, {d_k}), got {tuple(dir_bank.shape)}"
        )
    if cfg.num_dir_inv > 0 and cfg.rotary_dim >= d_k:
        raise ValueError(
            f"num_dir_inv={cfg.num_dir_inv} requires head_dim ({d_k}) > rotary_dim ({cfg.rotary_dim})"
        )

    eff_docs = doc_ids if doc_ids is not None else seg_ids
    seg_start, seg_end, _ = compute_segment_bounds(eff_docs, bsz, seqlen, q.device)
    if not need_cert:
        return _subquadratic_dyadic_fast_fp32(
            q, k, v, dyadic_beta, dyadic_bias, dir_bank, seg_start, seg_end, cfg
        )
    return _subquadratic_dyadic_certified_fp64(
        q,
        k,
        v,
        dyadic_beta,
        dyadic_bias,
        dir_bank,
        seg_start,
        seg_end,
        cfg,
        page_open_tol=page_open_tol,
        sync_diagnostics=sync_diagnostics,
    )


# ============================================================================
# SECTION 5: Offline 100%-GPU C(8, 4)^2 Directional Basis Selector (0 Backprop)
# ============================================================================


@torch.no_grad()
def _deterministic_weighted_spherical_kmeans(
    x_unit: torch.Tensor,
    weights: torch.Tensor,
    n_clusters: int,
    *,
    fallback_basis: torch.Tensor,
    n_iters: int = 12,
) -> torch.Tensor:
    """Deterministic farthest-point + weighted spherical k-means on `x_unit: [N, D]` (`weights: [N]`),
    returning `n_clusters` guaranteed unit-norm vectors `[n_clusters, D]` in FP64 with ZERO RNG,
    ZERO SVD/QR, ZERO `nonzero`/bool-mask indexing, and ZERO `_local_scalar_dense` / `.item()` (`B9`, `N1`)."""
    n_pts, dim = x_unit.shape
    dev = x_unit.device
    if n_clusters == 0:
        return torch.empty((0, dim), device=dev, dtype=torch.float64)
    fb = fallback_basis.to(device=dev, dtype=torch.float64)
    if n_pts == 0:
        return fb.clone()

    one64 = torch.ones((), device=dev, dtype=torch.float64)
    x_norms = _scaled_l2_norm(x_unit, dim=-1)
    x_valid = torch.isfinite(x_unit).all(dim=-1) & (x_norms > 1.0e-12)
    w_safe = torch.where(x_valid & torch.isfinite(weights), weights.clamp(min=0.0), torch.zeros_like(weights))
    # If all weights are zero on valid points, fall back to uniform weights on valid points only
    has_w = w_safe.sum() > 1.0e-12
    w_eff = torch.where(has_w, w_safe, x_valid.to(dtype=torch.float64))
    has_any_valid = w_eff.sum() > 1.0e-12

    # 1. Deterministic farthest-point seeding (index_select -> ZERO 0D-tensor indexing / host sync!)
    idx_n = torch.arange(n_pts, device=dev, dtype=torch.long)
    w_max = w_eff.amax()
    first_idx = torch.where(w_eff == w_max, idx_n, n_pts).amin().clamp(min=0, max=n_pts - 1)
    c0_raw = x_unit.index_select(0, first_idx.reshape(1)).squeeze(0)
    c0_ok = has_any_valid & (_scaled_l2_norm(c0_raw, dim=-1) > 1.0e-12)
    c0 = torch.where(c0_ok, c0_raw, fb[0])
    centers_list: list[torch.Tensor] = [c0]
    max_sim = torch.where(x_valid, (x_unit @ c0).clamp(min=-1.0, max=1.0), one64)
    for c in range(1, n_clusters):
        score = w_eff * (1.0 - max_sim)
        s_mx = score.amax()
        pick = torch.where(score == s_mx, idx_n, n_pts).amin().clamp(min=0, max=n_pts - 1)
        cand_c = x_unit.index_select(0, pick.reshape(1)).squeeze(0)
        cand_ok = has_any_valid & (_scaled_l2_norm(cand_c, dim=-1) > 1.0e-12)
        c_vec = torch.where(cand_ok, cand_c, fb[c])
        centers_list.append(c_vec)
        sim_c = torch.where(x_valid, (x_unit @ c_vec).clamp(min=-1.0, max=1.0), one64)
        max_sim = torch.maximum(max_sim, sim_c)
    centers = torch.stack(centers_list, dim=0)  # [C, D]

    # 2. Fixed-iteration weighted spherical k-means refinement with unit-norm subspace fallback
    idx_c = torch.arange(n_clusters, device=dev, dtype=torch.long)
    for _ in range(max(1, int(n_iters))):
        sims = x_unit @ centers.transpose(0, 1)  # [N, C]
        s_mx = sims.amax(dim=-1, keepdim=True)
        assign = torch.where(sims == s_mx, idx_c.unsqueeze(0), n_clusters).amin(dim=-1).clamp(min=0, max=n_clusters - 1)
        one_hot = (assign.unsqueeze(-1) == idx_c.unsqueeze(0)).to(dtype=torch.float64) * w_eff.unsqueeze(-1)
        new_c = one_hot.transpose(0, 1) @ x_unit  # [C, D]
        norms = _scaled_l2_norm(new_c, dim=-1)
        valid_c = norms > 1.0e-12
        updated = new_c / torch.where(valid_c, norms, one64).unsqueeze(-1)
        centers = torch.where(valid_c.unsqueeze(-1), updated, centers)

    # Final unit-norm guarantee (degenerate inputs always yield unit vectors in valid subspace!)
    fin_n = _scaled_l2_norm(centers, dim=-1)
    fin_ok = torch.isfinite(centers).all(dim=-1) & (fin_n > 1.0e-12)
    return torch.where(fin_ok.unsqueeze(-1), centers / torch.where(fin_ok, fin_n, one64).unsqueeze(-1), fb)


@torch.no_grad()
def select_dyadic_direction_bank(
    queries: torch.Tensor,
    keys: torch.Tensor,
    *,
    cfg: SubquadraticDyadicConfig,
    doc_ids: torch.Tensor | None = None,
    n_cand_per_band: int = 8,
    kmeans_iters: int = 12,
    max_events: int = 256,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Offline 100%-GPU, zero-backprop, zero-SVD/QR, zero-host-sync directional basis selector
    (Astra `#829` §2.5; `B9`, `N1`, `N6`).

    For each KV head `g`:
      1. Samples up to `max_events` positions per call using zero-copy per-batch key views (`N6`,
         eliminating `[E_pos, T, d_k]` allocation) and excludes degenerate zero/NaN queries (`N1`).
      2. Builds `n_cand_inv` RoPE-invariant (exact `0` on `[0 : rotary_dim]`) and `n_cand_full`
         full post-RoPE unit-norm candidates via deterministic weighted spherical k-means.
      3. Evaluates ALL `C(n_cand_inv, num_dir_inv) * C(n_cand_full, num_dir_full)` combinations
         using 100% device-native combination tables (`0` H2D copies, `0` `nonzero`, `0` `.item()`,
         `FakeTensorMode`-clean, `B9`).
    """
    if queries.ndim != 4 or keys.ndim != 4:
        raise ValueError(f"Expected 4D (queries, keys), got {tuple(queries.shape)}, {tuple(keys.shape)}")
    bsz, seqlen, h_q, d_k = queries.shape
    h_k = int(keys.size(2))
    if keys.shape[:2] != (bsz, seqlen) or int(keys.size(3)) != d_k or (h_q % h_k) != 0:
        raise ValueError(f"Incompatible shapes queries={tuple(queries.shape)}, keys={tuple(keys.shape)}")
    dev = queries.device
    k_dir = cfg.k_dir
    if k_dir == 0:
        return torch.empty((h_k, 0, d_k), device=dev, dtype=torch.float32), {
            "k_dir": 0,
            "n_combinations_evaluated": 0,
            "per_kv_head_weighted_coverage": torch.zeros((h_k,), device=dev, dtype=torch.float64),
            "zero_backprop_verified": True,
        }
    if cfg.num_dir_inv > 0 and cfg.rotary_dim >= d_k:
        raise ValueError(f"num_dir_inv={cfg.num_dir_inv} requires head_dim ({d_k}) > rotary_dim ({cfg.rotary_dim})")

    n_cand_inv = max(cfg.num_dir_inv, int(n_cand_per_band)) if cfg.num_dir_inv > 0 else 0
    n_cand_full = max(cfg.num_dir_full, int(n_cand_per_band)) if cfg.num_dir_full > 0 else 0
    # B9: Build combination tables 100% natively on `dev` (0 H2D copies, 0 nonzero, 0 .item()!)
    inv_c_t = _device_combinations_table(n_cand_inv, cfg.num_dir_inv, dev) if cfg.num_dir_inv > 0 else torch.empty((1, 0), device=dev, dtype=torch.long)
    full_c_t = _device_combinations_table(n_cand_full, cfg.num_dir_full, dev) if cfg.num_dir_full > 0 else torch.empty((1, 0), device=dev, dtype=torch.long)
    n_combos_total = int(inv_c_t.size(0)) * int(full_c_t.size(0))

    # N1: Handle empty sequence or zero batch cleanly with deterministic unit-norm default bank
    if seqlen == 0 or bsz == 0:
        return _default_direction_bank(h_k, d_k, cfg, device=dev, dtype=torch.float32), {
            "k_dir": int(k_dir),
            "num_dir_inv": int(cfg.num_dir_inv),
            "num_dir_full": int(cfg.num_dir_full),
            "n_cand_inv": int(n_cand_inv),
            "n_cand_full": int(n_cand_full),
            "n_combinations_evaluated": int(n_combos_total),
            "per_kv_head_weighted_coverage": torch.zeros((h_k,), device=dev, dtype=torch.float64),
            "zero_backprop_verified": True,
        }

    seg_start, _seg_end, _ = compute_segment_bounds(doc_ids, bsz, seqlen, dev)
    pos_all = torch.arange(seqlen, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
    doc_len = pos_all - seg_start + 1
    n_sinks = (doc_len - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
    n_pages = (doc_len - (cfg.window_size + cfg.sink_tokens)).clamp(min=0) // cfg.page_size
    rem_start = seg_start + n_sinks
    rem_end = rem_start + cfg.page_size * n_pages
    has_rem = n_pages > 0  # [B, T]

    # Sample evenly spaced time positions per batch element (`b_cnt * e_per_b <= max_events`,
    # ZERO [E_pos, T, d_k] key copy (`N6`), pure int64 indices immune to BF16/FP16 default dtype (`R2-B5`)!)
    max_ev = max(1, int(max_events))
    b_cnt = min(bsz, max_ev)
    b_list = (
        [0]
        if b_cnt == 1
        else [(i * (bsz - 1) + ((b_cnt - 1) // 2)) // (b_cnt - 1) for i in range(b_cnt)]
    )
    e_per_b = min(seqlen, max(1, max_ev // b_cnt))
    ev_t = _sample_even_indices(seqlen, e_per_b, dev)  # [E_b]
    j_t = torch.arange(seqlen, device=dev, dtype=torch.long).unsqueeze(0)  # [1, T]

    q64_raw = queries.detach().to(dtype=torch.float64)
    k64_raw = keys.detach().to(dtype=torch.float64)
    q_tok_fin = torch.isfinite(q64_raw).all(dim=-1)  # [B, T, H_q]
    k_tok_fin = torch.isfinite(k64_raw).all(dim=-1)  # [B, T, H_k]
    q64 = torch.where(torch.isfinite(q64_raw), q64_raw, torch.zeros_like(q64_raw))
    k64 = torch.where(torch.isfinite(k64_raw), k64_raw, torch.zeros_like(k64_raw))

    scale = 1.0 / math.sqrt(float(d_k))
    rep = h_q // h_k
    inv_start = min(cfg.rotary_dim, d_k)
    inv_dim = max(1, d_k - inv_start)
    d_ar = torch.arange(d_k, device=dev, dtype=torch.long)
    in_rot_band = d_ar < inv_start  # [d_k]
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    zero_0 = torch.zeros((), device=dev, dtype=torch.float64)
    one_0 = torch.ones((), device=dev, dtype=torch.float64)

    # Deterministic unit-norm subspace fallback bases (`N1`)
    if n_cand_inv > 0:
        inv_fb_cols = inv_start + (torch.arange(n_cand_inv, device=dev, dtype=torch.long) % inv_dim)
        fb_inv = (d_ar.unsqueeze(0) == inv_fb_cols.unsqueeze(1)).to(dtype=torch.float64)
    else:
        fb_inv = torch.empty((0, d_k), device=dev, dtype=torch.float64)
    if n_cand_full > 0:
        full_fb_cols = torch.arange(n_cand_full, device=dev, dtype=torch.long) % d_k
        fb_full = (d_ar.unsqueeze(0) == full_fb_cols.unsqueeze(1)).to(dtype=torch.float64)
    else:
        fb_full = torch.empty((0, d_k), device=dev, dtype=torch.float64)

    ev_s_all = seg_start.index_select(1, ev_t)  # [B, E_b]
    ev_rs_all = rem_start.index_select(1, ev_t)
    ev_re_all = rem_end.index_select(1, ev_t)
    ev_has_rem_all = has_rem.index_select(1, ev_t)

    ev_strip = 32
    head_banks: list[torch.Tensor] = []
    head_covs: list[torch.Tensor] = []

    for g in range(h_k):
        q_g_parts: list[torch.Tensor] = []
        w_parts: list[torch.Tensor] = []
        win_pos_by_b: list[torch.Tensor] = []
        valid_ev_by_b: list[torch.Tensor] = []

        # Per-batch zero-copy key scoring in bounded strips of `ev_strip` (`N6`: O(ev_strip * T) peak!)
        for b_i in b_list:
            k_bg = k64[b_i, :, g, :]  # [T, d_k] zero-copy view!
            k_bg_fin = k_tok_fin[b_i, :, g]  # [T]
            q_bg = q64[b_i].index_select(0, ev_t)[:, g * rep : (g + 1) * rep, :]  # [E_b, rep, d_k]
            q_bg_fin = q_tok_fin[b_i].index_select(0, ev_t)[:, g * rep : (g + 1) * rep]  # [E_b, rep]
            q_bg_nz = _scaled_l2_norm(q_bg, dim=-1) > 1.0e-12
            q_bg_valid = q_bg_fin & q_bg_nz  # [E_b, rep] (N1: exclude zero/NaN queries!)

            wp_b_parts: list[torch.Tensor] = []
            ve_b_parts: list[torch.Tensor] = []
            wm_b_parts: list[torch.Tensor] = []
            for e0 in range(0, e_per_b, ev_strip):
                e1 = min(e_per_b, e0 + ev_strip)
                q_st = q_bg[e0:e1]  # [Es, rep, d_k]
                qv_st = q_bg_valid[e0:e1]
                s_st = ev_s_all[b_i, e0:e1].unsqueeze(-1)
                t_st = ev_t[e0:e1].unsqueeze(-1)
                rs_st = ev_rs_all[b_i, e0:e1].unsqueeze(-1)
                re_st = ev_re_all[b_i, e0:e1].unsqueeze(-1)
                hr_st = ev_has_rem_all[b_i, e0:e1]  # [Es]

                causal_m = (j_t >= s_st) & (j_t <= t_st) & k_bg_fin.unsqueeze(0)  # [Es, T]
                rem_m = hr_st.unsqueeze(-1) & (j_t >= rs_st) & (j_t < re_st) & k_bg_fin.unsqueeze(0)
                has_rem_fin = rem_m.any(dim=-1)  # [Es]

                logits_st = torch.matmul(q_st * scale, k_bg.transpose(0, 1))  # [Es, rep, T]
                l_causal = torch.where(causal_m.unsqueeze(1), logits_st, neg_inf)
                lse_all = torch.logsumexp(l_causal, dim=-1)
                l_rem = torch.where(rem_m.unsqueeze(1), logits_st, neg_inf)
                rem_max = l_rem.amax(dim=-1)
                lse_rem = torch.where(has_rem_fin.unsqueeze(-1), torch.logsumexp(l_rem, dim=-1), neg_inf)

                ev_ok = qv_st & has_rem_fin.unsqueeze(-1) & torch.isfinite(lse_rem) & torch.isfinite(lse_all)
                rm_w = torch.where(ev_ok, torch.exp((lse_rem - lse_all).clamp(max=0.0)), zero_0)
                is_win = rem_m.unsqueeze(1) & (logits_st == rem_max.unsqueeze(-1))
                wp_st = torch.where(is_win, j_t.unsqueeze(1), seqlen).amin(dim=-1).clamp(min=0, max=seqlen - 1)
                wp_b_parts.append(wp_st)
                ve_b_parts.append(ev_ok)
                wm_b_parts.append(rm_w)

            q_g_parts.append(q_bg.reshape(e_per_b * rep, d_k))
            w_parts.append(torch.cat(wm_b_parts, dim=0).reshape(e_per_b * rep))
            win_pos_by_b.append(torch.cat(wp_b_parts, dim=0))  # [E_b, rep]
            valid_ev_by_b.append(torch.cat(ve_b_parts, dim=0))  # [E_b, rep]

        q_flat = torch.cat(q_g_parts, dim=0)  # [E, d_k]
        w_flat = torch.cat(w_parts, dim=0)  # [E]
        e_tot = int(w_flat.numel())
        q_flat_valid = torch.cat(
            [
                (
                    q_tok_fin[b_i].index_select(0, ev_t)[:, g * rep : (g + 1) * rep]
                    & (_scaled_l2_norm(q64[b_i].index_select(0, ev_t)[:, g * rep : (g + 1) * rep, :], dim=-1) > 1.0e-12)
                ).reshape(e_per_b * rep)
                for b_i in b_list
            ],
            dim=0,
        )
        # If no remote positions exist, cluster valid nonzero queries uniformly (still 0 weight on invalid/zero!)
        w_sum_ok = w_flat.sum() > 1.0e-12
        w_cluster = torch.where(w_sum_ok, w_flat, q_flat_valid.to(dtype=torch.float64))

        # Normalize queries for invariant band & full band (exact zero on rotary band via torch.where!)
        q_inv_raw = torch.where(in_rot_band.unsqueeze(0), zero_0, q_flat)
        q_inv_n = _scaled_l2_norm(q_inv_raw, dim=-1)
        q_inv_ok = q_flat_valid & (q_inv_n > 1.0e-12)
        q_inv_unit = torch.where(
            q_inv_ok.unsqueeze(-1), q_inv_raw / torch.where(q_inv_ok, q_inv_n, one_0).unsqueeze(-1), zero_0
        )

        q_full_n = _scaled_l2_norm(q_flat, dim=-1)
        q_full_ok = q_flat_valid & (q_full_n > 1.0e-12)
        q_full_unit = torch.where(
            q_full_ok.unsqueeze(-1), q_flat / torch.where(q_full_ok, q_full_n, one_0).unsqueeze(-1), zero_0
        )

        cand_inv = _deterministic_weighted_spherical_kmeans(
            q_inv_unit, w_cluster, n_cand_inv, fallback_basis=fb_inv, n_iters=kmeans_iters
        )
        if n_cand_inv > 0:
            cand_inv = torch.where(in_rot_band.unsqueeze(0), zero_0, cand_inv)
            cn_i = _scaled_l2_norm(cand_inv, dim=-1)
            cn_ok = cn_i > 1.0e-12
            cand_inv = torch.where(cn_ok.unsqueeze(-1), cand_inv / torch.where(cn_ok, cn_i, one_0).unsqueeze(-1), fb_inv)

        cand_full = _deterministic_weighted_spherical_kmeans(
            q_full_unit, w_cluster, n_cand_full, fallback_basis=fb_full, n_iters=kmeans_iters
        )

        # Evaluate exact directional winner coverage using zero-copy per-batch `[C, T]` scores (`N6`)!
        def _eval_cov(cands: torch.Tensor) -> torch.Tensor:
            n_c = int(cands.size(0))
            if n_c == 0:
                return torch.zeros((0, e_tot), device=dev, dtype=torch.bool)
            cov_b_list: list[torch.Tensor] = []
            for slot_b, b_i in enumerate(b_list):
                k_bg = k64[b_i, :, g, :]  # [T, d_k]
                k_bg_fin = k_tok_fin[b_i, :, g]
                sc_ct = torch.matmul(cands, k_bg.transpose(0, 1))  # [C, T] computed ONCE per batch!
                wp_b = win_pos_by_b[slot_b]
                ve_b = valid_ev_by_b[slot_b]
                strip_covs: list[torch.Tensor] = []
                for e0 in range(0, e_per_b, ev_strip):
                    e1 = min(e_per_b, e0 + ev_strip)
                    rs_st = ev_rs_all[b_i, e0:e1].unsqueeze(-1)
                    re_st = ev_re_all[b_i, e0:e1].unsqueeze(-1)
                    hr_st = ev_has_rem_all[b_i, e0:e1]
                    rem_m = hr_st.unsqueeze(-1) & (j_t >= rs_st) & (j_t < re_st) & k_bg_fin.unsqueeze(0)  # [Es, T]
                    sc_st = sc_ct.unsqueeze(0)  # [1, C, T]
                    sc_rem = torch.where(rem_m.unsqueeze(1), sc_st, neg_inf)  # [Es, C, T]
                    sc_mx = sc_rem.amax(dim=-1)  # [Es, C]
                    c_win = torch.where(rem_m.unsqueeze(1) & (sc_st == sc_mx.unsqueeze(-1)), j_t.unsqueeze(1), seqlen).amin(dim=-1)
                    cov_st = (c_win.unsqueeze(-1) == wp_b[e0:e1].unsqueeze(1)) & ve_b[e0:e1].unsqueeze(1)  # [Es, C, rep]
                    strip_covs.append(cov_st.permute(1, 0, 2).reshape(n_c, (e1 - e0) * rep))
                cov_b_list.append(torch.cat(strip_covs, dim=1))
            return torch.cat(cov_b_list, dim=1)  # [C, E]

        cov_inv = _eval_cov(cand_inv)
        cov_full = _eval_cov(cand_full)

        if cfg.num_dir_inv > 0:
            cov_inv_sub = cov_inv.index_select(0, inv_c_t.reshape(-1)).reshape(
                int(inv_c_t.size(0)), cfg.num_dir_inv, e_tot
            ).any(dim=1)
        else:
            cov_inv_sub = torch.zeros((1, e_tot), device=dev, dtype=torch.bool)
        if cfg.num_dir_full > 0:
            cov_full_sub = cov_full.index_select(0, full_c_t.reshape(-1)).reshape(
                int(full_c_t.size(0)), cfg.num_dir_full, e_tot
            ).any(dim=1)
        else:
            cov_full_sub = torch.zeros((1, e_tot), device=dev, dtype=torch.bool)

        n_isub = int(cov_inv_sub.size(0))
        n_fsub = int(cov_full_sub.size(0))
        pair_cov = cov_inv_sub.unsqueeze(1) | cov_full_sub.unsqueeze(0)  # [n_isub, n_fsub, E]
        pair_scores = (pair_cov.to(dtype=torch.float64) * w_flat.view(1, 1, -1)).sum(dim=-1)
        flat_scores = pair_scores.reshape(n_isub * n_fsub)
        best_mx = flat_scores.amax()
        idx_p = torch.arange(n_isub * n_fsub, device=dev, dtype=torch.long)
        best_flat = torch.where(flat_scores == best_mx, idx_p, n_isub * n_fsub).amin().clamp(min=0, max=n_isub * n_fsub - 1)
        best_i = best_flat // n_fsub
        best_f = best_flat % n_fsub

        # B9: index_select replaces 0D-tensor indexing -> ZERO _local_scalar_dense!
        parts: list[torch.Tensor] = []
        if cfg.num_dir_inv > 0:
            row_i = inv_c_t.index_select(0, best_i.reshape(1)).squeeze(0)
            parts.append(cand_inv.index_select(0, row_i))
        if cfg.num_dir_full > 0:
            row_f = full_c_t.index_select(0, best_f.reshape(1)).squeeze(0)
            parts.append(cand_full.index_select(0, row_f))
        head_banks.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
        tot_w = w_flat.sum()
        cov_ratio_t = torch.where(tot_w > 1.0e-12, best_mx / torch.where(tot_w > 1.0e-12, tot_w, one_0), zero_0)
        head_covs.append(cov_ratio_t)

    out_bank = torch.stack(head_banks, dim=0).to(dtype=torch.float32)
    per_kv_cov_t = torch.stack(head_covs, dim=0)
    return out_bank, {
        "k_dir": int(k_dir),
        "num_dir_inv": int(cfg.num_dir_inv),
        "num_dir_full": int(cfg.num_dir_full),
        "n_cand_inv": int(n_cand_inv),
        "n_cand_full": int(n_cand_full),
        "n_combinations_evaluated": int(n_combos_total),
        "per_kv_head_weighted_coverage": per_kv_cov_t,
        "zero_backprop_verified": True,
    }


@torch.no_grad()
def _dense_causal_reference_chunked_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    query_chunk_size: int = 64,
) -> torch.Tensor:
    """Memory-bounded exact FP64 causal same-document dense attention `[B, T, H_q, d_v]`."""
    bsz, seqlen, h_q, d_k = q.shape
    d_v = int(v.size(3))
    dev = q.device
    if seqlen == 0:
        return torch.empty((bsz, 0, h_q, d_v), device=dev, dtype=torch.float64)
    seg_start, _seg_end, _ = compute_segment_bounds(doc_ids, bsz, seqlen, dev)
    scale = 1.0 / math.sqrt(float(d_k))
    qd = q.detach().permute(0, 2, 1, 3).to(dtype=torch.float64) * scale
    kd = k.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    vd = v.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    j_all = torch.arange(seqlen, device=dev, dtype=torch.long).view(1, 1, seqlen)
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    q_blk = max(1, min(seqlen, int(query_chunk_size)))
    chunks: list[torch.Tensor] = []
    for t0 in range(0, seqlen, q_blk):
        t1 = min(seqlen, t0 + q_blk)
        t_sub = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t1 - t0, 1)
        s_sub = seg_start[:, t0:t1].unsqueeze(-1)
        vis = ((j_all >= s_sub) & (j_all <= t_sub)).unsqueeze(1)
        sc = _gqa_qk_matmul(qd[:, :, t0:t1, :], kd)
        sc = torch.where(vis, sc, neg_inf)
        w = torch.softmax(sc, dim=-1)
        chunks.append(_gqa_wv_matmul(w, vd))
    return (chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)).permute(0, 2, 1, 3)


@torch.no_grad()
def fit_dyadic_level_calibration(
    q_train: torch.Tensor,
    k_train: torch.Tensor,
    v_train: torch.Tensor,
    *,
    q_val: torch.Tensor,
    k_val: torch.Tensor,
    v_val: torch.Tensor,
    dir_bank: torch.Tensor,
    cfg: SubquadraticDyadicConfig,
    doc_ids_train: torch.Tensor | None = None,
    doc_ids_val: torch.Tensor | None = None,
    init_beta: torch.Tensor | None = None,
    init_bias: torch.Tensor | None = None,
    ridge: float = 1.0e-2,
    beta_bounds: tuple[float, float] = (0.5, 2.0),
    bias_bounds: tuple[float, float] = (-2.0, 2.0),
    max_train_queries: int = 256,
    min_relative_improvement: float = 1.0e-5,
    incumbent_oob_policy: Literal["reject", "project", "raise"] = "reject",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Incumbent-aware, held-out-MSE-gated per-(head, level) `(dyadic_beta, dyadic_bias)` calibrator
    (`#844`/`#845`, `B7`, `B8`, `B9`, `R2-B3`, `R2-B4`, `R2-B5`).

    - Preserves `(init_beta, init_bias)` in their exact destination precision (`float32` or `float64`)
      without truncating FP64 incumbents on rejected refits (`R2-B3`).
    - Clamps every newly fitted proposal AFTER destination-dtype conversion using exact inward-rounded
      bounds (`_inward_f32_bounds` for FP32, exact FP64 endpoints for FP64, `B8`).
    - Explicitly handles out-of-bounds incumbents under tighter requested bounds (`R2-B4`):
        * `"reject"` (default, 0 host syncs): transactionally rejects all proposals whenever ANY
          incumbent entry lies outside `(beta_bounds, bias_bounds)`, preserving the incumbent
          unmodified while reporting `bounds_compatible=False`, `per_head_bounds_incompatible`, and
          `output_within_bounds=False` (never falsely claiming bounded installation).
        * `"project"` (0 host syncs): clamps the incumbent into the requested box before selection so
          returned tensors strictly satisfy `output_within_bounds=True`.
        * `"raise"`: raises `ValueError` without mutating buffers if the incumbent violates the bounds.
    - Executes 100% on-device with pure `int64` sampling (`R2-B5`), ZERO `.tolist()`, ZERO `.item()`
      (under `"reject"` / `"project"`), ZERO `unique_consecutive`, ZERO `nonzero`, ZERO SVD/QR, and
      ZERO backprop (`B9`); convert tensor diagnostics to native Python via `diagnostics_to_python(diag)`.
    """
    if q_train.ndim != 4 or k_train.ndim != 4 or v_train.ndim != 4:
        raise ValueError("q_train, k_train, v_train must be 4D [B, T, H, d]")
    if q_val.ndim != 4 or k_val.ndim != 4 or v_val.ndim != 4:
        raise ValueError("q_val, k_val, v_val must be 4D [B, T, H, d]")
    if isinstance(ridge, bool) or (not math.isfinite(float(ridge))) or float(ridge) <= 0.0:
        raise ValueError(f"ridge must be finite > 0, got {ridge!r}")
    if isinstance(min_relative_improvement, bool) or (not math.isfinite(float(min_relative_improvement))) or float(min_relative_improvement) < 0.0:
        raise ValueError(f"min_relative_improvement must be finite >= 0, got {min_relative_improvement!r}")
    if incumbent_oob_policy not in ("reject", "project", "raise"):
        raise ValueError(
            f"incumbent_oob_policy must be 'reject', 'project', or 'raise', got {incumbent_oob_policy!r}"
        )

    bsz_tr, t_tr, h_q, d_k = q_train.shape
    dev = q_train.device
    l_max = int(cfg.max_levels)

    if (init_beta is None) != (init_bias is None):
        raise ValueError("init_beta and init_bias must either both be provided or both be None")
    if init_beta is not None and init_bias is not None:
        exp_sh = (h_q, l_max)
        for nm_i, t_i in (("init_beta", init_beta), ("init_bias", init_bias)):
            if (not isinstance(t_i, torch.Tensor)) or (not t_i.is_floating_point()) or t_i.element_size() < 4:
                raise ValueError(f"{nm_i} must be >= FP32 floating tensor")
            if tuple(t_i.shape) != exp_sh:
                raise ValueError(f"{nm_i} shape mismatch: {tuple(t_i.shape)} vs {exp_sh}")
        beta_dt = init_beta.dtype
        bias_dt = init_bias.dtype
        inc_beta = init_beta.detach().to(device=dev, dtype=beta_dt).clone()
        inc_bias = init_bias.detach().to(device=dev, dtype=bias_dt).clone()
    else:
        beta_dt = torch.float32
        bias_dt = torch.float32
        inc_beta = torch.ones((h_q, l_max), device=dev, dtype=beta_dt)
        inc_bias = torch.zeros((h_q, l_max), device=dev, dtype=bias_dt)

    # B8 + R2-B3: Exact destination-precision bounds (inward-rounded FP32 for FP32, exact FP64 for FP64!)
    b_lo_r, b_hi_r = _validate_dest_bounds(
        beta_bounds[0], beta_bounds[1], bracket=1.0, dtype=beta_dt, name="beta_bounds"
    )
    o_lo_r, o_hi_r = _validate_dest_bounds(
        bias_bounds[0], bias_bounds[1], bracket=0.0, dtype=bias_dt, name="bias_bounds"
    )

    beta_id = torch.ones((h_q, l_max), device=dev, dtype=beta_dt)
    bias_id = torch.zeros((h_q, l_max), device=dev, dtype=bias_dt)

    # R2-B4: Device-native incumbent bounds check (ZERO host syncs under "reject" / "project"!)
    inc_beta_in = torch.isfinite(inc_beta) & (inc_beta >= b_lo_r) & (inc_beta <= b_hi_r)
    inc_bias_in = torch.isfinite(inc_bias) & (inc_bias >= o_lo_r) & (inc_bias <= o_hi_r)
    per_head_inc_in = inc_beta_in.all(dim=-1) & inc_bias_in.all(dim=-1)  # [H_q]
    per_head_bounds_incompat = ~per_head_inc_in  # [H_q]
    bounds_compatible = per_head_inc_in.all()  # 0D bool tensor

    if incumbent_oob_policy == "raise" and (not bool(bounds_compatible.item())):
        raise ValueError(
            "Installed calibration incumbent violates requested (beta_bounds, bias_bounds); "
            "pass incumbent_oob_policy='project' to clamp or widen bounds."
        )

    if incumbent_oob_policy == "project":
        work_inc_beta = torch.where(torch.isfinite(inc_beta), inc_beta, beta_id).clamp(min=b_lo_r, max=b_hi_r)
        work_inc_bias = torch.where(torch.isfinite(inc_bias), inc_bias, bias_id).clamp(min=o_lo_r, max=o_hi_r)
    else:
        work_inc_beta = inc_beta
        work_inc_bias = inc_bias

    y_dense_val = _dense_causal_reference_chunked_fp64(
        q_val, k_val, v_val, doc_ids=doc_ids_val, query_chunk_size=cfg.query_chunk_size
    )

    def _val_mse_per_head(b_cand: torch.Tensor, o_cand: torch.Tensor) -> torch.Tensor:
        y_hat, _ = subquadratic_dyadic_attention(
            q_val, k_val, v_val, b_cand, o_cand, dir_bank, cfg, doc_ids=doc_ids_val, need_cert=False
        )
        diff = y_hat.detach().to(dtype=torch.float64) - y_dense_val
        mse_h = (diff * diff).mean(dim=(0, 1, 3))
        return torch.where(torch.isfinite(mse_h), mse_h, torch.full_like(mse_h, float("inf")))

    inc_mse_h = _val_mse_per_head(work_inc_beta, work_inc_bias)

    all_prop_names = (
        "incumbent",
        "identity",
        "uniform_affine",
        "capped_mass_affine",
        "uniform_bias_only",
        "capped_mass_bias_only",
    )

    # Fit per-(head, level) 2x2 SPD ridge targets on sampled training queries
    seg_s_tr, seg_e_tr, _ = compute_segment_bounds(doc_ids_train, bsz_tr, t_tr, dev)
    k_tr64 = k_train.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    v_tr64 = v_train.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    q_tr64 = q_train.detach().permute(0, 2, 1, 3).to(dtype=torch.float64) * (1.0 / math.sqrt(float(d_k)))
    k_tr64 = torch.where(torch.isfinite(k_tr64), k_tr64, torch.zeros_like(k_tr64))
    v_tr64 = torch.where(torch.isfinite(v_tr64), v_tr64, torch.zeros_like(v_tr64))
    q_tr64 = torch.where(torch.isfinite(q_tr64), q_tr64, torch.zeros_like(q_tr64))

    tree_tr = build_dyadic_tree(k_tr64, v_tr64, seg_s_tr, seg_e_tr, dir_bank, cfg, compute_cert_radii=False)
    layout_tr: DyadicTreeLayout = tree_tr["layout"]
    n_levels = layout_tr.n_levels

    if n_levels == 0 or t_tr == 0:
        out_in_b = (
            torch.isfinite(work_inc_beta) & (work_inc_beta >= b_lo_r) & (work_inc_beta <= b_hi_r)
        ).all() & (
            torch.isfinite(work_inc_bias) & (work_inc_bias >= o_lo_r) & (work_inc_bias <= o_hi_r)
        ).all()
        return work_inc_beta, work_inc_bias, {
            "baseline_val_mse": inc_mse_h.mean(),
            "final_val_mse": inc_mse_h.mean(),
            "per_head_baseline_val_mse": inc_mse_h,
            "per_head_final_val_mse": inc_mse_h,
            "per_head_accepted": torch.zeros((h_q,), device=dev, dtype=torch.bool),
            "per_head_selected_idx": torch.zeros((h_q,), device=dev, dtype=torch.long),
            "bounds_compatible": bounds_compatible,
            "per_head_bounds_incompatible": per_head_bounds_incompat,
            "output_within_bounds": out_in_b,
            "incumbent_oob_policy": str(incumbent_oob_policy),
            "proposal_names": list(all_prop_names),
            "zero_backprop_verified": True,
        }

    node_k_tr = tree_tr["node_k"]
    node_start_tr = tree_tr["node_start"]
    node_prom_tr = tree_tr["node_prom_pos"]
    node_lc_tr = tree_tr["node_left_child"]
    node_rc_tr = tree_tr["node_right_child"]
    k_tot = cfg.k_total
    use_beam = (cfg.routing_mode == "beam_dyadic") and (cfg.beam_width > 0)

    pos_tr = torch.arange(t_tr, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz_tr, t_tr)
    doc_len_tr = pos_tr - seg_s_tr + 1
    n_pages_tr = (doc_len_tr - (cfg.window_size + cfg.sink_tokens)).clamp(min=0) // cfg.page_size

    # B9 + R2-B5: Pure int64 evenly spaced query samples (immune to BF16/FP16 default dtype, 0 syncs!)
    q_s_cnt = min(t_tr, max(1, int(max_train_queries) // max(1, bsz_tr)))
    t_idx = _sample_even_indices(t_tr, q_s_cnt, dev)

    q_sub_tr = q_tr64.index_select(2, t_idx)
    s_sub_tr = seg_s_tr.index_select(1, t_idx)
    n_pg_sub_tr = n_pages_tr.index_select(1, t_idx)

    j_all_tr = torch.arange(t_tr, device=dev, dtype=torch.long).view(1, 1, t_tr)
    vis_dense_tr = ((j_all_tr >= s_sub_tr.unsqueeze(-1)) & (j_all_tr <= t_idx.view(1, q_s_cnt, 1))).unsqueeze(1)
    neg_inf64 = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)
    sc_dense_tr = _gqa_qk_matmul(q_sub_tr, k_tr64)
    lse_dense_tr = torch.logsumexp(torch.where(vis_dense_tr, sc_dense_tr, neg_inf64), dim=-1)

    st_idx_tr, st_vis_tr = _compute_query_dyadic_nodes_for_chunk(s_sub_tr, n_pg_sub_tr, layout_tr, cfg)
    if use_beam:
        lvl_idx_tr, lvl_vis_tr = _compute_beam_dyadic_nodes_for_chunk(
            q_sub_tr, node_k_tr, node_lc_tr, node_rc_tr, st_idx_tr, st_vis_tr, layout_tr, cfg
        )
    else:
        lvl_idx_tr, lvl_vis_tr = st_idx_tr, st_vis_tr

    fit_names = ("uniform_affine", "capped_mass_affine", "uniform_bias_only", "capped_mass_bias_only")
    prop_betas = {nm: beta_id.clone() for nm in fit_names}
    prop_biases = {nm: bias_id.clone() for nm in fit_names}
    lam_r = float(ridge)

    for lvl in range(n_levels):
        w = layout_tr.level_widths[lvl]
        n_res_int = w - k_tot
        if n_res_int <= 1:
            continue
        log_n_res = math.log(float(n_res_int))
        n_idx = lvl_idx_tr[lvl]
        n_vis = lvl_vis_tr[lvl]
        if use_beam:
            n_idx_hq = n_idx
            n_vis_hq = n_vis
        else:
            n_idx_hq = n_idx.unsqueeze(1).expand(bsz_tr, h_q, q_s_cnt, 3)
            n_vis_hq = n_vis.unsqueeze(1).expand(bsz_tr, h_q, q_s_cnt, 3)
        c_cnt = int(n_idx_hq.size(-1))

        flat_ns = n_idx_hq.reshape(bsz_tr, h_q * q_s_cnt * c_cnt)
        a_st = node_start_tr.gather(1, flat_ns).reshape(bsz_tr, h_q, q_s_cnt, c_cnt)
        if k_tot > 0:
            prom_p = _gather_node_vec_hq(node_prom_tr, n_idx_hq)
        else:
            prom_p = torch.empty((bsz_tr, h_q, q_s_cnt, c_cnt, 0), device=dev, dtype=torch.long)

        offs_w = torch.arange(w, device=dev, dtype=torch.long).view(1, 1, 1, 1, w)
        tok_w = (a_st.unsqueeze(-1) + offs_w).clamp(min=0, max=t_tr - 1)
        if k_tot > 0:
            is_prom_w = (tok_w.unsqueeze(-1) == prom_p.unsqueeze(-2)).any(dim=-1)
            is_res_w = (~is_prom_w) & n_vis_hq.unsqueeze(-1)
        else:
            is_res_w = n_vis_hq.unsqueeze(-1).expand(bsz_tr, h_q, q_s_cnt, c_cnt, w)

        sc_w = sc_dense_tr.gather(3, tok_w.reshape(bsz_tr, h_q, q_s_cnt, c_cnt * w)).reshape(
            bsz_tr, h_q, q_s_cnt, c_cnt, w
        )
        m_res = torch.where(is_res_w, sc_w, zero64).sum(dim=-1) / float(n_res_int)
        lse_res = torch.logsumexp(torch.where(is_res_w, sc_w, neg_inf64), dim=-1)
        y_logmgf = lse_res - log_n_res
        delta_y = y_logmgf - m_res
        valid_g = n_vis_hq & torch.isfinite(m_res) & torch.isfinite(delta_y) & torch.isfinite(lse_res)
        m_safe = torch.where(valid_g, m_res, zero64)
        dy_safe = torch.where(valid_g, delta_y, zero64)
        w_mass = torch.where(
            valid_g,
            torch.exp((lse_res - lse_dense_tr.unsqueeze(-1)).clamp(max=0.0)).clamp(max=0.25) + 1.0e-4,
            zero64,
        )
        w_unif = valid_g.to(dtype=torch.float64)

        for tag, w_g in (("uniform", w_unif), ("capped_mass", w_mass)):
            s00 = (w_g * m_safe * m_safe).sum(dim=(0, 2, 3)) + lam_r
            s01 = (w_g * m_safe).sum(dim=(0, 2, 3))
            s11 = w_g.sum(dim=(0, 2, 3)) + lam_r
            r0 = (w_g * m_safe * dy_safe).sum(dim=(0, 2, 3))
            r1 = (w_g * dy_safe).sum(dim=(0, 2, 3))
            det = (s00 * s11 - s01 * s01).clamp(min=1.0e-12)
            db_sol = (s11 * r0 - s01 * r1) / det
            o_sol = (-s01 * r0 + s00 * r1) / det
            has_obs = w_g.sum(dim=(0, 2, 3)) > 1.0e-12
            # B8 + R2-B3: Clamp AFTER destination-dtype conversion using exact destination-precision bounds!
            beta_hat = torch.where(has_obs, 1.0 + db_sol, torch.ones_like(db_sol)).to(dtype=beta_dt).clamp(
                min=b_lo_r, max=b_hi_r
            )
            bias_hat = torch.where(has_obs, o_sol, torch.zeros_like(o_sol)).to(dtype=bias_dt).clamp(
                min=o_lo_r, max=o_hi_r
            )
            prop_betas[f"{tag}_affine"][:, lvl] = beta_hat
            prop_biases[f"{tag}_affine"][:, lvl] = bias_hat

            o_only = torch.where(has_obs, r1 / s11, torch.zeros_like(r1)).to(dtype=bias_dt).clamp(
                min=o_lo_r, max=o_hi_r
            )
            prop_biases[f"{tag}_bias_only"][:, lvl] = o_only

    # B7 + B9 + R2-B3 + R2-B4: 100% device-native incumbent-aware held-out MSE selection (ZERO .tolist() / .item()!)
    cand_betas_list = [work_inc_beta, beta_id] + [prop_betas[nm] for nm in fit_names]
    cand_biases_list = [work_inc_bias, bias_id] + [prop_biases[nm] for nm in fit_names]
    cand_mses_list = [inc_mse_h, _val_mse_per_head(beta_id, bias_id)] + [
        _val_mse_per_head(prop_betas[nm], prop_biases[nm]) for nm in fit_names
    ]
    n_props = len(cand_mses_list)
    all_betas = torch.stack(cand_betas_list, dim=0)  # [P, H_q, L_max]
    all_biases = torch.stack(cand_biases_list, dim=0)  # [P, H_q, L_max]
    all_mses = torch.stack(cand_mses_list, dim=0)  # [P, H_q]

    rel_tol = float(min_relative_improvement)
    thresh_h = inc_mse_h * (1.0 - rel_tol)  # [H_q]
    p_ar = torch.arange(n_props, device=dev, dtype=torch.long).unsqueeze(1)  # [P, 1]
    is_inc = p_ar == 0
    cand_eligible = is_inc | (
        torch.isfinite(all_mses) & (all_mses < inc_mse_h.unsqueeze(0)) & (all_mses <= thresh_h.unsqueeze(0))
    )
    inf64 = torch.full((), float("inf"), device=dev, dtype=torch.float64)
    eff_mses = torch.where(cand_eligible, all_mses, inf64)
    min_mse = eff_mses.amin(dim=0, keepdim=True)
    # Deterministic lowest-proposal-index tie-break (prefers incumbent=0 on tie!)
    best_p_idx = torch.where(eff_mses == min_mse, p_ar, n_props).amin(dim=0).clamp(min=0, max=n_props - 1)  # [H_q]

    gather_idx = best_p_idx.view(1, h_q, 1).expand(1, h_q, l_max)
    beta_final = all_betas.gather(0, gather_idx).squeeze(0)
    bias_final = all_biases.gather(0, gather_idx).squeeze(0)

    # Paranoid tensorized rollback guard against incumbent (NEVER regress; under "reject", transactionally
    # reject ALL proposals if ANY incumbent entry violates tighter requested bounds, R2-B4!)
    final_mse_h = _val_mse_per_head(beta_final, bias_final)
    keep_new = torch.isfinite(final_mse_h) & (final_mse_h <= inc_mse_h) & (best_p_idx != 0)
    if incumbent_oob_policy == "reject":
        keep_new = keep_new & bounds_compatible
    beta_out = torch.where(keep_new.unsqueeze(-1), beta_final, work_inc_beta)
    bias_out = torch.where(keep_new.unsqueeze(-1), bias_final, work_inc_bias)
    final_mse_out = torch.where(keep_new, final_mse_h, inc_mse_h)
    selected_idx_out = torch.where(keep_new, best_p_idx, torch.zeros_like(best_p_idx))
    output_within_bounds = (
        torch.isfinite(beta_out) & (beta_out >= b_lo_r) & (beta_out <= b_hi_r)
    ).all() & (
        torch.isfinite(bias_out) & (bias_out >= o_lo_r) & (bias_out <= o_hi_r)
    ).all()

    return beta_out, bias_out, {
        "baseline_val_mse": inc_mse_h.mean(),
        "final_val_mse": final_mse_out.mean(),
        "per_head_baseline_val_mse": inc_mse_h,
        "per_head_final_val_mse": final_mse_out,
        "per_head_accepted": keep_new,
        "per_head_selected_idx": selected_idx_out,
        "bounds_compatible": bounds_compatible,
        "per_head_bounds_incompatible": per_head_bounds_incompat,
        "output_within_bounds": output_within_bounds,
        "incumbent_oob_policy": str(incumbent_oob_policy),
        "proposal_names": list(all_prop_names),
        "proposal_mean_val_mse": {nm: cand_mses_list[i].mean() for i, nm in enumerate(all_prop_names)},
        "zero_backprop_verified": True,
    }


# ============================================================================
# SECTION 6: Standalone nn.Module (`SubquadraticDyadicGroupedPagedAttention`)
# ============================================================================


def _is_symbolic_or_meta(t: torch.Tensor) -> bool:
    """Return True for `meta` or `FakeTensor` without triggering deprecated `data_ptr()` warnings."""
    if t.is_meta:
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor  # noqa: PLC0415
        if isinstance(t, FakeTensor):
            return True
    except Exception:
        pass
    return False


def _has_overlapping_stride(t: torch.Tensor) -> bool:
    """Detect internal element-address self-overlap (zero strides, `unfold` `(1, 1)`, negative/aliased strides).

    Pure metadata (ZERO tensor ops; safe on CPU, CUDA, `meta`, and `FakeTensor`, `R2-B2`)."""
    if t.numel() <= 1:
        return False
    dims: list[tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        if sz <= 1:
            continue
        ast = abs(int(st))
        if ast == 0:
            return True
        dims.append((ast, int(sz)))
    dims.sort(key=lambda pair: pair[0])
    max_reach = 0
    for ast, sz in dims:
        if ast <= max_reach:
            return True
        max_reach += (sz - 1) * ast
    return False


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Compute exact inclusive-exclusive `[lo, hi)` byte span relative to `t.untyped_storage()`."""
    es = int(t.element_size())
    off = int(t.storage_offset())
    min_el = off
    max_el = off
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st)
            if span < 0:
                min_el += span
            else:
                max_el += span
    return min_el * es, (max_el + 1) * es


def _tensors_share_storage_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Detect whether two tensors share overlapping byte ranges in storage (`R2-B2`).

    Pure metadata — ZERO tensor ops, zero `FakeTensor.data_ptr()` warnings."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if a is b:
        return True
    sa = a.untyped_storage()
    sb = b.untyped_storage()
    if _is_symbolic_or_meta(a) or _is_symbolic_or_meta(b):
        if int(sa._cdata) != int(sb._cdata):
            return False
        a_lo, a_hi = _tensor_byte_span(a)
        b_lo, b_hi = _tensor_byte_span(b)
        return a_lo < b_hi and b_lo < a_hi
    pa = int(sa.data_ptr())
    pb = int(sb.data_ptr())
    if pa == 0 or pb == 0:
        return int(sa._cdata) == int(sb._cdata)
    a_lo, a_hi = _tensor_byte_span(a)
    b_lo, b_hi = _tensor_byte_span(b)
    return (pa + a_lo) < (pb + b_hi) and (pb + b_lo) < (pa + a_hi)


class SubquadraticDyadicGroupedPagedAttention(nn.Module):
    """Standalone Chord v7.3 Subquadratic Dyadic Grouped-Paged Attention module.

    Stores protected `>= FP32` per-(head, level) calibration buffers (`dyadic_beta`, `dyadic_bias`)
    and directional promotion bank (`dir_bank`) immune to `.to(bfloat16)` / `.half()` / `_apply`
    downcasting and malformed `load_state_dict` (`B3`), with zero quadratic masks (`rem_mask`, `sink_mask`).
    """

    _PROTECTED_BUFFERS: tuple[str, ...] = ("dyadic_beta", "dyadic_bias", "dir_bank")

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        cfg: SubquadraticDyadicConfig | None = None,
        *,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if num_q_heads <= 0 or num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
            raise ValueError(f"Invalid GQA head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {head_dim}")
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.cfg = cfg if cfg is not None else SubquadraticDyadicConfig()
        if self.cfg.num_dir_inv > 0 and self.cfg.rotary_dim >= self.head_dim:
            raise ValueError(
                f"cfg.num_dir_inv={self.cfg.num_dir_inv} requires head_dim ({self.head_dim}) > rotary_dim ({self.cfg.rotary_dim})"
            )

        self.register_buffer(
            "dyadic_beta",
            torch.ones((self.num_q_heads, self.cfg.max_levels), device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "dyadic_bias",
            torch.zeros((self.num_q_heads, self.cfg.max_levels), device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "dir_bank",
            _default_direction_bank(self.num_kv_heads, self.head_dim, self.cfg, device=device, dtype=torch.float32),
            persistent=True,
        )
        self._caller_strict: bool | None = None

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Preserve public `strict=False` partial-load semantics alongside atomic `strict=True`
        rejection (`R3-B1`) — PyTorch 2.x hardcodes `strict=True` inside `nn.Module.load_state_dict`'s
        internal recursion, so we record the caller's actual `strict` flag cleanly."""
        prev = self._caller_strict
        self._caller_strict = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            self._caller_strict = prev

    def _validate_live_protected_storage(self, names: tuple[str, ...]) -> None:
        """Verify live protected destinations are writable (non-inference), `>= FP32`,
        non-self-overlapping, and pairwise storage-disjoint (`R2-B2`, `R3-B2`)."""
        live: list[tuple[str, torch.Tensor]] = []
        for name in names:
            dst = self._buffers.get(name)
            if (not isinstance(dst, torch.Tensor)) or (not dst.is_floating_point()) or dst.element_size() < 4:
                raise RuntimeError(f"Destination buffer {name!r} must be >= FP32 floating tensor")
            if dst.is_inference():
                raise RuntimeError(
                    f"Destination buffer {name!r} is an immutable inference tensor; "
                    "replace with a writable clone or load with assign=True"
                )
            if _has_overlapping_stride(dst):
                raise RuntimeError(f"Destination buffer {name!r} has overlapping strided storage")
            live.append((name, dst))
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                if _tensors_share_storage_overlap(live[i][1], live[j][1]):
                    raise RuntimeError(
                        f"Destination buffers {live[i][0]!r} and {live[j][0]!r} share overlapping storage"
                    )

    def _apply(self, fn: Any, recurse: bool = True) -> SubquadraticDyadicGroupedPagedAttention:
        """Protect `dyadic_beta`, `dyadic_bias`, and `dir_bank` from `< FP32` downcasting,
        FP64->FP32 cast overflow, and partial conversion exceptions during `.to()` / `.half()` /
        `_apply` while allowing `.double()` and device moves (`B3`, `R2-B1`)."""
        all_orig_bufs = dict(self._buffers)
        all_orig_params = dict(self._parameters)
        orig_bufs = {
            name: all_orig_bufs[name]
            for name in self._PROTECTED_BUFFERS
            if isinstance(all_orig_bufs.get(name), torch.Tensor)
        }
        orig_req = {name: bool(t.requires_grad) for name, t in orig_bufs.items()}
        try:
            for name, t in orig_bufs.items():
                if t.requires_grad:
                    self._buffers[name] = t.detach()
            super()._apply(fn, recurse=recurse)
            staged: dict[str, torch.Tensor] = {}
            for name, orig in orig_bufs.items():
                cur = self._buffers.get(name)
                if isinstance(cur, torch.Tensor):
                    if cur.is_floating_point() and cur.element_size() < 4:
                        keep_dtype = torch.float64 if orig.dtype == torch.float64 else torch.float32
                        if orig.device == cur.device and orig.dtype == keep_dtype:
                            cur = orig.detach().clone()
                        else:
                            cur = orig.detach().to(device=cur.device, dtype=keep_dtype)
                    elif (
                        orig.is_floating_point()
                        and cur.is_floating_point()
                        and orig.element_size() > cur.element_size()
                        and (not _is_symbolic_or_meta(orig))
                        and (not _is_symbolic_or_meta(cur))
                    ):
                        if bool(torch.isfinite(orig.detach()).all().item()) and (
                            not bool(torch.isfinite(cur.detach()).all().item())
                        ):
                            raise ValueError(
                                f'Protected buffer "{name}" overflowed to non-finite when cast from '
                                f"{orig.dtype} to {cur.dtype}."
                            )
                        if not cur.is_leaf:
                            cur = cur.detach().clone()
                    elif not cur.is_leaf:
                        cur = cur.detach().clone()
                    if orig_req[name]:
                        cur = cur.detach().requires_grad_(True)
                    staged[name] = cur
            for name, buf in staged.items():
                self._buffers[name] = buf
        except Exception:
            self._buffers.clear()
            self._buffers.update(all_orig_bufs)
            self._parameters.clear()
            self._parameters.update(all_orig_params)
            raise
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """100% pre-staged, fail-closed transactional checkpoint loader protecting `dyadic_beta`,
        `dyadic_bias`, and `dir_bank` against missing/unexpected strict keys (including dotted
        prefixes), nonfinite values, `< FP32` under `assign=True`, cast-overflow, internal stride
        overlap (`unfold`/zero-stride), cross-buffer storage aliasing, immutable inference destinations,
        and `requires_grad`/noncontiguous rotary cleanup (`B3`, `R2-B1`, `R2-B2`, `R3-B1`, `R3-B2`).

        Executes registered `_load_state_dict_pre_hooks`, preserves public `strict=False` partial
        loads (both standalone and nested inside containers), and NEVER mutates any live buffer,
        version counter, storage, or `requires_grad` on ANY preflight/strict failure path."""
        pre_err_before_hooks = len(error_msgs)
        for hook in self._load_state_dict_pre_hooks.values():
            hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

        # Determine true caller strictness (PyTorch 2.x passes strict=True into _load_from_state_dict
        # even when caller called load_state_dict(..., strict=False), both standalone and nested!)
        eff_strict = bool(strict)
        if self._caller_strict is not None:
            eff_strict = self._caller_strict
        else:
            frame = inspect.currentframe()
            try:
                cur_f = frame.f_back if frame is not None else None
                for _ in range(12):
                    if cur_f is None:
                        break
                    if cur_f.f_code.co_name == "load_state_dict" and "strict" in cur_f.f_locals:
                        if isinstance(cur_f.f_locals["strict"], bool):
                            eff_strict = cur_f.f_locals["strict"]
                            break
                    cur_f = cur_f.f_back
            finally:
                del frame

        assign_flag = bool(local_metadata.get("assign_to_params_buffers", False))
        persistent_names = [
            n for n, v in self._buffers.items() if (n not in self._non_persistent_buffers_set) and (v is not None)
        ]
        param_names = [n for n, v in self._parameters.items() if v is not None]
        local_valid_names = set(persistent_names) | set(param_names)
        local_missing = [prefix + n for n in (*param_names, *persistent_names) if (prefix + n) not in state_dict]
        local_unexpected: list[str] = []
        extra_state_key = prefix + getattr(nn.modules.module, "_EXTRA_STATE_KEY_SUFFIX", "_extra_state")
        if strict:
            for k_s in state_dict.keys():
                if k_s.startswith(prefix) and k_s != extra_state_key:
                    parts = k_s[len(prefix) :].split(".", 1)
                    if len(parts) > 1:
                        if parts[0] not in self._modules:
                            local_unexpected.append(k_s)
                    elif parts[0] not in local_valid_names:
                        local_unexpected.append(k_s)

        local_errors: list[str] = []
        staged: dict[str, torch.Tensor] = {}

        # Pre-validate live destinations (including inference-tensor writability!) BEFORE any live copy (`R3-B2`)
        if not assign_flag:
            live_dests: list[tuple[str, torch.Tensor]] = []
            for name in self._PROTECTED_BUFFERS:
                cur_buf = self._buffers.get(name)
                if isinstance(cur_buf, torch.Tensor):
                    if (not cur_buf.is_floating_point()) or cur_buf.element_size() < 4:
                        local_errors.append(
                            f'Live protected buffer "{prefix + name}" must be >= FP32 floating tensor, got {cur_buf.dtype}.'
                        )
                    elif cur_buf.is_inference() and (prefix + name) in state_dict:
                        local_errors.append(
                            f'Live protected buffer "{prefix + name}" is an immutable inference tensor '
                            "and cannot be copied into under assign=False."
                        )
                    elif _has_overlapping_stride(cur_buf):
                        local_errors.append(
                            f'Live protected buffer "{prefix + name}" has overlapping strided storage.'
                        )
                    live_dests.append((name, cur_buf))
            for i in range(len(live_dests)):
                for j in range(i + 1, len(live_dests)):
                    if _tensors_share_storage_overlap(live_dests[i][1], live_dests[j][1]):
                        local_errors.append(
                            f'Live protected buffers "{prefix + live_dests[i][0]}" and '
                            f'"{prefix + live_dests[j][0]}" share overlapping storage.'
                        )

        # Pre-validate & stage EVERY present protected buffer BEFORE mutating any live state!
        for name in self._PROTECTED_BUFFERS:
            key = prefix + name
            if key not in state_dict:
                continue
            cur_buf = self._buffers.get(name)
            val = state_dict[key]
            if not isinstance(val, torch.Tensor):
                local_errors.append(f'Protected buffer "{key}" must be a Tensor, got {type(val).__name__}.')
                continue
            if not isinstance(cur_buf, torch.Tensor):
                local_errors.append(f'Destination protected buffer "{key}" is missing.')
                continue
            if not val.is_floating_point():
                local_errors.append(f'Protected buffer "{key}" must be floating-point, got {val.dtype}.')
                continue
            if val.shape != cur_buf.shape:
                local_errors.append(
                    f'size mismatch for {key}: copying a param with shape {tuple(val.shape)} '
                    f"from checkpoint, the shape in current model is {tuple(cur_buf.shape)}."
                )
                continue
            if (not val.is_meta) and (not bool(torch.isfinite(val.detach()).all().item())):
                local_errors.append(f'Protected buffer "{key}" contains nonfinite (NaN/Inf) entries.')
                continue

            if assign_flag:
                if val.element_size() < 4:
                    local_errors.append(
                        f'Protected buffer "{key}" must be >= FP32 under assign=True, got {val.dtype}.'
                    )
                    continue
                if _has_overlapping_stride(val):
                    local_errors.append(
                        f'Protected buffer "{key}" has overlapping strided storage under assign=True.'
                    )
                    continue
                cand = val
                if name == "dir_bank" and self.cfg.num_dir_inv > 0 and self.cfg.rotary_dim > 0 and (not val.is_meta):
                    rot_end = min(self.cfg.rotary_dim, self.head_dim)
                    c_idx = torch.arange(self.cfg.k_dir, device=val.device, dtype=torch.long).view(1, self.cfg.k_dir, 1)
                    d_idx = torch.arange(self.head_dim, device=val.device, dtype=torch.long).view(1, 1, self.head_dim)
                    in_rot = (c_idx < self.cfg.num_dir_inv) & (d_idx < rot_end)
                    val_det = val.detach()
                    has_rot_nz = bool(torch.where(in_rot, val_det, torch.zeros_like(val_det)).ne(0.0).any().item())
                    if has_rot_nz:
                        # Out-of-place non-inference masked copy: works for noncontiguous/transposed,
                        # requires_grad=True, AND when load_state_dict runs inside torch.inference_mode() (`R3-B2`)!
                        with torch.inference_mode(False), torch.no_grad():
                            src_norm = val_det.clone() if val_det.is_inference() else val_det
                            in_rot_norm = in_rot.clone() if in_rot.is_inference() else in_rot
                            masked = torch.where(in_rot_norm, torch.zeros_like(src_norm), src_norm).contiguous()
                        if val.requires_grad:
                            masked = masked.detach().requires_grad_(True)
                        cand = masked
                staged[name] = cand
            else:
                if cur_buf.is_meta:
                    staged[name] = val
                elif val.is_meta:
                    local_errors.append(f'Cannot copy meta tensor into concrete protected buffer "{key}".')
                    continue
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        val_norm = val.detach().clone() if val.is_inference() else val.detach()
                        casted = val_norm.to(device=cur_buf.device, dtype=cur_buf.dtype).clone()
                    if not bool(torch.isfinite(casted).all().item()):
                        local_errors.append(
                            f'Protected buffer "{key}" overflows to nonfinite when cast from '
                            f"{val.dtype} to {cur_buf.dtype}."
                        )
                        continue
                    if name == "dir_bank" and self.cfg.num_dir_inv > 0 and self.cfg.rotary_dim > 0:
                        with torch.inference_mode(False), torch.no_grad():
                            rot_end = min(self.cfg.rotary_dim, self.head_dim)
                            c_idx = torch.arange(self.cfg.k_dir, device=casted.device, dtype=torch.long).view(
                                1, self.cfg.k_dir, 1
                            )
                            d_idx = torch.arange(self.head_dim, device=casted.device, dtype=torch.long).view(
                                1, 1, self.head_dim
                            )
                            in_rot = (c_idx < self.cfg.num_dir_inv) & (d_idx < rot_end)
                            casted = torch.where(in_rot, torch.zeros_like(casted), casted)
                    staged[name] = casted

        # Pairwise cross-buffer storage disjointness check under assign=True (`R2-B2`)
        if assign_flag:
            final_prot: list[tuple[str, torch.Tensor]] = []
            for name in self._PROTECTED_BUFFERS:
                cand_t = staged.get(name, self._buffers.get(name))
                if isinstance(cand_t, torch.Tensor):
                    final_prot.append((name, cand_t))
            for i in range(len(final_prot)):
                for j in range(i + 1, len(final_prot)):
                    if _tensors_share_storage_overlap(final_prot[i][1], final_prot[j][1]):
                        local_errors.append(
                            f'Protected buffers "{prefix + final_prot[i][0]}" and '
                            f'"{prefix + final_prot[j][0]}" share overlapping storage under assign=True.'
                        )

        # Atomic abort on ANY pre-hook error, validation error, OR strict-mode missing/unexpected keys (`R3-B1`)!
        hook_errored = len(error_msgs) > pre_err_before_hooks
        if local_errors or hook_errored or (eff_strict and (local_missing or local_unexpected)):
            missing_keys.extend(local_missing)
            unexpected_keys.extend(local_unexpected)
            error_msgs.extend(local_errors)
            return

        # Handle any extra non-protected subclass params/buffers (without re-running pre-hooks!)
        extra_names = [n for n in (*param_names, *persistent_names) if n not in self._PROTECTED_BUFFERS]
        if extra_names:
            pre_err = len(error_msgs)
            prot_keys = {prefix + n for n in self._PROTECTED_BUFFERS}
            extra_sd = {k_s: v_s for k_s, v_s in state_dict.items() if k_s not in prot_keys}
            saved_pre_hooks = self._load_state_dict_pre_hooks
            self._load_state_dict_pre_hooks = type(saved_pre_hooks)()
            try:
                super()._load_from_state_dict(
                    extra_sd, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
                )
            finally:
                self._load_state_dict_pre_hooks = saved_pre_hooks
            for pk in prot_keys:
                if pk in missing_keys and pk in state_dict:
                    missing_keys.remove(pk)
            if len(error_msgs) > pre_err:
                return
        else:
            missing_keys.extend(local_missing)
            unexpected_keys.extend(local_unexpected)

        # Commit phase (transactional with rollback on unexpected runtime error)
        if assign_flag:
            orig_refs = {name: self._buffers[name] for name in staged}
            try:
                for name, st_val in staged.items():
                    self._buffers[name] = st_val
            except Exception:
                for name, bk_ref in orig_refs.items():
                    self._buffers[name] = bk_ref
                raise
        else:
            orig_clones = {
                name: self._buffers[name].detach().clone()
                for name in staged
                if isinstance(self._buffers.get(name), torch.Tensor) and (not self._buffers[name].is_meta)
            }
            try:
                with torch.no_grad():
                    for name, st_val in staged.items():
                        dst = self._buffers.get(name)
                        if isinstance(dst, torch.Tensor) and (not dst.is_meta):
                            dst.copy_(st_val)
            except Exception:
                with torch.no_grad():
                    for name, bk_val in orig_clones.items():
                        dst = self._buffers.get(name)
                        if isinstance(dst, torch.Tensor) and (not dst.is_meta):
                            dst.copy_(bk_val)
                raise

    @torch.no_grad()
    def set_calibration_buffers(
        self,
        beta: torch.Tensor,
        bias: torch.Tensor,
        *,
        check_finite_host: bool = True,
    ) -> None:
        """Transactionally install validated `>= FP32` finite `[H_q, L_max]` calibration buffers
        (pre-validates internal/cross-buffer storage disjointness, clones staged sources to defeat
        self/swap aliasing, and rolls back cleanly on any error, `B7`, `R2-B2`)."""
        exp_shape = (self.num_q_heads, self.cfg.max_levels)
        for name, t in (("dyadic_beta", beta), ("dyadic_bias", bias)):
            if (not isinstance(t, torch.Tensor)) or (not t.is_floating_point()) or t.element_size() < 4:
                raise ValueError(f"{name} must be >= FP32 floating tensor, got {getattr(t, 'dtype', type(t))}")
            if tuple(t.shape) != exp_shape:
                raise ValueError(f"{name} shape mismatch: {tuple(t.shape)} vs {exp_shape}")
            if check_finite_host and (not bool(torch.isfinite(t).all().item())):
                raise ValueError(f"{name} contains non-finite values")
        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        for name, dst in (("dyadic_beta", self.dyadic_beta), ("dyadic_bias", self.dyadic_bias)):
            if tuple(dst.shape) != exp_shape:
                raise RuntimeError(f"Destination buffer {name!r} shape mismatch: {tuple(dst.shape)} vs {exp_shape}")
        # Always `.clone()` staged sources so swapped `set_calibration_buffers(mod.dyadic_bias, mod.dyadic_beta)` never aliases!
        new_beta = beta.detach().to(device=self.dyadic_beta.device, dtype=self.dyadic_beta.dtype).clone()
        new_bias = bias.detach().to(device=self.dyadic_bias.device, dtype=self.dyadic_bias.dtype).clone()
        if check_finite_host:
            if not bool(torch.isfinite(new_beta).all().item()):
                raise ValueError("dyadic_beta overflowed to non-finite upon cast")
            if not bool(torch.isfinite(new_bias).all().item()):
                raise ValueError("dyadic_bias overflowed to non-finite upon cast")
        old_beta = self.dyadic_beta.detach().clone()
        old_bias = self.dyadic_bias.detach().clone()
        try:
            self.dyadic_beta.copy_(new_beta)
            self.dyadic_bias.copy_(new_bias)
        except Exception:
            self.dyadic_beta.copy_(old_beta)
            self.dyadic_bias.copy_(old_bias)
            raise

    @torch.no_grad()
    def set_direction_bank(
        self,
        bank: torch.Tensor,
        *,
        check_finite_host: bool = True,
    ) -> None:
        """Transactionally install validated `>= FP32` finite `[H_k, K_dir, d_k]` directional bank
        (enforcing exact `0` on `[0 : rotary_dim]` for invariant-band directions via `torch.where`,
        with full storage-disjointness validation and exception rollback, `R2-B2`)."""
        exp_shape = (self.num_kv_heads, self.cfg.k_dir, self.head_dim)
        if (not isinstance(bank, torch.Tensor)) or (not bank.is_floating_point()) or bank.element_size() < 4:
            raise ValueError(f"dir_bank must be >= FP32 floating tensor, got {getattr(bank, 'dtype', type(bank))}")
        if tuple(bank.shape) != exp_shape:
            raise ValueError(f"dir_bank shape mismatch: {tuple(bank.shape)} vs {exp_shape}")
        if check_finite_host and (not bool(torch.isfinite(bank).all().item())):
            raise ValueError("dir_bank contains non-finite values")
        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        if tuple(self.dir_bank.shape) != exp_shape:
            raise RuntimeError(
                f"Destination buffer 'dir_bank' shape mismatch: {tuple(self.dir_bank.shape)} vs {exp_shape}"
            )
        cleaned = bank.detach().to(device=self.dir_bank.device, dtype=self.dir_bank.dtype).clone()
        if self.cfg.num_dir_inv > 0 and self.cfg.rotary_dim > 0:
            rot_end = min(self.cfg.rotary_dim, self.head_dim)
            c_idx = torch.arange(self.cfg.k_dir, device=cleaned.device, dtype=torch.long).view(1, self.cfg.k_dir, 1)
            d_idx = torch.arange(self.head_dim, device=cleaned.device, dtype=torch.long).view(1, 1, self.head_dim)
            in_rot = (c_idx < self.cfg.num_dir_inv) & (d_idx < rot_end)
            cleaned = torch.where(in_rot, torch.zeros_like(cleaned), cleaned)
        if check_finite_host and (not bool(torch.isfinite(cleaned).all().item())):
            raise ValueError("dir_bank overflowed to non-finite upon cast")
        old_bank = self.dir_bank.detach().clone()
        try:
            self.dir_bank.copy_(cleaned)
        except Exception:
            self.dir_bank.copy_(old_bank)
            raise

    @torch.no_grad()
    def fit_direction_bank(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        n_cand_per_band: int = 8,
        kmeans_iters: int = 12,
        max_events: int = 256,
    ) -> dict[str, Any]:
        """Run offline 100%-GPU `C(8, 4)^2` directional basis selection and install `dir_bank`
        with ZERO host syncs (`B9`, `R2-B2`, `R2-B5`)."""
        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        bank, diag = select_dyadic_direction_bank(
            queries,
            keys,
            cfg=self.cfg,
            doc_ids=doc_ids,
            n_cand_per_band=n_cand_per_band,
            kmeans_iters=kmeans_iters,
            max_events=max_events,
        )
        self.set_direction_bank(bank, check_finite_host=False)
        return diag

    @torch.no_grad()
    def fit_calibration(
        self,
        q_train: torch.Tensor,
        k_train: torch.Tensor,
        v_train: torch.Tensor,
        *,
        q_val: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
        doc_ids_train: torch.Tensor | None = None,
        doc_ids_val: torch.Tensor | None = None,
        ridge: float = 1.0e-2,
        beta_bounds: tuple[float, float] = (0.5, 2.0),
        bias_bounds: tuple[float, float] = (-2.0, 2.0),
        max_train_queries: int = 256,
        min_relative_improvement: float = 1.0e-5,
        incumbent_oob_policy: Literal["reject", "project", "raise"] = "reject",
    ) -> dict[str, Any]:
        """Incumbent-aware, transactional held-out-MSE-gated calibration with ZERO host syncs
        under `'reject'`/`'project'` (`B7`, `B8`, `B9`, `R2-B2`, `R2-B3`, `R2-B4`, `R2-B5`)."""
        # Pre-validate destinations BEFORE fitting so overlapping/aliased buffers fail cleanly!
        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        beta_new, bias_new, diag = fit_dyadic_level_calibration(
            q_train,
            k_train,
            v_train,
            q_val=q_val,
            k_val=k_val,
            v_val=v_val,
            dir_bank=self.dir_bank,
            cfg=self.cfg,
            doc_ids_train=doc_ids_train,
            doc_ids_val=doc_ids_val,
            init_beta=self.dyadic_beta,
            init_bias=self.dyadic_bias,
            ridge=ridge,
            beta_bounds=beta_bounds,
            bias_bounds=bias_bounds,
            max_train_queries=max_train_queries,
            min_relative_improvement=min_relative_improvement,
            incumbent_oob_policy=incumbent_oob_policy,
        )
        self.set_calibration_buffers(beta_new, bias_new, check_finite_host=False)
        return diag

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
        need_cert: bool = False,
        page_open_tol: float | None = None,
        sync_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return subquadratic_dyadic_attention(
            q,
            k,
            v,
            self.dyadic_beta,
            self.dyadic_bias,
            self.dir_bank,
            self.cfg,
            doc_ids=doc_ids,
            seg_ids=seg_ids,
            need_cert=need_cert,
            page_open_tol=page_open_tol,
            sync_diagnostics=sync_diagnostics,
        )


# ============================================================================
# SECTION 7: Independent CPU Reference Oracle & Comprehensive Self-Test
# ============================================================================


def dyadic_partition_reference_cpu(
    seg_start_val: int,
    t: int,
    cfg: SubquadraticDyadicConfig,
) -> tuple[list[int], list[tuple[int, int, int]], list[int]]:
    """Independent scalar reference implementing `Chord/SubquadraticGroupedPagedV73.lean`'s
    exact causal partition of `[seg_start, t]` into `(sinks, remote_nodes(start, width, lvl), locals)`."""
    m = t - seg_start_val + 1
    n_sinks = min(cfg.sink_tokens, max(0, m - cfg.window_size))
    n_pages = max(0, m - (cfg.window_size + cfg.sink_tokens)) // cfg.page_size
    rem_end = seg_start_val + n_sinks + cfg.page_size * n_pages
    sinks = list(range(seg_start_val, seg_start_val + n_sinks))
    remotes: list[tuple[int, int, int]] = []
    n_cur = n_pages
    lvl = 0
    while n_cur > 0:
        w = cfg.page_size << lvl
        older = max(0, n_cur - 2) // 2
        for j in range(2 * older, n_cur):
            remotes.append((seg_start_val + cfg.sink_tokens + j * w, w, lvl))
        n_cur = older
        lvl += 1
    locals_idx = list(range(rem_end, t + 1))
    return sinks, remotes, locals_idx


@torch.no_grad()
def _expanded_token_oracle_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dyadic_beta: torch.Tensor,
    dyadic_bias: torch.Tensor,
    dir_bank: torch.Tensor,
    doc_ids: torch.Tensor | None,
    cfg: SubquadraticDyadicConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 token-level scalar oracle computing:
      - `y_grouped_oracle`: exact real-arithmetic grouped output following the Lean partition
        and hierarchical promotion tree (built independently with Python sets/lists),
      - `y_dense_oracle`: exact causal same-document dense softmax attention in FP64.
    """
    bsz, seqlen, h_q, d_k = q.shape
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    scale = 1.0 / math.sqrt(float(d_k))
    qd = q.detach().to(device="cpu", dtype=torch.float64)
    kd = k.detach().to(device="cpu", dtype=torch.float64)
    vd = v.detach().to(device="cpu", dtype=torch.float64)
    bd = dyadic_beta.detach().to(device="cpu", dtype=torch.float64)
    od = dyadic_bias.detach().to(device="cpu", dtype=torch.float64)
    db = dir_bank.detach().to(device="cpu", dtype=torch.float64).clone()
    if cfg.num_dir_inv > 0 and cfg.rotary_dim > 0:
        db[:, : cfg.num_dir_inv, : min(cfg.rotary_dim, d_k)] = 0.0

    seg_start, _seg_end, _ = compute_segment_bounds(
        doc_ids.detach().cpu() if doc_ids is not None else None, bsz, seqlen, torch.device("cpu")
    )

    y_grp = torch.zeros((bsz, seqlen, h_q, d_v), dtype=torch.float64)
    y_den = torch.zeros((bsz, seqlen, h_q, d_v), dtype=torch.float64)

    for b in range(bsz):
        # Cache promoted sets per `(h_k, start, width)` with exact recursive tree policy
        prom_cache: dict[tuple[int, int, int], list[int]] = {}
        prio_cache: dict[tuple[int, int], list[float]] = {}

        def _leaf_prios(hk: int, leaf_start: int) -> None:
            pts = list(range(leaf_start, leaf_start + cfg.page_size))
            kl = kd[b, leaf_start : leaf_start + cfg.page_size, hk, :]  # [P, d_k]
            k_ref = kl[:1, :]
            dc = (kl - k_ref) - (kl - k_ref).mean(dim=0, keepdim=True)
            f0 = (dc * dc).sum(dim=-1).tolist()
            fdir = (kl @ db[hk].transpose(0, 1)).tolist() if cfg.k_dir > 0 else [[] for _ in pts]
            for idx_i, pos_i in enumerate(pts):
                ch: list[float] = []
                if cfg.use_centered_outlier:
                    ch.append(float(f0[idx_i]))
                ch.extend(float(x) for x in fdir[idx_i])
                prio_cache[(hk, pos_i)] = ch

        def _pick_node(hk: int, start: int, width: int) -> list[int]:
            key = (hk, start, width)
            if key in prom_cache:
                return prom_cache[key]
            if width == cfg.page_size:
                _leaf_prios(hk, start)
                cands = list(range(start, start + width))
            else:
                half = width // 2
                cands = _pick_node(hk, start, half) + _pick_node(hk, start + half, half)
            if cfg.k_total == 0:
                prom_cache[key] = []
                return []
            winners: set[int] = set()
            for ch_i in range(cfg.k_total):
                best_p = cands[0]
                best_v = prio_cache[(hk, best_p)][ch_i]
                for p_i in cands[1:]:
                    v_i = prio_cache[(hk, p_i)][ch_i]
                    if v_i > best_v:
                        best_v = v_i
                        best_p = p_i
                winners.add(best_p)
            chosen = sorted(winners)
            for p_i in cands:
                if len(chosen) >= cfg.k_total:
                    break
                if p_i not in winners:
                    chosen.append(p_i)
            chosen.sort()
            prom_cache[key] = chosen
            return chosen

        for t in range(seqlen):
            s = int(seg_start[b, t].item())
            sinks, remotes, locals_idx = dyadic_partition_reference_cpu(s, t, cfg)
            # Verify exact disjoint coverage of [s, t]
            covered: list[int] = list(sinks) + list(locals_idx)
            for st_r, w_r, _lv in remotes:
                covered.extend(range(st_r, st_r + w_r))
            assert sorted(covered) == list(range(s, t + 1)), (
                f"Partition mismatch at b={b}, t={t}, s={s}: covered {len(covered)} vs {t - s + 1}"
            )

            for hq in range(h_q):
                hk = hq // (h_q // h_k)
                hv = hq // (h_q // h_v)
                q_sc = qd[b, t, hq, :] * scale

                # Dense oracle over [s, t]
                k_all = kd[b, s : t + 1, hk, :]
                v_all = vd[b, s : t + 1, hv, :]
                sc_den = k_all @ q_sc
                w_den = torch.softmax(sc_den, dim=0)
                y_den[b, t, hq] = w_den @ v_all

                # Determine active remote nodes (static_dyadic or independent Python top-down beam_dyadic!)
                if cfg.routing_mode == "beam_dyadic" and cfg.beam_width > 0 and remotes:
                    max_lv = max(lv for _, _, lv in remotes)
                    by_lv: dict[int, list[tuple[int, int, int]]] = {lv_i: [] for lv_i in range(max_lv + 1)}
                    for node_r in remotes:
                        by_lv[node_r[2]].append(node_r)
                    # Maintain exact frontier slot ordering matching `_compute_beam_dyadic_nodes_for_chunk`:
                    # `carry = [left_0..left_{B-1}, right_0..right_{B-1}]` + `static_cut_at_lvl`
                    carry_slots: list[tuple[int, int, int] | None] = [None] * (2 * cfg.beam_width)
                    active_remotes: list[tuple[int, int, int]] = []
                    for lv_i in range(max_lv, -1, -1):
                        st_lv = by_lv[lv_i]
                        st_slots: list[tuple[int, int, int] | None] = [
                            st_lv[r_i] if r_i < len(st_lv) else None for r_i in range(3)
                        ]
                        frontier = carry_slots + st_slots
                        if lv_i == 0:
                            active_remotes.extend(nd for nd in frontier if nd is not None)
                            break
                        # Score valid frontier slots by exact residual-centroid logit `<q_sc, k_res>`
                        f_scores: list[float] = []
                        for nd in frontier:
                            if nd is None:
                                f_scores.append(float("-inf"))
                            else:
                                st_n, w_n, _ = nd
                                p_n = set(_pick_node(hk, st_n, w_n))
                                r_idx = [i for i in range(st_n, st_n + w_n) if i not in p_n]
                                k_rm = kd[b, r_idx, hk].mean(dim=0)
                                f_scores.append(float((q_sc @ k_rm).item()))
                        rem_s = [i for i, nd in enumerate(frontier) if nd is not None]
                        split_slots: list[int] = []
                        for _ in range(cfg.beam_width):
                            if not rem_s:
                                break
                            best_s = rem_s[0]
                            best_sc = f_scores[best_s]
                            for s_i in rem_s[1:]:
                                if f_scores[s_i] > best_sc:
                                    best_sc = f_scores[s_i]
                                    best_s = s_i
                            split_slots.append(best_s)
                            rem_s.remove(best_s)
                        split_set = set(split_slots)
                        for s_i, nd in enumerate(frontier):
                            if nd is not None and s_i not in split_set:
                                active_remotes.append(nd)
                        next_left: list[tuple[int, int, int] | None] = []
                        next_right: list[tuple[int, int, int] | None] = []
                        for b_i in range(cfg.beam_width):
                            if b_i < len(split_slots):
                                nd_p = frontier[split_slots[b_i]]
                                assert nd_p is not None
                                st_p, w_p, lv_p = nd_p
                                half_p = w_p // 2
                                next_left.append((st_p, half_p, lv_p - 1))
                                next_right.append((st_p + half_p, half_p, lv_p - 1))
                            else:
                                next_left.append(None)
                                next_right.append(None)
                        carry_slots = next_left + next_right
                    # Verify beam_dyadic preserves EXACT disjoint Cover of [s, t] for EVERY (b, t, h_q)!
                    cov_beam = list(sinks) + list(locals_idx)
                    for st_r, w_r, _lv in active_remotes:
                        cov_beam.extend(range(st_r, st_r + w_r))
                    assert sorted(cov_beam) == list(range(s, t + 1)), (
                        f"beam_dyadic disjoint Cover violated at b={b}, t={t}, hq={hq}"
                    )
                else:
                    active_remotes = remotes

                # Expanded token-level grouped oracle
                group_scores: list[float] = []
                group_mults: list[float] = []
                group_vals: list[torch.Tensor] = []

                for i_tok in sinks + locals_idx:
                    group_scores.append(float((q_sc @ kd[b, i_tok, hk]).item()))
                    group_mults.append(1.0)
                    group_vals.append(vd[b, i_tok, hv])

                for st_r, w_r, lv in active_remotes:
                    prom = _pick_node(hk, st_r, w_r)
                    prom_set = set(prom)
                    res_toks = [i for i in range(st_r, st_r + w_r) if i not in prom_set]
                    assert len(prom) == cfg.k_total and len(res_toks) == w_r - cfg.k_total
                    for i_p in prom:
                        group_scores.append(float((q_sc @ kd[b, i_p, hk]).item()))
                        group_mults.append(1.0)
                        group_vals.append(vd[b, i_p, hv])
                    k_res_mean = kd[b, res_toks, hk].mean(dim=0)
                    v_res_mean = vd[b, res_toks, hv].mean(dim=0)
                    m_raw = float((q_sc @ k_res_mean).item())
                    if len(res_toks) > 1:
                        a_sc = float(bd[hq, lv].item()) * m_raw + float(od[hq, lv].item())
                    else:
                        a_sc = m_raw
                    group_scores.append(a_sc)
                    group_mults.append(float(len(res_toks)))
                    group_vals.append(v_res_mean)

                m_max = max(group_scores)
                ws = [mult * math.exp(sc - m_max) for sc, mult in zip(group_scores, group_mults)]
                z_sum = sum(ws)
                y_vec = torch.zeros((d_v,), dtype=torch.float64)
                for w_g, v_g in zip(ws, group_vals):
                    y_vec = y_vec + (w_g / z_sum) * v_g
                y_grp[b, t, hq] = y_vec

    return y_grp, y_den


def run_self_test() -> dict[str, Any]:
    """Comprehensive CPU self-test verifying ALL Chord v7.3 Subquadratic Dyadic Pyramid invariants:
      1. Exact disjoint partition coverage across multi-doc packed layouts & reused labels `[7,7,3,7]`,
         plus Lean `G(T)` bound and `slots <= 2 * (T // P)` through `T = 65,536`.
      2. Hierarchical promotion (`parent ⊆ left ∪ right`, `merge_winners`) and exact `O(1)`
         `residual_merge` parity (`< 1e-14` vs brute-force descendant recomputation).
      3. FP64 expanded-token oracle parity (`< 1e-14`) across Candidate C (`K=9`) & Arm A (`K=1`),
         native GQA `(H_q, H_k, H_v)` & arbitrary `d_v` (`H_v = 1, d_v = 48`), non-identity per-(head, level)
         calibration, and multi-doc packed sequences.
      4. 5-way autograd parity (`q, k, v, dyadic_beta, dyadic_bias`) vs finite-difference / FP64 oracle.
      5. Exact `V`-linearity (`< 1e-14` in FP64) with shared KV (`H_v = 1, d_v = 64`).
      6. Certified FP64 mode (`need_cert=True`): 100% sound `||y_cert - y_dense||_2 <= eps_r` with
         ZERO additive tolerance, `eps_r == min(eps_r_closed_pages, eps_r_ratio_cert)`, `opened_pages == 0`,
         FP32 & BF16 output-cast enclosures, and fail-closed `+inf` on subnormals/NaNs.
      7. Non-finite causal & cross-document forward AND backward isolation (Doc 1 NaN -> 0 contamination
         in Doc 0 forward & gradients!).
      8. Covered directional needle preservation (Astra §2.4 witness: probability `>= 0.9999` vs dense!).
      9. Offline 100%-GPU `C(8, 4)^2 = 4,900` directional basis selector (exact zero on rotary band,
         0 backprop, 0 SVD/QR, 0 `nonzero`).
     10. `#666`/`#786` `TorchDispatchMode` purity AND strict `O(T)` memory verification at `T = 2,048`
         (`0` `nonzero`, `0` bool-mask `index.Tensor`, `0` `.item()` / `_local_scalar_dense`, `0` `.cpu()`,
         `0` `svd`/`qr`, and ZERO `[B, T, N_p]` / `[B, T, N_s]` / `[B, H, T, T]` allocations!).
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    cpu_dev = torch.device("cpu")
    torch.manual_seed(2026073)

    # --- 1. Exact Partition, Lean G(T) Witnesses & Zero-Prefix-Sum Slot Addressing ---
    cfg_prod = SubquadraticDyadicConfig()  # S=4, W=256, P=16, K_dir=8, K_out=1 -> K=9
    assert cfg_prod.k_total == 9 and cfg_prod.groups_per_node == 10
    for t_wit, g_exp in ((2048, 515), (8192, 575), (32768, 635), (65536, 665)):
        lay_w = dyadic_tree_layout(t_wit, cfg_prod)
        assert lay_w.total_slots <= 2 * (t_wit // cfg_prod.page_size)
        # Verify Lean depth(T) formula: G(T) = 275 + 30*(log2(T/16) + 1)
        g_lean = 275 + 30 * (int(math.log2(t_wit // 16)) + 1)
        assert g_lean == g_exp and lay_w.max_groups_per_query <= g_lean

    # Reused doc labels [7, 7, 3, 7] & irregular packed lengths
    reused_docs = torch.tensor([[7, 7, 3, 7], [5, 5, 5, 5]], dtype=torch.long)
    ss_r, se_r, sid_r = compute_segment_bounds(reused_docs, 2, 4, cpu_dev)
    assert ss_r[0].tolist() == [0, 0, 2, 3] and se_r[0].tolist() == [2, 2, 3, 4]
    assert sid_r[0].tolist() == [0, 0, 1, 2]
    assert ss_r[1].tolist() == [0, 0, 0, 0] and se_r[1].tolist() == [4, 4, 4, 4]

    # --- 2. Hierarchical Promotion, residual_merge, & Expanded-Token FP64 Oracle Parity ---
    # Multi-level dyadic test (W=16, P=12, S=4, K_dir=4 (2 inv + 2 full), K_out=1 -> K=5, T=180 => 3 levels!)
    cfg_small = SubquadraticDyadicConfig(
        sink_tokens=4,
        window_size=16,
        page_size=12,
        num_dir_inv=2,
        num_dir_full=2,
        use_centered_outlier=True,
        rotary_dim=8,
        max_levels=8,
        query_chunk_size=32,
    )
    bsz, seqlen, h_q, h_k, h_v, d_k, d_v = 2, 164, 4, 2, 2, 24, 20
    # Batch 0: 1 continuous doc (length 164 -> n_pages = 12 -> 3 dyadic levels: w=12, 24, 48!)
    # Batch 1: 3 packed docs with reused labels [7, ..., 3, ..., 7, ...] (lengths 76, 17, 71)
    doc_ids = torch.zeros((bsz, seqlen), dtype=torch.long)
    doc_ids[1, :76] = 7
    doc_ids[1, 76:93] = 3
    doc_ids[1, 93:] = 7

    q_fp64 = torch.randn((bsz, seqlen, h_q, d_k), dtype=torch.float64) * 0.5
    k_fp64 = torch.randn((bsz, seqlen, h_k, d_k), dtype=torch.float64) * 0.5
    v_fp64 = torch.randn((bsz, seqlen, h_v, d_v), dtype=torch.float64) * 0.5
    mod_small = SubquadraticDyadicGroupedPagedAttention(h_q, h_k, d_k, cfg_small)
    with torch.no_grad():
        beta_init = torch.linspace(0.85, 1.25, h_q * cfg_small.max_levels, dtype=torch.float32).reshape(h_q, cfg_small.max_levels)
        bias_init = torch.linspace(-0.2, 0.3, h_q * cfg_small.max_levels, dtype=torch.float32).reshape(h_q, cfg_small.max_levels)
        mod_small.set_calibration_buffers(beta_init, bias_init)

    # Check hierarchical subset & residual_merge parity against brute-force descendant sets
    seg_s, seg_e, _ = compute_segment_bounds(doc_ids, bsz, seqlen, cpu_dev)
    tree_chk = build_dyadic_tree(
        k_fp64.permute(0, 2, 1, 3),
        v_fp64.permute(0, 2, 1, 3),
        seg_s,
        seg_e,
        mod_small.dir_bank,
        cfg_small,
        compute_cert_radii=True,
    )
    lay_s: DyadicTreeLayout = tree_chk["layout"]
    assert lay_s.n_levels >= 3, f"Expected >= 3 dyadic levels, got {lay_s.n_levels}"
    max_res_merge_err = 0.0
    for lvl in range(lay_s.n_levels):
        w = lay_s.level_widths[lvl]
        cap = lay_s.level_caps[lvl]
        off = lay_s.level_offsets[lvl]
        for b_i in range(bsz):
            for j_b in range(cap):
                slot = off + j_b
                if not bool(tree_chk["node_valid"][b_i, slot].item()):
                    continue
                x_p = (j_b + 1) * w - 1
                s_v = int(seg_s[b_i, x_p].item())
                a_v = s_v + cfg_small.sink_tokens + ((x_p - s_v - cfg_small.sink_tokens) // w) * w
                for hk_i in range(h_k):
                    prom_p = tree_chk["node_prom_pos"][b_i, hk_i, slot].tolist()
                    assert len(set(prom_p)) == cfg_small.k_total
                    assert prom_p == sorted(prom_p)
                    assert all(a_v <= p_x < a_v + w for p_x in prom_p)
                    if lvl > 0:
                        wc = w >> 1
                        off_c = lay_s.level_offsets[lvl - 1]
                        sl_l = off_c + (a_v // wc)
                        sl_r = off_c + ((a_v + wc) // wc)
                        assert bool(tree_chk["node_valid"][b_i, sl_l].item())
                        assert bool(tree_chk["node_valid"][b_i, sl_r].item())
                        child_union = set(tree_chk["node_prom_pos"][b_i, hk_i, sl_l].tolist()) | set(
                            tree_chk["node_prom_pos"][b_i, hk_i, sl_r].tolist()
                        )
                        assert set(prom_p).issubset(child_union), "Hierarchical subset invariant violated!"
                    res_idx = [p_x for p_x in range(a_v, a_v + w) if p_x not in set(prom_p)]
                    ref_rk = k_fp64[b_i, res_idx, hk_i].mean(dim=0)
                    ref_rv = v_fp64[b_i, res_idx, hk_i].mean(dim=0)
                    err_rk = float((tree_chk["node_k"][b_i, hk_i, slot, cfg_small.k_total] - ref_rk).abs().max().item())
                    err_rv = float((tree_chk["node_v"][b_i, hk_i, slot, cfg_small.k_total] - ref_rv).abs().max().item())
                    max_res_merge_err = max(max_res_merge_err, err_rk, err_rv)
    assert max_res_merge_err < 1.0e-14, f"residual_merge error too large: {max_res_merge_err:.3e}"

    # FP64 expanded-token oracle parity + Certified FP64 soundness (0 tolerance!)
    y_cert64, cert64 = mod_small(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    y_ora_grp, y_ora_den = _expanded_token_oracle_fp64(
        q_fp64, k_fp64, v_fp64, mod_small.dyadic_beta, mod_small.dyadic_bias, mod_small.dir_bank, doc_ids, cfg_small
    )
    oracle_err_fp64 = float((y_cert64 - y_ora_grp).abs().max().item())
    assert oracle_err_fp64 < 1.0e-14, f"FP64 expanded-token oracle mismatch: {oracle_err_fp64:.3e}"
    assert bool(cert64["all_certified"]) is True and cert64["opened_pages"] == 0 and int(cert64["total_remote_pages"]) > 0
    assert torch.equal(cert64["eps_r"], torch.minimum(cert64["eps_r_closed_pages"], cert64["eps_r_ratio_cert"]))
    actual_err64 = torch.linalg.vector_norm(y_cert64 - y_ora_den, dim=-1)
    assert bool((actual_err64 <= cert64["eps_r"]).all().item()), (
        f"FP64 certificate violated: max(actual - eps_r) = {float((actual_err64 - cert64['eps_r']).amax().item()):.3e}"
    )

    # Check FP32 and BF16 cast certification soundness + fast-FP32 vs FP64 parity
    for dt_test, cast_tol in ((torch.float32, 5.0e-5), (torch.bfloat16, 2.0e-2)):
        q_dt = q_fp64.to(dtype=dt_test)
        k_dt = k_fp64.to(dtype=dt_test)
        v_dt = v_fp64.to(dtype=dt_test)
        y_c_dt, c_dt = mod_small(q_dt, k_dt, v_dt, doc_ids=doc_ids, need_cert=True)
        _, y_den_dt = _expanded_token_oracle_fp64(
            q_dt.double(), k_dt.double(), v_dt.double(), mod_small.dyadic_beta, mod_small.dyadic_bias, mod_small.dir_bank, doc_ids, cfg_small
        )
        err_c_dt = torch.linalg.vector_norm(y_c_dt.double() - y_den_dt, dim=-1)
        assert bool(c_dt["all_certified"]) is True
        assert bool((err_c_dt <= c_dt["eps_r"]).all().item()), f"{dt_test} cast certificate violated!"
        y_fast_dt, f_info = mod_small(q_dt, k_dt, v_dt, doc_ids=doc_ids, need_cert=False)
        assert f_info["opened_pages"] == 0
        fast_diff = float((y_fast_dt.double() - y_c_dt.double()).abs().max().item())
        assert fast_diff < cast_tol, f"Fast vs certified mismatch for {dt_test}: {fast_diff:.3e}"

    # Arm A (`K_dir = 0, K_out = 1`) oracle parity & certification
    cfg_arm_a = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=16, page_size=12, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True, rotary_dim=8
    )
    mod_arm_a = SubquadraticDyadicGroupedPagedAttention(h_q, h_k, d_k, cfg_arm_a)
    y_a64, c_a64 = mod_arm_a(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    y_a_ora, y_a_den = _expanded_token_oracle_fp64(
        q_fp64, k_fp64, v_fp64, mod_arm_a.dyadic_beta, mod_arm_a.dyadic_bias, mod_arm_a.dir_bank, doc_ids, cfg_arm_a
    )
    assert float((y_a64 - y_a_ora).abs().max().item()) < 1.0e-14
    assert bool((torch.linalg.vector_norm(y_a64 - y_a_den, dim=-1) <= c_a64["eps_r"]).all().item())

    # --- 3. Exact V-Linearity with Shared KV (`H_v = 1`, Arbitrary `d_v = 48`) ---
    v1_s = torch.randn((bsz, seqlen, 1, 48), dtype=torch.float64)
    v2_s = torch.randn((bsz, seqlen, 1, 48), dtype=torch.float64)
    a_lin, b_lin = 1.73, -0.61
    y_comb, _ = mod_small(q_fp64, k_fp64, a_lin * v1_s + b_lin * v2_s, doc_ids=doc_ids, need_cert=True)
    y_v1, _ = mod_small(q_fp64, k_fp64, v1_s, doc_ids=doc_ids, need_cert=True)
    y_v2, _ = mod_small(q_fp64, k_fp64, v2_s, doc_ids=doc_ids, need_cert=True)
    v_lin_err = float((y_comb - (a_lin * y_v1 + b_lin * y_v2)).abs().max().item())
    assert v_lin_err < 1.0e-14, f"Exact V-linearity violated: {v_lin_err:.3e}"

    # --- 4. 5-Way Autograd Parity (`q, k, v, dyadic_beta, dyadic_bias`) ---
    # Fast FP32 autograd vs FP64 certified autograd on identical inputs
    q_ag = q_fp64[:1, :72].detach().clone().to(dtype=torch.float32).requires_grad_(True)
    k_ag = k_fp64[:1, :72].detach().clone().to(dtype=torch.float32).requires_grad_(True)
    v_ag = v_fp64[:1, :72].detach().clone().to(dtype=torch.float32).requires_grad_(True)
    beta_ag = mod_small.dyadic_beta.detach().clone().requires_grad_(True)
    bias_ag = mod_small.dyadic_bias.detach().clone().requires_grad_(True)
    d_ag = doc_ids[:1, :72]
    g_out = torch.randn((1, 72, h_q, d_v), dtype=torch.float32)

    y_ag_f, _ = subquadratic_dyadic_attention(q_ag, k_ag, v_ag, beta_ag, bias_ag, mod_small.dir_bank, cfg_small, doc_ids=d_ag, need_cert=False)
    (y_ag_f * g_out).sum().backward()
    grads_fast = [t.grad.detach().double().clone() for t in (q_ag, k_ag, v_ag, beta_ag, bias_ag)]

    q_ag64 = q_ag.detach().double().requires_grad_(True)
    k_ag64 = k_ag.detach().double().requires_grad_(True)
    v_ag64 = v_ag.detach().double().requires_grad_(True)
    beta_ag64 = beta_ag.detach().double().requires_grad_(True)
    bias_ag64 = bias_ag.detach().double().requires_grad_(True)
    y_ag_c, _ = subquadratic_dyadic_attention(q_ag64, k_ag64, v_ag64, beta_ag64, bias_ag64, mod_small.dir_bank, cfg_small, doc_ids=d_ag, need_cert=True)
    (y_ag_c * g_out.double()).sum().backward()
    grads_ref = [t.grad.detach().clone() for t in (q_ag64, k_ag64, v_ag64, beta_ag64, bias_ag64)]

    grad_max_diffs: list[float] = []
    for g_name, gf, gr in zip(("dQ", "dK", "dV", "dBeta", "dBias"), grads_fast, grads_ref):
        assert torch.isfinite(gf).all() and torch.isfinite(gr).all(), f"Non-finite gradient in {g_name}"
        assert float(gr.abs().max().item()) > 1.0e-5, f"Unexpectedly zero gradient in {g_name}"
        gd = float((gf - gr).abs().max().item())
        grad_max_diffs.append(gd)
        assert gd < 1.0e-4, f"5-way autograd parity failed on {g_name}: {gd:.3e}"

    # Finite-difference spot-check on `dyadic_beta` and `dyadic_bias` (level 0 & level 1)
    eps_fd = 1.0e-6
    for param_idx, p_t, g_ana in ((0, beta_ag64, grads_ref[3]), (1, bias_ag64, grads_ref[4])):
        for lv_chk in (0, 1):
            p_plus = p_t.detach().clone()
            p_minus = p_t.detach().clone()
            p_plus[0, lv_chk] += eps_fd
            p_minus[0, lv_chk] -= eps_fd
            b_p, o_p = (p_plus, bias_ag64.detach()) if param_idx == 0 else (beta_ag64.detach(), p_plus)
            b_m, o_m = (p_minus, bias_ag64.detach()) if param_idx == 0 else (beta_ag64.detach(), p_minus)
            lp = float((subquadratic_dyadic_attention(q_ag64.detach(), k_ag64.detach(), v_ag64.detach(), b_p, o_p, mod_small.dir_bank, cfg_small, doc_ids=d_ag, need_cert=True)[0] * g_out.double()).sum().item())
            lm = float((subquadratic_dyadic_attention(q_ag64.detach(), k_ag64.detach(), v_ag64.detach(), b_m, o_m, mod_small.dir_bank, cfg_small, doc_ids=d_ag, need_cert=True)[0] * g_out.double()).sum().item())
            fd_val = (lp - lm) / (2.0 * eps_fd)
            ana_val = float(g_ana[0, lv_chk].item())
            assert abs(fd_val - ana_val) < 1.0e-6, f"FD mismatch param={param_idx}, lvl={lv_chk}: fd={fd_val} vs ana={ana_val}"

    # --- 5. Non-Finite Causal & Cross-Document Isolation (Forward + Backward + Fail-Closed Cert) ---
    q_iso = q_fp64[1:2].to(dtype=torch.float32).clone().requires_grad_(True)
    k_iso_clean = k_fp64[1:2].to(dtype=torch.float32).clone()
    v_iso_clean = v_fp64[1:2].to(dtype=torch.float32).clone()
    d_iso = doc_ids[1:2]  # Doc 0 = [0:76], Doc 1 = [76:93], Doc 2 = [93:164]
    y_clean_iso, _ = mod_small(q_iso.detach(), k_iso_clean, v_iso_clean, doc_ids=d_iso, need_cert=False)

    k_iso_nan = k_iso_clean.clone()
    v_iso_nan = v_iso_clean.clone()
    k_iso_nan[0, 100, :, :] = float("nan")  # Inside Doc 2!
    v_iso_nan[0, 80, :, :] = float("inf")   # Inside Doc 1!
    k_iso_nan.requires_grad_(True)
    v_iso_nan.requires_grad_(True)
    b_iso = mod_small.dyadic_beta.detach().clone().requires_grad_(True)
    o_iso = mod_small.dyadic_bias.detach().clone().requires_grad_(True)
    y_nan_iso, _ = subquadratic_dyadic_attention(q_iso, k_iso_nan, v_iso_nan, b_iso, o_iso, mod_small.dir_bank, cfg_small, doc_ids=d_iso, need_cert=False)
    # Doc 0 [0:76] MUST be bit-identical & 100% finite!
    assert bool(torch.isfinite(y_nan_iso[:, :76]).all().item())
    assert float((y_nan_iso[:, :76] - y_clean_iso[:, :76]).abs().max().item()) == 0.0
    # Doc 1 position >= 80 and Doc 2 position >= 100 MUST see NaN; Doc 2 [93:100] (causally BEFORE 100!) MUST be finite!
    assert bool(torch.isfinite(y_nan_iso[:, 93:100]).all().item())
    assert bool(torch.isnan(y_nan_iso[:, 80:93]).all().item())
    assert bool(torch.isnan(y_nan_iso[:, 100:]).all().item())
    # Backward on Doc 0 ONLY: zero NaN leak into dQ[0:76], dK[0:76], dV[0:76], dBeta, dBias!
    y_nan_iso[:, :76].sum().backward()
    assert bool(torch.isfinite(q_iso.grad[:, :76]).all().item())
    assert bool(torch.isfinite(k_iso_nan.grad[:, :76]).all().item())
    assert bool(torch.isfinite(v_iso_nan.grad[:, :76]).all().item())
    assert bool(torch.isfinite(b_iso.grad).all().item()) and bool(torch.isfinite(o_iso.grad).all().item())

    # Fail-closed certificate on subnormal FP32 input
    k_subn = k_iso_clean.clone()
    k_subn[0, 0, 0, 0] = 1.0e-40  # IEEE FP32 subnormal!
    _, c_subn = mod_small(q_iso.detach(), k_subn, v_iso_clean, doc_ids=d_iso, need_cert=True)
    assert bool(c_subn["all_certified"]) is False and math.isinf(float(c_subn["eps_r_max"]))

    # --- 6. Covered Directional Needle Witness (Astra §2.4) ---
    cfg_ndl = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=32, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=8
    )
    t_ndl, d_ndl = 512, 32
    mod_ndl = SubquadraticDyadicGroupedPagedAttention(4, 2, d_ndl, cfg_ndl)
    q_ndl = torch.zeros((1, t_ndl, 4, d_ndl), dtype=torch.float64)
    k_ndl = torch.zeros((1, t_ndl, 2, d_ndl), dtype=torch.float64)
    v_ndl = torch.zeros((1, t_ndl, 2, d_ndl), dtype=torch.float64)
    # Direction u = e_{rotary_dim} (in RoPE-invariant band), distractors orthogonal with larger norm!
    u_ndl = torch.zeros((d_ndl,), dtype=torch.float64)
    u_ndl[cfg_ndl.rotary_dim] = 1.0
    with torch.no_grad():
        bank_ndl = mod_ndl.dir_bank.clone()
        bank_ndl[:, 0, :] = u_ndl.float()
        mod_ndl.set_direction_bank(bank_ndl)
    # Place larger-norm orthogonal distractors across remote block, needle at pos 120 with score = 20!
    k_ndl[:, :, :, cfg_ndl.rotary_dim + 1] = 10.0  # norm 10 orthogonal distractor
    needle_pos = 120
    k_ndl[:, needle_pos, :, cfg_ndl.rotary_dim] = 20.0 * math.sqrt(float(d_ndl))
    k_ndl[:, needle_pos, :, cfg_ndl.rotary_dim + 1] = 0.0
    v_ndl[:, needle_pos, :, 0] = 1.0  # Indicator value = 1 at needle, 0 elsewhere
    q_ndl[:, -1, :, cfg_ndl.rotary_dim] = 1.0
    y_ndl, c_ndl = mod_ndl(q_ndl, k_ndl, v_ndl, need_cert=True)
    needle_prob = float(y_ndl[0, -1, 0, 0].item())
    dense_ndl_prob = math.exp(20.0) / (math.exp(20.0) + float(t_ndl - 1))
    assert abs(needle_prob - dense_ndl_prob) < 1.0e-12 and needle_prob > 0.99999, (
        f"Covered needle recovery failed: got {needle_prob:.9f} vs dense {dense_ndl_prob:.9f}"
    )

    # --- 7. Offline 100%-GPU C(8, 4)^2 Directional Basis Selector (0 Backprop, 0 SVD/QR, 0 Nonzero) ---
    q_sel = torch.randn((2, 96, 4, 24), dtype=torch.float32)
    k_sel = torch.randn((2, 96, 2, 24), dtype=torch.float32)
    # Plant strong remote retrieval along invariant coordinate 12 so selector discovers it
    q_sel[:, 60:, :, 12] += 4.0
    k_sel[:, 10, :, 12] += 6.0
    cfg_sel = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=16, page_size=12, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=8
    )

    class _PurityAndMemoryTracer(TorchDispatchMode):
        def __init__(self, *, t_check: int = 0, p_check: int = 16, q_blk_check: int = 64) -> None:
            super().__init__()
            self.nonzero_calls = 0
            self.bool_index_calls = 0
            self.svd_calls = 0
            self.qr_calls = 0
            self.scalar_sync_calls = 0
            self.to_cpu_calls = 0
            self.max_tensor_numel = 0
            self.quadratic_mask_allocs: list[tuple[int, ...]] = []
            self.t_check = int(t_check)
            self.n_p_check = max(1, (t_check - 256) // p_check) if t_check > 256 else 0
            self.q_blk_check = int(q_blk_check)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            if "aten.nonzero" in name:
                self.nonzero_calls += 1
            elif "aten.index.Tensor" in name:
                if len(args) >= 2 and isinstance(args[1], (list, tuple)):
                    for idx_t in args[1]:
                        if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                            self.bool_index_calls += 1
            elif "linalg_svd" in name or "aten.svd" in name:
                self.svd_calls += 1
            elif "linalg_qr" in name or "aten.qr" in name or "geqrf" in name:
                self.qr_calls += 1
            elif "_local_scalar_dense" in name:
                self.scalar_sync_calls += 1
            elif "_to_copy" in name and kwargs.get("device") == torch.device("cpu"):
                if len(args) >= 1 and isinstance(args[0], torch.Tensor) and args[0].device.type != "cpu":
                    self.to_cpu_calls += 1
            out = func(*args, **kwargs)
            if self.t_check > 0 and self.n_p_check > self.q_blk_check:
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if isinstance(o, torch.Tensor):
                        ne = int(o.numel())
                        if ne > self.max_tensor_numel:
                            self.max_tensor_numel = ne
                        sh = tuple(int(s) for s in o.shape)
                        # Flag any quadratic [..., T, >= N_p] or [..., T, T] allocation!
                        if self.t_check in sh:
                            big_dims = [s for s in sh if s >= self.n_p_check]
                            if len(big_dims) >= 2 and not (len(sh) == 4 and sh[1] == self.t_check and sh[3] <= 256):
                                # Exclude input/output activations [B, T, H, d] / [B, H, T, d] where d <= 256
                                if not (len(sh) == 4 and sh[2] == self.t_check and sh[3] <= 256):
                                    self.quadratic_mask_allocs.append(sh)
            return out

    with _PurityAndMemoryTracer() as tr_sel:
        sel_bank, sel_diag = select_dyadic_direction_bank(q_sel, k_sel, cfg=cfg_sel, n_cand_per_band=8, max_events=64)
    assert sel_bank.shape == (2, 8, 24)
    assert sel_diag["n_combinations_evaluated"] == 4900
    assert sel_diag["zero_backprop_verified"] is True
    assert float(sel_bank[:, :4, :8].abs().max().item()) == 0.0, "Invariant directions leaked into rotary band!"
    assert tr_sel.nonzero_calls == 0 and tr_sel.bool_index_calls == 0 and tr_sel.svd_calls == 0 and tr_sel.qr_calls == 0
    assert tr_sel.scalar_sync_calls == 0, f"B9: selector triggered _local_scalar_dense ({tr_sel.scalar_sync_calls})"

    # --- 8. #666/#786 Purity & Strict O(T) Memory Verification at T = 2,048 (Production W=256, P=16, S=4, K=9!) ---
    t_big = 2048
    cfg_big = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=256, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True,
        rotary_dim=16, max_levels=16, query_chunk_size=64,
    )
    mod_big = SubquadraticDyadicGroupedPagedAttention(4, 2, 32, cfg_big)
    q_big = torch.randn((1, t_big, 4, 32), dtype=torch.float32)
    k_big = torch.randn((1, t_big, 2, 32), dtype=torch.float32)
    v_big = torch.randn((1, t_big, 2, 32), dtype=torch.float32)
    with torch.no_grad():
        with _PurityAndMemoryTracer(t_check=t_big, p_check=16, q_blk_check=64) as tr_big:
            y_big, info_big = mod_big(q_big, k_big, v_big, need_cert=False)
    assert y_big.shape == (1, t_big, 4, 32) and bool(torch.isfinite(y_big).all().item())
    # For T=2048, W=256, S=4, P=16: n_0 = 111 -> 54 -> 26 -> 12 -> 5 -> 1 -> 0 => exactly 6 levels!
    assert info_big["opened_pages"] == 0 and info_big["n_levels"] == 6 and info_big["total_slots"] <= 2 * (t_big // 16)
    assert tr_big.nonzero_calls == 0, f"Forbidden nonzero calls: {tr_big.nonzero_calls}"
    assert tr_big.bool_index_calls == 0, f"Forbidden bool-mask index calls: {tr_big.bool_index_calls}"
    assert tr_big.svd_calls == 0 and tr_big.qr_calls == 0, f"Forbidden SVD/QR calls: {tr_big.svd_calls}/{tr_big.qr_calls}"
    assert tr_big.scalar_sync_calls == 0, f"Forbidden .item()/_local_scalar_dense syncs in deployed fast path: {tr_big.scalar_sync_calls}"
    assert tr_big.to_cpu_calls == 0, f"Forbidden .cpu() transfers: {tr_big.to_cpu_calls}"
    assert len(tr_big.quadratic_mask_allocs) == 0, f"Detected quadratic O(T*N_p) allocation(s): {tr_big.quadratic_mask_allocs[:5]}"

    # --- 9. Beam-Dyadic Routing (`routing_mode="beam_dyadic"`, `#845`) Full Verification ---
    # 9a. `beam_width=0` is bit-identical to `static_dyadic` on BOTH fast FP32 and certified FP64!
    cfg_beam0 = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=16, page_size=12, num_dir_inv=2, num_dir_full=2, use_centered_outlier=True,
        rotary_dim=8, max_levels=8, query_chunk_size=32, routing_mode="beam_dyadic", beam_width=0,
    )
    mod_beam0 = SubquadraticDyadicGroupedPagedAttention(h_q, h_k, d_k, cfg_beam0)
    mod_beam0.set_calibration_buffers(mod_small.dyadic_beta, mod_small.dyadic_bias)
    mod_beam0.set_direction_bank(mod_small.dir_bank)
    y_b0_64, _ = mod_beam0(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    assert float((y_b0_64 - y_cert64).abs().max().item()) == 0.0, "beam_width=0 FP64 must be bit-identical to static_dyadic"
    y_st_32, _ = mod_small(q_fp64.float(), k_fp64.float(), v_fp64.float(), doc_ids=doc_ids, need_cert=False)
    y_b0_32, _ = mod_beam0(q_fp64.float(), k_fp64.float(), v_fp64.float(), doc_ids=doc_ids, need_cert=False)
    assert float((y_b0_32 - y_st_32).abs().max().item()) == 0.0, "beam_width=0 FP32 must be bit-identical to static_dyadic"

    # 9b. `beam_width=2`: exact disjoint Cover + FP64 expanded-token oracle (< 1e-14) + 0-tol cert + V-linearity + autograd + isolation!
    cfg_beam2 = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=16, page_size=12, num_dir_inv=2, num_dir_full=2, use_centered_outlier=True,
        rotary_dim=8, max_levels=8, query_chunk_size=32, routing_mode="beam_dyadic", beam_width=2,
    )
    mod_beam2 = SubquadraticDyadicGroupedPagedAttention(h_q, h_k, d_k, cfg_beam2)
    mod_beam2.set_calibration_buffers(mod_small.dyadic_beta, mod_small.dyadic_bias)
    mod_beam2.set_direction_bank(mod_small.dir_bank)
    y_b2_64, cert_b2_64 = mod_beam2(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    y_b2_ora, y_b2_den = _expanded_token_oracle_fp64(
        q_fp64, k_fp64, v_fp64, mod_beam2.dyadic_beta, mod_beam2.dyadic_bias, mod_beam2.dir_bank, doc_ids, cfg_beam2
    )
    beam_oracle_err = float((y_b2_64 - y_b2_ora).abs().max().item())
    assert beam_oracle_err < 1.0e-14, f"beam_dyadic FP64 oracle mismatch: {beam_oracle_err:.3e}"
    assert bool(cert_b2_64["all_certified"]) is True and cert_b2_64["opened_pages"] == 0 and cert_b2_64["routing_mode"] == "beam_dyadic"
    assert torch.equal(cert_b2_64["eps_r"], torch.minimum(cert_b2_64["eps_r_closed_pages"], cert_b2_64["eps_r_ratio_cert"]))
    beam_err64 = torch.linalg.vector_norm(y_b2_64 - y_b2_den, dim=-1)
    assert bool((beam_err64 <= cert_b2_64["eps_r"]).all().item()), "beam_dyadic FP64 certificate violated!"
    # FP32 & BF16 certified soundness under beam_dyadic
    for dt_b in (torch.float32, torch.bfloat16):
        y_bc, c_bc = mod_beam2(q_fp64.to(dt_b), k_fp64.to(dt_b), v_fp64.to(dt_b), doc_ids=doc_ids, need_cert=True)
        _, y_bd = _expanded_token_oracle_fp64(
            q_fp64.to(dt_b).double(), k_fp64.to(dt_b).double(), v_fp64.to(dt_b).double(),
            mod_beam2.dyadic_beta, mod_beam2.dyadic_bias, mod_beam2.dir_bank, doc_ids, cfg_beam2,
        )
        assert bool(c_bc["all_certified"]) is True
        assert bool((torch.linalg.vector_norm(y_bc.double() - y_bd, dim=-1) <= c_bc["eps_r"]).all().item())
    # Exact V-linearity under beam_dyadic (`H_v = 1, d_v = 48`)
    y_b2_comb, _ = mod_beam2(q_fp64, k_fp64, a_lin * v1_s + b_lin * v2_s, doc_ids=doc_ids, need_cert=True)
    y_b2_v1, _ = mod_beam2(q_fp64, k_fp64, v1_s, doc_ids=doc_ids, need_cert=True)
    y_b2_v2, _ = mod_beam2(q_fp64, k_fp64, v2_s, doc_ids=doc_ids, need_cert=True)
    beam_v_lin_err = float((y_b2_comb - (a_lin * y_b2_v1 + b_lin * y_b2_v2)).abs().max().item())
    assert beam_v_lin_err < 1.0e-14, f"beam_dyadic V-linearity violated: {beam_v_lin_err:.3e}"
    # 5-way autograd parity under beam_dyadic
    qb_ag = q_ag.detach().clone().requires_grad_(True)
    kb_ag = k_ag.detach().clone().requires_grad_(True)
    vb_ag = v_ag.detach().clone().requires_grad_(True)
    bb_ag = mod_beam2.dyadic_beta.detach().clone().requires_grad_(True)
    ob_ag = mod_beam2.dyadic_bias.detach().clone().requires_grad_(True)
    yb_f, _ = subquadratic_dyadic_attention(qb_ag, kb_ag, vb_ag, bb_ag, ob_ag, mod_beam2.dir_bank, cfg_beam2, doc_ids=d_ag, need_cert=False)
    (yb_f * g_out).sum().backward()
    qb_64 = qb_ag.detach().double().requires_grad_(True)
    kb_64 = kb_ag.detach().double().requires_grad_(True)
    vb_64 = vb_ag.detach().double().requires_grad_(True)
    bb_64 = bb_ag.detach().double().requires_grad_(True)
    ob_64 = ob_ag.detach().double().requires_grad_(True)
    yb_c, _ = subquadratic_dyadic_attention(qb_64, kb_64, vb_64, bb_64, ob_64, mod_beam2.dir_bank, cfg_beam2, doc_ids=d_ag, need_cert=True)
    (yb_c * g_out.double()).sum().backward()
    for g_nm, gf_t, gr_t in zip(
        ("dQ", "dK", "dV", "dBeta", "dBias"),
        (qb_ag.grad, kb_ag.grad, vb_ag.grad, bb_ag.grad, ob_ag.grad),
        (qb_64.grad, kb_64.grad, vb_64.grad, bb_64.grad, ob_64.grad),
    ):
        assert gf_t is not None and gr_t is not None
        assert torch.isfinite(gf_t).all() and torch.isfinite(gr_t).all()
        assert float((gf_t.double() - gr_t).abs().max().item()) < 1.0e-4, f"beam_dyadic autograd parity failed on {g_nm}"
    # Cross-doc non-finite isolation under beam_dyadic
    y_b2_clean, _ = mod_beam2(q_iso.detach(), k_iso_clean, v_iso_clean, doc_ids=d_iso, need_cert=False)
    y_b2_nan, _ = mod_beam2(q_iso.detach(), k_iso_nan.detach(), v_iso_nan.detach(), doc_ids=d_iso, need_cert=False)
    assert bool(torch.isfinite(y_b2_nan[:, :76]).all().item())
    assert float((y_b2_nan[:, :76] - y_b2_clean[:, :76]).abs().max().item()) == 0.0
    assert bool(torch.isnan(y_b2_nan[:, 80:93]).all().item()) and bool(torch.isnan(y_b2_nan[:, 100:]).all().item())

    # 9c. Uncovered Orthogonal Needle Witness: static_dyadic demotes needle into coarse level-3 residual,
    # while beam_dyadic (beam_width=2) drills down to leaf level 0 and recovers it at > 0.9999!
    cfg_un_st = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=32, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True,
        rotary_dim=8, routing_mode="static_dyadic",
    )
    cfg_un_bm = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=32, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True,
        rotary_dim=8, routing_mode="beam_dyadic", beam_width=2,
    )
    t_un, d_un = 512, 32
    mod_un_st = SubquadraticDyadicGroupedPagedAttention(4, 2, d_un, cfg_un_st)
    mod_un_bm = SubquadraticDyadicGroupedPagedAttention(4, 2, d_un, cfg_un_bm)
    # Place all 8 static directions strictly inside coordinates [8..15]; needle lives on orthogonal coord 24!
    orth_bank = torch.zeros((2, 8, d_un), dtype=torch.float32)
    for c_i in range(8):
        orth_bank[:, c_i, 8 + c_i] = 1.0
    mod_un_st.set_direction_bank(orth_bank)
    mod_un_bm.set_direction_bank(orth_bank)
    q_un = torch.zeros((1, t_un, 4, d_un), dtype=torch.float64)
    k_un = torch.zeros((1, t_un, 2, d_un), dtype=torch.float64)
    v_un = torch.zeros((1, t_un, 2, d_un), dtype=torch.float64)
    # Plant a larger-norm distractor (coord 25, norm 200) in an adjacent leaf of the same coarse block [4..260),
    # so the distractor wins the single centered-outlier slot at coarse levels `lvl >= 1`, demoting the needle!
    k_un[:, 30, :, 25] = 200.0
    uncov_pos = 120
    k_un[:, uncov_pos, :, 24] = 18.0 * math.sqrt(float(d_un))  # norm ~101.8 < 200, score = 18!
    v_un[:, uncov_pos, :, 0] = 1.0
    q_un[:, -1, :, 24] = 1.0
    y_un_st, _ = mod_un_st(q_un, k_un, v_un, need_cert=True)
    y_un_bm, _ = mod_un_bm(q_un, k_un, v_un, need_cert=True)
    uncov_prob_static = float(y_un_st[0, -1, 0, 0].item())
    uncov_prob_beam = float(y_un_bm[0, -1, 0, 0].item())
    assert uncov_prob_static < 0.05, f"Expected static_dyadic to wash out uncovered needle, got {uncov_prob_static:.6f}"
    assert uncov_prob_beam > 0.9999, f"Expected beam_dyadic to recover uncovered needle, got {uncov_prob_beam:.6f}"

    # 9d. #666/#786 Purity & Strict O(T) Memory for `beam_dyadic` at T = 2,048!
    cfg_big_bm = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=256, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True,
        rotary_dim=16, max_levels=16, query_chunk_size=64, routing_mode="beam_dyadic", beam_width=2,
    )
    mod_big_bm = SubquadraticDyadicGroupedPagedAttention(4, 2, 32, cfg_big_bm)
    with torch.no_grad():
        with _PurityAndMemoryTracer(t_check=t_big, p_check=16, q_blk_check=64) as tr_big_bm:
            y_big_bm, info_big_bm = mod_big_bm(q_big, k_big, v_big, need_cert=False)
    assert y_big_bm.shape == (1, t_big, 4, 32) and bool(torch.isfinite(y_big_bm).all().item())
    assert info_big_bm["opened_pages"] == 0 and info_big_bm["routing_mode"] == "beam_dyadic" and info_big_bm["n_levels"] == 6
    assert tr_big_bm.nonzero_calls == 0 and tr_big_bm.bool_index_calls == 0
    assert tr_big_bm.svd_calls == 0 and tr_big_bm.qr_calls == 0
    assert tr_big_bm.scalar_sync_calls == 0 and tr_big_bm.to_cpu_calls == 0
    assert len(tr_big_bm.quadratic_mask_allocs) == 0, f"beam_dyadic quadratic allocs: {tr_big_bm.quadratic_mask_allocs[:5]}"

    # --- 10. Held-Out-MSE-Gated Per-(Head, Level) Calibration (`fit_dyadic_level_calibration`, `#844`/`#845`) ---
    cfg_cal = SubquadraticDyadicConfig(
        sink_tokens=4, window_size=16, page_size=12, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True,
        rotary_dim=8, max_levels=8, query_chunk_size=32, routing_mode="static_dyadic",
    )
    mod_cal = SubquadraticDyadicGroupedPagedAttention(4, 2, 24, cfg_cal)
    # 10a. Non-zero residual variance distribution where logMGF > m_res -> calibration MUST strictly improve held-out MSE!
    q_cal_tr = torch.randn((2, 128, 4, 24), dtype=torch.float32) * 2.2
    k_cal_tr = torch.randn((2, 128, 2, 24), dtype=torch.float32) * 2.2
    v_cal_tr = torch.randn((2, 128, 2, 20), dtype=torch.float32)
    q_cal_va = torch.randn((2, 128, 4, 24), dtype=torch.float32) * 2.2
    k_cal_va = torch.randn((2, 128, 2, 24), dtype=torch.float32) * 2.2
    v_cal_va = torch.randn((2, 128, 2, 20), dtype=torch.float32)
    with _PurityAndMemoryTracer() as tr_cal:
        cal_diag = mod_cal.fit_calibration(
            q_cal_tr, k_cal_tr, v_cal_tr, q_val=q_cal_va, k_val=k_cal_va, v_val=v_cal_va, max_train_queries=128
        )
    cal_diag_py = diagnostics_to_python(cal_diag)
    assert cal_diag_py["zero_backprop_verified"] is True
    assert tr_cal.svd_calls == 0 and tr_cal.qr_calls == 0 and tr_cal.nonzero_calls == 0 and tr_cal.scalar_sync_calls == 0
    assert cal_diag_py["final_val_mse"] < cal_diag_py["baseline_val_mse"], (
        f"Expected calibration to improve held-out MSE: {cal_diag_py['final_val_mse']} vs {cal_diag_py['baseline_val_mse']}"
    )
    assert any(cal_diag_py["per_head_accepted"]), f"Expected >= 1 head accepted, got {cal_diag_py['per_head_accepted']}"
    for m_fin, m_bas in zip(cal_diag_py["per_head_final_val_mse"], cal_diag_py["per_head_baseline_val_mse"]):
        assert m_fin <= m_bas, f"Held-out MSE regressed on head: {m_fin} > {m_bas}"

    # 10b. Adversarial train-vs-val scale shift (huge train variance, tiny near-exact val variance):
    # held-out gate MUST reject regressions and roll back to `(1.0, 0.0)` with zero regression!
    mod_cal_rb = SubquadraticDyadicGroupedPagedAttention(4, 2, 24, cfg_cal)
    q_adv_tr = torch.randn((2, 128, 4, 24), dtype=torch.float32) * 4.0
    k_adv_tr = torch.randn((2, 128, 2, 24), dtype=torch.float32) * 4.0
    v_adv_tr = torch.randn((2, 128, 2, 20), dtype=torch.float32)
    q_adv_va = torch.randn((2, 128, 4, 24), dtype=torch.float32) * 0.05
    k_adv_va = torch.randn((2, 128, 2, 24), dtype=torch.float32) * 0.05
    v_adv_va = torch.randn((2, 128, 2, 20), dtype=torch.float32)
    rb_diag = diagnostics_to_python(mod_cal_rb.fit_calibration(
        q_adv_tr, k_adv_tr, v_adv_tr, q_val=q_adv_va, k_val=k_adv_va, v_val=v_adv_va, max_train_queries=128
    ))
    assert rb_diag["final_val_mse"] <= rb_diag["baseline_val_mse"], "Held-out gate failed to prevent regression!"
    assert not any(rb_diag["per_head_accepted"]), f"Expected rollback on adversarial shift, got {rb_diag['per_head_accepted']}"
    assert float((mod_cal_rb.dyadic_beta - 1.0).abs().max().item()) == 0.0
    assert float(mod_cal_rb.dyadic_bias.abs().max().item()) == 0.0

    # --- 11. Round 2 Hardening Regressions (B1–B10 + N1–N7) ---
    # B1: Independent GQA `(H_q=6, H_k=2, H_v=3, d_k=6, d_v=5)` across both routing modes & fast/cert + autograd!
    for r_mode_b1 in ("static_dyadic", "beam_dyadic"):
        cfg_b1 = SubquadraticDyadicConfig(
            sink_tokens=2, window_size=5, page_size=4, num_dir_inv=1, num_dir_full=0,
            use_centered_outlier=True, rotary_dim=2, routing_mode=r_mode_b1, beam_width=2,
        )
        mod_b1 = SubquadraticDyadicGroupedPagedAttention(6, 2, 6, cfg_b1)
        q_b1 = torch.randn((1, 45, 6, 6), dtype=torch.float64, requires_grad=True)
        k_b1 = torch.randn((1, 45, 2, 6), dtype=torch.float64, requires_grad=True)
        v_b1 = torch.randn((1, 45, 3, 5), dtype=torch.float64, requires_grad=True)
        y_b1_f, _ = mod_b1(q_b1, k_b1, v_b1, need_cert=False)
        y_b1_c, c_b1 = mod_b1(q_b1.detach(), k_b1.detach(), v_b1.detach(), need_cert=True)
        y_b1_ora, y_b1_den = _expanded_token_oracle_fp64(
            q_b1, k_b1, v_b1, mod_b1.dyadic_beta, mod_b1.dyadic_bias, mod_b1.dir_bank, None, cfg_b1
        )
        assert float((y_b1_f.detach() - y_b1_ora).abs().max().item()) < 1.0e-14
        assert float((y_b1_c - y_b1_ora).abs().max().item()) < 1.0e-14
        assert bool(c_b1["all_certified"]) is True
        assert bool((torch.linalg.vector_norm(y_b1_c - y_b1_den, dim=-1) <= c_b1["eps_r"]).all().item())
        g_b1 = torch.randn_like(y_b1_f)
        (y_b1_f * g_b1).sum().backward()
        q_b1r = q_b1.detach().clone().requires_grad_(True)
        k_b1r = k_b1.detach().clone().requires_grad_(True)
        v_b1r = v_b1.detach().clone().requires_grad_(True)
        y_b1_cr, _ = mod_b1(q_b1r, k_b1r, v_b1r, need_cert=True)
        (y_b1_cr * g_b1).sum().backward()
        for ga, gb in ((q_b1.grad, q_b1r.grad), (k_b1.grad, k_b1r.grad), (v_b1.grad, v_b1r.grad)):
            assert ga is not None and gb is not None and float((ga - gb).abs().max().item()) < 1.0e-12

    # B2: Exact repeated-key prefix-extension invariance across T = 16, 29, 30, 60!
    g_b2 = torch.Generator().manual_seed(0)
    bank_b2 = torch.randn((1, 1, 32), generator=g_b2, dtype=torch.float32)
    bank_b2 = bank_b2 / bank_b2.norm(dim=-1, keepdim=True)
    key_b2 = torch.randn((1, 1, 1, 32), generator=g_b2, dtype=torch.float32)
    cfg_b2 = SubquadraticDyadicConfig(
        sink_tokens=0, window_size=1, page_size=15, num_dir_inv=0, num_dir_full=1,
        use_centered_outlier=False, rotary_dim=0,
    )
    mod_b2 = SubquadraticDyadicGroupedPagedAttention(1, 1, 32, cfg_b2)
    mod_b2.set_direction_bank(bank_b2)
    mod_b2.dyadic_bias.fill_(0.5)
    b2_outs: list[float] = []
    for t_b2 in (16, 29, 30, 60):
        q_2 = torch.zeros((1, t_b2, 1, 32), dtype=torch.float32)
        k_2 = key_b2.expand(1, t_b2, 1, 32).contiguous()
        v_2 = torch.zeros((1, t_b2, 1, 1), dtype=torch.float32)
        v_2[0, 0, 0, 0] = 1.0
        d_2 = (torch.arange(t_b2) >= 16).to(dtype=torch.long).unsqueeze(0)
        y_2f, _ = mod_b2(q_2, k_2, v_2, doc_ids=d_2, need_cert=False)
        b2_outs.append(float(y_2f[0, 15, 0, 0].item()))
    assert all(x == b2_outs[0] for x in b2_outs), f"B2 prefix extension changed output: {b2_outs}"

    # B3: Protected buffers immune to `.to(bfloat16)` / `_apply(half)` / malformed `load_state_dict`!
    mod_b3 = SubquadraticDyadicGroupedPagedAttention(2, 1, 16, cfg_b1)
    with torch.no_grad():
        mod_b3.dyadic_beta.fill_(1.001)
        mod_b3.dyadic_bias.fill_(0.12345)
        b3_orig_beta = mod_b3.dyadic_beta.clone()
        b3_orig_bias = mod_b3.dyadic_bias.clone()
        b3_orig_bank = mod_b3.dir_bank.clone()
    mod_b3.to(torch.bfloat16)
    assert mod_b3.dyadic_beta.dtype == torch.float32 and torch.equal(mod_b3.dyadic_beta, b3_orig_beta)
    assert mod_b3.dyadic_bias.dtype == torch.float32 and torch.equal(mod_b3.dyadic_bias, b3_orig_bias)
    assert mod_b3.dir_bank.dtype == torch.float32 and torch.equal(mod_b3.dir_bank, b3_orig_bank)
    mod_b3._apply(lambda x: x.half())
    assert mod_b3.dyadic_beta.dtype == torch.float32 and torch.equal(mod_b3.dyadic_beta, b3_orig_beta)
    bad_sd = {k_s: v_s.clone() for k_s, v_s in mod_b3.state_dict().items()}
    bad_sd["dyadic_beta"][0, 0] = float("nan")
    b3_nan_raised = False
    try:
        mod_b3.load_state_dict(bad_sd, strict=True)
    except RuntimeError:
        b3_nan_raised = True
    assert b3_nan_raised and torch.equal(mod_b3.dyadic_beta, b3_orig_beta)
    bf16_sd = {k_s: v_s.to(torch.bfloat16) for k_s, v_s in mod_b3.state_dict().items()}
    b3_assign_raised = False
    try:
        mod_b3.load_state_dict(bf16_sd, strict=True, assign=True)
    except RuntimeError:
        b3_assign_raised = True
    assert b3_assign_raised and mod_b3.dyadic_beta.dtype == torch.float32 and torch.equal(mod_b3.dyadic_beta, b3_orig_beta)

    # B4: Invalid `dir_bank` (`[NaN, 1]` on rotary band & `[0, NaN]` on active band) MUST fail closed!
    cfg_b4 = SubquadraticDyadicConfig(
        sink_tokens=0, window_size=1, page_size=4, num_dir_inv=1, num_dir_full=0,
        use_centered_outlier=False, rotary_dim=1,
    )
    q_b4 = torch.tensor([[[[0.0, 1.0]]] * 5], dtype=torch.float32)
    k_b4 = torch.zeros((1, 5, 1, 2), dtype=torch.float32)
    k_b4[0, 3, 0, 1] = 4.0
    v_b4 = torch.zeros((1, 5, 1, 1), dtype=torch.float32)
    v_b4[0, 3, 0, 0] = 1.0
    beta_b4 = torch.ones((1, cfg_b4.max_levels), dtype=torch.float32)
    bias_b4 = torch.zeros((1, cfg_b4.max_levels), dtype=torch.float32)
    for bad_bank_vals in ([[[float("nan"), 1.0]]], [[[0.0, float("nan")]]]):
        b_bad = torch.tensor(bad_bank_vals, dtype=torch.float32)
        y_b4f, _ = subquadratic_dyadic_attention(q_b4, k_b4, v_b4, beta_b4, bias_b4, b_bad, cfg_b4, need_cert=False)
        y_b4c, c_b4 = subquadratic_dyadic_attention(q_b4, k_b4, v_b4, beta_b4, bias_b4, b_bad, cfg_b4, need_cert=True)
        assert bool(torch.isnan(y_b4f[0, 4, 0, 0]).item()), "B4: fast path failed to invalidate corrupted dir_bank row"
        assert bool(torch.isnan(y_b4c[0, 4, 0, 0]).item()) and bool(c_b4["all_certified"]) is False

    # B5: Exact default-geometry `T=324, d_k=128, d_v=1` parent residual radius bound >= exact `11 / 11776`!
    k_b5 = torch.zeros((1, 1, 324, 128), dtype=torch.float64)
    k_b5[..., 64] = 1.0
    k_b5[0, 0, 19, 64] = 1.0 - 1.0 / 1024.0
    k_b5[0, 0, 35, 64] = 1.0 - 2.0 / 1024.0
    v_b5 = k_b5[..., 64:65].contiguous()
    s_b5, e_b5, _ = compute_segment_bounds(None, 1, 324, cpu_dev)
    db_b5 = _default_direction_bank(1, 128, cfg_prod, device=cpu_dev, dtype=torch.float32)
    tr_b5 = build_dyadic_tree(k_b5, v_b5, s_b5, e_b5, db_b5, cfg_prod, compute_cert_radii=True)
    par_slot_b5 = tr_b5["layout"].level_offsets[1]  # first width-32 parent
    exact_r_b5 = 11.0 / 11776.0
    assert float(tr_b5["cert_radii"]["r_k_ub"][0, 0, par_slot_b5].item()) >= exact_r_b5, "B5: r_k_ub underestimated!"
    assert float(tr_b5["cert_radii"]["r_v_ub"][0, 0, par_slot_b5].item()) >= exact_r_b5, "B5: r_v_ub underestimated!"

    # B6 + N3: Ratio cert ideal-output displacement + cross-doc subnormal isolation (`vcent` masking)!
    cfg_b6 = SubquadraticDyadicConfig(
        sink_tokens=0, window_size=2, page_size=4, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=0
    )
    q_b6 = torch.ones((1, 6, 1, 1), dtype=torch.float64)
    k_b6 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.2, 0.0], dtype=torch.float64).view(1, 6, 1, 1)
    v_b6 = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, -1.22], dtype=torch.float64).view(1, 6, 1, 1)
    mod_b6 = SubquadraticDyadicGroupedPagedAttention(1, 1, 1, cfg_b6)
    mod_b6.dyadic_bias.fill_(0.5)
    y_b6, c_b6 = mod_b6(q_b6, k_b6, v_b6, need_cert=True)
    _, y_b6_den = _expanded_token_oracle_fp64(q_b6, k_b6, v_b6, mod_b6.dyadic_beta, mod_b6.dyadic_bias, mod_b6.dir_bank, None, cfg_b6)
    assert bool(c_b6["all_certified"]) is True
    assert bool((torch.linalg.vector_norm(y_b6 - y_b6_den, dim=-1) <= c_b6["eps_r"]).all().item())
    # N3: Two 6-token docs; subnormal 1e-310 in Doc 0 MUST NOT contaminate Doc 1 certificates!
    q_n3 = torch.ones((1, 12, 1, 1), dtype=torch.float64)
    k_n3 = torch.zeros((1, 12, 1, 1), dtype=torch.float64)
    v_n3 = torch.ones((1, 12, 1, 1), dtype=torch.float64)
    v_n3[0, 0, 0, 0] = 1.0e-310
    d_n3 = torch.tensor([[0] * 6 + [1] * 6], dtype=torch.long)
    _, c_n3 = mod_b6(q_n3, k_n3, v_n3, doc_ids=d_n3, need_cert=True)
    assert bool(torch.isfinite(c_n3["eps_r"][0, 6:, 0]).all().item()), "N3: Doc 0 subnormal contaminated Doc 1 cert!"

    # B7 + B8: Incumbent-aware refit preservation + transactional error safety + strict post-cast FP32 bounds!
    b7_prev_beta = mod_cal.dyadic_beta.clone()
    b7_prev_bias = mod_cal.dyadic_bias.clone()
    refit_diag = diagnostics_to_python(mod_cal.fit_calibration(
        0.1 * q_cal_tr, 0.1 * k_cal_tr, v_cal_tr, q_val=q_cal_va, k_val=k_cal_va, v_val=v_cal_va, max_train_queries=128
    ))
    assert refit_diag["final_val_mse"] <= refit_diag["baseline_val_mse"]
    assert torch.equal(mod_cal.dyadic_beta, b7_prev_beta) and torch.equal(mod_cal.dyadic_bias, b7_prev_bias), (
        "B7: Refit with weaker training split overwrote superior incumbent calibration!"
    )
    # B8 exact post-cast FP32 bounds repro (`beta_bounds=(0.9, 1.1)`, `bias_bounds=(-0.1, 0.1)`)
    cfg_b8 = SubquadraticDyadicConfig(
        sink_tokens=0, window_size=1, page_size=4, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=0
    )
    mod_b8 = SubquadraticDyadicGroupedPagedAttention(1, 1, 1, cfg_b8)
    q_b8 = torch.ones((1, 5, 1, 1), dtype=torch.float32)
    k_b8_tr = torch.tensor([2.0, 0.0, 2.0, 0.0, 0.0], dtype=torch.float32).view(1, 5, 1, 1)
    k_b8_va = torch.tensor([2.2, -0.2, 2.2, -0.2, 0.0], dtype=torch.float32).view(1, 5, 1, 1)
    v_b8 = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float32).view(1, 5, 1, 1)
    mod_b8.fit_calibration(
        q_b8, k_b8_tr, v_b8, q_val=q_b8, k_val=k_b8_va, v_val=v_b8, beta_bounds=(0.9, 1.1), bias_bounds=(-0.1, 0.1)
    )
    assert float(mod_b8.dyadic_beta.max().item()) <= 1.1 and float(mod_b8.dyadic_beta.min().item()) >= 0.9, (
        f"B8: beta exceeded FP32 bounds: {mod_b8.dyadic_beta.min().item()}, {mod_b8.dyadic_beta.max().item()}"
    )
    assert float(mod_b8.dyadic_bias.max().item()) <= 0.1 and float(mod_b8.dyadic_bias.min().item()) >= -0.1, (
        f"B8: bias exceeded FP32 bounds: {mod_b8.dyadic_bias.min().item()}, {mod_b8.dyadic_bias.max().item()}"
    )

    # B9 + N1: Zero `_local_scalar_dense` in default-bank init, certified forward, & degenerate selector inputs!
    with _PurityAndMemoryTracer() as tr_init:
        _ = SubquadraticDyadicGroupedPagedAttention(4, 2, 32, cfg_big)
    assert tr_init.scalar_sync_calls == 0, f"B9: default bank init synced ({tr_init.scalar_sync_calls})"
    with _PurityAndMemoryTracer() as tr_cert_pure:
        _ = mod_small(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    assert tr_cert_pure.scalar_sync_calls == 0 and tr_cert_pure.nonzero_calls == 0
    # N1: all-zero, all-NaN, and T=0 queries yield unit-norm directions and 0.0 coverage!
    for q_deg in (
        torch.zeros((1, 48, 4, 24), dtype=torch.float32),
        torch.full((1, 48, 4, 24), float("nan"), dtype=torch.float32),
        torch.empty((1, 0, 4, 24), dtype=torch.float32),
    ):
        k_deg = torch.randn((1, int(q_deg.size(1)), 2, 24), dtype=torch.float32)
        db_deg, diag_deg = select_dyadic_direction_bank(q_deg, k_deg, cfg=cfg_sel, max_events=32)
        norms_deg = torch.linalg.vector_norm(db_deg.double(), dim=-1)
        assert float((norms_deg - 1.0).abs().max().item()) < 1.0e-5, f"N1: degenerate bank not unit-norm: {norms_deg}"
        assert float(diag_deg["per_kv_head_weighted_coverage"].abs().max().item()) == 0.0

    # B10 + N2 + N5: Strictly O(T) saved activation storage (<= 2.05x doubling 1024->2048, beam == static!),
    # SINGLE shared tree-grad buffer (no O(chunks*levels) full-tree new_zeros!), beam_width=0 exact backward parity,
    # and T=0 / uncompressed materialized zero grads!
    def _measure_saved_bytes_and_full_tree_zeros(
        t_len: int, r_mode_m: str, bw_m: int, *, need_cert_m: bool = False
    ) -> tuple[int, int]:
        cfg_m = SubquadraticDyadicConfig(
            sink_tokens=4, window_size=256, page_size=16, num_dir_inv=4, num_dir_full=4,
            use_centered_outlier=True, rotary_dim=4, max_levels=16, query_chunk_size=64,
            routing_mode=r_mode_m, beam_width=bw_m,
        )
        mod_m = SubquadraticDyadicGroupedPagedAttention(2, 1, 12, cfg_m)
        qm = torch.randn((1, t_len, 2, 12), dtype=torch.float32, requires_grad=True)
        km = torch.randn((1, t_len, 1, 12), dtype=torch.float32, requires_grad=True)
        vm = torch.randn((1, t_len, 1, 9), dtype=torch.float32, requires_grad=True)
        bm = mod_m.dyadic_beta.detach().clone().requires_grad_(True)
        om = mod_m.dyadic_bias.detach().clone().requires_grad_(True)
        saved_ptrs: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            st = t.untyped_storage()
            saved_ptrs[st.data_ptr()] = int(st.nbytes())
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
            ym, info_m = subquadratic_dyadic_attention(qm, km, vm, bm, om, mod_m.dir_bank, cfg_m, need_cert=need_cert_m)
        n_slots_m = int(info_m["total_slots"])

        class _TreeZeroAllocCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.full_tree_zeros = 0

            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                out_op = func(*args, **(kwargs or {}))
                if isinstance(out_op, torch.Tensor) and out_op.ndim == 5 and int(out_op.size(2)) == n_slots_m:
                    if any(k_op in str(func) for k_op in ("zeros", "zero_", "new_zeros", "empty")):
                        self.full_tree_zeros += 1
                return out_op

        with _TreeZeroAllocCounter() as ztr:
            ym.sum().backward()
        return sum(saved_ptrs.values()), ztr.full_tree_zeros

    s_st_1k, z_st_1k = _measure_saved_bytes_and_full_tree_zeros(1024, "static_dyadic", 0)
    s_st_2k, z_st_2k = _measure_saved_bytes_and_full_tree_zeros(2048, "static_dyadic", 0)
    s_bm_2k, z_bm_2k = _measure_saved_bytes_and_full_tree_zeros(2048, "beam_dyadic", 2)
    assert s_st_2k / max(1, s_st_1k) <= 2.05, f"B10: superlinear saved storage {s_st_1k} -> {s_st_2k}"
    assert s_bm_2k == s_st_2k, f"B10: beam saved extra storage vs static ({s_bm_2k} vs {s_st_2k})"
    assert z_st_2k <= 4 and z_bm_2k <= 4, f"B10: repeated full-tree zero allocs in backward: static={z_st_2k}, beam={z_bm_2k}"

    # R2-B6: Gradient-enabled certified path (`need_cert=True`) ALSO saves O(T) memory & <= 4 full-tree zero allocs!
    sc_st_1k, zc_st_1k = _measure_saved_bytes_and_full_tree_zeros(1024, "static_dyadic", 0, need_cert_m=True)
    sc_st_2k, zc_st_2k = _measure_saved_bytes_and_full_tree_zeros(2048, "static_dyadic", 0, need_cert_m=True)
    sc_bm_2k, zc_bm_2k = _measure_saved_bytes_and_full_tree_zeros(2048, "beam_dyadic", 2, need_cert_m=True)
    assert sc_st_2k / max(1, sc_st_1k) <= 2.05, f"R2-B6: superlinear cert saved storage {sc_st_1k} -> {sc_st_2k}"
    assert sc_bm_2k == sc_st_2k, f"R2-B6: cert beam saved extra storage vs static ({sc_bm_2k} vs {sc_st_2k})"
    assert zc_st_2k <= 4 and zc_bm_2k <= 4, f"R2-B6: cert backward full-tree zero allocs: static={zc_st_2k}, beam={zc_bm_2k}"

    # N2: beam_width=0 exact 0.0 backward parity & total_remote_pages match vs static_dyadic!
    q_n2a = q_ag.detach().clone().requires_grad_(True)
    k_n2a = k_ag.detach().clone().requires_grad_(True)
    v_n2a = v_ag.detach().clone().requires_grad_(True)
    b_n2a = mod_small.dyadic_beta.detach().clone().requires_grad_(True)
    o_n2a = mod_small.dyadic_bias.detach().clone().requires_grad_(True)
    y_n2a, _ = subquadratic_dyadic_attention(q_n2a, k_n2a, v_n2a, b_n2a, o_n2a, mod_small.dir_bank, cfg_small, doc_ids=d_ag, need_cert=False)
    (y_n2a * g_out).sum().backward()
    q_n2b = q_ag.detach().clone().requires_grad_(True)
    k_n2b = k_ag.detach().clone().requires_grad_(True)
    v_n2b = v_ag.detach().clone().requires_grad_(True)
    b_n2b = mod_small.dyadic_beta.detach().clone().requires_grad_(True)
    o_n2b = mod_small.dyadic_bias.detach().clone().requires_grad_(True)
    y_n2b, _ = subquadratic_dyadic_attention(q_n2b, k_n2b, v_n2b, b_n2b, o_n2b, mod_small.dir_bank, cfg_beam0, doc_ids=d_ag, need_cert=False)
    (y_n2b * g_out).sum().backward()
    for ga, gb in zip(
        (q_n2a.grad, k_n2a.grad, v_n2a.grad, b_n2a.grad, o_n2a.grad),
        (q_n2b.grad, k_n2b.grad, v_n2b.grad, b_n2b.grad, o_n2b.grad),
    ):
        assert ga is not None and gb is not None and torch.equal(ga, gb), "N2: beam_width=0 backward not bit-identical to static"
    _, c_n2_b0 = mod_beam0(q_fp64, k_fp64, v_fp64, doc_ids=doc_ids, need_cert=True)
    assert int(c_n2_b0["total_remote_pages"]) == int(cert64["total_remote_pages"])

    # N5: T=0 and short uncompressed certified sequences materialize exact zero gradients on all 5 inputs!
    for t_short, nc_short in ((0, False), (0, True), (3, True)):
        q_z0 = torch.randn((1, t_short, h_q, d_k), dtype=torch.float32, requires_grad=True)
        k_z0 = torch.randn((1, t_short, h_k, d_k), dtype=torch.float32, requires_grad=True)
        v_z0 = torch.randn((1, t_short, h_v, d_v), dtype=torch.float32, requires_grad=True)
        b_z0 = mod_small.dyadic_beta.detach().clone().requires_grad_(True)
        o_z0 = mod_small.dyadic_bias.detach().clone().requires_grad_(True)
        y_z0, _ = subquadratic_dyadic_attention(q_z0, k_z0, v_z0, b_z0, o_z0, mod_small.dir_bank, cfg_small, need_cert=nc_short)
        y_z0.sum().backward()
        for tz in (q_z0, k_z0, v_z0, b_z0, o_z0):
            assert tz.grad is not None and tz.grad.shape == tz.shape and bool(torch.isfinite(tz.grad).all().item())
        assert bool((b_z0.grad == 0).all().item()) and bool((o_z0.grad == 0).all().item())

    # --- 12. Round 3 Regressions (`R2-B1`..`R2-B5`: transactional checkpoints, aliasing, FP64/OOB cal, BF16 sampling) ---
    mod_r3 = SubquadraticDyadicGroupedPagedAttention(4, 2, 16, cfg_small)
    beta_ref3 = mod_r3.dyadic_beta.detach().clone()
    # R2-B1: strict missing key must NOT mutate dyadic_beta (both assign=False and assign=True)
    for assign_r3 in (False, True):
        bad_miss_sd = {"dyadic_beta": torch.full_like(beta_ref3, 1.5), "dir_bank": mod_r3.dir_bank.clone()}
        try:
            mod_r3.load_state_dict(bad_miss_sd, strict=True, assign=assign_r3)
            raise AssertionError("R2-B1: expected RuntimeError on strict missing key")
        except RuntimeError:
            pass
        assert torch.equal(mod_r3.dyadic_beta, beta_ref3), f"R2-B1: beta mutated on strict missing key (assign={assign_r3})"
    # R2-B1: nonfinite checkpoint preserves original buffer object, _version, and requires_grad!
    mod_r3._buffers["dyadic_beta"] = mod_r3.dyadic_beta.detach().clone().requires_grad_(True)
    orig_beta_ref = mod_r3.dyadic_beta
    orig_beta_ver = int(orig_beta_ref._version)
    bad_nf_sd = {k_s: v_s.clone() for k_s, v_s in mod_r3.state_dict().items()}
    bad_nf_sd["dyadic_beta"] = torch.full_like(beta_ref3, 1.7)
    bad_nf_sd["dyadic_bias"][0, 0] = float("nan")
    try:
        mod_r3.load_state_dict(bad_nf_sd, strict=True)
        raise AssertionError("R2-B1: expected RuntimeError on nonfinite bias")
    except RuntimeError:
        pass
    assert mod_r3.dyadic_beta is orig_beta_ref and int(mod_r3.dyadic_beta._version) == orig_beta_ver
    assert mod_r3.dyadic_beta.requires_grad is True and torch.equal(mod_r3.dyadic_beta.detach(), beta_ref3)
    mod_r3._buffers["dyadic_beta"] = mod_r3.dyadic_beta.detach().clone()
    # R2-B1: assign=True transposed noncontiguous requires_grad dir_bank with nonzero rotary band succeeds cleanly!
    db_rg = torch.ones((2, 16, cfg_small.k_dir), dtype=torch.float32).transpose(1, 2).requires_grad_(True)
    sd_rg = {k_s: v_s.clone() for k_s, v_s in mod_r3.state_dict().items()}
    sd_rg["dir_bank"] = db_rg
    mod_r3.load_state_dict(sd_rg, strict=True, assign=True)
    assert mod_r3.dir_bank.requires_grad is True
    assert bool((mod_r3.dir_bank.detach()[:, : cfg_small.num_dir_inv, : cfg_small.rotary_dim] == 0.0).all().item())
    mod_r3._buffers["dir_bank"] = mod_r3.dir_bank.detach().clone()
    # R2-B2: shared storage between beta & bias under assign=True rejected; unfold (1,1) rejected; swapped setter works!
    shared_one = torch.ones((4, cfg_small.max_levels), dtype=torch.float32)
    sd_alias = {"dyadic_beta": shared_one, "dyadic_bias": shared_one, "dir_bank": mod_r3.dir_bank.clone()}
    try:
        mod_r3.load_state_dict(sd_alias, strict=True, assign=True)
        raise AssertionError("R2-B2: expected RuntimeError on shared beta/bias storage under assign=True")
    except RuntimeError:
        pass
    unfold_bad = torch.ones((4 + cfg_small.max_levels,), dtype=torch.float32).unfold(0, cfg_small.max_levels, 1)
    assert _has_overlapping_stride(unfold_bad) is True
    b_sw = torch.full((4, cfg_small.max_levels), 1.25, dtype=torch.float32)
    o_sw = torch.full((4, cfg_small.max_levels), -0.25, dtype=torch.float32)
    mod_r3.set_calibration_buffers(b_sw, o_sw)
    mod_r3.set_calibration_buffers(mod_r3.dyadic_bias, mod_r3.dyadic_beta)
    assert torch.equal(mod_r3.dyadic_beta, o_sw) and torch.equal(mod_r3.dyadic_bias, b_sw)
    # R2-B3 + R2-B4: FP64 incumbent preservation on rejection + tighter-bounds OOB reject/project/raise!
    cfg_r3_cal = SubquadraticDyadicConfig(
        sink_tokens=0, window_size=1, page_size=2, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=0
    )
    mod_fp64_cal = SubquadraticDyadicGroupedPagedAttention(1, 1, 2, cfg_r3_cal).double()
    q_c64 = torch.randn((1, 12, 1, 2), dtype=torch.float64)
    k_c64 = torch.randn((1, 12, 1, 2), dtype=torch.float64)
    v_c64 = torch.randn((1, 12, 1, 2), dtype=torch.float64)
    b_prec = torch.full((1, cfg_r3_cal.max_levels), 1.0000000001, dtype=torch.float64)
    o_prec = torch.zeros((1, cfg_r3_cal.max_levels), dtype=torch.float64)
    mod_fp64_cal.set_calibration_buffers(b_prec, o_prec)
    d_fp64_rej = diagnostics_to_python(
        mod_fp64_cal.fit_calibration(
            q_c64 * 0.0, k_c64 * 0.0, v_c64, q_val=q_c64, k_val=k_c64, v_val=v_c64, min_relative_improvement=0.99
        )
    )
    assert mod_fp64_cal.dyadic_beta.dtype == torch.float64
    assert torch.equal(mod_fp64_cal.dyadic_beta, b_prec), "R2-B3: FP64 incumbent truncated on rejected refit"
    # Tighter bounds vs out-of-bounds incumbent: "reject" preserves + flags incompatible; "project" bounds; "raise" raises!
    b_oob = torch.full((1, cfg_r3_cal.max_levels), 1.3, dtype=torch.float64)
    o_oob = torch.full((1, cfg_r3_cal.max_levels), 0.3, dtype=torch.float64)
    mod_fp64_cal.set_calibration_buffers(b_oob, o_oob)
    d_oob_rej = diagnostics_to_python(
        mod_fp64_cal.fit_calibration(
            q_c64, k_c64, v_c64, q_val=q_c64, k_val=k_c64, v_val=v_c64,
            beta_bounds=(0.9, 1.1), bias_bounds=(-0.1, 0.1), incumbent_oob_policy="reject",
        )
    )
    assert d_oob_rej["bounds_compatible"] is False and d_oob_rej["output_within_bounds"] is False
    assert torch.equal(mod_fp64_cal.dyadic_beta, b_oob)
    try:
        mod_fp64_cal.fit_calibration(
            q_c64, k_c64, v_c64, q_val=q_c64, k_val=k_c64, v_val=v_c64,
            beta_bounds=(0.9, 1.1), bias_bounds=(-0.1, 0.1), incumbent_oob_policy="raise",
        )
        raise AssertionError("R2-B4: expected ValueError under incumbent_oob_policy='raise'")
    except ValueError:
        pass
    assert torch.equal(mod_fp64_cal.dyadic_beta, b_oob)
    d_oob_prj = diagnostics_to_python(
        mod_fp64_cal.fit_calibration(
            q_c64, k_c64, v_c64, q_val=q_c64, k_val=k_c64, v_val=v_c64,
            beta_bounds=(0.9, 1.1), bias_bounds=(-0.1, 0.1), incumbent_oob_policy="project",
        )
    )
    assert d_oob_prj["output_within_bounds"] is True
    assert float(mod_fp64_cal.dyadic_beta.max().item()) <= 1.1 and float(mod_fp64_cal.dyadic_bias.max().item()) <= 0.1
    # R2-B5: BF16 global default dtype sampling must stay strictly in [0, T-1]!
    prev_default_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        idx_bf = _sample_even_indices(512, 128, torch.device("cpu"))
        assert int(idx_bf.min().item()) == 0 and int(idx_bf.max().item()) == 511
    finally:
        torch.set_default_dtype(prev_default_dt)

    # --- 13. Round 4 Regressions (`R3-B1`..`R3-B4` + in-place output & B=0 certified) ---
    # R3-B1: dotted unexpected key rejected atomically, strict=False partial load works, pre-hooks run!
    mod_r4 = SubquadraticDyadicGroupedPagedAttention(4, 2, 16, cfg_small)
    sd_dot = {k_s: v_s.clone() for k_s, v_s in mod_r4.state_dict().items()}
    sd_dot["dyadic_beta"].fill_(1.5)
    sd_dot["obsolete.weight"] = torch.zeros(1)
    try:
        mod_r4.load_state_dict(sd_dot, strict=True)
        raise AssertionError("R3-B1: dotted unexpected key bypassed strict=True")
    except RuntimeError:
        pass
    assert bool((mod_r4.dyadic_beta == 1.0).all().item()), "R3-B1: beta mutated on dotted unexpected key"
    incomp = mod_r4.load_state_dict({"dyadic_beta": torch.full_like(mod_r4.dyadic_beta, 1.5)}, strict=False)
    assert "dyadic_bias" in incomp.missing_keys and bool((mod_r4.dyadic_beta == 1.5).all().item())
    hook_calls = {"n": 0}
    def _r4_pre_hook(_mod: Any, sd_h: dict[str, Any], pref: str, *_args: Any) -> None:
        hook_calls["n"] += 1
        if (pref + "dyadic_beta") in sd_h:
            sd_h[pref + "dyadic_beta"] = torch.full_like(sd_h[pref + "dyadic_beta"], 1.25)
    h_handle = mod_r4.register_load_state_dict_pre_hook(_r4_pre_hook)
    try:
        sd_hk = {k_s: v_s.clone() for k_s, v_s in mod_r4.state_dict().items()}
        sd_hk["dyadic_beta"].fill_(1.75)
        mod_r4.load_state_dict(sd_hk, strict=True)
        assert hook_calls["n"] == 1 and bool((mod_r4.dyadic_beta == 1.25).all().item())
    finally:
        h_handle.remove()
    # R3-B2: assign=True inside inference_mode keeps dir_bank writable; immutable inference destination preflights with +0 version!
    sd_inf_rot = {k_s: v_s.clone() for k_s, v_s in mod_r4.state_dict().items()}
    sd_inf_rot["dir_bank"].fill_(1.0)
    with torch.inference_mode():
        mod_r4.load_state_dict(sd_inf_rot, strict=True, assign=True)
    assert not mod_r4.dir_bank.is_inference()
    mod_r4.load_state_dict(sd_inf_rot, strict=True, assign=False)
    with torch.inference_mode():
        inf_only = torch.zeros_like(mod_r4.dir_bank)
    mod_r4._buffers["dir_bank"] = inf_only
    v_b_before = int(mod_r4.dyadic_beta._version)
    try:
        mod_r4.load_state_dict(sd_inf_rot, strict=True, assign=False)
        raise AssertionError("R3-B2: expected RuntimeError on inference dir_bank under assign=False")
    except RuntimeError:
        pass
    assert int(mod_r4.dyadic_beta._version) == v_b_before, "R3-B2: beta version bumped on preflight failure"
    mod_r4._buffers["dir_bank"] = sd_inf_rot["dir_bank"].clone()
    # R3-B3 + non-view output: pending fast & certified backward survive rejected refit AND in-place `y += x`!
    for nc_r4 in (False, True):
        q_r4 = torch.randn((1, 24, 4, 16), dtype=torch.float32, requires_grad=True)
        k_r4 = torch.randn((1, 24, 2, 16), dtype=torch.float32, requires_grad=True)
        v_r4 = torch.randn((1, 24, 2, 12), dtype=torch.float32, requires_grad=True)
        y_r4, _ = mod_r4(q_r4, k_r4, v_r4, need_cert=nc_r4)
        mod_r4.fit_calibration(
            q_r4.detach(), k_r4.detach(), v_r4.detach(),
            q_val=q_r4.detach(), k_val=k_r4.detach(), v_val=v_r4.detach(),
            beta_bounds=(0.9, 1.1), bias_bounds=(-0.1, 0.1), incumbent_oob_policy="reject",
        )
        y_r4 = y_r4 + 0.0
        y_r4.sum().backward()
        assert q_r4.grad is not None and bool(torch.isfinite(q_r4.grad).all().item())
        # Verify in-place residual modification `y += x` on returned custom-Function output!
        q_ip = torch.randn((1, 24, 4, 16), dtype=torch.float32, requires_grad=True)
        y_ip, _ = mod_r4(q_ip, k_r4.detach(), v_r4.detach(), need_cert=nc_r4)
        y_ip += 1.0
        y_ip.sum().backward()
        assert q_ip.grad is not None and bool(torch.isfinite(q_ip.grad).all().item())
    # R3-B4: B > max_events with independent GQA `(H_q=6, H_k=2)` succeeds cleanly!
    cfg_r4_b = SubquadraticDyadicConfig(
        sink_tokens=2, window_size=8, page_size=4, num_dir_inv=1, num_dir_full=1, use_centered_outlier=True, rotary_dim=2
    )
    mod_r4_gqa = SubquadraticDyadicGroupedPagedAttention(6, 2, 12, cfg_r4_b)
    q_r4_b = torch.randn((3, 32, 6, 12), dtype=torch.float32)
    k_r4_b = torch.randn((3, 32, 2, 12), dtype=torch.float32)
    mod_r4_gqa.fit_direction_bank(q_r4_b, k_r4_b, n_cand_per_band=3, kmeans_iters=3, max_events=2)
    assert bool(torch.isfinite(mod_r4_gqa.dir_bank).all().item())
    # Empty batch B=0, T>0 in both fast & certified modes!
    q_b0 = torch.empty((0, 35, 4, 16), dtype=torch.float32, requires_grad=True)
    k_b0 = torch.empty((0, 35, 2, 16), dtype=torch.float32, requires_grad=True)
    v_b0 = torch.empty((0, 35, 2, 12), dtype=torch.float32, requires_grad=True)
    y_b0_c, c_b0_c = mod_r4(q_b0, k_b0, v_b0, need_cert=True, sync_diagnostics=True)
    assert tuple(y_b0_c.shape) == (0, 35, 4, 12) and c_b0_c["all_certified"] is True
    y_b0_c.sum().backward()
    assert q_b0.grad is not None and tuple(q_b0.grad.shape) == (0, 35, 4, 16)

    return {
        "self_test_passed": True,
        "wall_time_s": float(time.perf_counter() - t0),
        "default_config": asdict(cfg_prod),
        "max_residual_merge_err_fp64": float(max_res_merge_err),
        "oracle_parity_err_fp64": float(oracle_err_fp64),
        "v_linearity_err_fp64": float(v_lin_err),
        "autograd_5way_max_diffs": grad_max_diffs,
        "cert_fp64_valid_and_remote_nodes": [bool(cert64["all_certified"]), int(cert64["total_remote_pages"])],
        "covered_needle_prob": float(needle_prob),
        "beam_dyadic_oracle_parity_err_fp64": float(beam_oracle_err),
        "beam_dyadic_v_linearity_err_fp64": float(beam_v_lin_err),
        "uncovered_needle_static_vs_beam_prob": [float(uncov_prob_static), float(uncov_prob_beam)],
        "calibration_mse_baseline_vs_final": [float(cal_diag_py["baseline_val_mse"]), float(cal_diag_py["final_val_mse"])],
        "calibration_adversarial_rollback_ok": bool(not any(rb_diag["per_head_accepted"])),
        "selector_combinations_evaluated": int(sel_diag["n_combinations_evaluated"]),
        "b10_saved_bytes_1k_2k_static_2k_beam": [int(s_st_1k), int(s_st_2k), int(s_bm_2k)],
        "b10_bwd_full_tree_zero_allocs_static_beam": [int(z_st_2k), int(z_bm_2k)],
        "r2_b6_cert_saved_bytes_1k_2k_static_2k_beam": [int(sc_st_1k), int(sc_st_2k), int(sc_bm_2k)],
        "r2_b6_cert_bwd_full_tree_zero_allocs_static_beam": [int(zc_st_2k), int(zc_bm_2k)],
        "t2048_layout": asdict(dyadic_tree_layout(t_big, cfg_big)),
        "t2048_purity_nonzero_bool_svd_qr_sync_cpu": [
            int(tr_big.nonzero_calls),
            int(tr_big.bool_index_calls),
            int(tr_big.svd_calls),
            int(tr_big.qr_calls),
            int(tr_big.scalar_sync_calls),
            int(tr_big.to_cpu_calls),
        ],
        "t2048_beam_purity_nonzero_bool_svd_qr_sync_cpu": [
            int(tr_big_bm.nonzero_calls),
            int(tr_big_bm.bool_index_calls),
            int(tr_big_bm.svd_calls),
            int(tr_big_bm.qr_calls),
            int(tr_big_bm.scalar_sync_calls),
            int(tr_big_bm.to_cpu_calls),
        ],
        "t2048_quadratic_allocs": len(tr_big.quadratic_mask_allocs),
        "t2048_beam_quadratic_allocs": len(tr_big_bm.quadratic_mask_allocs),
        "t2048_max_tensor_numel": int(tr_big.max_tensor_numel),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Chord v7.3 Subquadratic Static Dyadic Grouped-Paged Attention Pyramid")
    p.add_argument("--self-test", action="store_true", help="Run comprehensive CPU verification suite")
    args = p.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, allow_nan=False))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
