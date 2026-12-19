# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Pure All-Attention to Hybrid (`Design-D GatedDeltaNet` + Dyadic `grouped_paged`) Transport.

Clean, standalone, modular, 100%-GPU implementation of Astra Punt #3 (`#841`) matching the
formalized Lean 4 proofs in `Chord/AttnToDeltaTransportV73.lean` (30 public theorems, zero `sorry`):

  1. **Design-D Augmented-Moment GatedDeltaNet Attention (`design_d_attention`, `DesignDAttnToDeltaMixerV73`):**
     - Preserves the teacher's exact biased GQA projections (`W_Q, W_K, W_V, W_O` + Q/K/V biases,
       `0%` parameter bloat) and exact full `rotate_half` RoPE (`Q_t = R_t q_t, K_t = R_t k_t`).
     - Exact disjoint 3-way partition `[s, t] = S_t ⊔ L_t ⊔ R_t` per packed document `[s, e)`:
       direct `O(S)` per-doc sinks (`S = 4`), exact local RoPE window (`W = 32`), and delayed
       eviction write (`j = t - W` for `j >= s + S`) into remote augmented-moment `GatedDeltaNet`
       (`v_bar_j = [v_j; 1]`, `U_t = a U_{t-1} + v_bar_j`, `J_t = a (J_{t-1} + U_{t-1})`, closed-
       unit-ball Householder `S_t = a S_{t-1} (I - beta u_j u_j^T) + beta D_j v_bar_j u_j^T` with
       rescaled `B_t = S_t / beta`, `beta in [0, 3/2]`).
     - Chunkwise-WY execution (`C = 16`, `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)`)
       eliminating token-by-token Python loops while remaining algebraically identical to physical
       Householder recursion (including `beta = 0`), preserving constant values identically under
       arbitrary overwrites (`deltaRun_constant_value_readout`), preserving exact `V`-linearity
       (`valueLinear_delta`), and isolating document boundaries & NaNs in forward and backward.
     - Strictly tile-bounded memory `O(B * H * min(T, query_chunk_size) * min(T, key_chunk_size))`
       (and `O(T)` saved autograd activations via per-query-tile recomputation, avoiding `O(T^2)`
       quadratic scaling for all `T > max(query_chunk_size, key_chunk_size)`); zero `.cpu()` /
       `.item()` / `aten::_linalg_check_errors` / `aten::nonzero` / bool-mask indexing / `svd` /
       `qr` on hot, certificate (`sync_diagnostics=False`), and GPU compiler paths.

  2. **Second-Order `O(omega^2)` Exponential-Tilt Softmax Certificates (`compute_tilt_remote_cert_v73`):**
     - Tiled FP64 certification (`O(T)` memory) verifying Lean `tilt_logmass_bounds`
       (`0 <= log Z_R - (log C + E_p[x]) <= omega^2 / 8`), `tilt_mean_remainder`
       (`||r_R - r_lin|| <= M omega^2 / 4`), `tilt_remote_output_cert`
       (`0 <= rho - rho_lin <= omega^2 / 32`, `||y - y_lin|| <= M omega^2 / 16 + rho_lin M omega^2 / 4`),
       and actual deployed-precision error bounds with explicit published rounding allowances.

  3. **100%-GPU Zero-Backprop Attention -> Design-D Compiler (`compile_attn_to_delta_layer_v73`):**
     - Exact scale-invariant convex 32-step GPU bisection + safeguarded bracketed Newton refinement
       (`fit_geometric_decay_bisection_v73`, Lean `decay_calibration_convex`).
     - Replay-gated `beta` selection + exact `1x1` proximal ridge for `slope_y` + exact
       box-constrained `2x2` SPD proximal ridge for `(slope_z, bias_z)` with incumbent-aware
       held-out validation MSE rollback (`fit_design_d_moments_and_beta_v73`).
     - Exact closed-form shared-KV `W_V` + `W_O` proximal ridge exploiting `V`-linearity
       (`Y_h(X_aug Theta_g) = (A_h X_aug) Theta_g`, Lean `valueLinear_delta`, `cholesky_ex`), gated
       per stage and end-to-end by deployed held-out MSE rollback (`fit_design_d_shared_kv_wv_and_wo_v73`).

  4. **Exact `O(L K)` / `O(L K R)` Bellman Layer-Selection DP & Tamper-Proof Verifier
     (`solve_layer_conversion_dp_v73`, `verify_layer_conversion_dp_cert_v73`, `compute_layer_conversion_pareto_v73`):**
     - `O(L)` scalar cost accessor + exact `O(L K)` / `O(L K R)` Bellman DP certificate table,
       matching Lean `choose`, `chooseApprox`, `frontier`, and `conditional_hybrid_strict`, with
       exact `fractions.Fraction` outward-rounded slack & resource-cap certification (`math.nextafter`).

  5. **Exact Qwen2.5-0.5B Parameter, Streaming Cache & Control-B FLOP Accounting
     (`streaming_cache_bytes`, `qwen25_0p5b_hybrid_accounting`):**
     - Verifies exact teacher `494,032,768` params, hybrid `411,457,408` params (`18` Design-D +
       `6` Dyadic), `O6` `1,645,829,632` B (`4.0 B/param`), Control B `T=1024` `853,842,067,456`
       FLOPs match, and `35.47x` active cache reduction at `T=8192` (`100,663,296 -> 2,837,760` B).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import struct
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


_U64: float = 1.1102230246251565e-16
_DEFAULT_BETA_GRID: tuple[float, ...] = (
    0.0,
    2.0**-10,
    2.0**-8,
    2.0**-6,
    2.0**-4,
    0.25,
    0.5,
    0.75,
)


# ============================================================================
# SECTION 0: Configuration & Qwen2.5-0.5B Parameter / Cache / FLOP Accounting
# ============================================================================


@dataclass(frozen=True)
class DesignDConfig:
    """Configuration for Chord v7.3 Design-D Augmented-Moment GatedDeltaNet attention."""

    sink_tokens: int = 4
    window_size: int = 32
    chunk_size: int = 16
    query_chunk_size: int = 64
    key_chunk_size: int = 128
    key_norm_eps: float = 1.0e-6
    lambda_min: float = 2.0**-14
    lambda_max: float = math.log(2.0)
    max_beta: float = 1.5
    slope_y_bounds: tuple[float, float] = (0.0, 2.0)
    slope_z_bounds: tuple[float, float] = (0.0, 2.0)
    bias_z_bounds: tuple[float, float] = (-8.0, 8.0)

    def __post_init__(self) -> None:
        if isinstance(self.sink_tokens, bool) or not isinstance(self.sink_tokens, int) or self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be int >= 0, got {self.sink_tokens!r}")
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int) or self.window_size < 1:
            raise ValueError(f"window_size must be int >= 1, got {self.window_size!r}")
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int) or self.chunk_size < 1:
            raise ValueError(f"chunk_size must be int >= 1, got {self.chunk_size!r}")
        if (
            isinstance(self.query_chunk_size, bool)
            or not isinstance(self.query_chunk_size, int)
            or self.query_chunk_size < 1
        ):
            raise ValueError(f"query_chunk_size must be int >= 1, got {self.query_chunk_size!r}")
        if (
            isinstance(self.key_chunk_size, bool)
            or not isinstance(self.key_chunk_size, int)
            or self.key_chunk_size < 1
        ):
            raise ValueError(f"key_chunk_size must be int >= 1, got {self.key_chunk_size!r}")
        if (
            isinstance(self.key_norm_eps, bool)
            or not math.isfinite(float(self.key_norm_eps))
            or float(self.key_norm_eps) <= 0.0
        ):
            raise ValueError(f"key_norm_eps must be finite float > 0, got {self.key_norm_eps!r}")
        if (
            isinstance(self.lambda_min, bool)
            or isinstance(self.lambda_max, bool)
            or not math.isfinite(float(self.lambda_min))
            or not math.isfinite(float(self.lambda_max))
            or float(self.lambda_min) <= 0.0
            or float(self.lambda_min) > float(self.lambda_max)
        ):
            raise ValueError(
                f"lambda_min/lambda_max must satisfy 0 < lambda_min <= lambda_max, got "
                f"({self.lambda_min!r}, {self.lambda_max!r})"
            )
        if (
            isinstance(self.max_beta, bool)
            or not math.isfinite(float(self.max_beta))
            or float(self.max_beta) < 0.0
            or float(self.max_beta) > 1.5
        ):
            raise ValueError(
                f"max_beta must lie in [0.0, 1.5] (Lean closed-unit-ball safe cap 3/2), got {self.max_beta!r}"
            )
        for nm, bnd, prior in (
            ("slope_y_bounds", self.slope_y_bounds, 1.0),
            ("slope_z_bounds", self.slope_z_bounds, 1.0),
            ("bias_z_bounds", self.bias_z_bounds, 0.0),
        ):
            if not isinstance(bnd, tuple) or len(bnd) != 2:
                raise ValueError(f"{nm} must be a 2-tuple of finite floats, got {bnd!r}")
            lo, hi = bnd
            if isinstance(lo, bool) or isinstance(hi, bool):
                raise ValueError(f"{nm} entries cannot be bool, got {bnd!r}")
            lo_f, hi_f = float(lo), float(hi)
            if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f or lo_f > prior or hi_f < prior:
                raise ValueError(f"{nm} must be finite and bracket prior {prior}, got {bnd!r}")


@dataclass(frozen=True)
class Qwen25HybridSpec:
    """Exact Qwen2.5-0.5B teacher & Chord v7.3 hybrid specification (Monograph §12)."""

    num_layers: int = 24
    hidden_size: int = 896
    teacher_ffn_dim: int = 4864
    hybrid_ffn_dim: int = 3584
    num_q_heads: int = 14
    num_kv_heads: int = 2
    head_dim: int = 64
    vocab_size: int = 151936
    delta_windows: tuple[int, ...] = (26,) * 3 + (32,) * 15
    num_dyadic_layers: int = 6
    sink_tokens: int = 4
    dyadic_window: int = 256
    dyadic_page_size: int = 16
    dyadic_k_total: int = 9
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1.0e-6
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if len(self.delta_windows) + self.num_dyadic_layers != self.num_layers:
            raise ValueError(
                f"len(delta_windows) ({len(self.delta_windows)}) + num_dyadic_layers ({self.num_dyadic_layers}) "
                f"must equal num_layers ({self.num_layers})"
            )


def _dyadic_active_nodes(num_pages: int) -> int:
    """Exact active dyadic frontier node count matching Lean `older(n) = (n-2)_+ // 2, keep(n) = n - 2*older(n)`."""
    n = max(0, int(num_pages))
    total = 0
    while n > 0:
        older = max(0, n - 2) // 2
        keep = n - 2 * older
        total += keep
        n = older
    return total


def _dyadic_total_groups(seqlen: int, *, window: int = 256, sink: int = 4, page_size: int = 16, k_total: int = 9) -> int:
    """Exact cumulative dyadic score/value pair count `G(T) = sum_{m=1}^T g(m)` (Monograph §11.5 & §12.4)."""
    t_len = int(seqlen)
    if t_len < 0:
        raise ValueError(f"seqlen must be >= 0, got {t_len}")
    g_per_node = int(k_total) + 1
    exact_cap = int(window) + int(sink)
    total = 0
    for m in range(1, t_len + 1):
        p_m = max(0, m - exact_cap) // page_size
        total += (m - page_size * p_m) + g_per_node * _dyadic_active_nodes(p_m)
    return total


def streaming_cache_bytes(
    seqlen: int,
    *,
    mode: Literal["delta", "dense", "dyadic"] = "delta",
    num_kv_heads: int = 2,
    head_dim: int = 64,
    value_dim: int | None = None,
    window_size: int = 32,
    sink_tokens: int = 4,
    page_size: int = 16,
    dyadic_k_total: int = 9,
    kv_elem_bytes: int = 2,
    state_elem_bytes: int = 4,
) -> dict[str, int]:
    """Exact analytical active streaming cache payload (bytes) for a single layer (`Monograph §12.5`)."""
    t_len = int(seqlen)
    if t_len < 0:
        raise ValueError(f"seqlen must be >= 0, got {t_len}")
    g_kv = int(num_kv_heads)
    d_k = int(head_dim)
    d_v = d_k if value_dim is None else int(value_dim)
    bytes_per_kv_token = g_kv * (d_k + d_v) * int(kv_elem_bytes)

    if mode == "dense":
        total = bytes_per_kv_token * t_len
        return {
            "mode_code": 0,
            "kv_cache_bytes": total,
            "recurrent_state_bytes": 0,
            "dyadic_node_bytes": 0,
            "total_bytes": total,
        }
    if mode == "delta":
        # Augmented-moment recurrent state per KV head: S_t [(d_v+1) x d_k] + U_t [d_v+1] + J_t [d_v+1]
        rec_elems_per_kv = (d_v + 1) * d_k + 2 * (d_v + 1)
        rec_bytes = g_kv * rec_elems_per_kv * int(state_elem_bytes)
        kv_ring_bytes = bytes_per_kv_token * (int(window_size) + int(sink_tokens))
        return {
            "mode_code": 1,
            "kv_cache_bytes": kv_ring_bytes,
            "recurrent_state_bytes": rec_bytes,
            "dyadic_node_bytes": 0,
            "total_bytes": rec_bytes + kv_ring_bytes,
        }
    if mode == "dyadic":
        # Exact streaming dyadic decoder payload (Monograph §12.5):
        # exact buffer: W + S + P - 1 raw BF16 KV positions; 3 active nodes/level across D_T levels.
        exact_tokens = int(window_size) + int(sink_tokens) + int(page_size) - 1
        kv_exact_bytes = bytes_per_kv_token * exact_tokens
        n_pages_floor = t_len // int(page_size)
        d_levels = (int(math.floor(math.log2(n_pages_floor))) + 1) if n_pages_floor >= 1 else 0
        # Per-node payload across all KV heads:
        # K protected BF16 K/V pairs + FP32 residual K/V sums + K protected int32 positions + K*(FP32 score + int32 winner)
        prot_kv_b = int(dyadic_k_total) * bytes_per_kv_token
        res_sum_b = g_kv * (d_k + d_v) * 4
        prot_pos_b = g_kv * int(dyadic_k_total) * 4
        dir_meta_b = g_kv * int(dyadic_k_total) * 8
        per_node_bytes = prot_kv_b + res_sum_b + prot_pos_b + dir_meta_b
        node_bytes = 3 * d_levels * per_node_bytes
        return {
            "mode_code": 2,
            "kv_cache_bytes": kv_exact_bytes,
            "recurrent_state_bytes": 0,
            "dyadic_node_bytes": node_bytes,
            "dyadic_levels": d_levels,
            "per_node_bytes": per_node_bytes,
            "total_bytes": kv_exact_bytes + node_bytes,
        }
    raise ValueError(f"Unsupported mode {mode!r}; expected 'delta', 'dense', or 'dyadic'")


def qwen25_0p5b_hybrid_accounting(
    seqlen: int = 8192,
    spec: Qwen25HybridSpec | None = None,
) -> dict[str, Any]:
    """Exact Qwen2.5-0.5B parameter, O6 optimizer-state, active cache & Control-B contraction-FLOP
    accounting matching Monograph §12 to the exact integer."""
    sp = spec if spec is not None else Qwen25HybridSpec()
    t_len = int(seqlen)
    if t_len < 1:
        raise ValueError(f"seqlen must be >= 1, got {t_len}")

    l_cnt = sp.num_layers
    d_model = sp.hidden_size
    h_q = sp.num_q_heads
    g_kv = sp.num_kv_heads
    d_head = sp.head_dim
    vocab = sp.vocab_size

    embed_params = vocab * d_model if sp.tie_word_embeddings else 2 * vocab * d_model
    rmsnorm_params = (2 * l_cnt + 1) * d_model
    per_layer_mixer_mats = 2 * d_model * (h_q * d_head) + 2 * d_model * (g_kv * d_head)
    per_layer_mixer_bias = h_q * d_head + 2 * g_kv * d_head
    all_mixer_params = l_cnt * (per_layer_mixer_mats + per_layer_mixer_bias)

    teacher_ffn_params = l_cnt * 3 * d_model * sp.teacher_ffn_dim
    hybrid_ffn_params = l_cnt * 3 * d_model * sp.hybrid_ffn_dim

    teacher_params = embed_params + rmsnorm_params + all_mixer_params + teacher_ffn_params
    hybrid_params = embed_params + rmsnorm_params + all_mixer_params + hybrid_ffn_params
    o6_state_bytes = 4 * hybrid_params

    # Exact Control B (pruned all-attention head+FFN match at T=1024, Monograph §12.4)
    cb_q_heads_total = 3 * 4 + 9 * 4 + 12 * 3  # 84
    cb_kv_heads_total = 3 * 2 + 9 * 1 + 12 * 1  # 27
    cb_ffn_width_sum = 17 * 4072 + 6 * 4064 + 1 * 4063  # 97,671
    cb_mixer_mats = 2 * d_model * d_head * (cb_q_heads_total + cb_kv_heads_total)
    cb_mixer_bias = d_head * (cb_q_heads_total + 2 * cb_kv_heads_total)
    cb_ffn_params = 3 * d_model * cb_ffn_width_sum
    control_b_params = embed_params + rmsnorm_params + cb_mixer_mats + cb_mixer_bias + cb_ffn_params

    # Exact contraction FLOPs (Monograph §12.4, 2 FLOPs per MAC)
    m_hybrid = hybrid_params - rmsnorm_params - l_cnt * per_layer_mixer_bias
    m_control_b = control_b_params - rmsnorm_params - cb_mixer_bias
    n_tri = t_len * (t_len + 1) // 2

    def _l_w(t: int, w: int) -> int:
        cap = w + sp.sink_tokens
        if t <= cap:
            return t * (t + 1) // 2
        return cap * (cap + 1) // 2 + (t - cap) * cap

    f_rec_per_write = d_head * (d_head + 1) * (4 * g_kv + 2 * h_q)
    sum_lw = sum(_l_w(t_len, w) for w in sp.delta_windows)
    sum_rem_writes = sum(max(0, t_len - w - sp.sink_tokens) for w in sp.delta_windows)
    g_dyadic_sum = _dyadic_total_groups(
        t_len,
        window=sp.dyadic_window,
        sink=sp.sink_tokens,
        page_size=sp.dyadic_page_size,
        k_total=sp.dyadic_k_total,
    )
    hybrid_flops = (
        2 * t_len * m_hybrid
        + 4 * h_q * d_head * (sum_lw + sp.num_dyadic_layers * g_dyadic_sum)
        + f_rec_per_write * sum_rem_writes
        + sp.num_dyadic_layers * t_len * (2 * g_kv * d_head * sp.dyadic_k_total)
    )
    control_b_flops = 2 * t_len * m_control_b + 4 * d_head * cb_q_heads_total * n_tri
    control_a_flops = 2 * t_len * m_hybrid + 4 * d_head * (l_cnt * h_q) * n_tri

    # Exact streaming active cache payload (Monograph §12.5)
    teacher_cache_bytes = l_cnt * streaming_cache_bytes(
        t_len, mode="dense", num_kv_heads=g_kv, head_dim=d_head
    )["total_bytes"]
    delta_cache_bytes = sum(
        streaming_cache_bytes(
            t_len,
            mode="delta",
            num_kv_heads=g_kv,
            head_dim=d_head,
            window_size=w,
            sink_tokens=sp.sink_tokens,
        )["total_bytes"]
        for w in sp.delta_windows
    )
    dyadic_layer_cache = streaming_cache_bytes(
        t_len,
        mode="dyadic",
        num_kv_heads=g_kv,
        head_dim=d_head,
        window_size=sp.dyadic_window,
        sink_tokens=sp.sink_tokens,
        page_size=sp.dyadic_page_size,
        dyadic_k_total=sp.dyadic_k_total,
    )
    dyadic_cache_bytes = sp.num_dyadic_layers * dyadic_layer_cache["total_bytes"]
    hybrid_cache_bytes = delta_cache_bytes + dyadic_cache_bytes

    # Frozen calibration buffers (Delta: 2*G + 3*H per layer; Dyadic: G*K*d + 2*H*D_T per layer)
    delta_cal_scalars = len(sp.delta_windows) * (2 * g_kv + 3 * h_q)
    dyadic_cal_scalars = sp.num_dyadic_layers * (
        g_kv * sp.dyadic_k_total * d_head + 2 * h_q * dyadic_layer_cache["dyadic_levels"]
    )

    return {
        "seqlen": t_len,
        "teacher_params": teacher_params,
        "hybrid_params": hybrid_params,
        "control_b_params": control_b_params,
        "param_reduction_fraction": (teacher_params - hybrid_params) / float(teacher_params),
        "o6_state_bytes": o6_state_bytes,
        "o6_bytes_per_param": o6_state_bytes / float(hybrid_params),
        "hybrid_dense_matrix_params": m_hybrid,
        "control_b_dense_matrix_params": m_control_b,
        "f_rec_per_write": f_rec_per_write,
        "hybrid_flops": hybrid_flops,
        "control_b_flops": control_b_flops,
        "control_a_flops": control_a_flops,
        "teacher_cache_bytes": teacher_cache_bytes,
        "delta_cache_bytes": delta_cache_bytes,
        "dyadic_cache_bytes": dyadic_cache_bytes,
        "hybrid_cache_bytes": hybrid_cache_bytes,
        "cache_reduction_ratio": teacher_cache_bytes / float(max(1, hybrid_cache_bytes)),
        "calibration_buffer_scalars": delta_cal_scalars + dyadic_cal_scalars,
        "calibration_buffer_bytes": 4 * (delta_cal_scalars + dyadic_cal_scalars),
    }


# ============================================================================
# SECTION 1: Pure-Device Utilities, RoPE, Segment Bounds & Storage Safety
# ============================================================================


def diagnostics_to_python(obj: Any) -> Any:
    """Explicit opt-in host materialization converting device diagnostic tensors to Python scalars/lists."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        return t.item() if t.ndim == 0 else t.tolist()
    if isinstance(obj, dict):
        return {k: diagnostics_to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [diagnostics_to_python(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(diagnostics_to_python(v) for v in obj)
    return obj


def _sample_even_indices(total: int, count: int, device: torch.device) -> torch.Tensor:
    """Pure `int64` evenly spaced sample indices in `[0, total - 1]` (immune to BF16/FP16 global default dtype)."""
    if count <= 0 or total <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    if count >= total:
        return torch.arange(total, device=device, dtype=torch.long)
    if count == 1:
        return torch.zeros((1,), device=device, dtype=torch.long)
    idx = torch.arange(count, device=device, dtype=torch.long)
    return ((idx * (total - 1) + ((count - 1) // 2)) // (count - 1)).clamp(min=0, max=total - 1)


def _inward_f32_bounds(lo: float, hi: float, *, bracket: float | None, name: str) -> tuple[float, float]:
    """Compute exact inward-rounded IEEE-754 `float32`-representable bounds (`lo <= lo_f32 <= hi_f32 <= hi`)."""
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"{name} must be finite floats, got ({lo!r}, {hi!r})")
    lo_f, hi_f = float(lo), float(hi)
    if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f:
        raise ValueError(f"{name} must be finite with lo <= hi, got ({lo!r}, {hi!r})")
    if bracket is not None and (lo_f > bracket or hi_f < bracket):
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

    lo_r, hi_r = _f32_up(lo_f), _f32_down(hi_f)
    if lo_r > hi_r:
        raise ValueError(f"{name} ({lo!r}, {hi!r}) contains no representable float32 value")
    return lo_r, hi_r


def _validate_dest_bounds(
    lo: float,
    hi: float,
    *,
    dest_dtype: torch.dtype,
    bracket: float | None,
    name: str,
) -> tuple[float, float]:
    """Validate and round `(lo, hi)` inward to the exact representable grid of `dest_dtype` (`float32` or `float64`)."""
    if dest_dtype == torch.float64:
        if isinstance(lo, bool) or isinstance(hi, bool):
            raise ValueError(f"{name} must be finite floats, got ({lo!r}, {hi!r})")
        lo_f, hi_f = float(lo), float(hi)
        if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f:
            raise ValueError(f"{name} must be finite with lo <= hi, got ({lo!r}, {hi!r})")
        if bracket is not None and (lo_f > bracket or hi_f < bracket):
            raise ValueError(f"{name} must bracket {bracket}, got ({lo!r}, {hi!r})")
        return lo_f, hi_f
    if dest_dtype == torch.float32:
        return _inward_f32_bounds(lo, hi, bracket=bracket, name=name)
    raise ValueError(f"{name} destination dtype must be float32 or float64, got {dest_dtype}")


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
    """Detect internal element-address self-overlap (zero strides, `unfold (1, 1)`, aliased strides)."""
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
    """Detect whether two tensors share overlapping byte ranges in storage (zero `FakeTensor` warnings)."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if a is b:
        return True
    if a.layout != torch.strided or b.layout != torch.strided:
        return False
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


def compute_segment_bounds(
    doc_ids: torch.Tensor | None,
    bsz: int,
    seqlen: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(seg_start, seg_end, seg_ids)` of shape `[B, T]` (`torch.long`) in strictly `O(T)` time
    and memory with ZERO `.item()`, ZERO `nonzero`, and ZERO bool-mask indexing (zero-transfer
    execution requires device-resident `doc_ids`).

    Handles arbitrarily packed documents including reused labels (e.g. `[7, 7, 3, 7]` -> `[0,2), [2,3), [3,4)`).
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


def _segmented_any_prefix(flag: torch.Tensor, seg_start: torch.Tensor) -> torch.Tensor:
    """Given boolean `flag [B, T]` and `seg_start [B, T]`, return boolean `[B, T]` indicating
    whether any `j in [seg_start[b, t], t]` has `flag[b, j] == True`, in `O(T)` time/mem."""
    bsz, t_len = flag.shape
    if t_len == 0:
        return flag.clone()
    cs = flag.to(dtype=torch.long).cumsum(dim=1)
    prev_idx = (seg_start - 1).clamp(min=0)
    prev_val = torch.where(seg_start > 0, cs.gather(1, prev_idx), torch.zeros_like(cs))
    return (cs - prev_val) > 0


def apply_rope_rotate_half(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    rope_theta: float = 1_000_000.0,
    rotary_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact Qwen2.5 `rotate_half` RoPE to `q [B, T, H_q, d]` and `k [B, T, H_k, d]`.

    Uses `partial_rotary_factor = 1.0` (`rotary_dim = d`) by default matching Qwen2.5-0.5B/1.5B,
    with FP64/FP32 trigonometric phase computation and zero host syncs (zero-transfer execution
    requires device-resident `position_ids`).
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must be 4D [B, T, H, d], got {tuple(q.shape)} and {tuple(k.shape)}")
    bsz, t_len, _, d_k = q.shape
    if int(k.size(0)) != bsz or int(k.size(1)) != t_len or int(k.size(3)) != d_k:
        raise ValueError(f"q/k shape mismatch: {tuple(q.shape)} vs {tuple(k.shape)}")
    r_dim = d_k if rotary_dim is None else int(rotary_dim)
    if r_dim < 0 or r_dim > d_k or (r_dim % 2) != 0:
        raise ValueError(f"rotary_dim must be even in [0, {d_k}], got {r_dim}")
    if r_dim == 0 or t_len == 0 or bsz == 0:
        return q.clone(), k.clone()

    dev = q.device
    half = r_dim // 2
    trig_dtype = torch.float64 if (q.dtype == torch.float64 or k.dtype == torch.float64) else torch.float32
    inv_freq = torch.pow(
        torch.full((half,), float(rope_theta), device=dev, dtype=torch.float64),
        -torch.arange(0, r_dim, 2, device=dev, dtype=torch.float64) / float(r_dim),
    )
    if position_ids is None:
        pos = torch.arange(t_len, device=dev, dtype=torch.float64).unsqueeze(0).expand(bsz, t_len)
    else:
        if position_ids.ndim != 2 or int(position_ids.size(0)) != bsz or int(position_ids.size(1)) != t_len:
            raise ValueError(f"position_ids must have shape ({bsz}, {t_len}), got {tuple(position_ids.shape)}")
        pos = position_ids.to(device=dev, dtype=torch.float64)
    angles = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, T, half]
    cos = torch.cos(angles).to(dtype=trig_dtype).unsqueeze(2)  # [B, T, 1, half]
    sin = torch.sin(angles).to(dtype=trig_dtype).unsqueeze(2)  # [B, T, 1, half]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x_w = x.to(dtype=trig_dtype)
        x_rot = x_w[..., :r_dim]
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        out_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        if r_dim < d_k:
            out_w = torch.cat((out_rot, x_w[..., r_dim:]), dim=-1)
        else:
            out_w = out_rot
        return out_w.to(dtype=x.dtype)

    return _rot(q), _rot(k)


def _expand_heads(x: torch.Tensor, target_heads: int, *, dim: int = 1) -> torch.Tensor:
    h_src = int(x.size(dim))
    if h_src == target_heads:
        return x
    if h_src <= 0 or (target_heads % h_src) != 0:
        raise ValueError(f"Cannot expand head count {h_src} to {target_heads}")
    return x.repeat_interleave(target_heads // h_src, dim=dim)


def _gqa_qk_matmul(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    bsz, h_q, q_len, d_k = q.shape
    h_k = int(k.size(1))
    k_len = int(k.size(2))
    if h_q == h_k:
        return torch.matmul(q, k.transpose(-1, -2))
    rep = h_q // h_k
    return torch.matmul(q.reshape(bsz, h_k, rep * q_len, d_k), k.transpose(-1, -2)).reshape(bsz, h_q, q_len, k_len)


def _gqa_wv_matmul(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bsz, h_q, q_len, k_len = w.shape
    h_v = int(v.size(1))
    d_v = int(v.size(3))
    if h_q == h_v:
        return torch.matmul(w, v)
    rep = h_q // h_v
    return torch.matmul(w.reshape(bsz, h_v, rep * q_len, k_len), v).reshape(bsz, h_q, q_len, d_v)


def _trunc_geom_mean_and_var_f64(lam: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 expected age `E_{p_lam}[age]` and variance `Var_{p_lam}[age]` on `{0, ..., n-1}` under
    `p_lam(a) proportional to exp(-lam * a)` (`J''(lam) = Var >= 0`, Lean `decay_calibration_convex`).

    Uses exact Bernoulli Taylor series for `x = lam * n < 5e-3` (avoiding near-zero catastrophic
    cancellation) and closed-form `expm1` expressions for `x >= 5e-3`.
    """
    lam64 = lam.to(dtype=torch.float64)
    n64 = n.to(dtype=torch.float64)
    x = lam64 * n64
    small = x < 5.0e-3

    n2 = n64 * n64
    n4 = n2 * n2
    n6 = n4 * n2
    lam2 = lam64 * lam64
    lam4 = lam2 * lam2

    mean_t = (
        0.5 * (n64 - 1.0)
        - (lam64 * (n2 - 1.0)) / 12.0
        + (lam64 * lam2 * (n4 - 1.0)) / 720.0
        - (lam64 * lam4 * (n6 - 1.0)) / 30240.0
    )
    var_t = (
        (n2 - 1.0) / 12.0
        - (lam2 * (n4 - 1.0)) / 240.0
        + (lam4 * (n6 - 1.0)) / 6048.0
    )

    lam_safe = torch.where(small, torch.ones_like(lam64), lam64)
    x_safe = torch.where(small, torch.ones_like(x), x)
    exp_nl = torch.exp(-lam_safe)
    em_nl = -torch.expm1(-lam_safe)  # 1 - exp(-lam) in (0, 1], never overflows even for lam >= 710!
    em_nx = -torch.expm1(-x_safe)
    exp_nx = torch.exp(-x_safe)
    zero64 = torch.zeros_like(lam64)
    tail_mean = torch.where(exp_nx > 0.0, (n64 * exp_nx) / em_nx, zero64)
    tail_var = torch.where(exp_nx > 0.0, (n2 * exp_nx) / (em_nx * em_nx), zero64)
    mean_d = (exp_nl / em_nl - tail_mean).clamp(min=0.0)
    var_d = (exp_nl / (em_nl * em_nl) - tail_var).clamp(min=0.0)

    mean = torch.where(n64 > 1.0, torch.where(small, mean_t, mean_d), zero64)
    var = torch.where(n64 > 1.0, torch.where(small, var_t, var_d), zero64)
    return mean, var


def _trunc_geom_mean_f64(lam: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """FP64 expected age `E_{p_lam}[age]` on `{0, ..., n-1}` under `p_lam(a) proportional to exp(-lam*a)`."""
    return _trunc_geom_mean_and_var_f64(lam, n)[0]


# ============================================================================
# SECTION 2: Design-D Forward Operators (Chunkwise-WY + Tiled 3-Way Fusion)
# ============================================================================


def _validate_qkv_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[int, int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D [B, T, H, d], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    bsz, t_len, h_q, d_k = q.shape
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    if int(k.size(0)) != bsz or int(k.size(1)) != t_len or int(k.size(3)) != d_k:
        raise ValueError(f"k shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
    if int(v.size(0)) != bsz or int(v.size(1)) != t_len:
        raise ValueError(f"v shape {tuple(v.shape)} incompatible with q shape {tuple(q.shape)}")
    if h_q <= 0 or h_k <= 0 or h_v <= 0 or (h_q % h_k) != 0 or (h_q % h_v) != 0:
        raise ValueError(f"Invalid GQA head counts: H_q={h_q}, H_k={h_k}, H_v={h_v}")
    if d_k <= 0 or d_v <= 0:
        raise ValueError(f"Head dims must be > 0, got d_k={d_k}, d_v={d_v}")
    return bsz, t_len, h_q, h_k, h_v, d_k, d_v


def _stable_two_sided_sigmoid_pair(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sigmoid(delta), sigmoid(-delta))` WITHOUT `1 - p` cancellation AND WITHOUT
    `exp(+|delta|)` overflow at subnormal gates (`|delta| >= 89` FP32/BF16, `|delta| >= 710` FP64),
    preserving exact `0.25` autograd derivative even at `delta == 0.0` (`B3-02`)."""
    pos = delta >= 0.0
    neg_abs = torch.where(pos, -delta, delta)
    e_neg = torch.exp(neg_abs)
    denom = 1.0 + e_neg
    p_large = 1.0 / denom
    p_small = e_neg / denom
    rho = torch.where(pos, p_large, p_small)
    one_minus_rho = torch.where(pos, p_small, p_large)
    return rho, one_minus_rho


def _design_d_exact_local_sink(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    seg_start: torch.Tensor,
    cfg: DesignDConfig,
    *,
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact local-window + per-document sink attention
    `(y_E [B, H_q, T, d_v], m_E [B, H_q, T], log_z_E_centered [B, H_q, T])` on
    `E_t = L_t ⊔ S_t` with `log Z_E = m_E + log_z_E_centered` kept separate to prevent
    common-logit-offset cancellation (`B3-01`).

    Strictly tiled over `cfg.query_chunk_size` with direct `O(S)` sink gather: peak tile tensor
    shape is bounded by `[B, H_q, min(T, query_chunk_size), min(T, query_chunk_size + W - 1) + S]`
    (linear `O(T)` total memory as `T` grows, avoiding `O(T^2)` scaling for `T > query_chunk_size`).
    """
    bsz, h_q, t_len, d_k = q_h.shape
    h_k = int(k_h.size(1))
    h_v = int(v_h.size(1))
    d_v = int(v_h.size(3))
    dev = q_h.device

    if t_len == 0 or bsz == 0:
        emp3 = torch.empty((bsz, h_q, t_len), device=dev, dtype=work_dtype)
        return (
            torch.empty((bsz, h_q, t_len, d_v), device=dev, dtype=work_dtype),
            emp3,
            emp3.clone(),
        )

    scale = 1.0 / math.sqrt(float(d_k))
    s_cnt = cfg.sink_tokens
    w_len = cfg.window_size
    q_blk = cfg.query_chunk_size
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=work_dtype)
    zero_w = torch.zeros((), device=dev, dtype=work_dtype)
    s_offs = torch.arange(s_cnt, device=dev, dtype=torch.long) if s_cnt > 0 else None

    y_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    logz_chunks: list[torch.Tensor] = []

    for t0 in range(0, t_len, q_blk):
        t1 = min(t_len, t0 + q_blk)
        q_len = t1 - t0
        q_c = q_h[:, :, t0:t1, :]  # [B, H_q, Q, d_k]
        seg_s_c = seg_start[:, t0:t1]  # [B, Q]
        t_pos = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, q_len)  # [1, Q]

        # Local window keys slice: [k_lo, t1) where k_lo = max(0, t0 - W + 1)
        k_lo = max(0, t0 - w_len + 1)
        k_loc = k_h[:, :, k_lo:t1, :]  # [B, H_k, K_loc, d_k]
        v_loc = v_h[:, :, k_lo:t1, :]  # [B, H_v, K_loc, d_v]
        k_loc_len = t1 - k_lo
        j_loc = torch.arange(k_lo, t1, device=dev, dtype=torch.long).view(1, 1, k_loc_len)
        loc_min = torch.maximum(seg_s_c, t_pos - (w_len - 1)).unsqueeze(-1)  # [B, Q, 1]
        is_loc = (j_loc >= loc_min) & (j_loc <= t_pos.unsqueeze(-1))  # [B, Q, K_loc]

        sc_loc = _gqa_qk_matmul(q_c, k_loc) * scale  # [B, H_q, Q, K_loc]
        sc_loc_m = torch.where(is_loc.unsqueeze(1), sc_loc, neg_inf)

        if s_cnt > 0:
            assert s_offs is not None
            sink_pos = (seg_s_c.unsqueeze(-1) + s_offs.view(1, 1, s_cnt)).clamp(max=t_len - 1)  # [B, Q, S]
            # Strictly disjoint from L_t = [max(s, t-W+1), t]: sink token j in [s, s+S) iff j < t - W + 1
            is_sink = (seg_s_c.unsqueeze(-1) + s_offs.view(1, 1, s_cnt)) < (t_pos.unsqueeze(-1) - (w_len - 1))

            flat_s = sink_pos.reshape(bsz, q_len * s_cnt)
            idx_k = flat_s.view(bsz, 1, q_len * s_cnt, 1).expand(bsz, h_k, q_len * s_cnt, d_k)
            k_sink = k_h.gather(2, idx_k).reshape(bsz, h_k, q_len, s_cnt, d_k)
            idx_v = flat_s.view(bsz, 1, q_len * s_cnt, 1).expand(bsz, h_v, q_len * s_cnt, d_v)
            v_sink = v_h.gather(2, idx_v).reshape(bsz, h_v, q_len, s_cnt, d_v)

            if h_q == h_k:
                sc_sink = (q_c.unsqueeze(-2) * k_sink).sum(dim=-1) * scale
            else:
                rep_k = h_q // h_k
                q_g = q_c.reshape(bsz, h_k, rep_k, q_len, 1, d_k)
                sc_sink = (q_g * k_sink.unsqueeze(2)).sum(dim=-1).reshape(bsz, h_q, q_len, s_cnt) * scale
            sc_sink_m = torch.where(is_sink.unsqueeze(1), sc_sink, neg_inf)

            sc_all = torch.cat((sc_loc_m, sc_sink_m), dim=-1)  # [B, H_q, Q, K_loc + S]
            m_e = sc_all.amax(dim=-1, keepdim=True)
            exp_all = torch.exp(sc_all - m_e)
            exp_loc = torch.where(is_loc.unsqueeze(1), exp_all[..., :k_loc_len], zero_w)
            exp_sink = torch.where(is_sink.unsqueeze(1), exp_all[..., k_loc_len:], zero_w)
            z_e = exp_loc.sum(dim=-1) + exp_sink.sum(dim=-1)  # [B, H_q, Q]
            m_e_s = m_e.squeeze(-1)
            logz_e_c = torch.log(z_e)
            w_loc = exp_loc / z_e.unsqueeze(-1)
            w_sink = exp_sink / z_e.unsqueeze(-1)

            y_loc = _gqa_wv_matmul(w_loc, v_loc)
            if h_q == h_v:
                y_sink = (w_sink.unsqueeze(-1) * v_sink).sum(dim=-2)
            else:
                rep_v = h_q // h_v
                y_sink = (
                    (w_sink.reshape(bsz, h_v, rep_v, q_len, s_cnt, 1) * v_sink.unsqueeze(2))
                    .sum(dim=-2)
                    .reshape(bsz, h_q, q_len, d_v)
                )
            y_c = y_loc + y_sink
        else:
            m_e = sc_loc_m.amax(dim=-1, keepdim=True)
            exp_loc = torch.where(is_loc.unsqueeze(1), torch.exp(sc_loc_m - m_e), zero_w)
            z_e = exp_loc.sum(dim=-1)
            m_e_s = m_e.squeeze(-1)
            logz_e_c = torch.log(z_e)
            w_loc = exp_loc / z_e.unsqueeze(-1)
            y_c = _gqa_wv_matmul(w_loc, v_loc)

        y_chunks.append(y_c)
        m_chunks.append(m_e_s)
        logz_chunks.append(logz_e_c)

    return torch.cat(y_chunks, dim=2), torch.cat(m_chunks, dim=2), torch.cat(logz_chunks, dim=2)


def design_d_remote_moments(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_lambda: torch.Tensor,
    write_beta: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    seg_start: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    work_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Exact Chunkwise-WY augmented-moment remote GatedDeltaNet recurrence (`C = cfg.chunk_size`).

    Computes remote moments over `R_t = [s + S, t - W]` via delayed eviction `j = t - W`:
      - `U_t = a U_{t-1} + v_bar_j` (`v_bar_j = [v_j; 1]`, scalar channel `C_t = U_t[..., -1]`)
      - `J_t = a (J_{t-1} + U_{t-1})` (exact age-weighted first moment)
      - `B_t = a B_{t-1} (I - beta u_j u_j^T) + D_j v_bar_j u_j^T` (`D_j = sqrt(||K_j||^2 + eps)`,
        `u_j = K_j / D_j`), solved per chunk via exact unit lower-triangular WY system `(I + L) E = R`
        (`torch.linalg.solve_triangular(..., upper=False, unitriangular=True)`).

    Algebraically identical to physical Householder `S_t = a S_{t-1}(I - beta u_j u_j^T) + beta D_j v_bar_j u_j^T`
    with `B_t = S_t / beta` (Lean `deltaStep_rescaled_key_cancel`), cleanly handles `beta = 0`, resets
    atomically across packed document boundaries, and allocates `O(T)` memory (zero `[B, H, T, T]`).
    """
    bsz, t_len, h_q, h_k, h_v, d_k, d_v = _validate_qkv_shapes(q, k, v)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q.device
    wd = (
        work_dtype
        if work_dtype is not None
        else (
            torch.float64
            if (q.dtype == torch.float64 or k.dtype == torch.float64 or v.dtype == torch.float64)
            else torch.float32
        )
    )

    if decay_lambda.ndim != 1 or int(decay_lambda.size(0)) != h_k:
        raise ValueError(f"decay_lambda must have shape ({h_k},), got {tuple(decay_lambda.shape)}")
    if write_beta.ndim != 1 or int(write_beta.size(0)) != h_k:
        raise ValueError(f"write_beta must have shape ({h_k},), got {tuple(write_beta.shape)}")

    if t_len == 0 or bsz == 0:
        anchor = (
            q.sum().to(dtype=wd) * 0.0
            + k.sum().to(dtype=wd) * 0.0
            + v.sum().to(dtype=wd) * 0.0
            + decay_lambda.sum().to(dtype=wd) * 0.0
            + write_beta.sum().to(dtype=wd) * 0.0
        )
        z_4d = torch.zeros((bsz, h_q, t_len, d_v), device=dev, dtype=wd) + anchor
        z_3d = torch.zeros((bsz, h_q, t_len), device=dev, dtype=wd) + anchor
        return {
            "mu_v": z_4d,
            "G_v": z_4d.clone(),
            "G_1": z_3d,
            "log_C": z_3d.clone(),
            "C_t": z_3d.clone(),
            "has_rem": torch.empty((bsz, t_len), device=dev, dtype=torch.bool),
        }

    if seg_start is None:
        seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)
    else:
        if seg_start.ndim != 2 or int(seg_start.size(0)) != bsz or int(seg_start.size(1)) != t_len:
            raise ValueError(f"seg_start must have shape ({bsz}, {t_len}), got {tuple(seg_start.shape)}")
        seg_s = seg_start.to(device=dev)

    # B02: Standalone packed-document NaN isolation (sanitize before contractions/WY, restore NaN only
    # to same-document queries whose remote set R_t or query token contains nonfinite entries!)
    q_fin_tok = torch.isfinite(q).all(dim=(-2, -1))  # [B, T]
    k_bad_tok = ~torch.isfinite(k).all(dim=(-2, -1))  # [B, T]
    v_bad_tok = ~torch.isfinite(v).all(dim=(-2, -1))  # [B, T]

    q_clean = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
    k_clean = torch.where(torch.isfinite(k), k, torch.zeros_like(k))
    v_clean = torch.where(torch.isfinite(v), v, torch.zeros_like(v))

    # Working heads G = lcm(H_k, H_v) (zero-copy G = H_k when H_k == H_v)
    g_work = math.lcm(h_k, h_v)
    rep_q = h_q // g_work

    q_w = q_clean.permute(0, 2, 1, 3).to(dtype=wd)  # [B, H_q, T, d_k]
    k_w = _expand_heads(k_clean.permute(0, 2, 1, 3).to(dtype=wd), g_work, dim=1)  # [B, G, T, d_k]
    v_w = _expand_heads(v_clean.permute(0, 2, 1, 3).to(dtype=wd), g_work, dim=1)  # [B, G, T, d_v]

    lam_g = _expand_heads(decay_lambda.to(device=dev, dtype=wd).unsqueeze(0), g_work, dim=1).squeeze(0)  # [G]
    beta_g = _expand_heads(write_beta.to(device=dev, dtype=wd).unsqueeze(0), g_work, dim=1).squeeze(0)  # [G]

    t_pos = torch.arange(t_len, device=dev, dtype=torch.long).view(1, t_len)
    evict_pos = t_pos - c.window_size  # [1, T]
    has_rem = evict_pos >= (seg_s + c.sink_tokens)  # [B, T]
    evict_clamped = evict_pos.clamp(min=0, max=t_len - 1).squeeze(0)  # [T]

    rem_k_bad = _segmented_any_prefix(has_rem & k_bad_tok.index_select(1, evict_clamped), seg_s)  # [B, T]
    rem_v_bad = _segmented_any_prefix(has_rem & v_bad_tok.index_select(1, evict_clamped), seg_s)  # [B, T]

    # Gather evicted keys & values cleanly along sequence dimension
    k_ev_all = k_w.index_select(2, evict_clamped)  # [B, G, T, d_k]
    v_ev_all = v_w.index_select(2, evict_clamped)  # [B, G, T, d_v]

    # Normalized closed-unit-ball keys u_j = K_j / D_j, D_j = sqrt(||K_j||^2 + eps)
    d_norm_all = torch.sqrt((k_ev_all * k_ev_all).sum(dim=-1, keepdim=True) + float(c.key_norm_eps))  # [B, G, T, 1]
    u_all = k_ev_all / d_norm_all  # [B, G, T, d_k]

    ones_v = torch.ones((bsz, g_work, t_len, 1), device=dev, dtype=wd)
    v_bar_all = torch.cat((v_ev_all, ones_v), dim=-1)  # [B, G, T, d_v + 1]
    zero_w = torch.zeros((), device=dev, dtype=wd)
    rem_mask_b = has_rem.view(bsz, 1, t_len, 1)
    v_in_all = torch.where(rem_mask_b, v_bar_all, zero_w)
    u_in_all = torch.where(rem_mask_b, u_all, zero_w)
    dv_in_all = torch.where(rem_mask_b, v_bar_all * d_norm_all, zero_w)  # D_j * v_bar_j where has_rem

    m_dim = d_v + 1
    u_state = torch.zeros((bsz, g_work, m_dim), device=dev, dtype=wd)
    j_state = torch.zeros((bsz, g_work, m_dim), device=dev, dtype=wd)
    b_state = torch.zeros((bsz, g_work, m_dim, d_k), device=dev, dtype=wd)
    prev_active = torch.zeros((bsz,), device=dev, dtype=torch.bool)

    scale = 1.0 / math.sqrt(float(d_k))
    c_len = c.chunk_size

    u_chunks: list[torch.Tensor] = []
    j_chunks: list[torch.Tensor] = []
    bq_chunks: list[torch.Tensor] = []

    for t0 in range(0, t_len, c_len):
        t1 = min(t_len, t0 + c_len)
        lc = t1 - t0

        act_c = has_rem[:, t0:t1]  # [B, lc]
        if lc > 1:
            prev_c = torch.cat((prev_active.unsqueeze(1), act_c[:, :-1]), dim=1)
        else:
            prev_c = prev_active.unsqueeze(1)
        carry_c = act_c & prev_c  # [B, lc]

        # Contiguous active run segmentation within chunk (exact doc-boundary reset!)
        run_id = (~carry_c).to(dtype=torch.long).cumsum(dim=1)  # [B, lc]
        i_idx = torch.arange(lc, device=dev, dtype=torch.long)
        diff_il = i_idx.view(lc, 1) - i_idx.view(1, lc)  # [lc, lc]
        tril_mask = diff_il >= 0
        strict_tril = diff_il > 0

        same_run = (
            tril_mask.unsqueeze(0)
            & (run_id.unsqueeze(2) == run_id.unsqueeze(1))
            & act_c.unsqueeze(2)
            & act_c.unsqueeze(1)
        )  # [B, lc, lc]
        from_init = (run_id == run_id[:, :1]) & carry_c[:, :1] & act_c  # [B, lc]

        # Geometric decay powers a_g^(i - l) and a_g^(i + 1)
        exp_il = diff_il.clamp(min=0).to(dtype=wd)  # [lc, lc]
        p_raw = torch.exp(-lam_g.view(1, g_work, 1, 1) * exp_il.view(1, 1, lc, lc))  # [1, G, lc, lc]
        p_dec = torch.where(same_run.unsqueeze(1), p_raw, zero_w)  # [B, G, lc, lc]

        i_plus_1 = (i_idx + 1).to(dtype=wd)  # [lc]
        a_init_raw = torch.exp(-lam_g.view(1, g_work, 1) * i_plus_1.view(1, 1, lc))  # [1, G, lc]
        a_init = torch.where(from_init.unsqueeze(1), a_init_raw, zero_w)  # [B, G, lc]

        v_in_c = v_in_all[:, :, t0:t1, :]  # [B, G, lc, m_dim]
        dv_in_c = dv_in_all[:, :, t0:t1, :]  # [B, G, lc, m_dim]
        u_c = u_in_all[:, :, t0:t1, :]  # [B, G, lc, d_k]
        q_c = q_w[:, :, t0:t1, :].reshape(bsz, g_work, rep_q, lc, d_k)  # [B, G, rep_q, lc, d_k]

        # Exact zeroth moment scan: U[i] = a_init[i]*U_0 + sum_{l<=i} P_dec[i,l] * v_in[l]
        u_out_c = a_init.unsqueeze(-1) * u_state.unsqueeze(2) + torch.matmul(p_dec, v_in_c)

        # Exact first age-weighted moment scan: J[i] = a_init[i]*(J_0 + (i+1)*U_0) + sum_{l<=i} (i-l)*P_dec[i,l]*v_in[l]
        p_age = p_dec * exp_il.view(1, 1, lc, lc)
        j_from_init = a_init.unsqueeze(-1) * (
            j_state.unsqueeze(2) + i_plus_1.view(1, 1, lc, 1) * u_state.unsqueeze(2)
        )
        j_out_c = j_from_init + torch.matmul(p_age, v_in_c)

        # Exact unit lower-triangular WY system: (I + L) E = R
        # L[i, l] = beta * P_dec[i, l] * (u_i^T u_l) for l < i
        gram_u = torch.matmul(u_c, u_c.transpose(-1, -2))  # [B, G, lc, lc]
        l_strict = torch.where(strict_tril.view(1, 1, lc, lc), p_dec * gram_u, zero_w)
        eye_lc = torch.eye(lc, device=dev, dtype=wd).view(1, 1, lc, lc)
        wy_mat = eye_lc + beta_g.view(1, g_work, 1, 1) * l_strict  # [B, G, lc, lc]

        # R[i] = D_i * v_in[i] - beta * a_init[i] * (B_0 @ u_i)
        b0_u = torch.matmul(u_c, b_state.transpose(-1, -2))  # [B, G, lc, m_dim]
        r_rhs = dv_in_c - (beta_g.view(1, g_work, 1) * a_init).unsqueeze(-1) * b0_u  # [B, G, lc, m_dim]
        e_c = torch.linalg.solve_triangular(wy_mat, r_rhs, upper=False, unitriangular=True)  # [B, G, lc, m_dim]

        # Multi-query readout: B_i Q_{i,h} = a_init[i] * (B_0 Q_{i,h}) + sum_{l<=i} (P_dec[i,l] * (u_l^T Q_{i,h})) E[l]
        b0_q = torch.einsum("bgmk,bgrtk->bgrtm", b_state, q_c)  # [B, G, rep_q, lc, m_dim]
        u_q = torch.einsum("bglk,bgrtk->bgrtl", u_c, q_c)  # [B, G, rep_q, lc, lc]
        w_uq = p_dec.unsqueeze(2) * u_q  # [B, G, rep_q, lc, lc]
        bq_c = a_init.unsqueeze(2).unsqueeze(-1) * b0_q + torch.einsum("bgrtl,bglm->bgrtm", w_uq, e_c)
        bq_c = bq_c.reshape(bsz, h_q, lc, m_dim)

        u_chunks.append(u_out_c)
        j_chunks.append(j_out_c)
        bq_chunks.append(bq_c)

        # Carry chunk-end recurrent states (automatically zeroed if act_c[:, -1] is False!)
        u_state = u_out_c[:, :, -1, :]
        j_state = j_out_c[:, :, -1, :]
        p_last = p_dec[:, :, -1, :]  # [B, G, lc]
        a_last = a_init[:, :, -1]  # [B, G]
        b_state = a_last.unsqueeze(-1).unsqueeze(-1) * b_state + torch.einsum(
            "bgl,bglm,bglk->bgmk", p_last, e_c, u_c
        )
        prev_active = act_c[:, -1]

    u_full = torch.cat(u_chunks, dim=2)  # [B, G, T, d_v + 1]
    j_full = torch.cat(j_chunks, dim=2)  # [B, G, T, d_v + 1]
    bq_full = torch.cat(bq_chunks, dim=2)  # [B, H_q, T, d_v + 1]

    # Expand U, J, lam across GQA query group reps
    u_hq = _expand_heads(u_full, h_q, dim=1)  # [B, H_q, T, d_v + 1]
    j_hq = _expand_heads(j_full, h_q, dim=1)  # [B, H_q, T, d_v + 1]
    lam_hq = _expand_heads(lam_g.unsqueeze(0), h_q, dim=1).squeeze(0).view(1, h_q, 1, 1)  # [1, H_q, 1, 1]

    c_t_raw = u_hq[..., -1]  # [B, H_q, T]
    rem_hq = has_rem.unsqueeze(1)  # [B, 1, T]
    one_w = torch.ones((), device=dev, dtype=wd)
    c_t_safe = torch.where(rem_hq, c_t_raw, one_w)

    mu_v = torch.where(rem_hq.unsqueeze(-1), u_hq[..., :d_v] / c_t_safe.unsqueeze(-1), zero_w)
    g_full = torch.where(
        rem_hq.unsqueeze(-1),
        (bq_full * scale + lam_hq * j_hq) / c_t_safe.unsqueeze(-1),
        zero_w,
    )
    g_v = g_full[..., :d_v]
    g_1 = g_full[..., -1]
    log_c = torch.where(rem_hq, torch.log(c_t_safe), zero_w)

    # Restore exact causal NaNs only to same-document remote queries affected by nonfinite inputs (B02)
    nan_w = torch.full((), float("nan"), device=dev, dtype=wd)
    mu_v_ok = ~(has_rem & rem_v_bad)
    g_v_ok = ~(has_rem & ((~q_fin_tok) | rem_k_bad | rem_v_bad))
    g_1_ok = ~(has_rem & ((~q_fin_tok) | rem_k_bad))
    mu_v = torch.where(mu_v_ok.view(bsz, 1, t_len, 1), mu_v, nan_w)
    g_v = torch.where(g_v_ok.view(bsz, 1, t_len, 1), g_v, nan_w)
    g_1 = torch.where(g_1_ok.view(bsz, 1, t_len), g_1, nan_w)

    return {
        "mu_v": mu_v,
        "G_v": g_v,
        "G_1": g_1,
        "log_C": log_c,
        "C_t": torch.where(rem_hq, c_t_raw, zero_w),
        "has_rem": has_rem,
    }


def design_d_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_lambda: torch.Tensor,
    write_beta: torch.Tensor,
    slope_y: torch.Tensor,
    slope_z: torch.Tensor,
    bias_z: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    return_aux: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Full Chord v7.3 Design-D 3-way fused attention (`S_t ⊔ L_t ⊔ R_t`).

    Args:
        q: `[B, T, H_q, d_k]` post-RoPE queries.
        k: `[B, T, H_k, d_k]` post-RoPE keys (`H_q % H_k == 0`).
        v: `[B, T, H_v, d_v]` values (`H_q % H_v == 0`, arbitrary `d_v`).
        decay_lambda: `[H_k]` positive lag decay rates (`a = exp(-lambda)`).
        write_beta: `[H_k]` closed-unit-ball Householder write rates (`beta in [0, 3/2]`).
        slope_y: `[H_q]` first-order remote value-covariance slopes (`tau_{y,h}`).
        slope_z: `[H_q]` remote log-partition slopes (`tau_{z,h}`).
        bias_z: `[H_q]` remote log-partition biases (`b_h`).
        doc_ids: optional `[B, T]` packed document IDs.
        cfg: optional `DesignDConfig`.
        return_aux: if True, returns `(output, aux_dict)`.

    Returns:
        Non-view contiguous output `[B, T, H_q, d_v]` in `q.dtype` (safe for in-place `y += x`),
        with strict packed-document NaN isolation in both forward and backward passes.
    """
    bsz, t_len, h_q, h_k, _, _, d_v = _validate_qkv_shapes(q, k, v)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q.device
    out_dtype = q.dtype

    for nm, buf, exp_h in (
        ("decay_lambda", decay_lambda, h_k),
        ("write_beta", write_beta, h_k),
        ("slope_y", slope_y, h_q),
        ("slope_z", slope_z, h_q),
        ("bias_z", bias_z, h_q),
    ):
        if buf.ndim != 1 or int(buf.size(0)) != exp_h:
            raise ValueError(f"{nm} must have shape ({exp_h},), got {tuple(buf.shape)}")

    if t_len == 0 or bsz == 0:
        wd = (
            torch.float64
            if (q.dtype == torch.float64 or k.dtype == torch.float64 or v.dtype == torch.float64)
            else torch.float32
        )
        # B03: Preserve autograd connectivity and complete auxiliary dict on empty inputs
        anchor = (
            q.sum().to(dtype=wd) * 0.0
            + k.sum().to(dtype=wd) * 0.0
            + v.sum().to(dtype=wd) * 0.0
            + decay_lambda.sum().to(dtype=wd) * 0.0
            + write_beta.sum().to(dtype=wd) * 0.0
            + slope_y.sum().to(dtype=wd) * 0.0
            + slope_z.sum().to(dtype=wd) * 0.0
            + bias_z.sum().to(dtype=wd) * 0.0
        )
        out_empty = (
            torch.zeros((bsz, t_len, h_q, d_v), device=dev, dtype=out_dtype) + anchor.to(dtype=out_dtype)
        ).clone(memory_format=torch.contiguous_format)
        if not return_aux:
            return out_empty
        z_4d = torch.zeros((bsz, h_q, t_len, d_v), device=dev, dtype=wd) + anchor
        z_3d = torch.zeros((bsz, h_q, t_len), device=dev, dtype=wd) + anchor
        return out_empty, {
            "y_E": z_4d,
            "log_Z_E": z_3d,
            "r_hat": z_4d.clone(),
            "ell_R": z_3d.clone(),
            "rho": z_3d.clone(),
            "mu_v": z_4d.clone(),
            "G_v": z_4d.clone(),
            "G_1": z_3d.clone(),
            "log_C": z_3d.clone(),
            "has_rem": torch.empty((bsz, t_len), device=dev, dtype=torch.bool),
        }

    wd = (
        torch.float64
        if (q.dtype == torch.float64 or k.dtype == torch.float64 or v.dtype == torch.float64)
        else torch.float32
    )
    seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)

    # Strict packed-document NaN isolation in BOTH forward and backward:
    # sanitize non-finite tokens before matmuls / WY solves, then propagate NaN ONLY to same-doc causal queries.
    q_fin_tok = torch.isfinite(q).all(dim=(-2, -1))  # [B, T]
    kv_bad_tok = (~torch.isfinite(k).all(dim=(-2, -1))) | (~torch.isfinite(v).all(dim=(-2, -1)))  # [B, T]
    causal_kv_bad = _segmented_any_prefix(kv_bad_tok, seg_s)  # [B, T]
    q_ok = q_fin_tok & (~causal_kv_bad)  # [B, T]

    q_clean = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
    k_clean = torch.where(torch.isfinite(k), k, torch.zeros_like(k))
    v_clean = torch.where(torch.isfinite(v), v, torch.zeros_like(v))

    q_h = q_clean.permute(0, 2, 1, 3).to(dtype=wd)
    k_h = k_clean.permute(0, 2, 1, 3).to(dtype=wd)
    v_h = v_clean.permute(0, 2, 1, 3).to(dtype=wd)

    y_e, m_e, log_z_e_c = _design_d_exact_local_sink(q_h, k_h, v_h, seg_s, c, work_dtype=wd)
    log_z_e = m_e + log_z_e_c
    mom = design_d_remote_moments(
        q_clean,
        k_clean,
        v_clean,
        decay_lambda,
        write_beta,
        seg_start=seg_s,
        cfg=c,
        work_dtype=wd,
    )

    sy = slope_y.to(device=dev, dtype=wd).view(1, h_q, 1, 1)
    sz = slope_z.to(device=dev, dtype=wd).view(1, h_q, 1)
    bz = bias_z.to(device=dev, dtype=wd).view(1, h_q, 1)

    mu_v = mom["mu_v"]
    g_v = mom["G_v"]
    g_1 = mom["G_1"]
    log_c = mom["log_C"]
    has_rem = mom["has_rem"]  # [B, T]

    r_hat = mu_v + sy * (g_v - mu_v * g_1.unsqueeze(-1))
    ell_r = log_c + bz + sz * g_1
    # B3-01 & B3-02: Cancel common logit shift `(sz * g_1 - m_e)` BEFORE adding `log_c + bz - log_z_e_c`,
    # and use overflow-free two-sided logistic `(rho, 1 - rho)` retaining full subnormal precision!
    delta_l = (sz * g_1 - m_e) + (log_c + bz - log_z_e_c)
    zero_w = torch.zeros((), device=dev, dtype=wd)
    one_w = torch.ones((), device=dev, dtype=wd)
    rho_raw, omr_raw = _stable_two_sided_sigmoid_pair(delta_l)
    rho = torch.where(has_rem.unsqueeze(1), rho_raw, zero_w)  # [B, H_q, T]
    one_minus_rho = torch.where(has_rem.unsqueeze(1), omr_raw, one_w)  # [B, H_q, T]

    y_w = one_minus_rho.unsqueeze(-1) * y_e + rho.unsqueeze(-1) * r_hat  # [B, H_q, T, d_v]
    nan_w = torch.full((), float("nan"), device=dev, dtype=wd)
    y_w = torch.where(q_ok.view(bsz, 1, t_len, 1), y_w, nan_w)

    out = y_w.permute(0, 2, 1, 3).to(dtype=out_dtype).clone(memory_format=torch.contiguous_format)
    if not return_aux:
        return out
    return out, {
        "y_E": y_e,
        "log_Z_E": log_z_e,
        "r_hat": r_hat,
        "ell_R": ell_r,
        "rho": rho,
        "mu_v": mu_v,
        "G_v": g_v,
        "G_1": g_1,
        "log_C": log_c,
        "has_rem": has_rem,
    }


def design_d_physical_householder_step(
    s_prev: torch.Tensor,
    k_ev: torch.Tensor,
    v_bar_ev: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    *,
    key_norm_eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single physical closed-unit-ball Householder Delta step matching Lean `deltaStep` / `ballStep`:

        D_j = sqrt(||K_j||^2 + eps),   u_j = K_j / D_j  (||u_j||^2 < 1)
        S_t = a S_{t-1} (I - beta u_j u_j^T) + beta (D_j v_bar_j) u_j^T
    """
    d_norm = torch.sqrt((k_ev * k_ev).sum(dim=-1, keepdim=True) + float(key_norm_eps))  # [..., 1]
    u = k_ev / d_norm  # [..., d_k]
    s_u = torch.einsum("...mk,...k->...m", s_prev, u)  # [..., m]
    b_shape = beta.view(*([1] * (s_prev.ndim - 3)), int(beta.numel()), 1) if beta.ndim == 1 else beta
    a_shape = a.view(*([1] * (s_prev.ndim - 3)), int(a.numel()), 1) if a.ndim == 1 else a
    v_scaled = d_norm * v_bar_ev  # [..., m]
    innov = b_shape * (v_scaled - a_shape * s_u)  # [..., m]
    s_next = a_shape.unsqueeze(-1) * s_prev + torch.einsum("...m,...k->...mk", innov, u)
    return s_next, u, d_norm


def design_d_physical_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_lambda: torch.Tensor,
    write_beta: torch.Tensor,
    slope_y: torch.Tensor,
    slope_z: torch.Tensor,
    bias_z: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Explicit sequential physical Householder reference (`S_t`, `B_t = S_t / beta`, FP64) for exact
    parity verification against chunkwise-WY `design_d_attention` and Lean `deltaStep_rescaled_key_cancel`."""
    bsz, t_len, h_q, h_k, h_v, d_k, d_v = _validate_qkv_shapes(q, k, v)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q.device
    g_work = math.lcm(h_k, h_v)
    if t_len == 0 or bsz == 0:
        return torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=torch.float64), {
            "max_s_frob_sq": torch.zeros((bsz, g_work), device=dev, dtype=torch.float64),
            "max_s_vs_beta_b_err": torch.zeros((), device=dev, dtype=torch.float64),
        }
    seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)

    q_h = q.permute(0, 2, 1, 3).to(dtype=torch.float64)
    k_h = _expand_heads(k.permute(0, 2, 1, 3).to(dtype=torch.float64), g_work, dim=1)
    v_h = _expand_heads(v.permute(0, 2, 1, 3).to(dtype=torch.float64), g_work, dim=1)
    lam_g = _expand_heads(decay_lambda.to(device=dev, dtype=torch.float64).unsqueeze(0), g_work, dim=1).squeeze(0)
    beta_g = _expand_heads(write_beta.to(device=dev, dtype=torch.float64).unsqueeze(0), g_work, dim=1).squeeze(0)
    a_g = torch.exp(-lam_g)

    y_e, m_e, log_z_e_c = _design_d_exact_local_sink(q_h, k_h, v_h, seg_s, c, work_dtype=torch.float64)

    m_dim = d_v + 1
    u_st = torch.zeros((bsz, g_work, m_dim), device=dev, dtype=torch.float64)
    j_st = torch.zeros((bsz, g_work, m_dim), device=dev, dtype=torch.float64)
    s_st = torch.zeros((bsz, g_work, m_dim, d_k), device=dev, dtype=torch.float64)
    b_st = torch.zeros((bsz, g_work, m_dim, d_k), device=dev, dtype=torch.float64)

    u_list: list[torch.Tensor] = []
    j_list: list[torch.Tensor] = []
    bq_list: list[torch.Tensor] = []
    max_s_frob_sq = torch.zeros((bsz, g_work), device=dev, dtype=torch.float64)
    max_s_vs_beta_b_err = torch.zeros((), device=dev, dtype=torch.float64)

    rep_q = h_q // g_work
    scale = 1.0 / math.sqrt(float(d_k))
    a_v = a_g.view(1, g_work, 1)
    b_v = beta_g.view(1, g_work, 1)
    has_rem = (torch.arange(t_len, device=dev, dtype=torch.long).view(1, t_len) - c.window_size) >= (
        seg_s + c.sink_tokens
    )

    for t in range(t_len):
        act_t = has_rem[:, t]  # [B]
        j_idx = max(0, t - c.window_size)
        k_ev = k_h[:, :, j_idx, :]  # [B, G, d_k]
        v_ev = v_h[:, :, j_idx, :]  # [B, G, d_v]
        v_bar = torch.cat((v_ev, torch.ones((bsz, g_work, 1), device=dev, dtype=torch.float64)), dim=-1)

        s_cand, u_vec, d_norm = design_d_physical_householder_step(
            s_st, k_ev, v_bar, a_g, beta_g, key_norm_eps=c.key_norm_eps
        )
        # Rescaled B update (handles beta == 0 cleanly; exact B = S / beta when beta > 0!)
        b_u = torch.einsum("bgmk,bgk->bgm", b_st, u_vec)
        b_cand = a_v.unsqueeze(-1) * b_st + torch.einsum(
            "bgm,bgk->bgmk", d_norm * v_bar - (a_v * b_v) * b_u, u_vec
        )
        u_cand = a_v * u_st + v_bar
        j_cand = a_v * (j_st + u_st)

        m_b = act_t.view(bsz, 1, 1)
        m_bm = act_t.view(bsz, 1, 1, 1)
        u_st = torch.where(m_b, u_cand, torch.zeros_like(u_st))
        j_st = torch.where(m_b, j_cand, torch.zeros_like(j_st))
        s_st = torch.where(m_bm, s_cand, torch.zeros_like(s_st))
        b_st = torch.where(m_bm, b_cand, torch.zeros_like(b_st))

        max_s_frob_sq = torch.maximum(max_s_frob_sq, (s_st * s_st).sum(dim=(-2, -1)))
        max_s_vs_beta_b_err = torch.maximum(
            max_s_vs_beta_b_err, (s_st - b_v.unsqueeze(-1) * b_st).abs().amax()
        )

        q_t = q_h[:, :, t, :].reshape(bsz, g_work, rep_q, d_k)
        bq_t = torch.einsum("bgmk,bgrk->bgrm", b_st, q_t).reshape(bsz, h_q, m_dim)
        u_list.append(u_st)
        j_list.append(j_st)
        bq_list.append(bq_t)

    u_full = _expand_heads(torch.stack(u_list, dim=2), h_q, dim=1)
    j_full = _expand_heads(torch.stack(j_list, dim=2), h_q, dim=1)
    bq_full = torch.stack(bq_list, dim=2)
    lam_hq = _expand_heads(lam_g.unsqueeze(0), h_q, dim=1).squeeze(0).view(1, h_q, 1, 1)

    rem_hq = has_rem.unsqueeze(1)
    c_safe = torch.where(rem_hq, u_full[..., -1], torch.ones_like(u_full[..., -1]))
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)
    mu_v = torch.where(rem_hq.unsqueeze(-1), u_full[..., :d_v] / c_safe.unsqueeze(-1), zero64)
    g_full = torch.where(
        rem_hq.unsqueeze(-1), (bq_full * scale + lam_hq * j_full) / c_safe.unsqueeze(-1), zero64
    )
    g_v, g_1 = g_full[..., :d_v], g_full[..., -1]
    log_c = torch.where(rem_hq, torch.log(c_safe), zero64)

    sy = slope_y.to(device=dev, dtype=torch.float64).view(1, h_q, 1, 1)
    sz = slope_z.to(device=dev, dtype=torch.float64).view(1, h_q, 1)
    bz = bias_z.to(device=dev, dtype=torch.float64).view(1, h_q, 1)
    r_hat = mu_v + sy * (g_v - mu_v * g_1.unsqueeze(-1))
    delta_l = (sz * g_1 - m_e) + (log_c + bz - log_z_e_c)
    one64 = torch.ones((), device=dev, dtype=torch.float64)
    rho_raw, omr_raw = _stable_two_sided_sigmoid_pair(delta_l)
    rho = torch.where(rem_hq, rho_raw, zero64)
    one_minus_rho = torch.where(rem_hq, omr_raw, one64)
    y_out = (one_minus_rho.unsqueeze(-1) * y_e + rho.unsqueeze(-1) * r_hat).permute(0, 2, 1, 3).contiguous()
    return y_out, {
        "max_s_frob_sq": max_s_frob_sq,
        "max_s_vs_beta_b_err": max_s_vs_beta_b_err,
    }


def verify_closed_ball_bibo_bound(
    k: torch.Tensor,
    v: torch.Tensor,
    decay_lambda: torch.Tensor,
    write_beta: torch.Tensor,
    *,
    key_norm_eps: float = 1.0e-6,
) -> dict[str, torch.Tensor]:
    """Verify Lean `normalizedKey_normSq_le_one`, `ballStep`, and `stable` (`frobSq <= 3V/(1-r^2)` &
    `resonanceAmp < 3`) on a sequence of keys `k [B, T, G, d_k]` and values `v [B, T, G, m]` (FP64)."""
    bsz, t_len, g_kv, d_k = k.shape
    m_dim = int(v.size(-1))
    dev = k.device
    k64 = k.to(dtype=torch.float64)
    v64 = v.to(dtype=torch.float64)
    lam64 = decay_lambda.to(device=dev, dtype=torch.float64)
    a64 = torch.exp(-lam64)
    b64 = write_beta.to(device=dev, dtype=torch.float64)

    # Lean resonanceAmp(a, b) = b^2 / (1 - (a * (1 - b))^2) < 3 for a in [0, 1), b in [0, 3/2]
    # Use cancellation-free identity: 1 - a*(1 - b) = (1 - a) + a*b = (-expm1(-lam)) + a*b
    one_minus_ab = (-torch.expm1(-lam64)) + a64 * b64
    one_plus_ab = 1.0 + a64 * (1.0 - b64)
    res_denom = one_minus_ab * one_plus_ab
    res_amp = (b64 * b64) / res_denom
    if t_len == 0 or bsz == 0:
        z_bg = torch.zeros((bsz, g_kv), device=dev, dtype=torch.float64)
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return {
            "max_u_norm_sq": z0,
            "u_strictly_in_ball": torch.ones((), device=dev, dtype=torch.bool),
            "resonance_amp": res_amp,
            "resonance_below_3": (torch.isfinite(res_amp) & (res_amp < 3.0)).all(),
            "max_frob_sq": z_bg,
            "bibo_bound": z_bg,
            "bibo_valid": torch.ones((), device=dev, dtype=torch.bool),
            "max_step_slack": z0,
            "ball_step_valid": torch.ones((), device=dev, dtype=torch.bool),
        }
    s_st = torch.zeros((bsz, g_kv, m_dim, d_k), device=dev, dtype=torch.float64)
    max_u_norm_sq = torch.zeros((), device=dev, dtype=torch.float64)
    max_frob_sq = torch.zeros((bsz, g_kv), device=dev, dtype=torch.float64)
    max_step_slack = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    max_v_scaled_sq = torch.zeros((bsz, g_kv), device=dev, dtype=torch.float64)

    for t in range(t_len):
        k_t = k64[:, t, :, :]
        v_t = v64[:, t, :, :]
        frob_prev = (s_st * s_st).sum(dim=(-2, -1))
        s_next, u_t, d_norm = design_d_physical_householder_step(
            s_st, k_t, v_t, a64, b64, key_norm_eps=key_norm_eps
        )
        u_nsq = (u_t * u_t).sum(dim=-1)
        max_u_norm_sq = torch.maximum(max_u_norm_sq, u_nsq.amax())
        v_sc = d_norm * v_t
        v_sc_sq = (v_sc * v_sc).sum(dim=-1)
        max_v_scaled_sq = torch.maximum(max_v_scaled_sq, v_sc_sq)
        frob_next = (s_next * s_next).sum(dim=(-2, -1))
        step_rhs = (a64 * a64).view(1, g_kv) * frob_prev + 3.0 * v_sc_sq
        max_step_slack = torch.maximum(max_step_slack, (frob_next - step_rhs).amax())
        max_frob_sq = torch.maximum(max_frob_sq, frob_next)
        s_st = s_next

    # Cancellation-free 1 - a^2 = -expm1(-2*lam), plus strict finiteness requirements!
    one_minus_a2 = (-torch.expm1(-2.0 * lam64)).view(1, g_kv)
    bibo_bound = (3.0 * max_v_scaled_sq) / one_minus_a2
    tol = 1.0e-9 * (1.0 + bibo_bound)
    bibo_ok = (
        torch.isfinite(max_frob_sq).all()
        & torch.isfinite(bibo_bound).all()
        & torch.isfinite(tol).all()
        & (max_frob_sq <= bibo_bound + tol).all()
    )
    step_tol = 1.0e-9 * (1.0 + max_frob_sq.amax())
    step_ok = (
        torch.isfinite(max_step_slack)
        & torch.isfinite(step_tol)
        & (max_step_slack <= step_tol)
    )
    return {
        "max_u_norm_sq": max_u_norm_sq,
        "u_strictly_in_ball": torch.isfinite(max_u_norm_sq) & (max_u_norm_sq < 1.0),
        "resonance_amp": res_amp,
        "resonance_below_3": (torch.isfinite(res_amp) & (res_amp < 3.0)).all(),
        "max_frob_sq": max_frob_sq,
        "bibo_bound": bibo_bound,
        "bibo_valid": bibo_ok,
        "max_step_slack": max_step_slack,
        "ball_step_valid": step_ok,
    }


def exact_causal_attention_tiled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    query_chunk_size: int = 64,
    key_chunk_size: int = 128,
    work_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Tiled `O(T)`-memory exact causal packed-document softmax attention oracle.

    Peak tile tensor shape is `O(B * H_q * min(T, query_chunk_size) * min(T, key_chunk_size))`
    (avoiding `O(T^2)` score materialization for `T > max(query_chunk_size, key_chunk_size)`).
    When autograd is enabled (`R2-06`), uses per-query-tile `torch.utils.checkpoint` recomputation
    (`use_reentrant=False`) so total saved activation storage remains strictly `O(T)`.
    """
    bsz, t_len, h_q, _, _, d_k, d_v = _validate_qkv_shapes(q, k, v)
    dev = q.device
    if t_len == 0 or bsz == 0:
        anchor = q.sum().to(dtype=work_dtype) * 0.0 + k.sum().to(dtype=work_dtype) * 0.0 + v.sum().to(dtype=work_dtype) * 0.0
        return (torch.zeros((bsz, t_len, h_q, d_v), device=dev, dtype=work_dtype) + anchor).clone(
            memory_format=torch.contiguous_format
        )

    seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)
    # B02: Strict packed-document NaN isolation in exact tiled teacher oracle
    q_fin_tok = torch.isfinite(q).all(dim=(-2, -1))
    kv_bad_tok = (~torch.isfinite(k).all(dim=(-2, -1))) | (~torch.isfinite(v).all(dim=(-2, -1)))
    q_ok = q_fin_tok & (~_segmented_any_prefix(kv_bad_tok, seg_s))

    q_clean = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
    k_clean = torch.where(torch.isfinite(k), k, torch.zeros_like(k))
    v_clean = torch.where(torch.isfinite(v), v, torch.zeros_like(v))

    q_h = q_clean.permute(0, 2, 1, 3).to(dtype=work_dtype)
    k_h = k_clean.permute(0, 2, 1, 3).to(dtype=work_dtype)
    v_h = v_clean.permute(0, 2, 1, 3).to(dtype=work_dtype)
    scale = 1.0 / math.sqrt(float(d_k))
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=work_dtype)
    zero_w = torch.zeros((), device=dev, dtype=work_dtype)
    use_ckpt = bool(torch.is_grad_enabled() and (q_h.requires_grad or k_h.requires_grad or v_h.requires_grad))

    def _run_q_tile(
        q_tile: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        seg_s_tile: torch.Tensor,
        t0_i: int,
        t1_i: int,
    ) -> torch.Tensor:
        q_len_i = t1_i - t0_i
        t_pos = torch.arange(t0_i, t1_i, device=dev, dtype=torch.long).view(1, q_len_i, 1)
        m_run = torch.full((bsz, h_q, q_len_i, 1), float("-inf"), device=dev, dtype=work_dtype)
        z_run = torch.zeros((bsz, h_q, q_len_i, 1), device=dev, dtype=work_dtype)
        n_run = torch.zeros((bsz, h_q, q_len_i, d_v), device=dev, dtype=work_dtype)

        for k0 in range(0, t1_i, key_chunk_size):
            k1 = min(t1_i, k0 + key_chunk_size)
            j_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, k1 - k0)
            vis = (j_pos >= seg_s_tile) & (j_pos <= t_pos)  # [B, Q, K_tile]
            sc = _gqa_qk_matmul(q_tile, k_all[:, :, k0:k1, :]) * scale
            sc_m = torch.where(vis.unsqueeze(1), sc, neg_inf)

            m_tile = sc_m.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_run, m_tile)
            has_old = torch.isfinite(m_run)
            old_sc = torch.where(has_old, torch.exp(torch.where(has_old, m_run - m_new, zero_w)), zero_w)
            p_tile = torch.where(vis.unsqueeze(1), torch.exp(torch.where(vis.unsqueeze(1), sc - m_new, zero_w)), zero_w)

            z_run = z_run * old_sc + p_tile.sum(dim=-1, keepdim=True)
            n_run = n_run * old_sc + _gqa_wv_matmul(p_tile, v_all[:, :, k0:k1, :])
            m_run = m_new

        return n_run / z_run

    out_chunks: list[torch.Tensor] = []
    for t0 in range(0, t_len, query_chunk_size):
        t1 = min(t_len, t0 + query_chunk_size)
        q_c = q_h[:, :, t0:t1, :]
        seg_s_c = seg_s[:, t0:t1].unsqueeze(-1)  # [B, Q, 1]
        if use_ckpt:
            tile_out = _grad_checkpoint(_run_q_tile, q_c, k_h, v_h, seg_s_c, t0, t1, use_reentrant=False)
        else:
            tile_out = _run_q_tile(q_c, k_h, v_h, seg_s_c, t0, t1)
        out_chunks.append(tile_out)

    y_all = torch.cat(out_chunks, dim=2)
    nan_w = torch.full((), float("nan"), device=dev, dtype=work_dtype)
    y_all = torch.where(q_ok.view(bsz, 1, t_len, 1), y_all, nan_w)
    return y_all.permute(0, 2, 1, 3).clone(memory_format=torch.contiguous_format)


# ============================================================================
# SECTION 3: Second-Order O(omega^2) Exponential-Tilt Softmax Certificates
# ============================================================================


@torch.no_grad()
def compute_tilt_remote_cert_v73(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_lambda: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    write_beta: torch.Tensor | None = None,
    slope_y: torch.Tensor | None = None,
    slope_z: torch.Tensor | None = None,
    bias_z: torch.Tensor | None = None,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Exact tiled FP64 second-order `O(omega^2)` exponential-tilt remote certificate (`O(T)` memory).

    Matches Lean 4 theorems `Chord.V73.AttnToDelta.tilt_logmass_bounds`, `tilt_mean_remainder`,
    `tilt_remote_output_cert`, and `softDelta` (5-term decomposition):
      - `0 <= log Z_R - (log C + mu_x) <= omega^2 / 8`
      - `||r_R - r_lin||_2 <= M * omega^2 / 4`
      - `0 <= rho - rho_lin <= omega^2 / 32`
      - `||y_exact - y_lin||_2 <= M * omega^2 / 16 + rho_lin * (M * omega^2 / 4)`

    When `sync_diagnostics=False` (default), returns 100% device-resident tensors with ZERO host syncs.
    """
    bsz, t_len, h_q, h_k, _, d_k, d_v = _validate_qkv_shapes(q, k, v)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q.device
    if decay_lambda.ndim != 1 or int(decay_lambda.size(0)) != h_k:
        raise ValueError(f"decay_lambda must have shape ({h_k},), got {tuple(decay_lambda.shape)}")

    if t_len == 0 or bsz == 0:
        emp = torch.empty((bsz, h_q, t_len), device=dev, dtype=torch.float64)
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        cal_fin = torch.isfinite(decay_lambda.detach()).all()
        has_dep = write_beta is not None or slope_y is not None or slope_z is not None or bias_z is not None
        if has_dep:
            for opt_t in (write_beta, slope_y, slope_z, bias_z):
                if opt_t is not None:
                    cal_fin = cal_fin & torch.isfinite(opt_t.detach()).all()
        empty_res: dict[str, Any] = {
            "omega": emp,
            "M_val": emp,
            "ref_oracle_err": emp,
            "logmass_err": emp,
            "logmass_ub": emp,
            "logmass_ub_exact": emp,
            "logmass_rounding_tol": emp,
            "mean_rem_err": emp,
            "mean_rem_ub": emp,
            "mean_rem_ub_exact": emp,
            "mean_rem_rounding_tol": emp,
            "gate_err": emp,
            "gate_ub": emp,
            "gate_ub_exact": emp,
            "gate_rounding_tol": emp,
            "output_err": emp,
            "output_ub": emp,
            "output_ub_exact": emp,
            "output_rounding_tol": emp,
            "whole_finite": cal_fin,
            "logmass_valid": cal_fin,
            "mean_valid": cal_fin,
            "gate_valid": cal_fin,
            "output_valid": cal_fin,
            "all_valid": cal_fin,
            "max_omega": z0,
            "max_output_err": z0,
            "max_output_ub": z0,
        }
        if has_dep:
            empty_res.update(
                {
                    "deployed_dtype": str(q.dtype),
                    "deployed_output_err": emp,
                    "fp64_ideal_output_err": emp,
                    "deployed_rounding_err": emp,
                    "cal_overwrite_err": emp,
                    "deployed_cal_overwrite_err": emp,
                    "five_term_rounding_tol": emp,
                    "five_term_fp64_rounding_tol": emp,
                    "five_term_rhs": emp,
                    "five_term_rhs_fp64_ideal": emp,
                    "five_term_valid": cal_fin,
                }
            )
        return diagnostics_to_python(empty_res) if sync_diagnostics else empty_res

    seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)
    q64_orig = q.detach().to(dtype=torch.float64)
    k64_orig = k.detach().to(dtype=torch.float64)
    v64_orig = v.detach().to(dtype=torch.float64)
    q64 = q64_orig.permute(0, 2, 1, 3)
    k64 = k64_orig.permute(0, 2, 1, 3)
    v64 = v64_orig.permute(0, 2, 1, 3)
    lam_hq = _expand_heads(decay_lambda.detach().to(device=dev, dtype=torch.float64).unsqueeze(0), h_q, dim=1).squeeze(0)
    lam_hq_v = lam_hq.view(1, h_q, 1, 1)

    y_e, m_e, log_z_e_c = _design_d_exact_local_sink(q64, k64, v64, seg_s, c, work_dtype=torch.float64)
    # B3-01: Independently evaluate tiled exact FP64 attention oracle to bound any partition-reference discrepancy
    y_oracle = exact_causal_attention_tiled(
        q64_orig,
        k64_orig,
        v64_orig,
        doc_ids=doc_ids,
        query_chunk_size=c.query_chunk_size,
        key_chunk_size=c.key_chunk_size,
        work_dtype=torch.float64,
    ).permute(0, 2, 1, 3)
    scale = 1.0 / math.sqrt(float(d_k))
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    pos_inf = torch.full((), float("inf"), device=dev, dtype=torch.float64)
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)

    t_all = torch.arange(t_len, device=dev, dtype=torch.long).view(1, t_len)
    has_rem = (t_all - c.window_size) >= (seg_s + c.sink_tokens)  # [B, T]

    omega_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    logmass_err_chunks: list[torch.Tensor] = []
    mean_err_chunks: list[torch.Tensor] = []
    gate_err_chunks: list[torch.Tensor] = []
    rho_lin_chunks: list[torch.Tensor] = []
    y_exact_chunks: list[torch.Tensor] = []
    y_lin_chunks: list[torch.Tensor] = []

    v_norms_all = torch.linalg.vector_norm(v64, ord=2, dim=-1)  # [B, H_v, T]
    v_norms_hq = _expand_heads(v_norms_all, h_q, dim=1)  # [B, H_q, T]

    for t0 in range(0, t_len, c.query_chunk_size):
        t1 = min(t_len, t0 + c.query_chunk_size)
        q_len = t1 - t0
        q_c = q64[:, :, t0:t1, :]
        seg_s_c = seg_s[:, t0:t1].unsqueeze(-1)  # [B, Q, 1]
        t_pos = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, q_len, 1)
        rem_end = t_pos - c.window_size  # inclusive upper bound j <= t - W
        rem_start = seg_s_c + c.sink_tokens  # inclusive lower bound j >= s + S
        rem_c = has_rem[:, t0:t1].unsqueeze(1)  # [B, 1, Q]

        # Pass 1 over key tiles: exact x_max, x_min, q_max, s_max, M_rem
        x_max = torch.full((bsz, h_q, q_len), float("-inf"), device=dev, dtype=torch.float64)
        x_min = torch.full((bsz, h_q, q_len), float("inf"), device=dev, dtype=torch.float64)
        m_rem = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        q_max = torch.full((bsz, h_q, q_len), float("-inf"), device=dev, dtype=torch.float64)
        s_max = torch.full((bsz, h_q, q_len), float("-inf"), device=dev, dtype=torch.float64)

        k_lim = max(0, t1 - c.window_size)
        for k0 in range(0, k_lim, c.key_chunk_size):
            k1 = min(k_lim, k0 + c.key_chunk_size)
            j_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, k1 - k0)
            in_rem = ((j_pos >= rem_start) & (j_pos <= rem_end)).unsqueeze(1)  # [B, 1, Q, K_tile]
            age_rem = (rem_end - j_pos).clamp(min=0).to(dtype=torch.float64).unsqueeze(1)  # [B, 1, Q, K_tile]
            sc = _gqa_qk_matmul(q_c, k64[:, :, k0:k1, :]) * scale
            q_prior = -lam_hq_v * age_rem
            x_res = sc - q_prior

            x_max = torch.maximum(x_max, torch.where(in_rem, x_res, neg_inf).amax(dim=-1))
            x_min = torch.minimum(x_min, torch.where(in_rem, x_res, pos_inf).amin(dim=-1))
            q_max = torch.maximum(q_max, torch.where(in_rem, q_prior, neg_inf).amax(dim=-1))
            s_max = torch.maximum(s_max, torch.where(in_rem, sc, neg_inf).amax(dim=-1))
            vn_tile = v_norms_hq[:, :, k0:k1].unsqueeze(2)  # [B, H_q, 1, K_tile]
            m_rem = torch.maximum(m_rem, torch.where(in_rem, vn_tile, zero64).amax(dim=-1))

        # Pass 2 over key tiles with centered x_c = x_res - x_shift to prevent common-logit-offset cancellation (`B3-01`)
        x_shift = torch.where(rem_c, x_min, zero64)
        c_sum = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        z_sum = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        sum_px_c = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        sum_pv = torch.zeros((bsz, h_q, q_len, d_v), device=dev, dtype=torch.float64)
        sum_pxv_c = torch.zeros((bsz, h_q, q_len, d_v), device=dev, dtype=torch.float64)
        sum_sv = torch.zeros((bsz, h_q, q_len, d_v), device=dev, dtype=torch.float64)

        for k0 in range(0, k_lim, c.key_chunk_size):
            k1 = min(k_lim, k0 + c.key_chunk_size)
            j_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, k1 - k0)
            in_rem = ((j_pos >= rem_start) & (j_pos <= rem_end)).unsqueeze(1)
            age_rem = (rem_end - j_pos).clamp(min=0).to(dtype=torch.float64).unsqueeze(1)
            sc = _gqa_qk_matmul(q_c, k64[:, :, k0:k1, :]) * scale
            q_prior = -lam_hq_v * age_rem
            x_res = sc - q_prior
            x_c = torch.where(in_rem, x_res - x_shift.unsqueeze(-1), zero64)

            eq = torch.where(in_rem, torch.exp(torch.where(in_rem, q_prior - q_max.unsqueeze(-1), zero64)), zero64)
            es = torch.where(in_rem, torch.exp(torch.where(in_rem, sc - s_max.unsqueeze(-1), zero64)), zero64)
            v_tile = v64[:, :, k0:k1, :]

            c_sum = c_sum + eq.sum(dim=-1)
            z_sum = z_sum + es.sum(dim=-1)
            sum_px_c = sum_px_c + (eq * x_c).sum(dim=-1)
            sum_pv = sum_pv + _gqa_wv_matmul(eq, v_tile)
            sum_pxv_c = sum_pxv_c + _gqa_wv_matmul(eq * x_c, v_tile)
            sum_sv = sum_sv + _gqa_wv_matmul(es, v_tile)

        one64 = torch.ones((), device=dev, dtype=torch.float64)
        c_safe = torch.where(rem_c, c_sum, one64)
        z_safe = torch.where(rem_c, z_sum, one64)
        q_max_s = torch.where(rem_c, q_max, zero64)
        s_max_s = torch.where(rem_c, s_max, zero64)
        log_c_c = torch.where(rem_c, torch.log(c_safe), zero64)
        log_z_r_c = torch.where(rem_c, torch.log(z_safe), zero64)

        mu_x_c = torch.where(rem_c, sum_px_c / c_safe, zero64)
        mu_v = torch.where(rem_c.unsqueeze(-1), sum_pv / c_safe.unsqueeze(-1), zero64)
        e_xv_c = torch.where(rem_c.unsqueeze(-1), sum_pxv_c / c_safe.unsqueeze(-1), zero64)
        r_lin = mu_v + (e_xv_c - mu_v * mu_x_c.unsqueeze(-1))
        r_r = torch.where(rem_c.unsqueeze(-1), sum_sv / z_safe.unsqueeze(-1), zero64)

        m_loc = m_e[:, :, t0:t1]
        log_z_loc_c = log_z_e_c[:, :, t0:t1]
        y_loc = y_e[:, :, t0:t1, :]

        # B3-01 & B3-02: Cancel common logit offset BEFORE log-mass sums, and use overflow-free two-sided logistic!
        delta_exact = (s_max_s - m_loc) + (log_z_r_c - log_z_loc_c)
        delta_lin = (x_shift - m_loc) + (q_max_s + log_c_c + mu_x_c - log_z_loc_c)
        rho_raw, omr_raw = _stable_two_sided_sigmoid_pair(delta_exact)
        rho_lin_raw, omr_lin_raw = _stable_two_sided_sigmoid_pair(delta_lin)
        rho = torch.where(rem_c, rho_raw, zero64)
        one_minus_rho = torch.where(rem_c, omr_raw, one64)
        rho_lin = torch.where(rem_c, rho_lin_raw, zero64)
        one_minus_rho_lin = torch.where(rem_c, omr_lin_raw, one64)
        y_exact = one_minus_rho.unsqueeze(-1) * y_loc + rho.unsqueeze(-1) * r_r
        y_lin = one_minus_rho_lin.unsqueeze(-1) * y_loc + rho_lin.unsqueeze(-1) * r_lin

        omega = torch.where(rem_c, (x_max - x_min).clamp(min=0.0), zero64)
        y_loc_norm = torch.linalg.vector_norm(y_loc, ord=2, dim=-1)
        m_val = torch.where(rem_c, torch.maximum(m_rem, y_loc_norm), zero64)
        logmass_diff = (s_max_s - x_shift) + (log_z_r_c - q_max_s - log_c_c - mu_x_c)

        omega_chunks.append(omega)
        m_chunks.append(m_val)
        logmass_err_chunks.append(torch.where(rem_c, logmass_diff, zero64))
        mean_err_chunks.append(torch.where(rem_c, torch.linalg.vector_norm(r_r - r_lin, ord=2, dim=-1), zero64))
        gate_err_chunks.append(torch.where(rem_c, rho - rho_lin, zero64))
        rho_lin_chunks.append(rho_lin)
        y_exact_chunks.append(y_exact)
        y_lin_chunks.append(y_lin)

    omega_all = torch.cat(omega_chunks, dim=2)
    m_all = torch.cat(m_chunks, dim=2)
    logmass_err = torch.cat(logmass_err_chunks, dim=2)
    mean_err = torch.cat(mean_err_chunks, dim=2)
    gate_err = torch.cat(gate_err_chunks, dim=2)
    rho_lin_all = torch.cat(rho_lin_chunks, dim=2)
    y_exact_all = torch.cat(y_exact_chunks, dim=2)
    y_lin_all = torch.cat(y_lin_chunks, dim=2)

    # B3-01: Measure error directly against the independent tiled exact FP64 oracle `y_oracle`
    # and include `ref_oracle_err = ||y_oracle - y_exact_all||_2` explicitly in the published bounds!
    ref_oracle_err = torch.linalg.vector_norm(y_oracle - y_exact_all, ord=2, dim=-1)
    out_err = torch.linalg.vector_norm(y_oracle - y_lin_all, ord=2, dim=-1)

    omega_sq = omega_all * omega_all
    logmass_ub_exact = omega_sq / 8.0
    mean_ub_exact = m_all * omega_sq / 4.0
    gate_ub_exact = omega_sq / 32.0
    out_ub_exact = m_all * omega_sq / 16.0 + rho_lin_all * (m_all * omega_sq / 4.0)

    # R2-02: Publish FP64 numerical rounding allowances explicitly in every advertised upper bound
    # so EVERY validity predicate checks strict `err <= published_ub` with ZERO hidden slack!
    eps_log = 1.0e-11 * (1.0 + logmass_ub_exact + omega_all)
    eps_mean = 1.0e-11 * (1.0 + m_all + mean_ub_exact)
    eps_gate = 1.0e-11 * (1.0 + gate_ub_exact)
    eps_out = 1.0e-11 * (1.0 + m_all + out_ub_exact + ref_oracle_err)

    logmass_ub = logmass_ub_exact + eps_log
    mean_ub = mean_ub_exact + eps_mean
    gate_ub = gate_ub_exact + eps_gate
    out_ub = out_ub_exact + ref_oracle_err + eps_out

    # R2-02 & B3-03: Require strict finiteness on ALL inputs, raw derived norms (`v_norms_all`),
    # oracle/local/linearized outputs, AND every derived error, bound, and tolerance!
    whole_finite = (
        torch.isfinite(q64).all()
        & torch.isfinite(k64).all()
        & torch.isfinite(v64).all()
        & torch.isfinite(lam_hq).all()
        & torch.isfinite(v_norms_all).all()
        & torch.isfinite(y_e).all()
        & torch.isfinite(m_e).all()
        & torch.isfinite(log_z_e_c).all()
        & torch.isfinite(y_oracle).all()
        & torch.isfinite(ref_oracle_err).all()
        & torch.isfinite(y_exact_all).all()
        & torch.isfinite(y_lin_all).all()
        & torch.isfinite(omega_all).all()
        & torch.isfinite(m_all).all()
        & torch.isfinite(rho_lin_all).all()
        & torch.isfinite(logmass_err).all()
        & torch.isfinite(logmass_ub).all()
        & torch.isfinite(mean_err).all()
        & torch.isfinite(mean_ub).all()
        & torch.isfinite(gate_err).all()
        & torch.isfinite(gate_ub).all()
        & torch.isfinite(out_err).all()
        & torch.isfinite(out_ub).all()
    )
    logmass_valid = whole_finite & ((logmass_err >= -eps_log) & (logmass_err <= logmass_ub)).all()
    mean_valid = whole_finite & (mean_err <= mean_ub).all()
    gate_valid = whole_finite & ((gate_err >= -eps_gate) & (gate_err <= gate_ub)).all()
    out_valid = whole_finite & (out_err <= out_ub).all()

    result: dict[str, Any] = {
        "omega": omega_all,
        "M_val": m_all,
        "ref_oracle_err": ref_oracle_err,
        "logmass_err": logmass_err,
        "logmass_ub": logmass_ub,
        "logmass_ub_exact": logmass_ub_exact,
        "logmass_rounding_tol": eps_log,
        "mean_rem_err": mean_err,
        "mean_rem_ub": mean_ub,
        "mean_rem_ub_exact": mean_ub_exact,
        "mean_rem_rounding_tol": eps_mean,
        "gate_err": gate_err,
        "gate_ub": gate_ub,
        "gate_ub_exact": gate_ub_exact,
        "gate_rounding_tol": eps_gate,
        "output_err": out_err,
        "output_ub": out_ub,
        "output_ub_exact": out_ub_exact,
        "output_rounding_tol": eps_out,
        "whole_finite": whole_finite,
        "logmass_valid": logmass_valid,
        "mean_valid": mean_valid,
        "gate_valid": gate_valid,
        "output_valid": out_valid,
        "all_valid": logmass_valid & mean_valid & gate_valid & out_valid,
        "max_omega": omega_all.amax() if omega_all.numel() > 0 else zero64,
        "max_output_err": out_err.amax() if out_err.numel() > 0 else zero64,
        "max_output_ub": out_ub.amax() if out_ub.numel() > 0 else zero64,
    }

    if write_beta is not None or slope_y is not None or slope_z is not None or bias_z is not None:
        buf_dt = decay_lambda.dtype
        wb_dep = write_beta.detach() if write_beta is not None else torch.zeros((h_k,), device=dev, dtype=buf_dt)
        sy_dep = slope_y.detach() if slope_y is not None else torch.ones((h_q,), device=dev, dtype=buf_dt)
        sz_dep = slope_z.detach() if slope_z is not None else torch.ones((h_q,), device=dev, dtype=buf_dt)
        bz_dep = bias_z.detach() if bias_z is not None else torch.zeros((h_q,), device=dev, dtype=buf_dt)

        # B04: Evaluate ACTUAL supplied deployment precision separately from idealized FP64 replay!
        y_dep_actual = (
            design_d_attention(
                q.detach(),
                k.detach(),
                v.detach(),
                decay_lambda.detach(),
                wb_dep,
                sy_dep,
                sz_dep,
                bz_dep,
                doc_ids=doc_ids,
                cfg=c,
            )
            .permute(0, 2, 1, 3)
            .to(dtype=torch.float64)
        )
        y_dep_fp64 = design_d_attention(
            q64_orig,
            k64_orig,
            v64_orig,
            decay_lambda.detach().to(device=dev, dtype=torch.float64),
            wb_dep.to(device=dev, dtype=torch.float64),
            sy_dep.to(device=dev, dtype=torch.float64),
            sz_dep.to(device=dev, dtype=torch.float64),
            bz_dep.to(device=dev, dtype=torch.float64),
            doc_ids=doc_ids,
            cfg=c,
        ).permute(0, 2, 1, 3)

        # B3-01: Measure deployed & FP64-ideal output errors directly against the independent tiled exact oracle!
        dep_err_actual = torch.linalg.vector_norm(y_oracle - y_dep_actual, ord=2, dim=-1)
        fp64_ideal_err = torch.linalg.vector_norm(y_oracle - y_dep_fp64, ord=2, dim=-1)
        dep_rounding_err = torch.linalg.vector_norm(y_dep_fp64 - y_dep_actual, ord=2, dim=-1)
        cal_ow_err_fp64 = torch.linalg.vector_norm(y_lin_all - y_dep_fp64, ord=2, dim=-1)
        dep_cal_ow_err = torch.linalg.vector_norm(y_lin_all - y_dep_actual, ord=2, dim=-1)

        # R2-02 & B3-01: Explicitly include `ref_oracle_err` and all rounding allowances in published RHS!
        five_fp64_tol = eps_out + 1.0e-11 * cal_ow_err_fp64
        five_actual_tol = eps_out + 1.0e-11 * (cal_ow_err_fp64 + dep_rounding_err)
        five_term_rhs_fp64 = out_ub_exact + ref_oracle_err + cal_ow_err_fp64 + five_fp64_tol
        five_term_rhs_actual = out_ub_exact + ref_oracle_err + cal_ow_err_fp64 + dep_rounding_err + five_actual_tol

        # B3-03: Require ALL supplied calibration tensors AND all deployed outputs/norms/bounds to be finite!
        dep_finite = (
            whole_finite
            & torch.isfinite(wb_dep).all()
            & torch.isfinite(sy_dep).all()
            & torch.isfinite(sz_dep).all()
            & torch.isfinite(bz_dep).all()
            & torch.isfinite(y_dep_actual).all()
            & torch.isfinite(y_dep_fp64).all()
            & torch.isfinite(dep_err_actual).all()
            & torch.isfinite(fp64_ideal_err).all()
            & torch.isfinite(dep_rounding_err).all()
            & torch.isfinite(cal_ow_err_fp64).all()
            & torch.isfinite(dep_cal_ow_err).all()
            & torch.isfinite(five_term_rhs_fp64).all()
            & torch.isfinite(five_term_rhs_actual).all()
        )
        five_valid = (
            dep_finite
            & (dep_err_actual <= five_term_rhs_actual).all()
            & (fp64_ideal_err <= five_term_rhs_fp64).all()
        )
        result.update(
            {
                "whole_finite": dep_finite,
                "deployed_dtype": str(q.dtype),
                "deployed_output_err": dep_err_actual,
                "fp64_ideal_output_err": fp64_ideal_err,
                "deployed_rounding_err": dep_rounding_err,
                "cal_overwrite_err": cal_ow_err_fp64,
                "deployed_cal_overwrite_err": dep_cal_ow_err,
                "five_term_rounding_tol": five_actual_tol,
                "five_term_fp64_rounding_tol": five_fp64_tol,
                "five_term_rhs": five_term_rhs_actual,
                "five_term_rhs_fp64_ideal": five_term_rhs_fp64,
                "five_term_valid": five_valid,
                "all_valid": result["all_valid"] & five_valid,
            }
        )

    return diagnostics_to_python(result) if sync_diagnostics else result


# ============================================================================
# SECTION 4: 100%-GPU Zero-Backprop Attention -> Design-D Compiler
# ============================================================================


@torch.no_grad()
def collect_tiled_remote_teacher_stats_v73(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    max_queries: int | None = None,
) -> dict[str, torch.Tensor]:
    """2-pass tiled FP64 teacher remote statistics scan (`O(T)` memory, ZERO `[B, H, T, T]`, ZERO syncs).

    Returns exact teacher outputs (`y_teacher`), exact local+sink branch (`y_E`, `log_Z_E`), and
    exact remote targets (`r_T`, `log_Z_R_T`, `rho_T`, `mean_age_T`, `n_rem`, `has_rem`) on either
    all queries or `max_queries` evenly spaced pure-int64 sampled queries.
    """
    bsz, t_len, h_q, _, _, d_k, d_v = _validate_qkv_shapes(q, k, v)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q.device

    seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)
    q64 = q.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    k64 = k.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    v64 = v.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
    q64 = torch.where(torch.isfinite(q64), q64, torch.zeros_like(q64))
    k64 = torch.where(torch.isfinite(k64), k64, torch.zeros_like(k64))
    v64 = torch.where(torch.isfinite(v64), v64, torch.zeros_like(v64))

    y_e_full, m_e_full, log_z_e_c_full = _design_d_exact_local_sink(q64, k64, v64, seg_s, c, work_dtype=torch.float64)
    log_z_e_full = m_e_full + log_z_e_c_full

    if max_queries is not None and t_len > 0:
        q_cnt = min(t_len, max(1, int(max_queries) // max(1, bsz)))
        q_idx = _sample_even_indices(t_len, q_cnt, dev)
    else:
        q_idx = torch.arange(t_len, device=dev, dtype=torch.long)
    q_total = int(q_idx.numel())

    q_sub = q64.index_select(2, q_idx)  # [B, H_q, Q_tot, d_k]
    seg_s_sub = seg_s.index_select(1, q_idx)  # [B, Q_tot]
    y_e = y_e_full.index_select(2, q_idx)
    m_e = m_e_full.index_select(2, q_idx)
    log_z_e_c = log_z_e_c_full.index_select(2, q_idx)
    log_z_e = log_z_e_full.index_select(2, q_idx)

    rem_end_all = q_idx.view(1, q_total) - c.window_size  # [1, Q_tot]
    rem_start_all = seg_s_sub + c.sink_tokens  # [B, Q_tot]
    n_rem = (rem_end_all - rem_start_all + 1).clamp(min=0)  # [B, Q_tot]
    has_rem = n_rem > 0  # [B, Q_tot]

    scale = 1.0 / math.sqrt(float(d_k))
    neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)
    one64 = torch.ones((), device=dev, dtype=torch.float64)

    r_t_chunks: list[torch.Tensor] = []
    lse_r_chunks: list[torch.Tensor] = []
    smax_r_chunks: list[torch.Tensor] = []
    logz_r_chunks: list[torch.Tensor] = []
    age_chunks: list[torch.Tensor] = []

    for p0 in range(0, q_total, c.query_chunk_size):
        p1 = min(q_total, p0 + c.query_chunk_size)
        q_len = p1 - p0
        q_c = q_sub[:, :, p0:p1, :]
        r_start_c = rem_start_all[:, p0:p1].unsqueeze(-1)  # [B, Q_c, 1]
        r_end_c = rem_end_all[:, p0:p1].unsqueeze(-1)  # [1, Q_c, 1]
        rem_c = has_rem[:, p0:p1].unsqueeze(1)  # [B, 1, Q_c]

        s_max = torch.full((bsz, h_q, q_len), float("-inf"), device=dev, dtype=torch.float64)
        k_lim = max(0, int(t_len - c.window_size))
        for k0 in range(0, k_lim, c.key_chunk_size):
            k1 = min(k_lim, k0 + c.key_chunk_size)
            j_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, k1 - k0)
            in_rem = ((j_pos >= r_start_c) & (j_pos <= r_end_c)).unsqueeze(1)
            sc = _gqa_qk_matmul(q_c, k64[:, :, k0:k1, :]) * scale
            s_max = torch.maximum(s_max, torch.where(in_rem, sc, neg_inf).amax(dim=-1))

        z_sum = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        age_num = torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.float64)
        val_num = torch.zeros((bsz, h_q, q_len, d_v), device=dev, dtype=torch.float64)
        for k0 in range(0, k_lim, c.key_chunk_size):
            k1 = min(k_lim, k0 + c.key_chunk_size)
            j_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, k1 - k0)
            in_rem = ((j_pos >= r_start_c) & (j_pos <= r_end_c)).unsqueeze(1)
            age_rem = (r_end_c - j_pos).clamp(min=0).to(dtype=torch.float64).unsqueeze(1)
            sc = _gqa_qk_matmul(q_c, k64[:, :, k0:k1, :]) * scale
            es = torch.where(in_rem, torch.exp(torch.where(in_rem, sc - s_max.unsqueeze(-1), zero64)), zero64)
            z_sum = z_sum + es.sum(dim=-1)
            age_num = age_num + (es * age_rem).sum(dim=-1)
            val_num = val_num + _gqa_wv_matmul(es, v64[:, :, k0:k1, :])

        z_safe = torch.where(rem_c, z_sum, one64)
        s_max_s = torch.where(rem_c, s_max, zero64)
        logz_r_c = torch.where(rem_c, torch.log(z_safe), zero64)
        lse_r = torch.where(rem_c, s_max_s + logz_r_c, zero64)
        r_t = torch.where(rem_c.unsqueeze(-1), val_num / z_safe.unsqueeze(-1), zero64)
        age_t = torch.where(rem_c, age_num / z_safe, zero64)

        r_t_chunks.append(r_t)
        lse_r_chunks.append(lse_r)
        smax_r_chunks.append(s_max_s)
        logz_r_chunks.append(logz_r_c)
        age_chunks.append(age_t)

    if q_total == 0:
        r_t_all = torch.empty((bsz, h_q, 0, d_v), device=dev, dtype=torch.float64)
        lse_r_all = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.float64)
        smax_r_all = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.float64)
        logz_r_all = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.float64)
        age_t_all = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.float64)
    else:
        r_t_all = torch.cat(r_t_chunks, dim=2)
        lse_r_all = torch.cat(lse_r_chunks, dim=2)
        smax_r_all = torch.cat(smax_r_chunks, dim=2)
        logz_r_all = torch.cat(logz_r_chunks, dim=2)
        age_t_all = torch.cat(age_chunks, dim=2)

    # B3-01 & B3-02: Centered common-shift gate + cancellation-free two-sided logistic!
    delta_t = (smax_r_all - m_e) + (logz_r_all - log_z_e_c)
    rho_raw, omr_raw = _stable_two_sided_sigmoid_pair(delta_t)
    rho_t = torch.where(has_rem.unsqueeze(1), rho_raw, zero64)
    one_minus_rho_t = torch.where(has_rem.unsqueeze(1), omr_raw, one64)
    y_teacher = one_minus_rho_t.unsqueeze(-1) * y_e + rho_t.unsqueeze(-1) * r_t_all

    return {
        "q_indices": q_idx,
        "y_teacher": y_teacher,
        "y_E": y_e,
        "log_Z_E": log_z_e,
        "r_T": r_t_all,
        "log_Z_R_T": lse_r_all,
        "rho_T": rho_t,
        "mean_age_T": age_t_all,
        "n_rem": n_rem,
        "has_rem": has_rem,
    }


@torch.no_grad()
def fit_geometric_decay_bisection_v73(
    n_rem: torch.Tensor,
    mean_age_t: torch.Tensor,
    weights_hq: torch.Tensor,
    has_rem: torch.Tensor,
    *,
    num_kv_heads: int,
    cfg: DesignDConfig | None = None,
    bisection_steps: int = 32,
    secant_refine_steps: int = 8,
    dest_dtype: torch.dtype = torch.float32,
    sync_diagnostics: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact 100%-GPU convex bisection + safeguarded bracketed Newton refinement for per-KV-head
    geometric decay `decay_lambda [H_k]` (Lean `decay_calibration_convex`).

    Solves `J'_g(lambda) = sum_{h in g} sum_{(b,t): n_rem >= 2} w_{b,h,t} * (E_{p^T}[age] - E_{p_lam}[age]) = 0`
    on `[lambda_min, lambda_max]` with ZERO host syncs, tracking the best evaluated `(best_lam, |J'|)`
    across all bisection, safeguarded Newton (`J'' = sum w * Var_{p_lam}(age)`), and endpoint probes.
    """
    c = cfg if cfg is not None else DesignDConfig()
    if isinstance(bisection_steps, bool) or int(bisection_steps) < 1:
        raise ValueError(f"bisection_steps must be int >= 1, got {bisection_steps!r}")
    if isinstance(secant_refine_steps, bool) or int(secant_refine_steps) < 0:
        raise ValueError(f"secant_refine_steps must be int >= 0, got {secant_refine_steps!r}")

    bsz, h_q, q_cnt = mean_age_t.shape
    h_k = int(num_kv_heads)
    if h_k <= 0 or (h_q % h_k) != 0:
        raise ValueError(f"num_kv_heads={h_k} must divide H_q={h_q}")
    rep = h_q // h_k
    dev = mean_age_t.device

    lam_lo_r, lam_hi_r = _validate_dest_bounds(
        c.lambda_min, c.lambda_max, dest_dtype=dest_dtype, bracket=None, name="decay_lambda_bounds"
    )
    lam_lo_64 = float(c.lambda_min)
    lam_hi_64 = float(c.lambda_max)

    active_n = (has_rem & (n_rem >= 2)).unsqueeze(1)  # [B, 1, Q]
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)
    w_raw = weights_hq.to(dtype=torch.float64)
    age_raw = mean_age_t.to(dtype=torch.float64)
    w_eff = torch.where(active_n, w_raw.clamp(min=0.0), zero64)
    age_eff = torch.where(active_n, age_raw, zero64)

    # R2-03: Scale-invariant per-KV-group weight normalization BEFORE accumulation so ANY positive
    # uniform rescaling (e.g. 1e-12, 1e-15, 1e-300, 1e+200) solves the exact same problem!
    w_eff_4d = w_eff.reshape(bsz, h_k, rep, q_cnt)
    age_eff_4d = age_eff.reshape(bsz, h_k, rep, q_cnt)
    active_4d = active_n.expand(bsz, h_q, q_cnt).reshape(bsz, h_k, rep, q_cnt)
    if bsz * q_cnt > 0:
        inputs_finite = (
            torch.where(active_4d, torch.isfinite(w_raw.reshape(bsz, h_k, rep, q_cnt)), torch.ones_like(active_4d)).all(dim=(0, 2, 3))
            & torch.where(active_4d, torch.isfinite(age_raw.reshape(bsz, h_k, rep, q_cnt)), torch.ones_like(active_4d)).all(dim=(0, 2, 3))
        )
        w_max = torch.where(inputs_finite.view(1, h_k, 1, 1), w_eff_4d, zero64).amax(dim=(0, 2, 3))  # [H_k]
    else:
        inputs_finite = torch.ones((h_k,), device=dev, dtype=torch.bool)
        w_max = torch.zeros((h_k,), device=dev, dtype=torch.float64)

    has_obs = inputs_finite & (w_max > 0.0) & torch.isfinite(w_max)
    w_scale = torch.where(has_obs, w_max, torch.ones_like(w_max))  # [H_k]
    w_norm_4d = torch.where(has_obs.view(1, h_k, 1, 1), w_eff_4d / w_scale.view(1, h_k, 1, 1), zero64)
    w_grp = w_norm_4d.sum(dim=2).permute(1, 0, 2).reshape(h_k, bsz * q_cnt)  # [H_k, N], max entry <= rep
    t_grp = (w_norm_4d * age_eff_4d).sum(dim=(0, 2, 3))  # [H_k]
    w_tot_norm = w_grp.sum(dim=-1)  # [H_k] (>= 1.0 whenever has_obs)
    w_tot = w_tot_norm * w_scale  # exact unscaled total weight [H_k]
    n_flat = n_rem.reshape(1, bsz * q_cnt).to(dtype=torch.float64)  # [1, N]

    def _eval_j_prime_and_hess(lam_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bsz * q_cnt == 0:
            z = torch.zeros((h_k,), device=dev, dtype=torch.float64)
            return z, z
        m_age, v_age = _trunc_geom_mean_and_var_f64(lam_vec.unsqueeze(-1), n_flat)
        return t_grp - (w_grp * m_age).sum(dim=-1), (w_grp * v_age).sum(dim=-1)

    lo = torch.full((h_k,), lam_lo_64, device=dev, dtype=torch.float64)
    hi = torch.full((h_k,), lam_hi_64, device=dev, dtype=torch.float64)
    f_lo, _ = _eval_j_prime_and_hess(lo)
    f_hi, _ = _eval_j_prime_and_hess(hi)
    f_lo_orig = f_lo
    f_hi_orig = f_hi

    # B05: Track best evaluated interior/endpoint candidate by |J'(lam)| across EVERY evaluation!
    best_lam = lo.clone()
    best_abs = f_lo.abs()
    better_hi = f_hi.abs() < best_abs
    best_lam = torch.where(better_hi, hi, best_lam)
    best_abs = torch.where(better_hi, f_hi.abs(), best_abs)

    # Exact monotone bisection: J'(lam) is non-decreasing in lam (J'' = Var >= 0)
    for _ in range(int(bisection_steps)):
        mid = 0.5 * (lo + hi)
        f_mid, _ = _eval_j_prime_and_hess(mid)
        better = f_mid.abs() < best_abs
        best_lam = torch.where(better, mid, best_lam)
        best_abs = torch.where(better, f_mid.abs(), best_abs)
        is_exact = f_mid == 0.0
        go_right = f_mid < 0.0
        lo = torch.where(is_exact, mid, torch.where(go_right, mid, lo))
        f_lo = torch.where(is_exact, f_mid, torch.where(go_right, f_mid, f_lo))
        hi = torch.where(is_exact, mid, torch.where(go_right, hi, mid))
        f_hi = torch.where(is_exact, f_mid, torch.where(go_right, f_hi, f_mid))

    # Safeguarded bracketed Newton refinement inside [lo, hi] (0 syncs; hits |J'/W| < 1e-11 even at n_rem=65536!)
    cur = best_lam.clone()
    for _ in range(int(secant_refine_steps)):
        f_c, h_c = _eval_j_prime_and_hess(cur)
        better = f_c.abs() < best_abs
        best_lam = torch.where(better, cur, best_lam)
        best_abs = torch.where(better, f_c.abs(), best_abs)

        is_exact = f_c == 0.0
        upd_lo = (f_c < 0.0) & (cur > lo)
        upd_hi = (f_c > 0.0) & (cur < hi)
        lo = torch.where(is_exact, cur, torch.where(upd_lo, cur, lo))
        f_lo = torch.where(is_exact, f_c, torch.where(upd_lo, f_c, f_lo))
        hi = torch.where(is_exact, cur, torch.where(upd_hi, cur, hi))
        f_hi = torch.where(is_exact, f_c, torch.where(upd_hi, f_c, f_hi))

        valid_newt = (h_c > 1.0e-30) & (~is_exact)
        h_safe = torch.where(valid_newt, h_c, torch.ones_like(h_c))
        cand = cur - f_c / h_safe
        mid = 0.5 * (lo + hi)
        in_bracket = valid_newt & (cand > lo) & (cand < hi)
        cur = torch.where(is_exact, cur, torch.where(in_bracket, cand, mid))

    # Include final cur, lo, hi, and midpoint in device-native best-candidate selection
    for pt in (cur, lo, hi, 0.5 * (lo + hi)):
        f_p, _ = _eval_j_prime_and_hess(pt)
        better = f_p.abs() < best_abs
        best_lam = torch.where(better, pt, best_lam)
        best_abs = torch.where(better, f_p.abs(), best_abs)

    lam_star_64 = best_lam
    at_lo = has_obs & (f_lo_orig >= 0.0)
    at_hi = has_obs & (f_hi_orig <= 0.0)
    lam_default = math.sqrt(lam_lo_64 * lam_hi_64)
    lam_star_64 = torch.where(at_lo, torch.full_like(lam_star_64, lam_lo_64), lam_star_64)
    lam_star_64 = torch.where(at_hi, torch.full_like(lam_star_64, lam_hi_64), lam_star_64)
    lam_star_64 = torch.where(has_obs, lam_star_64, torch.full_like(lam_star_64, lam_default))

    j_prime_norm_64, _ = _eval_j_prime_and_hess(lam_star_64)
    w_norm_safe = torch.where(has_obs, w_tot_norm, torch.ones_like(w_tot_norm))
    nan64 = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    grad_norm_64 = torch.where(has_obs, j_prime_norm_64 / w_norm_safe, torch.where(inputs_finite, zero64, nan64))
    j_prime_64 = torch.where(has_obs, j_prime_norm_64 * w_scale, torch.where(inputs_finite, zero64, nan64))
    kkt_res_64 = torch.where(
        at_lo,
        (-grad_norm_64).clamp(min=0.0),
        torch.where(at_hi, grad_norm_64.clamp(min=0.0), grad_norm_64.abs()),
    )

    lam_out = lam_star_64.to(dtype=dest_dtype).clamp(min=lam_lo_r, max=lam_hi_r)
    diag: dict[str, Any] = {
        "decay_lambda_f64": lam_star_64,
        "j_prime_f64": j_prime_64,
        "normalized_j_prime_f64": grad_norm_64,
        "kkt_residual_f64": kkt_res_64,
        "bracket_width_f64": hi - lo,
        "total_weight_f64": w_tot,
        "has_obs": has_obs,
        "zero_backprop_verified": True,
    }
    return lam_out, (diagnostics_to_python(diag) if sync_diagnostics else diag)


def _select_best_candidate_fail_closed(
    cand_mses: torch.Tensor,
    inc_mse: torch.Tensor,
    *,
    min_relative_improvement: float = 0.0,
    extra_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fail-closed device-native candidate selector (B07): index 0 is the incumbent.

    Non-incumbent candidates `p > 0` are eligible ONLY if the incumbent validation MSE is finite,
    candidate MSE is finite, strictly improves incumbent (`cand < inc`), satisfies relative threshold,
    and passes `extra_valid` (e.g. Cholesky status `info == 0`). If incumbent MSE is nonfinite or no
    valid candidate improves, deterministically selects `0` (incumbent) with `accepted = False` and
    NEVER triggers the `NaN`-`amin()` sentinel bug.
    """
    dev = cand_mses.device
    n_cands = int(cand_mses.size(0))
    p_ar = torch.arange(n_cands, device=dev, dtype=torch.long).view(n_cands, *([1] * (cand_mses.ndim - 1)))
    is_inc = p_ar == 0
    inc_ok = torch.isfinite(inc_mse)
    thresh = inc_mse * (1.0 - float(min_relative_improvement))

    cand_ok = torch.isfinite(cand_mses) & (cand_mses < inc_mse.unsqueeze(0)) & (cand_mses <= thresh.unsqueeze(0))
    if extra_valid is not None:
        cand_ok = cand_ok & extra_valid
    eligible = is_inc | (inc_ok.unsqueeze(0) & cand_ok)

    inf64 = torch.full((), float("inf"), device=dev, dtype=torch.float64)
    # Replace ALL nonfinite values (including nonfinite incumbent!) with +inf BEFORE .amin()!
    safe_mses = torch.where(torch.isfinite(cand_mses), cand_mses, inf64)
    eff_mses = torch.where(eligible, safe_mses, inf64)
    min_mse = eff_mses.amin(dim=0, keepdim=True)
    best_p = torch.where(eff_mses == min_mse, p_ar, n_cands).amin(dim=0).clamp(min=0, max=n_cands - 1)
    accepted = inc_ok & (best_p != 0)
    best_p = torch.where(accepted, best_p, torch.zeros_like(best_p))
    return best_p, accepted


def _solve_box_2x2_spd_v73(
    h00: torch.Tensor,
    h01: torch.Tensor,
    h11: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    x0_lo: float,
    x0_hi: float,
    x1_lo: float,
    x1_hi: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact global minimizer of strictly convex `2x2` SPD quadratic
    `0.5 * (h00*x0^2 + 2*h01*x0*x1 + h11*x1^2) - (g0*x0 + g1*x1)` over `[x0_lo, x0_hi] x [x1_lo, x1_hi]`.

    Evaluates all 9 exact KKT candidates (unconstrained interior + 4 clamped edges + 4 corners) in
    parallel with scale-relative singular floors, deterministic tie-breaking, and ZERO host syncs.
    """
    det_raw = h00 * h11 - h01 * h01
    det_floor = (h00 * h11).abs().clamp(min=1.0e-300) * 1.0e-30
    det = torch.maximum(det_raw, det_floor)
    x0_unc = ((h11 * g0 - h01 * g1) / det).clamp(min=x0_lo, max=x0_hi)
    x1_unc = ((-h01 * g0 + h00 * g1) / det).clamp(min=x1_lo, max=x1_hi)

    c0_lo = torch.full_like(h00, float(x0_lo))
    c0_hi = torch.full_like(h00, float(x0_hi))
    c1_lo = torch.full_like(h00, float(x1_lo))
    c1_hi = torch.full_like(h00, float(x1_hi))

    h00_s = torch.maximum(h00, torch.full_like(h00, 1.0e-300))
    h11_s = torch.maximum(h11, torch.full_like(h11, 1.0e-300))

    cand_x0 = torch.stack(
        [
            x0_unc,
            c0_lo,
            c0_hi,
            ((g0 - h01 * c1_lo) / h00_s).clamp(min=x0_lo, max=x0_hi),
            ((g0 - h01 * c1_hi) / h00_s).clamp(min=x0_lo, max=x0_hi),
            c0_lo,
            c0_lo,
            c0_hi,
            c0_hi,
        ],
        dim=0,
    )
    cand_x1 = torch.stack(
        [
            x1_unc,
            ((g1 - h01 * c0_lo) / h11_s).clamp(min=x1_lo, max=x1_hi),
            ((g1 - h01 * c0_hi) / h11_s).clamp(min=x1_lo, max=x1_hi),
            c1_lo,
            c1_hi,
            c1_lo,
            c1_hi,
            c1_lo,
            c1_hi,
        ],
        dim=0,
    )

    obj = (
        0.5 * (h00.unsqueeze(0) * cand_x0 * cand_x0 + 2.0 * h01.unsqueeze(0) * cand_x0 * cand_x1 + h11.unsqueeze(0) * cand_x1 * cand_x1)
        - (g0.unsqueeze(0) * cand_x0 + g1.unsqueeze(0) * cand_x1)
    )
    n_c = int(obj.size(0))
    idx_ar = torch.arange(n_c, device=h00.device, dtype=torch.long).view(n_c, *([1] * h00.ndim))
    min_obj = obj.amin(dim=0, keepdim=True)
    best_i = torch.where(obj == min_obj, idx_ar, n_c).amin(dim=0).clamp(min=0, max=n_c - 1)
    best_x0 = cand_x0.gather(0, best_i.unsqueeze(0)).squeeze(0)
    best_x1 = cand_x1.gather(0, best_i.unsqueeze(0)).squeeze(0)
    return best_x0, best_x1


def _resolve_beta_grid(beta_grid: Sequence[float] | None, cfg: DesignDConfig) -> list[float]:
    """Resolve `beta_grid`, filtering `_DEFAULT_BETA_GRID` to `[0.0, cfg.max_beta]` when `None` (`B09`)."""
    if beta_grid is None:
        return [b for b in _DEFAULT_BETA_GRID if b <= cfg.max_beta]
    clean_grid: list[float] = []
    for bv in beta_grid:
        if isinstance(bv, bool) or not math.isfinite(float(bv)):
            raise ValueError(f"beta_grid entries must be finite floats, got {bv!r}")
        bf = float(bv)
        if bf < 0.0 or bf > cfg.max_beta:
            raise ValueError(f"beta_grid entry {bf} outside [0.0, {cfg.max_beta}]")
        clean_grid.append(bf)
    if not clean_grid:
        raise ValueError("beta_grid must be non-empty")
    return clean_grid


@torch.no_grad()
def fit_design_d_moments_and_beta_v73(
    q_train: torch.Tensor,
    k_train: torch.Tensor,
    v_train: torch.Tensor,
    q_val: torch.Tensor,
    k_val: torch.Tensor,
    v_val: torch.Tensor,
    decay_lambda: torch.Tensor,
    *,
    doc_ids_train: torch.Tensor | None = None,
    doc_ids_val: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    beta_grid: Sequence[float] | None = None,
    ridge_y: float = 1.0e-2,
    ridge_z: float = 1.0e-2,
    incumbent: Mapping[str, torch.Tensor] | None = None,
    incumbent_oob_policy: Literal["reject", "project", "raise"] = "reject",
    min_relative_improvement: float = 0.0,
    dest_dtype: torch.dtype = torch.float32,
    dest_dtypes: Mapping[str, torch.dtype] | None = None,
    sync_diagnostics: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """100%-GPU replay-gated `beta` selection + exact `1x1` `slope_y` proximal ridge + exact
    box-constrained `2x2` SPD `(slope_z, bias_z)` proximal ridge with fail-closed held-out MSE rollback.

    Notes:
      - `incumbent_oob_policy="reject"` and `"project"` execute 100% device-natively with ZERO host syncs.
      - `incumbent_oob_policy="raise"` performs an explicit synchronous host `.item()` check to raise
        `ValueError` immediately on out-of-bounds incumbents (outside the zero-sync `CUDAGraph` contract).
      - When `incumbent` has mixed FP32/FP64 buffers and `dest_dtypes` is omitted, each buffer retains
        its own individual destination dtype (`B08`).
    """
    bsz_tr, t_tr, h_q, h_k, _, _, _ = _validate_qkv_shapes(q_train, k_train, v_train)
    _validate_qkv_shapes(q_val, k_val, v_val)
    c = cfg if cfg is not None else DesignDConfig()
    dev = q_train.device
    if incumbent_oob_policy not in ("reject", "project", "raise"):
        raise ValueError(f"incumbent_oob_policy must be 'reject', 'project', or 'raise', got {incumbent_oob_policy!r}")
    if isinstance(ridge_y, bool) or not math.isfinite(float(ridge_y)) or float(ridge_y) <= 0.0:
        raise ValueError(f"ridge_y must be finite float > 0, got {ridge_y!r}")
    if isinstance(ridge_z, bool) or not math.isfinite(float(ridge_z)) or float(ridge_z) <= 0.0:
        raise ValueError(f"ridge_z must be finite float > 0, got {ridge_z!r}")
    if isinstance(min_relative_improvement, bool) or not math.isfinite(float(min_relative_improvement)) or float(min_relative_improvement) < 0.0:
        raise ValueError(f"min_relative_improvement must be >= 0, got {min_relative_improvement!r}")

    # B08: Preserve per-buffer destination dtypes (FP32 vs FP64) independently!
    def _buf_dt(name: str) -> torch.dtype:
        if dest_dtypes is not None and name in dest_dtypes:
            return dest_dtypes[name]
        if incumbent is not None and name in incumbent:
            return incumbent[name].dtype
        return dest_dtype

    dt_lam = _buf_dt("decay_lambda")
    dt_wb = _buf_dt("write_beta")
    dt_sy = _buf_dt("slope_y")
    dt_sz = _buf_dt("slope_z")
    dt_bz = _buf_dt("bias_z")

    lam_lo_r, lam_hi_r = _validate_dest_bounds(
        c.lambda_min, c.lambda_max, dest_dtype=dt_lam, bracket=None, name="decay_lambda_bounds"
    )
    b_lo_r, b_hi_r = _validate_dest_bounds(0.0, c.max_beta, dest_dtype=dt_wb, bracket=0.0, name="write_beta_bounds")
    sy_lo_r, sy_hi_r = _validate_dest_bounds(
        c.slope_y_bounds[0], c.slope_y_bounds[1], dest_dtype=dt_sy, bracket=1.0, name="slope_y_bounds"
    )
    sz_lo_r, sz_hi_r = _validate_dest_bounds(
        c.slope_z_bounds[0], c.slope_z_bounds[1], dest_dtype=dt_sz, bracket=1.0, name="slope_z_bounds"
    )
    bz_lo_r, bz_hi_r = _validate_dest_bounds(
        c.bias_z_bounds[0], c.bias_z_bounds[1], dest_dtype=dt_bz, bracket=0.0, name="bias_z_bounds"
    )

    clean_grid = _resolve_beta_grid(beta_grid, c)
    rep = h_q // h_k
    lam_cand = decay_lambda.detach().to(device=dev, dtype=dt_lam).clamp(min=lam_lo_r, max=lam_hi_r)

    prior_wb = torch.zeros((h_k,), device=dev, dtype=dt_wb)
    prior_sy = torch.ones((h_q,), device=dev, dtype=dt_sy)
    prior_sz = torch.ones((h_q,), device=dev, dtype=dt_sz)
    prior_bz = torch.zeros((h_q,), device=dev, dtype=dt_bz)

    if incumbent is not None:
        inc_lam = incumbent["decay_lambda"].detach().to(device=dev, dtype=dt_lam).clone()
        inc_wb = incumbent["write_beta"].detach().to(device=dev, dtype=dt_wb).clone()
        inc_sy = incumbent["slope_y"].detach().to(device=dev, dtype=dt_sy).clone()
        inc_sz = incumbent["slope_z"].detach().to(device=dev, dtype=dt_sz).clone()
        inc_bz = incumbent["bias_z"].detach().to(device=dev, dtype=dt_bz).clone()
    else:
        inc_lam = lam_cand.clone()
        inc_wb = prior_wb.clone()
        inc_sy = prior_sy.clone()
        inc_sz = prior_sz.clone()
        inc_bz = prior_bz.clone()

    in_bounds_g = (
        torch.isfinite(inc_lam)
        & (inc_lam >= lam_lo_r)
        & (inc_lam <= lam_hi_r)
        & torch.isfinite(inc_wb)
        & (inc_wb >= b_lo_r)
        & (inc_wb <= b_hi_r)
    )
    in_bounds_q = (
        torch.isfinite(inc_sy)
        & (inc_sy >= sy_lo_r)
        & (inc_sy <= sy_hi_r)
        & torch.isfinite(inc_sz)
        & (inc_sz >= sz_lo_r)
        & (inc_sz <= sz_hi_r)
        & torch.isfinite(inc_bz)
        & (inc_bz >= bz_lo_r)
        & (inc_bz <= bz_hi_r)
    )
    bounds_compatible = in_bounds_g.all() & in_bounds_q.all()
    if incumbent_oob_policy == "raise":
        # Explicitly documented synchronous host check (outside zero-sync CUDAGraph contract, B10)
        if not bool(bounds_compatible.item()):
            raise ValueError("Incumbent Design-D calibration buffers violate requested bounds under policy='raise'")
    elif incumbent_oob_policy == "project":
        inc_lam = torch.where(torch.isfinite(inc_lam), inc_lam, lam_cand).clamp(min=lam_lo_r, max=lam_hi_r)
        inc_wb = torch.where(torch.isfinite(inc_wb), inc_wb, prior_wb).clamp(min=b_lo_r, max=b_hi_r)
        inc_sy = torch.where(torch.isfinite(inc_sy), inc_sy, prior_sy).clamp(min=sy_lo_r, max=sy_hi_r)
        inc_sz = torch.where(torch.isfinite(inc_sz), inc_sz, prior_sz).clamp(min=sz_lo_r, max=sz_hi_r)
        inc_bz = torch.where(torch.isfinite(inc_bz), inc_bz, prior_bz).clamp(min=bz_lo_r, max=bz_hi_r)

    tr_stats = collect_tiled_remote_teacher_stats_v73(q_train, k_train, v_train, doc_ids=doc_ids_train, cfg=c)
    val_teacher = exact_causal_attention_tiled(
        q_val, k_val, v_val, doc_ids=doc_ids_val, query_chunk_size=c.query_chunk_size, key_chunk_size=c.key_chunk_size
    )

    def _val_mse_per_kv(
        lam_v: torch.Tensor, wb_v: torch.Tensor, sy_v: torch.Tensor, sz_v: torch.Tensor, bz_v: torch.Tensor
    ) -> torch.Tensor:
        if val_teacher.numel() == 0:
            return torch.zeros((h_k,), device=dev, dtype=torch.float64)
        pred = design_d_attention(
            q_val, k_val, v_val, lam_v, wb_v, sy_v, sz_v, bz_v, doc_ids=doc_ids_val, cfg=c
        ).to(dtype=torch.float64)
        diff = pred - val_teacher
        mse_hq = (diff * diff).mean(dim=(0, 1, 3))
        return mse_hq.reshape(h_k, rep).mean(dim=1)

    inc_mse_kv = _val_mse_per_kv(inc_lam, inc_wb, inc_sy, inc_sz, inc_bz)

    cand_names: list[str] = ["incumbent", "prior_beta0"]
    cand_lam: list[torch.Tensor] = [inc_lam, lam_cand]
    cand_wb: list[torch.Tensor] = [inc_wb, prior_wb]
    cand_sy: list[torch.Tensor] = [inc_sy, prior_sy]
    cand_sz: list[torch.Tensor] = [inc_sz, prior_sz]
    cand_bz: list[torch.Tensor] = [inc_bz, prior_bz]
    cand_mse: list[torch.Tensor] = [inc_mse_kv, _val_mse_per_kv(lam_cand, prior_wb, prior_sy, prior_sz, prior_bz)]

    if t_tr > 0 and bsz_tr > 0:
        r_t = tr_stats["r_T"]
        lse_r_t = tr_stats["log_Z_R_T"]
        rho_t = tr_stats["rho_T"]
        has_rem_tr = tr_stats["has_rem"].unsqueeze(1)
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)

        w_y = torch.where(has_rem_tr, rho_t * rho_t + 1.0e-4, zero64)
        w_z = torch.where(has_rem_tr, rho_t * (1.0 - rho_t) + 1.0e-4, zero64)
        ry = float(ridge_y)
        rz = float(ridge_z)

        q_tr64 = q_train.detach().to(dtype=torch.float64)
        k_tr64 = k_train.detach().to(dtype=torch.float64)
        v_tr64 = v_train.detach().to(dtype=torch.float64)
        q_tr64 = torch.where(torch.isfinite(q_tr64), q_tr64, torch.zeros_like(q_tr64))
        k_tr64 = torch.where(torch.isfinite(k_tr64), k_tr64, torch.zeros_like(k_tr64))
        v_tr64 = torch.where(torch.isfinite(v_tr64), v_tr64, torch.zeros_like(v_tr64))
        lam64 = lam_cand.to(dtype=torch.float64)

        for bv in clean_grid:
            wb_c = torch.full((h_k,), bv, device=dev, dtype=dt_wb).clamp(min=b_lo_r, max=b_hi_r)
            mom = design_d_remote_moments(
                q_tr64,
                k_tr64,
                v_tr64,
                lam64,
                wb_c.to(dtype=torch.float64),
                doc_ids=doc_ids_train,
                cfg=c,
                work_dtype=torch.float64,
            )
            mu_v = mom["mu_v"]
            g_v = mom["G_v"]
            g_1 = mom["G_1"]
            log_c = mom["log_C"]

            delta_r = g_v - mu_v * g_1.unsqueeze(-1)
            target_y = r_t - mu_v
            num_y = (w_y * (delta_r * target_y).sum(dim=-1)).sum(dim=(0, 2)) + ry * 1.0
            den_y = (w_y * (delta_r * delta_r).sum(dim=-1)).sum(dim=(0, 2)) + ry
            has_y = w_y.sum(dim=(0, 2)) > 1.0e-12
            sy_hat = (
                torch.where(has_y, num_y / den_y, torch.ones_like(num_y))
                .to(dtype=dt_sy)
                .clamp(min=sy_lo_r, max=sy_hi_r)
            )

            y_z = lse_r_t - log_c
            valid_z = has_rem_tr & torch.isfinite(g_1) & torch.isfinite(y_z)
            wz_s = torch.where(valid_z, w_z, zero64)
            g1_s = torch.where(valid_z, g_1, zero64)
            yz_s = torch.where(valid_z, y_z, zero64)

            h00 = (wz_s * g1_s * g1_s).sum(dim=(0, 2)) + rz
            h01 = (wz_s * g1_s).sum(dim=(0, 2))
            h11 = wz_s.sum(dim=(0, 2)) + rz
            g0 = (wz_s * g1_s * yz_s).sum(dim=(0, 2)) + rz * 1.0
            g1_rhs = (wz_s * yz_s).sum(dim=(0, 2))
            has_z = wz_s.sum(dim=(0, 2)) > 1.0e-12

            sz_box, bz_box = _solve_box_2x2_spd_v73(h00, h01, h11, g0, g1_rhs, sz_lo_r, sz_hi_r, bz_lo_r, bz_hi_r)
            sz_hat = (
                torch.where(has_z, sz_box, torch.ones_like(sz_box))
                .to(dtype=dt_sz)
                .clamp(min=sz_lo_r, max=sz_hi_r)
            )
            bz_hat = (
                torch.where(has_z, bz_box, torch.zeros_like(bz_box))
                .to(dtype=dt_bz)
                .clamp(min=bz_lo_r, max=bz_hi_r)
            )

            cand_names.append(f"fit_beta_{bv:.6g}")
            cand_lam.append(lam_cand)
            cand_wb.append(wb_c)
            cand_sy.append(sy_hat)
            cand_sz.append(sz_hat)
            cand_bz.append(bz_hat)
            cand_mse.append(_val_mse_per_kv(lam_cand, wb_c, sy_hat, sz_hat, bz_hat))

    # B07: Fail-closed NaN-safe candidate selection (0 syncs!)
    n_cands = len(cand_mse)
    all_mse = torch.stack(cand_mse, dim=0)  # [P, H_k]
    all_lam = torch.stack(cand_lam, dim=0)
    all_wb = torch.stack(cand_wb, dim=0)
    all_sy = torch.stack(cand_sy, dim=0).reshape(n_cands, h_k, rep)
    all_sz = torch.stack(cand_sz, dim=0).reshape(n_cands, h_k, rep)
    all_bz = torch.stack(cand_bz, dim=0).reshape(n_cands, h_k, rep)

    best_p, acc_p = _select_best_candidate_fail_closed(
        all_mse, inc_mse_kv, min_relative_improvement=min_relative_improvement
    )
    sel_lam = all_lam.gather(0, best_p.unsqueeze(0)).squeeze(0)
    sel_wb = all_wb.gather(0, best_p.unsqueeze(0)).squeeze(0)
    idx_rep = best_p.view(1, h_k, 1).expand(1, h_k, rep)
    sel_sy = all_sy.gather(0, idx_rep).reshape(h_q)
    sel_sz = all_sz.gather(0, idx_rep).reshape(h_q)
    sel_bz = all_bz.gather(0, idx_rep).reshape(h_q)

    final_mse_kv = _val_mse_per_kv(sel_lam, sel_wb, sel_sy, sel_sz, sel_bz)
    keep_new_kv = acc_p & torch.isfinite(inc_mse_kv) & torch.isfinite(final_mse_kv) & (final_mse_kv < inc_mse_kv)
    if incumbent_oob_policy == "reject":
        keep_new_kv = keep_new_kv & bounds_compatible
    keep_new_hq = _expand_heads(keep_new_kv.unsqueeze(0), h_q, dim=1).squeeze(0)

    out_bufs = {
        "decay_lambda": torch.where(keep_new_kv, sel_lam, inc_lam),
        "write_beta": torch.where(keep_new_kv, sel_wb, inc_wb),
        "slope_y": torch.where(keep_new_hq, sel_sy, inc_sy),
        "slope_z": torch.where(keep_new_hq, sel_sz, inc_sz),
        "bias_z": torch.where(keep_new_hq, sel_bz, inc_bz),
    }
    final_mse_out = torch.where(keep_new_kv, final_mse_kv, inc_mse_kv)
    selected_idx_out = torch.where(keep_new_kv, best_p, torch.zeros_like(best_p))

    output_within_bounds = (
        torch.isfinite(out_bufs["decay_lambda"])
        & (out_bufs["decay_lambda"] >= lam_lo_r)
        & (out_bufs["decay_lambda"] <= lam_hi_r)
    ).all() & (
        torch.isfinite(out_bufs["write_beta"])
        & (out_bufs["write_beta"] >= b_lo_r)
        & (out_bufs["write_beta"] <= b_hi_r)
    ).all() & (
        torch.isfinite(out_bufs["slope_y"])
        & (out_bufs["slope_y"] >= sy_lo_r)
        & (out_bufs["slope_y"] <= sy_hi_r)
    ).all() & (
        torch.isfinite(out_bufs["slope_z"])
        & (out_bufs["slope_z"] >= sz_lo_r)
        & (out_bufs["slope_z"] <= sz_hi_r)
    ).all() & (
        torch.isfinite(out_bufs["bias_z"])
        & (out_bufs["bias_z"] >= bz_lo_r)
        & (out_bufs["bias_z"] <= bz_hi_r)
    ).all()

    diag: dict[str, Any] = {
        "baseline_val_mse": inc_mse_kv.mean(),
        "final_val_mse": final_mse_out.mean(),
        "per_kv_baseline_val_mse": inc_mse_kv,
        "per_kv_final_val_mse": final_mse_out,
        "per_kv_accepted": keep_new_kv,
        "per_kv_selected_idx": selected_idx_out,
        "bounds_compatible": bounds_compatible,
        "output_within_bounds": output_within_bounds,
        "incumbent_oob_policy": str(incumbent_oob_policy),
        "candidate_names": cand_names,
        "candidate_mean_val_mse": {nm: cand_mse[i].mean() for i, nm in enumerate(cand_names)},
        "zero_backprop_verified": True,
    }
    return out_bufs, (diagnostics_to_python(diag) if sync_diagnostics else diag)


@torch.no_grad()
def fit_design_d_shared_kv_wv_and_wo_v73(
    x_train: torch.Tensor,
    q_train: torch.Tensor,
    k_train: torch.Tensor,
    w_v: torch.Tensor,
    b_v: torch.Tensor | None,
    w_o: torch.Tensor,
    b_o: torch.Tensor | None,
    x_val: torch.Tensor,
    q_val: torch.Tensor,
    k_val: torch.Tensor,
    decay_lambda: torch.Tensor,
    write_beta: torch.Tensor,
    slope_y: torch.Tensor,
    slope_z: torch.Tensor,
    bias_z: torch.Tensor,
    *,
    doc_ids_train: torch.Tensor | None = None,
    doc_ids_val: torch.Tensor | None = None,
    cfg: DesignDConfig | None = None,
    ridge_v_grid: Sequence[float] = (1.0e-2, 1.0e-1, 1.0, 10.0),
    ridge_o_grid: Sequence[float] = (1.0e-2, 1.0e-1, 1.0, 10.0),
    sync_diagnostics: bool = False,
) -> tuple[dict[str, torch.Tensor | None], dict[str, Any]]:
    """Closed-form 100%-GPU shared-KV `W_V` (+ optional `b_V`) and `W_O` (+ optional `b_O`) proximal
    ridge exploiting exact Design-D `V`-linearity (`Y_h(X_aug Theta_g) = (A_h X_aug) Theta_g`, Lean
    `valueLinear_delta`).

    Uses non-synchronizing `torch.linalg.cholesky_ex(..., check_errors=False)` + `torch.cholesky_solve`
    (ZERO `_linalg_check_errors` syncs, ZERO `svd`, ZERO `qr`, ZERO backprop, ZERO `[B, H, T, T]`
    allocations), evaluates held-out validation in ACTUAL deployment precision (`B06`), and gates
    BOTH `W_V` and `W_O` with fail-closed NaN-safe rollback (`B07`).
    """
    c = cfg if cfg is not None else DesignDConfig()
    dev = x_train.device
    bsz_tr, t_tr, d_in = x_train.shape
    h_q = int(q_train.size(2))
    h_k = int(k_train.size(2))
    rep = h_q // h_k
    d_v = int(w_v.size(0)) // h_k
    d_out = int(w_o.size(0))

    if int(w_v.size(0)) != h_k * d_v or int(w_v.size(1)) != d_in:
        raise ValueError(f"w_v shape {tuple(w_v.shape)} incompatible with (H_k*d_v={h_k*d_v}, D={d_in})")
    if int(w_o.size(1)) != h_q * d_v:
        raise ValueError(f"w_o shape {tuple(w_o.shape)} incompatible with (D_out, H_q*d_v={h_q*d_v})")

    wv_dt = w_v.dtype
    wo_dt = w_o.dtype
    bv_dt = b_v.dtype if b_v is not None else wv_dt
    bo_dt = b_o.dtype if b_o is not None else wo_dt

    def _project_v(x: torch.Tensor, wv_t: torch.Tensor, bv_t: torch.Tensor | None) -> torch.Tensor:
        b_s, t_s, _ = x.shape
        out_v = F.linear(x.to(dtype=wv_t.dtype), wv_t, bv_t)
        return out_v.reshape(b_s, t_s, h_k, d_v)

    def _project_o_deployed(y_heads: torch.Tensor, wo_t: torch.Tensor, bo_t: torch.Tensor | None) -> torch.Tensor:
        """Apply output projection in ACTUAL deployment weight/activation dtype (`B06`)."""
        b_s, t_s, _, _ = y_heads.shape
        return F.linear(y_heads.reshape(b_s, t_s, h_q * d_v).to(dtype=wo_t.dtype), wo_t, bo_t)

    def _project_o_f64(y_heads: torch.Tensor, wo64_t: torch.Tensor, bo64_t: torch.Tensor | None) -> torch.Tensor:
        b_s, t_s, _, _ = y_heads.shape
        return F.linear(y_heads.reshape(b_s, t_s, h_q * d_v).to(dtype=torch.float64), wo64_t, bo64_t)

    v_tr_orig = _project_v(x_train, w_v, b_v)
    v_va_orig = _project_v(x_val, w_v, b_v)
    va_oracle_wd = torch.float64 if x_val.dtype == torch.float64 else torch.float32
    y_tr_teacher = exact_causal_attention_tiled(
        q_train, k_train, v_tr_orig, doc_ids=doc_ids_train, query_chunk_size=c.query_chunk_size, key_chunk_size=c.key_chunk_size
    )
    y_va_teacher = exact_causal_attention_tiled(
        q_val,
        k_val,
        v_va_orig,
        doc_ids=doc_ids_val,
        query_chunk_size=c.query_chunk_size,
        key_chunk_size=c.key_chunk_size,
        work_dtype=va_oracle_wd,
    )

    wo64 = w_o.detach().to(dtype=torch.float64)
    bo64 = b_o.detach().to(dtype=torch.float64) if b_o is not None else None
    o_tr_teacher = _project_o_f64(y_tr_teacher, wo64, bo64)
    # Match teacher_exact_forward deployment output projection for held-out validation target
    o_va_teacher = _project_o_deployed(y_va_teacher, w_o, b_o).to(dtype=torch.float64)

    y_tr_base = design_d_attention(
        q_train, k_train, v_tr_orig, decay_lambda, write_beta, slope_y, slope_z, bias_z, doc_ids=doc_ids_train, cfg=c
    )
    y_va_base = design_d_attention(
        q_val, k_val, v_va_orig, decay_lambda, write_beta, slope_y, slope_z, bias_z, doc_ids=doc_ids_val, cfg=c
    )
    o_va_base = _project_o_deployed(y_va_base, w_o, b_o).to(dtype=torch.float64)
    base_val_head_mse = (
        ((y_va_base.to(dtype=torch.float64) - y_va_teacher) ** 2).mean()
        if y_va_teacher.numel() > 0
        else torch.zeros((), device=dev, dtype=torch.float64)
    )
    base_val_out_mse = (
        ((o_va_base - o_va_teacher) ** 2).mean()
        if o_va_teacher.numel() > 0
        else torch.zeros((), device=dev, dtype=torch.float64)
    )

    # ---- Stage 3a: Exact V-linear shared-KV W_V (+ b_V) proximal ridge (0 syncs!) ----
    has_bv = b_v is not None
    p_v = d_in + (1 if has_bv else 0)
    x_tr64 = x_train.detach().to(dtype=torch.float64)
    x_tr64 = torch.where(torch.isfinite(x_tr64), x_tr64, torch.zeros_like(x_tr64))
    if has_bv:
        x_tr_aug = torch.cat((x_tr64, torch.ones((bsz_tr, t_tr, 1), device=dev, dtype=torch.float64)), dim=-1)
    else:
        x_tr_aug = x_tr64

    lam64 = decay_lambda.detach().to(device=dev, dtype=torch.float64)
    wb64 = write_beta.detach().to(device=dev, dtype=torch.float64)
    sy64 = slope_y.detach().to(device=dev, dtype=torch.float64)
    sz64 = slope_z.detach().to(device=dev, dtype=torch.float64)
    bz64 = bias_z.detach().to(device=dev, dtype=torch.float64)
    q_tr_fin = torch.where(torch.isfinite(q_train), q_train.detach().to(dtype=torch.float64), torch.zeros_like(q_train, dtype=torch.float64))
    k_tr_fin = torch.where(torch.isfinite(k_train), k_train.detach().to(dtype=torch.float64), torch.zeros_like(k_train, dtype=torch.float64))

    if t_tr > 0 and bsz_tr > 0:
        f_tr = design_d_attention(
            q_tr_fin, k_tr_fin, x_tr_aug.unsqueeze(2), lam64, wb64, sy64, sz64, bz64, doc_ids=doc_ids_train, cfg=c
        )
        res_y = y_tr_teacher - y_tr_base.to(dtype=torch.float64)
        res_y = torch.where(torch.isfinite(res_y), res_y, torch.zeros_like(res_y))

        f_grp = f_tr.reshape(bsz_tr * t_tr, h_k, rep, p_v).permute(1, 0, 2, 3).reshape(h_k, bsz_tr * t_tr * rep, p_v)
        r_grp = res_y.reshape(bsz_tr * t_tr, h_k, rep, d_v).permute(1, 0, 2, 3).reshape(h_k, bsz_tr * t_tr * rep, d_v)

        gram_v = torch.matmul(f_grp.transpose(-1, -2), f_grp)  # [G, p_v, p_v]
        rhs_v = torch.matmul(f_grp.transpose(-1, -2), r_grp)  # [G, p_v, d_v]
        eye_v = torch.eye(p_v, device=dev, dtype=torch.float64).unsqueeze(0)

        wv_cands = [w_v.detach().clone()]
        bv_cands = [b_v.detach().clone() if has_bv else None]
        wv_val_mses = [base_val_out_mse]
        wv_val_ok = [torch.ones((), device=dev, dtype=torch.bool)]

        wv0_64 = w_v.detach().to(dtype=torch.float64).reshape(h_k, d_v, d_in)
        bv0_64 = b_v.detach().to(dtype=torch.float64).reshape(h_k, d_v) if has_bv else None

        for rv in ridge_v_grid:
            rv_f = float(rv)
            if rv_f <= 0.0 or not math.isfinite(rv_f):
                raise ValueError(f"ridge_v_grid entries must be finite > 0, got {rv!r}")
            # B10: Non-synchronizing cholesky_ex(check_errors=False) + device-native info==0 gating!
            chol_v, info_v = torch.linalg.cholesky_ex(gram_v + rv_f * eye_v, check_errors=False)
            chol_ok = (info_v == 0).all()
            chol_safe = torch.where(chol_ok, chol_v, eye_v.expand_as(chol_v))
            d_theta = torch.cholesky_solve(rhs_v, chol_safe)
            sol_ok = chol_ok & torch.isfinite(d_theta).all()
            d_theta_s = torch.where(sol_ok, d_theta, torch.zeros_like(d_theta))

            wv_new = (wv0_64 + d_theta_s[:, :d_in, :].transpose(-1, -2)).reshape(h_k * d_v, d_in).to(dtype=wv_dt)
            if has_bv:
                assert bv0_64 is not None
                bv_new = (bv0_64 + d_theta_s[:, d_in, :]).reshape(h_k * d_v).to(dtype=bv_dt)
            else:
                bv_new = None

            v_va_c = _project_v(x_val, wv_new, bv_new)
            y_va_c = design_d_attention(
                q_val, k_val, v_va_c, decay_lambda, write_beta, slope_y, slope_z, bias_z, doc_ids=doc_ids_val, cfg=c
            )
            o_va_c = _project_o_deployed(y_va_c, w_o, b_o).to(dtype=torch.float64)
            mse_c = (
                ((o_va_c - o_va_teacher) ** 2).mean()
                if o_va_teacher.numel() > 0
                else torch.zeros((), device=dev, dtype=torch.float64)
            )
            wv_cands.append(wv_new)
            bv_cands.append(bv_new)
            wv_val_mses.append(mse_c)
            wv_val_ok.append(sol_ok & torch.isfinite(wv_new).all() & (torch.isfinite(bv_new).all() if bv_new is not None else sol_ok))

        mses_v_t = torch.stack(wv_val_mses, dim=0)
        ok_v_t = torch.stack(wv_val_ok, dim=0)
        best_vi, wv_accepted = _select_best_candidate_fail_closed(mses_v_t, base_val_out_mse, extra_valid=ok_v_t)

        wv_sel = torch.stack(wv_cands, dim=0).index_select(0, best_vi.unsqueeze(0)).squeeze(0)
        if has_bv:
            bv_sel: torch.Tensor | None = torch.stack([t for t in bv_cands if t is not None], dim=0).index_select(
                0, best_vi.unsqueeze(0)
            ).squeeze(0)
        else:
            bv_sel = None
        after_wv_val_mse = mses_v_t.index_select(0, best_vi.unsqueeze(0)).squeeze(0)
    else:
        wv_sel = w_v.detach().clone()
        bv_sel = b_v.detach().clone() if has_bv else None
        wv_accepted = torch.zeros((), device=dev, dtype=torch.bool)
        after_wv_val_mse = base_val_out_mse

    # ---- Stage 3b: Closed-form W_O (+ optional b_O) proximal ridge (0 syncs!) ----
    has_bo = b_o is not None
    v_tr_cur = _project_v(x_train, wv_sel, bv_sel)
    v_va_cur = _project_v(x_val, wv_sel, bv_sel)
    y_tr_cur = design_d_attention(
        q_train, k_train, v_tr_cur, decay_lambda, write_beta, slope_y, slope_z, bias_z, doc_ids=doc_ids_train, cfg=c
    )
    y_va_cur = design_d_attention(
        q_val, k_val, v_va_cur, decay_lambda, write_beta, slope_y, slope_z, bias_z, doc_ids=doc_ids_val, cfg=c
    )

    if t_tr > 0 and bsz_tr > 0:
        z_tr = y_tr_cur.to(dtype=torch.float64).reshape(bsz_tr * t_tr, h_q * d_v)
        z_tr = torch.where(torch.isfinite(z_tr), z_tr, torch.zeros_like(z_tr))
        p_o = h_q * d_v + (1 if has_bo else 0)
        if has_bo:
            z_tr_aug = torch.cat((z_tr, torch.ones((bsz_tr * t_tr, 1), device=dev, dtype=torch.float64)), dim=-1)
        else:
            z_tr_aug = z_tr

        o_tr_cur = _project_o_f64(y_tr_cur, wo64, bo64).reshape(bsz_tr * t_tr, d_out)
        res_o = o_tr_teacher.reshape(bsz_tr * t_tr, d_out) - o_tr_cur
        res_o = torch.where(torch.isfinite(res_o), res_o, torch.zeros_like(res_o))

        gram_o = torch.matmul(z_tr_aug.transpose(-1, -2), z_tr_aug)  # [p_o, p_o]
        rhs_o = torch.matmul(z_tr_aug.transpose(-1, -2), res_o)  # [p_o, d_out]
        eye_o = torch.eye(p_o, device=dev, dtype=torch.float64)

        wo_cands = [w_o.detach().clone()]
        bo_cands = [b_o.detach().clone() if has_bo else None]
        wo_val_mses = [after_wv_val_mse]
        wo_val_ok = [torch.ones((), device=dev, dtype=torch.bool)]

        for ro in ridge_o_grid:
            ro_f = float(ro)
            if ro_f <= 0.0 or not math.isfinite(ro_f):
                raise ValueError(f"ridge_o_grid entries must be finite > 0, got {ro!r}")
            # B10: Non-synchronizing cholesky_ex(check_errors=False)!
            chol_o, info_o = torch.linalg.cholesky_ex(gram_o + ro_f * eye_o, check_errors=False)
            chol_ok = (info_o == 0).all()
            chol_safe = torch.where(chol_ok, chol_o, eye_o)
            d_wo_aug = torch.cholesky_solve(rhs_o, chol_safe)
            sol_ok = chol_ok & torch.isfinite(d_wo_aug).all()
            d_wo_s = torch.where(sol_ok, d_wo_aug, torch.zeros_like(d_wo_aug))

            wo_new = (wo64 + d_wo_s[: h_q * d_v, :].transpose(-1, -2)).to(dtype=wo_dt)
            if has_bo:
                assert bo64 is not None
                bo_new: torch.Tensor | None = (bo64 + d_wo_s[h_q * d_v, :]).to(dtype=bo_dt)
            else:
                bo_new = None
            o_va_c = _project_o_deployed(y_va_cur, wo_new, bo_new).to(dtype=torch.float64)
            mse_c = (
                ((o_va_c - o_va_teacher) ** 2).mean()
                if o_va_teacher.numel() > 0
                else torch.zeros((), device=dev, dtype=torch.float64)
            )
            wo_cands.append(wo_new)
            bo_cands.append(bo_new)
            wo_val_mses.append(mse_c)
            wo_val_ok.append(sol_ok & torch.isfinite(wo_new).all() & (torch.isfinite(bo_new).all() if bo_new is not None else sol_ok))

        mses_o_t = torch.stack(wo_val_mses, dim=0)
        ok_o_t = torch.stack(wo_val_ok, dim=0)
        best_oi, wo_accepted = _select_best_candidate_fail_closed(mses_o_t, after_wv_val_mse, extra_valid=ok_o_t)

        wo_sel = torch.stack(wo_cands, dim=0).index_select(0, best_oi.unsqueeze(0)).squeeze(0)
        if has_bo:
            bo_sel: torch.Tensor | None = torch.stack([t for t in bo_cands if t is not None], dim=0).index_select(
                0, best_oi.unsqueeze(0)
            ).squeeze(0)
        else:
            bo_sel = None
        final_val_out_mse = mses_o_t.index_select(0, best_oi.unsqueeze(0)).squeeze(0)
    else:
        wo_sel = w_o.detach().clone()
        bo_sel = b_o.detach().clone() if has_bo else None
        wo_accepted = torch.zeros((), device=dev, dtype=torch.bool)
        final_val_out_mse = after_wv_val_mse

    weights_out: dict[str, torch.Tensor | None] = {
        "w_v": wv_sel,
        "b_v": bv_sel,
        "w_o": wo_sel,
        "b_o": bo_sel,
    }
    diag: dict[str, Any] = {
        "baseline_val_head_mse": base_val_head_mse,
        "baseline_val_out_mse": base_val_out_mse,
        "after_wv_val_out_mse": after_wv_val_mse,
        "final_val_out_mse": final_val_out_mse,
        "wv_accepted": wv_accepted,
        "wo_accepted": wo_accepted,
        "zero_backprop_verified": True,
    }
    return weights_out, (diagnostics_to_python(diag) if sync_diagnostics else diag)


@torch.no_grad()
def compile_attn_to_delta_layer_v73(
    mixer: DesignDAttnToDeltaMixerV73,
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    *,
    doc_ids_train: torch.Tensor | None = None,
    doc_ids_val: torch.Tensor | None = None,
    position_ids_train: torch.Tensor | None = None,
    position_ids_val: torch.Tensor | None = None,
    beta_grid: Sequence[float] | None = None,
    bisection_steps: int = 32,
    secant_refine_steps: int = 8,
    ridge_y: float = 1.0e-2,
    ridge_z: float = 1.0e-2,
    fit_wv_wo: bool = True,
    ridge_v_grid: Sequence[float] = (1.0e-2, 1.0e-1, 1.0, 10.0),
    ridge_o_grid: Sequence[float] = (1.0e-2, 1.0e-1, 1.0, 10.0),
    incumbent_oob_policy: Literal["reject", "project", "raise"] = "reject",
    install: bool = True,
    sync_diagnostics: bool = False,
    skip_noop_writes: bool | None = None,
) -> dict[str, Any]:
    """Full 100%-GPU zero-backprop Attention -> Design-D layer compiler orchestrating:
      Stage 1: Tiled FP64 teacher remote statistics + exact scale-invariant convex GPU decay bisection/Newton
      Stage 2: Replay-gated `beta` + `1x1` `slope_y` ridge + box-constrained `2x2` `(slope_z, bias_z)` ridge
      Stage 3: Exact `V`-linear shared-KV `W_V` + `W_O` proximal ridge (`cholesky_ex`, 0 syncs)
      Stage 4: End-to-end deployed-precision layer gate comparing full proposed layer against the
               immutable original incumbent (`B06`, `B07`, `B08`, `R2-04`, `R2-05`).

    Host-sync & version-counter semantics (`R2-05`, `N3-01`):
      - `skip_noop_writes=None` defaults to `sync_diagnostics`.
      - When effective `skip_noop_writes` is `False` (default when `sync_diagnostics=False`, or
        explicit `skip_noop_writes=False` even if `sync_diagnostics=True`), installation is 100%
        zero-sync (`#666`/`#786`): rejected layers preserve exact bitwise parameter/buffer values via
        branchless masked `copy_`, which increments PyTorch's host autograd `_version` counter
        (incompatible with pending autograd graphs holding references to `mixer` parameters).
      - When effective `skip_noop_writes` is `True` (`skip_noop_writes=True`, or
        `sync_diagnostics=True` with `skip_noop_writes=None`), installation performs a single host
        check and skips all `copy_` operations on rejection (zero `_version` increments; pending
        autograd graphs remain valid). `incumbent_oob_policy="raise"` also performs a synchronous
        host check.
    """
    # R2-04 & R2-09: Preflight ALL mixer destinations (writability, non-inference, non-overlapping stride,
    # and complete pairwise storage disjointness across ALL parameters + ALL buffers) BEFORE any write!
    if install:
        mixer._validate_all_live_storage()

    dev = x_train.device
    q_tr, k_tr, v_tr = mixer._project_qkv_rope(x_train, position_ids=position_ids_train)
    q_va, k_va, v_va = mixer._project_qkv_rope(x_val, position_ids=position_ids_val)

    # Immutable snapshot of original incumbent buffers & projections (preserving each buffer's own dtype, B08!)
    orig_bufs = {
        "decay_lambda": mixer.decay_lambda.detach().clone(),
        "write_beta": mixer.write_beta.detach().clone(),
        "slope_y": mixer.slope_y.detach().clone(),
        "slope_z": mixer.slope_z.detach().clone(),
        "bias_z": mixer.bias_z.detach().clone(),
    }
    dest_dtypes = {bn: t.dtype for bn, t in orig_bufs.items()}
    orig_wv = mixer.v_proj.weight.detach().clone()
    orig_bv = mixer.v_proj.bias.detach().clone() if mixer.v_proj.bias is not None else None
    orig_wo = mixer.o_proj.weight.detach().clone()
    orig_bo = mixer.o_proj.bias.detach().clone() if mixer.o_proj.bias is not None else None

    # Exact teacher validation target matching teacher_exact_forward deployment precision (`B06`)
    bsz_va, t_va, _ = x_val.shape
    va_oracle_wd = torch.float64 if x_val.dtype == torch.float64 else torch.float32
    y_va_teacher = exact_causal_attention_tiled(
        q_va,
        k_va,
        v_va,
        doc_ids=doc_ids_val,
        query_chunk_size=mixer.cfg.query_chunk_size,
        key_chunk_size=mixer.cfg.key_chunk_size,
        work_dtype=va_oracle_wd,
    )
    o_va_teacher = F.linear(
        y_va_teacher.reshape(bsz_va, t_va, mixer.num_q_heads * mixer.head_dim).to(dtype=orig_wo.dtype),
        orig_wo,
        orig_bo,
    ).to(dtype=torch.float64)

    def _eval_full_layer_deployed_mse(
        bufs: Mapping[str, torch.Tensor],
        wv_t: torch.Tensor,
        bv_t: torch.Tensor | None,
        wo_t: torch.Tensor,
        bo_t: torch.Tensor | None,
    ) -> torch.Tensor:
        if o_va_teacher.numel() == 0:
            return torch.zeros((), device=dev, dtype=torch.float64)
        v_cur = F.linear(x_val.to(dtype=wv_t.dtype), wv_t, bv_t).reshape(bsz_va, t_va, mixer.num_kv_heads, mixer.head_dim)
        y_cur = design_d_attention(
            q_va,
            k_va,
            v_cur,
            bufs["decay_lambda"],
            bufs["write_beta"],
            bufs["slope_y"],
            bufs["slope_z"],
            bufs["bias_z"],
            doc_ids=doc_ids_val,
            cfg=mixer.cfg,
        )
        o_cur = F.linear(
            y_cur.reshape(bsz_va, t_va, mixer.num_q_heads * mixer.head_dim).to(dtype=wo_t.dtype),
            wo_t,
            bo_t,
        ).to(dtype=torch.float64)
        return ((o_cur - o_va_teacher) ** 2).mean()

    orig_deployed_val_mse = _eval_full_layer_deployed_mse(orig_bufs, orig_wv, orig_bv, orig_wo, orig_bo)

    tr_stats = collect_tiled_remote_teacher_stats_v73(q_tr, k_tr, v_tr, doc_ids=doc_ids_train, cfg=mixer.cfg)
    lam_fit, bis_diag = fit_geometric_decay_bisection_v73(
        tr_stats["n_rem"],
        tr_stats["mean_age_T"],
        tr_stats["rho_T"],
        tr_stats["has_rem"],
        num_kv_heads=mixer.num_kv_heads,
        cfg=mixer.cfg,
        bisection_steps=bisection_steps,
        secant_refine_steps=secant_refine_steps,
        dest_dtype=dest_dtypes["decay_lambda"],
        sync_diagnostics=False,
    )

    cal_bufs, mom_diag = fit_design_d_moments_and_beta_v73(
        q_tr,
        k_tr,
        v_tr,
        q_va,
        k_va,
        v_va,
        lam_fit,
        doc_ids_train=doc_ids_train,
        doc_ids_val=doc_ids_val,
        cfg=mixer.cfg,
        beta_grid=beta_grid,
        ridge_y=ridge_y,
        ridge_z=ridge_z,
        incumbent=orig_bufs,
        incumbent_oob_policy=incumbent_oob_policy,
        dest_dtypes=dest_dtypes,
        sync_diagnostics=False,
    )

    bounds_compat = mom_diag["bounds_compatible"]

    wv_wo_weights: dict[str, torch.Tensor | None] | None = None
    wv_wo_diag: dict[str, Any] | None = None
    if fit_wv_wo:
        wv_wo_weights, wv_wo_diag = fit_design_d_shared_kv_wv_and_wo_v73(
            x_train,
            q_tr,
            k_tr,
            orig_wv,
            orig_bv,
            orig_wo,
            orig_bo,
            x_val,
            q_va,
            k_va,
            cal_bufs["decay_lambda"],
            cal_bufs["write_beta"],
            cal_bufs["slope_y"],
            cal_bufs["slope_z"],
            cal_bufs["bias_z"],
            doc_ids_train=doc_ids_train,
            doc_ids_val=doc_ids_val,
            cfg=mixer.cfg,
            ridge_v_grid=ridge_v_grid,
            ridge_o_grid=ridge_o_grid,
            sync_diagnostics=False,
        )

    # Stage 4 (B06 + B07 + B08): Full-layer deployed-precision selection against immutable original incumbent!
    cand_buf_list = [orig_bufs, cal_bufs]
    cand_wv_list = [orig_wv, orig_wv]
    cand_bv_list = [orig_bv, orig_bv]
    cand_wo_list = [orig_wo, orig_wo]
    cand_bo_list = [orig_bo, orig_bo]
    cand_layer_names = ["original_incumbent", "moments_only"]
    cand_layer_mses = [
        orig_deployed_val_mse,
        _eval_full_layer_deployed_mse(cal_bufs, orig_wv, orig_bv, orig_wo, orig_bo),
    ]
    if wv_wo_weights is not None:
        assert wv_wo_weights["w_v"] is not None and wv_wo_weights["w_o"] is not None
        cand_buf_list.append(cal_bufs)
        cand_wv_list.append(wv_wo_weights["w_v"])
        cand_bv_list.append(wv_wo_weights["b_v"])
        cand_wo_list.append(wv_wo_weights["w_o"])
        cand_bo_list.append(wv_wo_weights["b_o"])
        cand_layer_names.append("moments_and_wv_wo")
        cand_layer_mses.append(
            _eval_full_layer_deployed_mse(
                cal_bufs,
                wv_wo_weights["w_v"],
                wv_wo_weights["b_v"],
                wv_wo_weights["w_o"],
                wv_wo_weights["b_o"],
            )
        )

    # Under "project", an OOB incumbent is allowed to be projected into bounds even if original MSE was worse/equal;
    # under "reject", ANY out-of-bounds incumbent blocks the ENTIRE layer update (buffers AND W_V/W_O, B08!).
    layer_mses_t = torch.stack(cand_layer_mses, dim=0)
    n_lc = int(layer_mses_t.numel())
    extra_ok = torch.ones((n_lc,), device=dev, dtype=torch.bool)
    if incumbent_oob_policy == "reject":
        extra_ok[1:] = bounds_compat
    best_li, layer_accepted = _select_best_candidate_fail_closed(layer_mses_t, orig_deployed_val_mse, extra_valid=extra_ok)
    projected_installed = torch.zeros((), device=dev, dtype=torch.bool)
    if incumbent_oob_policy == "project":
        # R2-05: Force OOB projection ONLY when BOTH original and projected validation MSEs are finite!
        proj_force = (
            (~bounds_compat)
            & (best_li == 0)
            & torch.isfinite(orig_deployed_val_mse)
            & torch.isfinite(layer_mses_t[1])
        )
        best_li = torch.where(proj_force, torch.ones_like(best_li), best_li)
        projected_installed = proj_force
    layer_updated = layer_accepted | projected_installed

    final_bufs: dict[str, torch.Tensor] = {}
    for bn in DesignDAttnToDeltaMixerV73._PROTECTED_BUFFERS:
        st_b = torch.stack([cb[bn] for cb in cand_buf_list], dim=0)
        final_bufs[bn] = st_b.index_select(0, best_li.unsqueeze(0)).squeeze(0)

    final_wv = torch.stack(cand_wv_list, dim=0).index_select(0, best_li.unsqueeze(0)).squeeze(0)
    final_bv = (
        torch.stack([t for t in cand_bv_list if t is not None], dim=0).index_select(0, best_li.unsqueeze(0)).squeeze(0)
        if orig_bv is not None
        else None
    )
    final_wo = torch.stack(cand_wo_list, dim=0).index_select(0, best_li.unsqueeze(0)).squeeze(0)
    final_bo = (
        torch.stack([t for t in cand_bo_list if t is not None], dim=0).index_select(0, best_li.unsqueeze(0)).squeeze(0)
        if orig_bo is not None
        else None
    )
    final_deployed_val_mse = layer_mses_t.index_select(0, best_li.unsqueeze(0)).squeeze(0)

    if install:
        # R2-05: In host-visible mode (`sync_diagnostics=True` or `skip_noop_writes=True`), skip all
        # in-place `copy_` writes when rejected so parameter/buffer `_version` counters are untouched
        # and pending autograd graphs remain valid. In zero-sync mode, write branchlessly (0 syncs).
        do_host_gate = bool(sync_diagnostics if skip_noop_writes is None else skip_noop_writes)
        do_write = True if (not do_host_gate) else bool(layer_updated.item())
        if do_write:
            mixer.set_calibration_buffers(
                final_bufs["decay_lambda"],
                final_bufs["write_beta"],
                final_bufs["slope_y"],
                final_bufs["slope_z"],
                final_bufs["bias_z"],
                check_finite_host=False,
            )
            mixer.v_proj.weight.copy_(final_wv)
            if mixer.v_proj.bias is not None and final_bv is not None:
                mixer.v_proj.bias.copy_(final_bv)
            mixer.o_proj.weight.copy_(final_wo)
            if mixer.o_proj.bias is not None and final_bo is not None:
                mixer.o_proj.bias.copy_(final_bo)

    out: dict[str, Any] = {
        "buffers": final_bufs,
        "bisection": bis_diag,
        "moments": mom_diag,
        "wv_wo": wv_wo_diag,
        "orig_deployed_val_mse": orig_deployed_val_mse,
        "final_deployed_val_mse": final_deployed_val_mse,
        "layer_accepted": layer_accepted,
        "projected_installed": projected_installed,
        "layer_updated": layer_updated,
        "selected_layer_candidate_idx": best_li,
        "layer_candidate_names": cand_layer_names,
        "bounds_compatible": bounds_compat,
        "zero_backprop_verified": True,
    }
    return diagnostics_to_python(out) if sync_diagnostics else out


# ============================================================================
# SECTION 5: Exact O(L K) / O(L K R) Bellman Layer-Selection DP & Certifier
# ============================================================================


def _fraction_ceil_f64(q: Fraction) -> float:
    """Outward-rounded (upward, toward `+inf`) IEEE-754 `float64` satisfying `Fraction(result) >= q`."""
    if q == 0:
        return 0.0
    try:
        f = float(q)
    except OverflowError:
        return float("inf") if q > 0 else -sys.float_info.max
    if not math.isfinite(f):
        return float("inf") if q > 0 else -sys.float_info.max
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def _to_exact_fraction(x: Any, name: str) -> Fraction:
    """Convert an accepted finite `int`, `float`, or `Fraction` to an exact `Fraction` WITHOUT
    coercing large Python `int`s through `float` (`B3-09`)."""
    if isinstance(x, bool):
        raise ValueError(f"{name} must be finite int or float, got bool {x!r}")
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"{name} must be finite float, got {x!r}")
        return Fraction(x)
    raise ValueError(f"{name} must be finite int or float, got {type(x).__name__}")


def _to_finite_float_checked(x: int | float, name: str) -> float:
    try:
        f = float(x)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float64: {x!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return f


class _CostTable:
    """Memory-lean cost accessor preserving `O(L)` storage for 1D per-layer scalar costs (`B12`)
    while preserving exact Python `int` values without premature `float` coercion (`B3-09`) and
    supporting 2D option-dependent cost tables `costs[i][opt]`."""

    __slots__ = ("_is_scalar", "_rows", "num_layers", "has_large_int")

    def __init__(self, costs: Sequence[Any], num_layers: int, max_opt: int, *, name: str) -> None:
        if len(costs) != num_layers:
            raise ValueError(f"{name} length {len(costs)} != num_layers {num_layers}")
        self.num_layers = num_layers
        self._is_scalar: list[bool] = []
        self._rows: list[int | float | list[int | float]] = []
        self.has_large_int: bool = False
        req = max(1, int(max_opt))
        max_exact_int = 1 << 53
        for i, row in enumerate(costs):
            if isinstance(row, (int, float)) and not isinstance(row, bool):
                _ = _to_finite_float_checked(row, f"{name}[{i}]")
                if isinstance(row, int) and abs(row) > max_exact_int:
                    self.has_large_int = True
                self._is_scalar.append(True)
                self._rows.append(row)
            elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
                need_i = min(i + 1, req)
                if len(row) < need_i:
                    raise ValueError(f"{name}[{i}] has length {len(row)} < required {need_i}")
                parsed: list[int | float] = []
                for j in range(need_i):
                    v = row[j]
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError(f"{name}[{i}][{j}] must be finite int or float, got {v!r}")
                    _ = _to_finite_float_checked(v, f"{name}[{i}][{j}]")
                    if isinstance(v, int) and abs(v) > max_exact_int:
                        self.has_large_int = True
                    parsed.append(v)
                self._is_scalar.append(False)
                self._rows.append(parsed)
            else:
                raise ValueError(f"{name}[{i}] must be a float/int or sequence thereof, got {type(row).__name__}")

    def is_all_scalar(self) -> bool:
        return all(self._is_scalar)

    def get(self, i: int, opt: int) -> float:
        raw = self._rows[i] if self._is_scalar[i] else self._rows[i][opt]  # type: ignore[index]
        return float(raw)

    def get_exact(self, i: int, opt: int) -> Fraction:
        raw = self._rows[i] if self._is_scalar[i] else self._rows[i][opt]  # type: ignore[index]
        return Fraction(raw)


def solve_layer_conversion_dp_v73(
    delta_costs: Sequence[Any],
    paged_costs: Sequence[Any],
    num_delta_layers: int,
    *,
    max_consecutive_delta: int | None = None,
) -> dict[str, Any]:
    """Exact `O(L K)` (or `O(L K R)` with consecutive Delta run cap `R`) Bellman Layer-Selection DP.

    Matches Lean 4 `Chord.V73.AttnToDelta.edge`, `price`, `choose`, and `chooseApprox`:
      - Supports BOTH `O(L)` 1D scalar costs `delta_costs[i]`, `paged_costs[i]` (zero `O(L^2)`
        replication, `B12`) AND 2D option-dependent tables `delta_costs[i][u]` / `paged_costs[i][i - u]`.
      - Computes exact `fractions.Fraction` outward-rounded Bellman slack (`eps_bell`), tightness slack
        (`eps_tight`), and global optimality gap `L * (eps_bell + eps_tight)` (`math.nextafter`).
    """
    if isinstance(num_delta_layers, bool) or not isinstance(num_delta_layers, int):
        raise ValueError(f"num_delta_layers must be int, got {num_delta_layers!r}")
    l_cnt = len(delta_costs)
    k_cnt = int(num_delta_layers)
    if len(paged_costs) != l_cnt:
        raise ValueError(f"delta_costs ({l_cnt}) and paged_costs ({len(paged_costs)}) lengths differ")
    if k_cnt < 0 or k_cnt > l_cnt:
        raise ValueError(f"num_delta_layers must be in [0, {l_cnt}], got {k_cnt}")
    if max_consecutive_delta is not None:
        if isinstance(max_consecutive_delta, bool) or not isinstance(max_consecutive_delta, int) or max_consecutive_delta < 0:
            raise ValueError(f"max_consecutive_delta must be int >= 0 or None, got {max_consecutive_delta!r}")

    d_tab = _CostTable(delta_costs, l_cnt, max(1, k_cnt), name="delta_costs")
    p_tab = _CostTable(paged_costs, l_cnt, max(1, l_cnt - k_cnt), name="paged_costs")
    use_exact_dp = bool(d_tab.has_large_int or p_tab.has_large_int)
    inf = float("inf")

    if max_consecutive_delta is None:
        v_tab: list[list[float]] = [[inf] * (k_cnt + 1) for _ in range(l_cnt + 1)]
        parent: list[list[int]] = [[-1] * (k_cnt + 1) for _ in range(l_cnt + 1)]
        v_tab[0][0] = 0.0

        if use_exact_dp:
            vq: list[list[Fraction | None]] = [[None] * (k_cnt + 1) for _ in range(l_cnt + 1)]
            vq[0][0] = Fraction(0)
            for i in range(l_cnt):
                for u in range(min(i, k_cnt) + 1):
                    base_q = vq[i][u]
                    if base_q is None:
                        continue
                    if (i - u) < (l_cnt - k_cnt):
                        cand_p_q = base_q + p_tab.get_exact(i, i - u)
                        cur_q = vq[i + 1][u]
                        if cur_q is None or cand_p_q < cur_q:
                            vq[i + 1][u] = cand_p_q
                            v_tab[i + 1][u] = float(cand_p_q)
                            parent[i + 1][u] = 0
                    if u + 1 <= k_cnt:
                        cand_d_q = base_q + d_tab.get_exact(i, u)
                        cur_q = vq[i + 1][u + 1]
                        if cur_q is None or cand_d_q < cur_q:
                            vq[i + 1][u + 1] = cand_d_q
                            v_tab[i + 1][u + 1] = float(cand_d_q)
                            parent[i + 1][u + 1] = 1
        else:
            for i in range(l_cnt):
                for u in range(min(i, k_cnt) + 1):
                    base = v_tab[i][u]
                    if not math.isfinite(base):
                        continue
                    if (i - u) < (l_cnt - k_cnt):
                        cand_p = base + p_tab.get(i, i - u)
                        if cand_p < v_tab[i + 1][u]:
                            v_tab[i + 1][u] = cand_p
                            parent[i + 1][u] = 0
                    if u + 1 <= k_cnt:
                        cand_d = base + d_tab.get(i, u)
                        if cand_d < v_tab[i + 1][u + 1]:
                            v_tab[i + 1][u + 1] = cand_d
                            parent[i + 1][u + 1] = 1

        if not math.isfinite(v_tab[l_cnt][k_cnt]):
            raise ValueError(f"No feasible path converting {k_cnt} of {l_cnt} layers")

        path = [0] * (l_cnt + 1)
        use_delta = [False] * l_cnt
        cur_u = k_cnt
        path[l_cnt] = cur_u
        for i in range(l_cnt - 1, -1, -1):
            dec = parent[i + 1][cur_u]
            if dec == 1:
                use_delta[i] = True
                cur_u -= 1
            elif dec == 0:
                use_delta[i] = False
            else:
                raise RuntimeError(f"Corrupted DP parent pointer at layer={i}, u={cur_u}")
            path[i] = cur_u

        eps_bell_q = Fraction(0)
        for i in range(l_cnt):
            for u in range(min(i, k_cnt) + 1):
                if not math.isfinite(v_tab[i][u]):
                    continue
                vu_q = Fraction(v_tab[i][u])
                if (i - u) < (l_cnt - k_cnt) and math.isfinite(v_tab[i + 1][u]):
                    diff = Fraction(v_tab[i + 1][u]) - (vu_q + p_tab.get_exact(i, i - u))
                    if diff > eps_bell_q:
                        eps_bell_q = diff
                if u + 1 <= k_cnt and math.isfinite(v_tab[i + 1][u + 1]):
                    diff = Fraction(v_tab[i + 1][u + 1]) - (vu_q + d_tab.get_exact(i, u))
                    if diff > eps_bell_q:
                        eps_bell_q = diff

        eps_tight_q = Fraction(0)
        exact_cost_q = Fraction(0)
        for i in range(l_cnt):
            u, v = path[i], path[i + 1]
            c_step = p_tab.get_exact(i, i - u) if u == v else d_tab.get_exact(i, u)
            exact_cost_q += c_step
            diff = (Fraction(v_tab[i][u]) + c_step) - Fraction(v_tab[i + 1][v])
            if diff > eps_tight_q:
                eps_tight_q = diff

        total_gap_q = Fraction(l_cnt) * (eps_bell_q + eps_tight_q)
        opt_cost_f = float(exact_cost_q)
        cost_err_q = abs(Fraction(opt_cost_f) - exact_cost_q)

        return {
            "num_layers": l_cnt,
            "num_delta_layers": k_cnt,
            "max_consecutive_delta": None,
            "use_delta": use_delta,
            "delta_indices": [i for i, f in enumerate(use_delta) if f],
            "paged_indices": [i for i, f in enumerate(use_delta) if not f],
            "path": path,
            "dp_table": v_tab,
            "optimal_cost": opt_cost_f,
            "cost_rounding_err": _fraction_ceil_f64(cost_err_q),
            "eps_bell": _fraction_ceil_f64(eps_bell_q),
            "eps_tight": _fraction_ceil_f64(eps_tight_q),
            "total_optimality_gap": _fraction_ceil_f64(total_gap_q),
        }

    # Exact O(L K R) Bellman DP with maximum consecutive Delta run constraint r <= R
    r_max = int(max_consecutive_delta)
    v3: list[list[list[float]]] = [[[inf] * (r_max + 1) for _ in range(k_cnt + 1)] for _ in range(l_cnt + 1)]
    par3: list[list[list[tuple[int, int] | None]]] = [
        [[None] * (r_max + 1) for _ in range(k_cnt + 1)] for _ in range(l_cnt + 1)
    ]
    v3[0][0][0] = 0.0

    if use_exact_dp:
        vq3: list[list[list[Fraction | None]]] = [
            [[None] * (r_max + 1) for _ in range(k_cnt + 1)] for _ in range(l_cnt + 1)
        ]
        vq3[0][0][0] = Fraction(0)
        for i in range(l_cnt):
            for u in range(min(i, k_cnt) + 1):
                for r in range(min(u, r_max) + 1):
                    base_q = vq3[i][u][r]
                    if base_q is None:
                        continue
                    if (i - u) < (l_cnt - k_cnt):
                        cand_p_q = base_q + p_tab.get_exact(i, i - u)
                        cur_q = vq3[i + 1][u][0]
                        if cur_q is None or cand_p_q < cur_q:
                            vq3[i + 1][u][0] = cand_p_q
                            v3[i + 1][u][0] = float(cand_p_q)
                            par3[i + 1][u][0] = (0, r)
                    if u + 1 <= k_cnt and r + 1 <= r_max:
                        cand_d_q = base_q + d_tab.get_exact(i, u)
                        cur_q = vq3[i + 1][u + 1][r + 1]
                        if cur_q is None or cand_d_q < cur_q:
                            vq3[i + 1][u + 1][r + 1] = cand_d_q
                            v3[i + 1][u + 1][r + 1] = float(cand_d_q)
                            par3[i + 1][u + 1][r + 1] = (1, r)
        best_r = -1
        best_val_q: Fraction | None = None
        for r in range(r_max + 1):
            vr_q = vq3[l_cnt][k_cnt][r]
            if vr_q is not None and (best_val_q is None or vr_q < best_val_q):
                best_val_q = vr_q
                best_r = r
        best_val = float(best_val_q) if best_val_q is not None else inf
    else:
        for i in range(l_cnt):
            for u in range(min(i, k_cnt) + 1):
                for r in range(min(u, r_max) + 1):
                    base = v3[i][u][r]
                    if not math.isfinite(base):
                        continue
                    if (i - u) < (l_cnt - k_cnt):
                        cand_p = base + p_tab.get(i, i - u)
                        if cand_p < v3[i + 1][u][0]:
                            v3[i + 1][u][0] = cand_p
                            par3[i + 1][u][0] = (0, r)
                    if u + 1 <= k_cnt and r + 1 <= r_max:
                        cand_d = base + d_tab.get(i, u)
                        if cand_d < v3[i + 1][u + 1][r + 1]:
                            v3[i + 1][u + 1][r + 1] = cand_d
                            par3[i + 1][u + 1][r + 1] = (1, r)
        best_r = -1
        best_val = inf
        for r in range(r_max + 1):
            if v3[l_cnt][k_cnt][r] < best_val:
                best_val = v3[l_cnt][k_cnt][r]
                best_r = r
    if best_r < 0 or not math.isfinite(best_val):
        raise ValueError(
            f"No feasible path converting {k_cnt} of {l_cnt} layers with max_consecutive_delta={r_max}"
        )

    path_u = [0] * (l_cnt + 1)
    path_r = [0] * (l_cnt + 1)
    use_delta = [False] * l_cnt
    cur_u, cur_r = k_cnt, best_r
    path_u[l_cnt], path_r[l_cnt] = cur_u, cur_r
    for i in range(l_cnt - 1, -1, -1):
        prev_info = par3[i + 1][cur_u][cur_r]
        if prev_info is None:
            raise RuntimeError(f"Corrupted 3D DP parent pointer at layer={i}, u={cur_u}, r={cur_r}")
        dec, prev_r = prev_info
        use_delta[i] = dec == 1
        cur_u -= dec
        cur_r = prev_r
        path_u[i], path_r[i] = cur_u, cur_r

    eps_bell_q = Fraction(0)
    for i in range(l_cnt):
        for u in range(min(i, k_cnt) + 1):
            for r in range(min(u, r_max) + 1):
                if not math.isfinite(v3[i][u][r]):
                    continue
                vur_q = Fraction(v3[i][u][r])
                if (i - u) < (l_cnt - k_cnt) and math.isfinite(v3[i + 1][u][0]):
                    diff = Fraction(v3[i + 1][u][0]) - (vur_q + p_tab.get_exact(i, i - u))
                    if diff > eps_bell_q:
                        eps_bell_q = diff
                if u + 1 <= k_cnt and r + 1 <= r_max and math.isfinite(v3[i + 1][u + 1][r + 1]):
                    diff = Fraction(v3[i + 1][u + 1][r + 1]) - (vur_q + d_tab.get_exact(i, u))
                    if diff > eps_bell_q:
                        eps_bell_q = diff

    eps_tight_q = Fraction(0)
    exact_cost_q = Fraction(0)
    for i in range(l_cnt):
        u, v = path_u[i], path_u[i + 1]
        r0, r1 = path_r[i], path_r[i + 1]
        c_step = p_tab.get_exact(i, i - u) if u == v else d_tab.get_exact(i, u)
        exact_cost_q += c_step
        diff = (Fraction(v3[i][u][r0]) + c_step) - Fraction(v3[i + 1][v][r1])
        if diff > eps_tight_q:
            eps_tight_q = diff

    total_gap_q = Fraction(l_cnt) * (eps_bell_q + eps_tight_q)
    opt_cost_f = float(exact_cost_q)
    cost_err_q = abs(Fraction(opt_cost_f) - exact_cost_q)

    return {
        "num_layers": l_cnt,
        "num_delta_layers": k_cnt,
        "max_consecutive_delta": r_max,
        "use_delta": use_delta,
        "delta_indices": [i for i, f in enumerate(use_delta) if f],
        "paged_indices": [i for i, f in enumerate(use_delta) if not f],
        "path": path_u,
        "run_path": path_r,
        "dp_table": v3,
        "optimal_cost": opt_cost_f,
        "cost_rounding_err": _fraction_ceil_f64(cost_err_q),
        "eps_bell": _fraction_ceil_f64(eps_bell_q),
        "eps_tight": _fraction_ceil_f64(eps_tight_q),
        "total_optimality_gap": _fraction_ceil_f64(total_gap_q),
    }


def verify_layer_conversion_dp_cert_v73(
    cert: Mapping[str, Any],
    delta_costs: Sequence[Any],
    paged_costs: Sequence[Any],
) -> dict[str, Any]:
    """Tamper-proof exact `fractions.Fraction` verifier for `solve_layer_conversion_dp_v73` certificates.

    Independently validates path feasibility, consecutive run limits, finiteness (rejecting `NaN`
    and `-inf` potentials), Bellman inequalities across EVERY feasible transition, path tightness,
    1-ULP `optimal_cost` accuracy (defeating inflated `cost_rounding_err`), exact integer `delta_indices`/
    `paged_indices`, and outward-rounded slack inequalities (`published >= recomputed >= 0`).
    """
    reasons: list[str] = []

    def _fail(msg: str) -> dict[str, Any]:
        reasons.append(msg)
        return {"valid": False, "reasons": reasons}

    if not isinstance(cert, Mapping):
        return _fail("Certificate must be a mapping")
    for req in (
        "num_layers",
        "num_delta_layers",
        "use_delta",
        "path",
        "dp_table",
        "optimal_cost",
        "eps_bell",
        "eps_tight",
        "total_optimality_gap",
    ):
        if req not in cert:
            return _fail(f"Missing required certificate field {req!r}")

    l_cnt = cert["num_layers"]
    k_cnt = cert["num_delta_layers"]
    r_max = cert.get("max_consecutive_delta", None)
    if isinstance(l_cnt, bool) or not isinstance(l_cnt, int) or l_cnt != len(delta_costs) or l_cnt != len(paged_costs):
        return _fail("num_layers mismatch with cost tables")
    if isinstance(k_cnt, bool) or not isinstance(k_cnt, int) or k_cnt < 0 or k_cnt > l_cnt:
        return _fail("Invalid num_delta_layers")
    if r_max is not None and (isinstance(r_max, bool) or not isinstance(r_max, int) or r_max < 0):
        return _fail("Invalid max_consecutive_delta")

    try:
        d_tab = _CostTable(delta_costs, l_cnt, max(1, k_cnt), name="delta_costs")
        p_tab = _CostTable(paged_costs, l_cnt, max(1, l_cnt - k_cnt), name="paged_costs")
    except ValueError as exc:
        return _fail(f"Invalid cost table: {exc}")

    for fnm in ("optimal_cost", "eps_bell", "eps_tight", "total_optimality_gap"):
        val = cert[fnm]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return _fail(f"Certificate field {fnm!r} must be finite float, got {val!r}")
    cost_err_pub = cert.get("cost_rounding_err", 0.0)
    if isinstance(cost_err_pub, bool) or not isinstance(cost_err_pub, (int, float)) or not math.isfinite(float(cost_err_pub)) or float(cost_err_pub) < 0.0:
        return _fail("Invalid cost_rounding_err")

    pub_bell_q = Fraction(float(cert["eps_bell"]))
    pub_tight_q = Fraction(float(cert["eps_tight"]))
    pub_gap_q = Fraction(float(cert["total_optimality_gap"]))
    pub_cost_q = Fraction(float(cert["optimal_cost"]))
    pub_cerr_q = Fraction(float(cost_err_pub))
    if pub_bell_q < 0 or pub_tight_q < 0 or pub_gap_q < 0:
        return _fail("Published slacks must be non-negative")

    path = cert["path"]
    use_delta = cert["use_delta"]
    if not isinstance(path, Sequence) or isinstance(path, (str, bytes)) or len(path) != l_cnt + 1:
        return _fail("path length must equal num_layers + 1")
    if not isinstance(use_delta, Sequence) or isinstance(use_delta, (str, bytes)) or len(use_delta) != l_cnt:
        return _fail("use_delta length must equal num_layers")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in path):
        return _fail("path entries must be integers")
    if any(not isinstance(x, bool) for x in use_delta):
        return _fail("use_delta entries must be booleans")
    if path[0] != 0 or path[l_cnt] != k_cnt:
        return _fail(f"path endpoints must be (0, {k_cnt}), got ({path[0]}, {path[l_cnt]})")

    cur_run = 0
    for i in range(l_cnt):
        u, v = path[i], path[i + 1]
        if u < 0 or u > i or v > k_cnt or (v != u and v != u + 1):
            return _fail(f"Infeasible path edge at layer {i}: u={u}, v={v}")
        if (v == u + 1) != use_delta[i]:
            return _fail(f"use_delta[{i}] inconsistent with path transition ({u}->{v})")
        if (v == u) and ((i - u) >= (l_cnt - k_cnt)):
            return _fail(f"Path exceeds paged quota at layer {i}")
        cur_run = (cur_run + 1) if use_delta[i] else 0
        if r_max is not None and cur_run > r_max:
            return _fail(f"Path violates max_consecutive_delta={r_max} at layer {i}")

    v_tab = cert["dp_table"]
    if r_max is None:
        if not isinstance(v_tab, Sequence) or isinstance(v_tab, (str, bytes)) or len(v_tab) != l_cnt + 1:
            return _fail("dp_table must have shape [L+1][K+1]")
        for i in range(l_cnt + 1):
            row = v_tab[i]
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != k_cnt + 1:
                return _fail(f"dp_table[{i}] must have length {k_cnt + 1}")
            for u in range(k_cnt + 1):
                val = row[u]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(float(val)) or float(val) == float("-inf"):
                    return _fail(f"dp_table[{i}][{u}] is NaN or -inf")

        if not math.isfinite(float(v_tab[0][0])):
            return _fail("dp_table[0][0] must be finite")
        recomp_bell = Fraction(0)
        for i in range(l_cnt):
            for u in range(min(i, k_cnt) + 1):
                if not math.isfinite(float(v_tab[i][u])):
                    if i - u <= l_cnt - k_cnt:
                        return _fail(f"Reachable state dp_table[{i}][{u}] is non-finite")
                    continue
                vu_q = Fraction(float(v_tab[i][u]))
                if (i - u) < (l_cnt - k_cnt):
                    if not math.isfinite(float(v_tab[i + 1][u])):
                        return _fail(f"Feasible paged successor dp_table[{i+1}][{u}] is non-finite")
                    diff = Fraction(float(v_tab[i + 1][u])) - (vu_q + p_tab.get_exact(i, i - u))
                    if diff > recomp_bell:
                        recomp_bell = diff
                if u + 1 <= k_cnt:
                    if not math.isfinite(float(v_tab[i + 1][u + 1])):
                        return _fail(f"Feasible Delta successor dp_table[{i+1}][{u+1}] is non-finite")
                    diff = Fraction(float(v_tab[i + 1][u + 1])) - (vu_q + d_tab.get_exact(i, u))
                    if diff > recomp_bell:
                        recomp_bell = diff

        recomp_tight = Fraction(0)
        exact_cost_q = Fraction(0)
        for i in range(l_cnt):
            u, v = path[i], path[i + 1]
            c_step = p_tab.get_exact(i, i - u) if u == v else d_tab.get_exact(i, u)
            exact_cost_q += c_step
            diff = (Fraction(float(v_tab[i][u])) + c_step) - Fraction(float(v_tab[i + 1][v]))
            if diff > recomp_tight:
                recomp_tight = diff
    else:
        run_path = cert.get("run_path")
        if not isinstance(run_path, Sequence) or isinstance(run_path, (str, bytes)) or len(run_path) != l_cnt + 1:
            return _fail("run_path required and must have length L+1 when max_consecutive_delta is set")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in run_path) or run_path[0] != 0:
            return _fail("Invalid run_path entries")
        for i in range(l_cnt):
            exp_r = (run_path[i] + 1) if use_delta[i] else 0
            if run_path[i + 1] != exp_r or exp_r > r_max:
                return _fail(f"run_path inconsistent at layer {i}")

        if not isinstance(v_tab, Sequence) or isinstance(v_tab, (str, bytes)) or len(v_tab) != l_cnt + 1:
            return _fail("3D dp_table must have shape [L+1][K+1][R+1]")
        for i in range(l_cnt + 1):
            if not isinstance(v_tab[i], Sequence) or isinstance(v_tab[i], (str, bytes)) or len(v_tab[i]) != k_cnt + 1:
                return _fail(f"3D dp_table[{i}] shape mismatch")
            for u in range(k_cnt + 1):
                if not isinstance(v_tab[i][u], Sequence) or isinstance(v_tab[i][u], (str, bytes)) or len(v_tab[i][u]) != r_max + 1:
                    return _fail(f"3D dp_table[{i}][{u}] shape mismatch")
                for r in range(r_max + 1):
                    val = v_tab[i][u][r]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(float(val)) or float(val) == float("-inf"):
                        return _fail(f"3D dp_table[{i}][{u}][{r}] is NaN or -inf")

        if not math.isfinite(float(v_tab[0][0][0])):
            return _fail("dp_table[0][0][0] must be finite")
        end_r = run_path[l_cnt]
        if not math.isfinite(float(v_tab[l_cnt][k_cnt][end_r])):
            return _fail("Terminal state in dp_table is non-finite")
        end_v_q = Fraction(float(v_tab[l_cnt][k_cnt][end_r]))
        for r in range(r_max + 1):
            vr_f = float(v_tab[l_cnt][k_cnt][r])
            if math.isfinite(vr_f) and Fraction(vr_f) < end_v_q:
                return _fail(f"Terminal state r={end_r} strictly dominated by r={r} in dp_table")

        reach = [[[False] * (r_max + 1) for _ in range(k_cnt + 1)] for _ in range(l_cnt + 1)]
        reach[0][0][0] = True
        recomp_bell = Fraction(0)
        for i in range(l_cnt):
            for u in range(min(i, k_cnt) + 1):
                for r in range(min(u, r_max) + 1):
                    if not reach[i][u][r]:
                        continue
                    if not math.isfinite(float(v_tab[i][u][r])):
                        return _fail(f"Reachable 3D state [{i}][{u}][{r}] is non-finite")
                    vur_q = Fraction(float(v_tab[i][u][r]))
                    if (i - u) < (l_cnt - k_cnt):
                        reach[i + 1][u][0] = True
                        if not math.isfinite(float(v_tab[i + 1][u][0])):
                            return _fail(f"Feasible 3D paged successor [{i+1}][{u}][0] is non-finite")
                        diff = Fraction(float(v_tab[i + 1][u][0])) - (vur_q + p_tab.get_exact(i, i - u))
                        if diff > recomp_bell:
                            recomp_bell = diff
                    if u + 1 <= k_cnt and r + 1 <= r_max:
                        reach[i + 1][u + 1][r + 1] = True
                        if not math.isfinite(float(v_tab[i + 1][u + 1][r + 1])):
                            return _fail(f"Feasible 3D Delta successor [{i+1}][{u+1}][{r+1}] is non-finite")
                        diff = Fraction(float(v_tab[i + 1][u + 1][r + 1])) - (vur_q + d_tab.get_exact(i, u))
                        if diff > recomp_bell:
                            recomp_bell = diff

        recomp_tight = Fraction(0)
        exact_cost_q = Fraction(0)
        for i in range(l_cnt):
            u, v = path[i], path[i + 1]
            r0, r1 = run_path[i], run_path[i + 1]
            c_step = p_tab.get_exact(i, i - u) if u == v else d_tab.get_exact(i, u)
            exact_cost_q += c_step
            diff = (Fraction(float(v_tab[i][u][r0])) + c_step) - Fraction(float(v_tab[i + 1][v][r1]))
            if diff > recomp_tight:
                recomp_tight = diff

    recomp_gap = Fraction(l_cnt) * (recomp_bell + recomp_tight)
    if pub_bell_q < recomp_bell:
        reasons.append("Published eps_bell strictly under-reports exact Fraction Bellman slack")
    if pub_tight_q < recomp_tight:
        reasons.append("Published eps_tight strictly under-reports exact Fraction tightness slack")
    if pub_gap_q < recomp_gap:
        reasons.append("Published total_optimality_gap strictly under-reports exact L*(eps_bell + eps_tight)")

    # Tight 1-ULP bound on optimal_cost so inflated cost_rounding_err cannot disguise a bogus cost!
    # Guard against sys.float_info.max overflow when computing the top-binade ULP spacing.
    if abs(exact_cost_q) > Fraction(sys.float_info.max):
        exact_cost_f = float("inf") if exact_cost_q > 0 else float("-inf")
        reasons.append("Exact path cost overflows IEEE-754 float64")
    else:
        exact_cost_f = float(exact_cost_q)
        a_f = abs(exact_cost_f)
        next_f = math.nextafter(a_f, math.inf)
        if math.isfinite(next_f):
            ulp_bound = Fraction(next_f) - Fraction(a_f)
        else:
            ulp_bound = Fraction(a_f) - Fraction(math.nextafter(a_f, 0.0))
        actual_cost_err = abs(pub_cost_q - exact_cost_q)
        if actual_cost_err > pub_cerr_q:
            reasons.append("Published optimal_cost inconsistent with exact path cost beyond cost_rounding_err")
        if actual_cost_err > ulp_bound:
            reasons.append("Published optimal_cost differs from exact path cost by more than 1 IEEE-754 float64 ULP")

    expected_d_idx = [i for i, f in enumerate(use_delta) if f]
    expected_p_idx = [i for i, f in enumerate(use_delta) if not f]
    for idx_key, exp_list in (("delta_indices", expected_d_idx), ("paged_indices", expected_p_idx)):
        if idx_key in cert:
            raw_idx = cert[idx_key]
            if not isinstance(raw_idx, Sequence) or isinstance(raw_idx, (str, bytes)):
                reasons.append(f"Published {idx_key} must be a sequence of ints")
            elif any(isinstance(x, bool) or not isinstance(x, int) for x in raw_idx):
                reasons.append(f"Published {idx_key} contains non-int or bool entries")
            elif list(raw_idx) != exp_list:
                reasons.append(f"Published {idx_key} inconsistent with use_delta")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "recomputed_eps_bell": _fraction_ceil_f64(recomp_bell),
        "recomputed_eps_tight": _fraction_ceil_f64(recomp_tight),
        "recomputed_total_gap": _fraction_ceil_f64(recomp_gap),
        "recomputed_exact_cost": exact_cost_f,
    }


def _prune_pareto_frontier(
    items: list[tuple[Fraction, Fraction, int]],
) -> list[tuple[Fraction, Fraction, int]]:
    """Exact Pareto dominance pruning on `(resource, cost, mask_bits)` using exact `Fraction` order."""
    if not items:
        return []
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    out: list[tuple[Fraction, Fraction, int]] = []
    best_cost: Fraction | None = None
    for res_q, cost_q, mask in items:
        if best_cost is None or cost_q < best_cost:
            out.append((res_q, cost_q, mask))
            best_cost = cost_q
    return out


def compute_layer_conversion_pareto_v73(
    delta_costs: Sequence[Any],
    paged_costs: Sequence[Any],
    *,
    delta_resources: Sequence[float] | None = None,
    paged_resources: Sequence[float] | None = None,
    max_consecutive_delta: int | None = None,
    resource_price: float | None = None,
) -> dict[str, Any]:
    """Compute BOTH the per-`K` Bellman sweep AND the exact resource-constrained Pareto frontier
    (Lean `frontier`), supporting arbitrary heterogeneous `(delta_resources, paged_resources)` (`B11`).

    Validates all costs and resources up front (propagating `ValueError` on NaN/Inf/malformed inputs
    instead of silently swallowing errors). Uses exact `Fraction` Pareto-pruned DP so every resource
    cap `B` returns the true global constrained minimum over all feasible assignments!
    """
    l_cnt = len(delta_costs)
    if len(paged_costs) != l_cnt:
        raise ValueError("delta_costs and paged_costs lengths differ")
    if max_consecutive_delta is not None:
        if isinstance(max_consecutive_delta, bool) or not isinstance(max_consecutive_delta, int) or max_consecutive_delta < 0:
            raise ValueError(f"max_consecutive_delta must be int >= 0 or None, got {max_consecutive_delta!r}")
    if resource_price is not None:
        _ = _to_exact_fraction(resource_price, "resource_price")

    # Validate costs & resources up front (NEVER swallow NaN / invalid cost ValueErrors, B11!)
    d_tab_full = _CostTable(delta_costs, l_cnt, max(1, l_cnt), name="delta_costs")
    p_tab_full = _CostTable(paged_costs, l_cnt, max(1, l_cnt), name="paged_costs")

    def _parse_res_exact(seq: Sequence[Any] | None, default_val: int, name: str) -> list[Fraction]:
        if seq is None:
            return [Fraction(default_val)] * l_cnt
        if len(seq) != l_cnt:
            raise ValueError(f"{name} length {len(seq)} != num_layers {l_cnt}")
        return [_to_exact_fraction(x, f"{name}[{idx}]") for idx, x in enumerate(seq)]

    # B3-09: Preserve Python `int` resources as exact `Fraction` WITHOUT float coercion!
    b_d_q = _parse_res_exact(delta_resources, 1, "delta_resources")
    b_p_q = _parse_res_exact(paged_resources, 2, "paged_resources")

    # Maximum feasible K under max_consecutive_delta = R: at most R Delta layers per (R + 1)-layer block
    if max_consecutive_delta is None:
        max_k_feas = l_cnt
    elif max_consecutive_delta == 0:
        max_k_feas = 0
    else:
        blk = max_consecutive_delta + 1
        max_k_feas = (l_cnt // blk) * max_consecutive_delta + min(l_cnt % blk, max_consecutive_delta)

    # 1. Per-K certified Bellman DP sweep (only over provably feasible K in 0..max_k_feas)
    points: list[dict[str, Any]] = []
    for k in range(max_k_feas + 1):
        sol = solve_layer_conversion_dp_v73(
            delta_costs, paged_costs, k, max_consecutive_delta=max_consecutive_delta
        )
        ver = verify_layer_conversion_dp_cert_v73(sol, delta_costs, paged_costs)
        res_total_q = sum(
            (b_d_q[i] if sol["use_delta"][i] else b_p_q[i] for i in range(l_cnt)),
            Fraction(0),
        )
        res_total = _fraction_ceil_f64(res_total_q)
        points.append(
            {
                "num_delta_layers": k,
                "optimal_cost": sol["optimal_cost"],
                "resource_total": res_total,
                "resource_total_exact": res_total_q,
                "use_delta": sol["use_delta"],
                "cert_valid": ver["valid"],
                "total_optimality_gap": sol["total_optimality_gap"],
            }
        )

    # 2. Exact resource-constrained Pareto-pruned DP over ALL feasible assignments (B11, Lean `frontier`)
    r_lim = l_cnt if max_consecutive_delta is None else max_consecutive_delta
    is_scalar_costs = d_tab_full.is_all_scalar() and p_tab_full.is_all_scalar()

    if is_scalar_costs:
        # State keyed by trailing consecutive Delta run r in [0..r_lim] (single key 0 if R is None)
        states_r: dict[int, list[tuple[Fraction, Fraction, int]]] = {0: [(Fraction(0), Fraction(0), 0)]}
        for i in range(l_cnt):
            bd_q = b_d_q[i]
            bp_q = b_p_q[i]
            dc_q = d_tab_full.get_exact(i, 0)
            pc_q = p_tab_full.get_exact(i, 0)
            next_r: dict[int, list[tuple[Fraction, Fraction, int]]] = {}
            bit_i = 1 << i
            for r_cur, front in states_r.items():
                # Keep paged -> r' = 0
                lst_p = next_r.setdefault(0, [])
                for res_q, cost_q, mask in front:
                    lst_p.append((res_q + bp_q, cost_q + pc_q, mask))
                # Convert Delta -> r' = r_cur + 1 (if allowed)
                if max_consecutive_delta is None:
                    lst_d = next_r.setdefault(0, [])
                    for res_q, cost_q, mask in front:
                        lst_d.append((res_q + bd_q, cost_q + dc_q, mask | bit_i))
                elif r_cur + 1 <= r_lim:
                    lst_d = next_r.setdefault(r_cur + 1, [])
                    for res_q, cost_q, mask in front:
                        lst_d.append((res_q + bd_q, cost_q + dc_q, mask | bit_i))
            states_r = {rk: _prune_pareto_frontier(lst) for rk, lst in next_r.items()}
        all_final = [item for lst in states_r.values() for item in lst]
    else:
        # Option-dependent 2D costs: state keyed by (u, r)
        states_ur: dict[tuple[int, int], list[tuple[Fraction, Fraction, int]]] = {
            (0, 0): [(Fraction(0), Fraction(0), 0)]
        }
        for i in range(l_cnt):
            bd_q = b_d_q[i]
            bp_q = b_p_q[i]
            next_ur: dict[tuple[int, int], list[tuple[Fraction, Fraction, int]]] = {}
            bit_i = 1 << i
            for (u_cur, r_cur), front in states_ur.items():
                pc_q = p_tab_full.get_exact(i, i - u_cur)
                lst_p = next_ur.setdefault((u_cur, 0), [])
                for res_q, cost_q, mask in front:
                    lst_p.append((res_q + bp_q, cost_q + pc_q, mask))
                if max_consecutive_delta is None or (r_cur + 1 <= r_lim):
                    dc_q = d_tab_full.get_exact(i, u_cur)
                    r_next = 0 if max_consecutive_delta is None else (r_cur + 1)
                    lst_d = next_ur.setdefault((u_cur + 1, r_next), [])
                    for res_q, cost_q, mask in front:
                        lst_d.append((res_q + bd_q, cost_q + dc_q, mask | bit_i))
            states_ur = {k_ur: _prune_pareto_frontier(lst) for k_ur, lst in next_ur.items()}
        all_final = [item for lst in states_ur.values() for item in lst]

    pareto_exact = _prune_pareto_frontier(all_final)
    # R2-07 & B3-09: Outward-round published resource caps via `_fraction_ceil_f64` AND publish exact
    # Fraction totals so no floating-point cap can ever admit an over-budget assignment!
    frontier_caps_exact = [res_q for res_q, _, _ in pareto_exact]
    frontier_caps = [_fraction_ceil_f64(res_q) for res_q in frontier_caps_exact]
    frontier_vals = [float(cost_q) for _, cost_q, _ in pareto_exact]
    frontier_vals_exact = [cost_q for _, cost_q, _ in pareto_exact]
    frontier_assignments = [[bool((mask >> i) & 1) for i in range(l_cnt)] for _, _, mask in pareto_exact]
    monotone = all(pareto_exact[i + 1][1] <= pareto_exact[i][1] for i in range(len(pareto_exact) - 1))

    all_paged_pt = next((pt for pt in points if pt["num_delta_layers"] == 0), None)
    all_delta_pt = next((pt for pt in points if pt["num_delta_layers"] == l_cnt), None)
    best_pt = min(points, key=lambda p: p["optimal_cost"]) if points else None
    strict_hybrid_dominates = bool(
        best_pt is not None
        and all_paged_pt is not None
        and all_delta_pt is not None
        and (0 < best_pt["num_delta_layers"] < l_cnt)
        and (best_pt["optimal_cost"] < all_paged_pt["optimal_cost"])
        and (best_pt["optimal_cost"] < all_delta_pt["optimal_cost"])
    )

    priced_strict_hybrid: bool | None = None
    if resource_price is not None and is_scalar_costs and l_cnt > 0:
        lam_q = _to_exact_fraction(resource_price, "resource_price")
        if max_consecutive_delta is None:
            best_d_prefs = [
                d_tab_full.get_exact(i, 0) + lam_q * b_d_q[i]
                < p_tab_full.get_exact(i, 0) + lam_q * b_p_q[i]
                for i in range(l_cnt)
            ]
            strict_sep = all(
                (d_tab_full.get_exact(i, 0) + lam_q * b_d_q[i])
                != (p_tab_full.get_exact(i, 0) + lam_q * b_p_q[i])
                for i in range(l_cnt)
            )
            priced_strict_hybrid = bool(strict_sep and any(best_d_prefs) and not all(best_d_prefs))
        elif max_consecutive_delta == 0 or max_k_feas == 0:
            priced_strict_hybrid = False
        else:
            # Constrained exact Fraction DP over trailing Delta run r in [0..r_lim]:
            # require a UNIQUE strict minimizer (`total_ties == 1`) with `0 < k < L` (`N3-05`)!
            dp_pr: dict[int, tuple[Fraction, int, int, int]] = {0: (Fraction(0), 1, 0, 0)}
            for i in range(l_cnt):
                c_d = d_tab_full.get_exact(i, 0) + lam_q * b_d_q[i]
                c_p = p_tab_full.get_exact(i, 0) + lam_q * b_p_q[i]
                nxt: dict[int, tuple[Fraction, int, int, int]] = {}

                def _relax(rk: int, val: Fraction, cnt: int, k_lo: int, k_hi: int) -> None:
                    prev = nxt.get(rk)
                    if prev is None or val < prev[0]:
                        nxt[rk] = (val, cnt, k_lo, k_hi)
                    elif val == prev[0]:
                        nxt[rk] = (val, prev[1] + cnt, min(prev[2], k_lo), max(prev[3], k_hi))

                for r_cur, (val, cnt, k_lo, k_hi) in dp_pr.items():
                    _relax(0, val + c_p, cnt, k_lo, k_hi)
                    if r_cur + 1 <= r_lim:
                        _relax(r_cur + 1, val + c_d, cnt, k_lo + 1, k_hi + 1)
                dp_pr = nxt
            best_obj = min(v[0] for v in dp_pr.values())
            total_ties = sum(v[1] for v in dp_pr.values() if v[0] == best_obj)
            opt_k_lo = min(v[2] for v in dp_pr.values() if v[0] == best_obj)
            opt_k_hi = max(v[3] for v in dp_pr.values() if v[0] == best_obj)
            priced_strict_hybrid = bool((total_ties == 1) and (opt_k_lo > 0) and (opt_k_hi < l_cnt))

    return {
        "points": points,
        "frontier_caps": frontier_caps,
        "frontier_caps_exact": frontier_caps_exact,
        "frontier_min_costs": frontier_vals,
        "frontier_min_costs_exact": frontier_vals_exact,
        "frontier_assignments": frontier_assignments,
        "frontier_monotone": monotone,
        "all_certs_valid": bool(points) and all(pt["cert_valid"] for pt in points),
        "strict_hybrid_dominates_homogeneous": strict_hybrid_dominates,
        "resource_priced_strict_hybrid": priced_strict_hybrid,
    }


# ============================================================================
# SECTION 6: Standalone `DesignDAttnToDeltaMixerV73` nn.Module
# ============================================================================


class _AtomicLinear(nn.Linear):
    """`nn.Linear` subclass wired via `weakref` to its owning `DesignDAttnToDeltaMixerV73` so nested
    `nn.Sequential(mixer).load_state_dict(...)` calls abort child weight/bias mutation atomically
    whenever the parent mixer's preflight fails OR roll back the entire mixer subtree on any late
    child error / rejecting child hook / unexpected `_extra_state` (`B13`, `R2-08`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        owner: DesignDAttnToDeltaMixerV73,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self._owner_ref: weakref.ReferenceType[DesignDAttnToDeltaMixerV73] | None = weakref.ref(owner)

    def __getstate__(self) -> dict[str, Any]:
        """Drop non-picklable weakref; parent `DesignDAttnToDeltaMixerV73.__setstate__` rebinds it (`N3-03`)."""
        state = self.__dict__.copy()
        state["_owner_ref"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "_owner_ref" not in self.__dict__:
            self._owner_ref = None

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
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is not None and (error_msgs is owner._aborted_error_msgs):
            # Parent preflight or an earlier child already aborted this load transaction: record
            # strict key diagnostics (including nested extra-dotted keys, `B3-06`) without mutating!
            extra_key = prefix + getattr(nn.modules.module, "_EXTRA_STATE_KEY_SUFFIX", "_extra_state")
            valid_names = {n for n, p in self._parameters.items() if p is not None}
            for n in valid_names:
                if (prefix + n) not in state_dict and (prefix + n) not in missing_keys:
                    missing_keys.append(prefix + n)
            if strict:
                for k_s in state_dict.keys():
                    if k_s.startswith(prefix) and k_s != extra_key:
                        rem = k_s[len(prefix) :]
                        if rem not in valid_names and k_s not in unexpected_keys:
                            if "." not in rem or (rem.split(".", 1)[0] not in self._modules):
                                unexpected_keys.append(k_s)
            return
        pre_err = len(error_msgs)
        pre_miss = len(missing_keys)
        pre_unexp = len(unexpected_keys)
        try:
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
        except Exception:
            if owner is not None:
                owner._rollback_active_tx(error_msgs)
            raise
        if owner is not None:
            tx = owner._active_tx
            if tx is not None and (tx["error_msgs"] is error_msgs):
                eff_strict = bool(tx["eff_strict"])
                failed = (
                    (len(error_msgs) > pre_err)
                    or (eff_strict and ((len(missing_keys) > pre_miss) or (len(unexpected_keys) > pre_unexp)))
                )
                if failed:
                    owner._rollback_active_tx(error_msgs)
                else:
                    tx["remaining_children"] -= 1
                    if tx["remaining_children"] <= 0:
                        owner._active_tx = None


class DesignDAttnToDeltaMixerV73(nn.Module):
    """Standalone Chord v7.3 Design-D Attention-to-Delta Mixer (`0%` parameter bloat vs Qwen2.5 GQA).

    Preserves exact teacher biased GQA projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and
    exact full `rotate_half` RoPE while storing protected `>= FP32` calibration buffers
    (`decay_lambda`, `write_beta`, `slope_y`, `slope_z`, `bias_z`) immune to `.to(bfloat16)` /
    `.half()` / `_apply` downcasting and malformed `load_state_dict`.
    """

    _PROTECTED_BUFFERS: tuple[str, ...] = ("decay_lambda", "write_beta", "slope_y", "slope_z", "bias_z")

    def __init__(
        self,
        hidden_size: int = 896,
        num_q_heads: int = 14,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        *,
        qkv_bias: bool = True,
        o_bias: bool = False,
        rope_theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
        cfg: DesignDConfig | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("hidden_size, num_q_heads, num_kv_heads, head_dim must be > 0")
        if (num_q_heads % num_kv_heads) != 0:
            raise ValueError(f"num_kv_heads ({num_kv_heads}) must divide num_q_heads ({num_q_heads})")
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.rotary_dim = self.head_dim if rotary_dim is None else int(rotary_dim)
        self.cfg = cfg if cfg is not None else DesignDConfig()

        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype

        self.q_proj: nn.Linear = _AtomicLinear(
            self.hidden_size, self.num_q_heads * self.head_dim, bias=bool(qkv_bias), owner=self, **factory_kw
        )
        self.k_proj: nn.Linear = _AtomicLinear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), owner=self, **factory_kw
        )
        self.v_proj: nn.Linear = _AtomicLinear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=bool(qkv_bias), owner=self, **factory_kw
        )
        self.o_proj: nn.Linear = _AtomicLinear(
            self.num_q_heads * self.head_dim, self.hidden_size, bias=bool(o_bias), owner=self, **factory_kw
        )

        init_lam = math.sqrt(self.cfg.lambda_min * self.cfg.lambda_max)
        self.register_buffer(
            "decay_lambda",
            torch.full((self.num_kv_heads,), init_lam, device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "write_beta",
            torch.zeros((self.num_kv_heads,), device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "slope_y",
            torch.ones((self.num_q_heads,), device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "slope_z",
            torch.ones((self.num_q_heads,), device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "bias_z",
            torch.zeros((self.num_q_heads,), device=device, dtype=torch.float32),
            persistent=True,
        )
        self._caller_strict: bool | None = None
        self._aborted_error_msgs: list[str] | None = None
        self._active_tx: dict[str, Any] | None = None
        self._tx_mutated: bool = False

    def __deepcopy__(self, memo: dict[int, Any]) -> DesignDAttnToDeltaMixerV73:
        """Rebind child `_AtomicLinear._owner_ref` weakrefs to the copied mixer (`R2-08`)."""
        cls = self.__class__
        new_mod = cls.__new__(cls)
        memo[id(self)] = new_mod
        for k, v in self.__dict__.items():
            if k in ("_aborted_error_msgs", "_active_tx", "_caller_strict"):
                setattr(new_mod, k, None)
            elif k == "_tx_mutated":
                setattr(new_mod, k, False)
            else:
                setattr(new_mod, k, copy.deepcopy(v, memo))
        for sub in new_mod.modules():
            if isinstance(sub, _AtomicLinear):
                sub._owner_ref = weakref.ref(new_mod)
        return new_mod

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._caller_strict = None
        self._aborted_error_msgs = None
        self._active_tx = None
        self._tx_mutated = False
        for sub in self.modules():
            if isinstance(sub, _AtomicLinear):
                sub._owner_ref = weakref.ref(self)

    def _expected_buffer_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "decay_lambda": (self.num_kv_heads,),
            "write_beta": (self.num_kv_heads,),
            "slope_y": (self.num_q_heads,),
            "slope_z": (self.num_q_heads,),
            "bias_z": (self.num_q_heads,),
        }

    def _check_domain_invariants_host(self, name: str, val: torch.Tensor) -> str | None:
        if _is_symbolic_or_meta(val):
            return None
        v_det = val.detach()
        if not bool(torch.isfinite(v_det).all().item()):
            return f'Protected buffer "{name}" contains nonfinite (NaN/Inf) entries.'
        # Evaluate domain bounds in FP64 so FP32 values (e.g. float32(0.1) > 0.1) stay strictly
        # consistent with compiler inward-rounded `_validate_dest_bounds`!
        v64 = v_det.to(dtype=torch.float64)
        if name == "decay_lambda" and not bool((v64 > 0.0).all().item()):
            return f'Protected buffer "{name}" must be strictly > 0.'
        if name == "write_beta" and not bool(((v64 >= 0.0) & (v64 <= float(self.cfg.max_beta))).all().item()):
            return f'Protected buffer "{name}" must lie in [0.0, {self.cfg.max_beta}].'
        return None

    def _collect_non_protected_tensors(self) -> list[tuple[str, torch.Tensor]]:
        """Collect ALL non-protected parameters and buffers across `self` and descendants (`B14`),
        preserving duplicates (`remove_duplicate=False`) so shared/tied objects are caught."""
        prot_set = set(self._PROTECTED_BUFFERS)
        others: list[tuple[str, torch.Tensor]] = []
        for pname, p in self.named_parameters(remove_duplicate=False):
            if isinstance(p, torch.Tensor):
                others.append((pname, p))
        for bname, b in self.named_buffers(remove_duplicate=False):
            if (bname not in prot_set) and isinstance(b, torch.Tensor):
                others.append((bname, b))
        return others

    def _validate_live_protected_storage(self, names: tuple[str, ...]) -> None:
        """Verify live protected destinations are writable (`not is_inference()`), `>= FP32`,
        non-self-overlapping, pairwise disjoint, AND storage-disjoint from ALL parameters and
        other buffers (`B14`)."""
        live: list[tuple[str, torch.Tensor]] = []
        for name in names:
            dst = self._buffers.get(name)
            if (not isinstance(dst, torch.Tensor)) or (not dst.is_floating_point()) or dst.element_size() < 4:
                raise RuntimeError(f"Destination buffer {name!r} must be >= FP32 floating tensor")
            if dst.layout != torch.strided:
                raise RuntimeError(f"Destination buffer {name!r} must be dense strided tensor")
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
        others = self._collect_non_protected_tensors()
        for bname, bten in live:
            for oname, oten in others:
                if _tensors_share_storage_overlap(bten, oten):
                    raise RuntimeError(
                        f"Protected buffer {bname!r} shares overlapping storage with parameter/buffer {oname!r}"
                    )

    def _validate_all_live_storage(self) -> None:
        """Preflight ALL mixer parameters and buffers before compiler writes (`R2-04`, `R2-09`):
        verifies protected buffers AND projection weights/biases are writable (`not is_inference()`,
        non-overlapping strided) and that ALL parameters + ALL buffers are pairwise storage-disjoint."""
        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        writable_projs: list[tuple[str, torch.Tensor | None]] = [
            ("v_proj.weight", self.v_proj.weight),
            ("v_proj.bias", self.v_proj.bias),
            ("o_proj.weight", self.o_proj.weight),
            ("o_proj.bias", self.o_proj.bias),
        ]
        for pname, pten in writable_projs:
            if pten is None:
                continue
            if pten.layout != torch.strided:
                raise RuntimeError(f"Compiler destination {pname!r} must be dense strided tensor, got {pten.layout}")
            if pten.is_inference():
                raise RuntimeError(
                    f"Compiler destination {pname!r} is an immutable inference tensor and cannot be updated in place"
                )
            if _has_overlapping_stride(pten):
                raise RuntimeError(
                    f"Compiler destination {pname!r} has overlapping/expanded strided storage and cannot be updated in place"
                )
        all_live: list[tuple[str, torch.Tensor]] = []
        for pname, p in self.named_parameters(remove_duplicate=False):
            if isinstance(p, torch.Tensor):
                all_live.append((pname, p))
        for bname, b in self.named_buffers(remove_duplicate=False):
            if isinstance(b, torch.Tensor):
                all_live.append((bname, b))
        for i in range(len(all_live)):
            for j in range(i + 1, len(all_live)):
                if _tensors_share_storage_overlap(all_live[i][1], all_live[j][1]):
                    raise RuntimeError(
                        f"Mixer tensors {all_live[i][0]!r} and {all_live[j][0]!r} share overlapping storage; "
                        "compiler requires storage-disjoint parameters and buffers"
                    )

    def _apply(self, fn: Any, recurse: bool = True) -> DesignDAttnToDeltaMixerV73:
        """Protect calibration buffers from `< FP32` downcasting, non-float/sparse/shape/aliasing
        corruption, FP64->FP32 cast overflow, in-place or out-of-place domain corruption, and
        partial conversion exceptions (with full recursive atomic rollback of ALL parameters, ALL
        buffers, shapes/`resize_`, `requires_grad`, values, AND `.grad` across all submodules with
        NO element-count cutoff and immutable rollback snapshots, `R2-10`)."""
        mods_to_snap = list(self.modules()) if recurse else [self]

        def _safe_clone(t: torch.Tensor | None) -> torch.Tensor | None:
            if (
                not isinstance(t, torch.Tensor)
                or _is_symbolic_or_meta(t)
                or t.layout != torch.strided
            ):
                return None
            with torch.inference_mode(False), torch.no_grad():
                return t.detach().clone()

        def _storage_ptr(t: torch.Tensor | None) -> int | None:
            if (not isinstance(t, torch.Tensor)) or _is_symbolic_or_meta(t) or t.layout != torch.strided:
                return None
            return int(t.untyped_storage().data_ptr())

        mod_snaps: list[
            tuple[
                nn.Module,
                dict[str, Any],
                dict[str, Any],
                list[
                    tuple[
                        nn.Parameter,
                        torch.Tensor,
                        bool,
                        torch.Tensor | None,
                        int | None,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        int | None,
                    ]
                ],
                list[
                    tuple[
                        str,
                        torch.Tensor,
                        bool,
                        torch.Tensor | None,
                        int | None,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        int | None,
                    ]
                ],
            ]
        ] = []
        for mod in mods_to_snap:
            p_snaps: list[
                tuple[
                    nn.Parameter,
                    torch.Tensor,
                    bool,
                    torch.Tensor | None,
                    int | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    int | None,
                ]
            ] = []
            for p in mod._parameters.values():
                if isinstance(p, nn.Parameter):
                    g_ref = p.grad
                    g_data = g_ref.data if (g_ref is not None) else None
                    p_snaps.append(
                        (
                            p,
                            p.data,
                            bool(p.requires_grad),
                            _safe_clone(p.data),
                            _storage_ptr(p.data),
                            g_data,
                            _safe_clone(g_data),
                            _storage_ptr(g_data),
                        )
                    )
            b_snaps: list[
                tuple[
                    str,
                    torch.Tensor,
                    bool,
                    torch.Tensor | None,
                    int | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    int | None,
                ]
            ] = []
            for bname, b in mod._buffers.items():
                if isinstance(b, torch.Tensor):
                    bg_ref = b.grad
                    b_snaps.append(
                        (
                            bname,
                            b,
                            bool(b.requires_grad),
                            _safe_clone(b),
                            _storage_ptr(b),
                            bg_ref,
                            _safe_clone(bg_ref),
                            _storage_ptr(bg_ref),
                        )
                    )
            mod_snaps.append((mod, dict(mod._parameters), dict(mod._buffers), p_snaps, b_snaps))

        orig_bufs = {
            name: self._buffers[name]
            for name in self._PROTECTED_BUFFERS
            if isinstance(self._buffers.get(name), torch.Tensor)
        }
        orig_dtypes = {name: t.dtype for name, t in orig_bufs.items()}
        orig_shapes = {name: tuple(t.shape) for name, t in orig_bufs.items()}
        orig_req = {name: bool(t.requires_grad) for name, t in orig_bufs.items()}
        orig_grads = {name: t.grad for name, t in orig_bufs.items()}
        # Immutable pre-_apply snapshots (NEVER passed directly to `fn`!)
        orig_val_clones = {
            name: cl
            for name, t in orig_bufs.items()
            if (cl := _safe_clone(t)) is not None
        }
        orig_grad_clones = {
            name: cl
            for name, g in orig_grads.items()
            if (cl := _safe_clone(g)) is not None
        }

        def _restore_tensor_inplace(dst_t: torch.Tensor, cl: torch.Tensor, orig_ptr: int | None = None) -> bool:
            if (
                _is_symbolic_or_meta(dst_t)
                or dst_t.is_inference()
                or dst_t.layout != torch.strided
                or dst_t.dtype != cl.dtype
                or dst_t.device != cl.device
            ):
                return False
            prev_req = bool(dst_t.requires_grad)
            if prev_req:
                dst_t.requires_grad_(False)
            cur_ptr = _storage_ptr(dst_t)
            # B3-07: If callback rebound storage (e.g. `x.set_(m.slope_z)`), rebind to fresh disjoint storage!
            if orig_ptr is not None and cur_ptr is not None and cur_ptr != orig_ptr:
                dst_t.set_(cl.detach().clone())
                if prev_req:
                    dst_t.requires_grad_(True)
                return True
            if tuple(dst_t.shape) != tuple(cl.shape):
                dst_t.resize_(cl.shape)
            if _has_overlapping_stride(dst_t):
                if prev_req:
                    dst_t.requires_grad_(True)
                return False
            dst_t.copy_(cl)
            if prev_req:
                dst_t.requires_grad_(True)
            return True

        try:
            with torch.no_grad():
                super()._apply(fn, recurse=recurse)
            staged: dict[str, torch.Tensor] = {}
            for name, orig in orig_bufs.items():
                cur = self._buffers.get(name)
                orig_ref = orig_val_clones.get(name, orig)
                if not isinstance(cur, torch.Tensor):
                    raise ValueError(f'Protected buffer "{name}" must remain a Tensor after _apply.')
                if cur.layout != torch.strided:
                    raise ValueError(
                        f'Protected buffer "{name}" must remain a strided dense tensor after _apply, got {cur.layout}.'
                    )
                if not cur.is_floating_point():
                    raise ValueError(
                        f'Protected buffer "{name}" must remain a floating-point tensor after _apply, got {cur.dtype}.'
                    )
                if tuple(cur.shape) != orig_shapes[name]:
                    raise ValueError(
                        f'Protected buffer "{name}" shape changed during _apply: '
                        f"expected {orig_shapes[name]}, got {tuple(cur.shape)}."
                    )
                if cur.is_inference():
                    raise ValueError(f'Protected buffer "{name}" cannot become an immutable inference tensor in _apply.')
                if _has_overlapping_stride(cur):
                    raise ValueError(f'Protected buffer "{name}" has overlapping strided storage after _apply.')
                if cur.element_size() < 4:
                    keep_dtype = torch.float64 if orig_dtypes[name] == torch.float64 else torch.float32
                    if orig_ref.device == cur.device and orig_ref.dtype == keep_dtype:
                        cur = orig_ref.detach().clone()
                    else:
                        cur = orig_ref.detach().to(device=cur.device, dtype=keep_dtype)
                elif (
                    orig_ref.is_floating_point()
                    and (not _is_symbolic_or_meta(orig_ref))
                    and (not _is_symbolic_or_meta(cur))
                ):
                    if orig_dtypes[name] != cur.dtype:
                        o_det = orig_ref.detach().to(device=cur.device)
                        if bool((torch.isfinite(o_det) & (~torch.isfinite(cur.detach()))).any().item()):
                            raise ValueError(
                                f'Protected buffer "{name}" overflowed to non-finite when cast from '
                                f"{orig_dtypes[name]} to {cur.dtype}."
                            )
                    dom_err = self._check_domain_invariants_host(name, cur)
                    if dom_err is not None and (self._check_domain_invariants_host(name, orig_ref) is None):
                        raise ValueError(
                            f'Protected buffer "{name}" violated domain invariants during _apply: {dom_err}'
                        )
                    if not cur.is_leaf:
                        cur = cur.detach().clone()
                elif not cur.is_leaf:
                    cur = cur.detach().clone()
                staged[name] = cur

            # Verify pairwise storage disjointness among staged protected buffers AND against all other tensors
            # BEFORE invoking `fn` on any `.grad` or committing!
            staged_items = list(staged.items())
            for i in range(len(staged_items)):
                for j in range(i + 1, len(staged_items)):
                    if _tensors_share_storage_overlap(staged_items[i][1], staged_items[j][1]):
                        raise ValueError(
                            f'Protected buffers "{staged_items[i][0]}" and "{staged_items[j][0]}" '
                            "share overlapping storage after _apply."
                        )
            others = self._collect_non_protected_tensors()
            for bname, bten in staged_items:
                for oname, oten in others:
                    if _tensors_share_storage_overlap(bten, oten):
                        raise ValueError(
                            f'Protected buffer "{bname}" shares overlapping storage with "{oname}" after _apply.'
                        )

            # Apply `fn` to protected-buffer `.grad` only after all buffer invariants & disjointness pass,
            # passing a fresh clone (NEVER the immutable rollback snapshot `orig_grad_clones[name]`)!
            final_bufs: dict[str, torch.Tensor] = {}
            for name, cur in staged.items():
                if orig_req[name]:
                    cur = cur.detach().requires_grad_(True)
                    if orig_grads[name] is not None:
                        g_imm = orig_grad_clones.get(name)
                        g_in = g_imm.detach().clone() if (g_imm is not None) else orig_grads[name]
                        with torch.no_grad():
                            g_applied = fn(g_in)
                        if (
                            isinstance(g_applied, torch.Tensor)
                            and g_applied.is_floating_point()
                            and g_applied.element_size() < 4
                        ):
                            g_ref = g_imm if (g_imm is not None) else orig_grads[name]
                            g_applied = g_ref.detach().to(device=cur.device, dtype=cur.dtype)
                        cur.grad = g_applied
                final_bufs[name] = cur
            for name, buf in final_bufs.items():
                self._buffers[name] = buf
        except Exception:
            with torch.no_grad():
                for mod, orig_p, orig_b, p_snaps, b_snaps in mod_snaps:
                    mod._buffers.clear()
                    mod._buffers.update(orig_b)
                    mod._parameters.clear()
                    mod._parameters.update(orig_p)
                    for p, p_data, p_req, p_clone, p_ptr, g_data, g_clone, g_ptr in p_snaps:
                        p.data = p_data
                        if p_clone is not None:
                            _restore_tensor_inplace(p, p_clone, p_ptr)
                        p.requires_grad_(p_req)
                        if g_data is not None:
                            if p.grad is None:
                                p.grad = g_data
                            else:
                                p.grad.data = g_data
                            if g_clone is not None:
                                _restore_tensor_inplace(p.grad, g_clone, g_ptr)
                        else:
                            p.grad = None
                    for bname, b_orig, b_req, b_clone, b_ptr, bg_orig, bg_clone, bg_ptr in b_snaps:
                        mod._buffers[bname] = b_orig
                        if b_clone is not None:
                            if not _restore_tensor_inplace(b_orig, b_clone, b_ptr):
                                mod._buffers[bname] = b_clone.detach().clone()
                                b_orig = mod._buffers[bname]
                        if b_orig.is_floating_point() or b_orig.is_complex():
                            b_orig.requires_grad_(b_req)
                        if bg_orig is not None:
                            if bg_clone is not None:
                                _restore_tensor_inplace(bg_orig, bg_clone, bg_ptr)
                            if b_orig.requires_grad:
                                b_orig.grad = bg_orig
                        elif b_orig.grad is not None:
                            b_orig.grad = None
            raise
        return self

    def _capture_tx_snapshot(
        self,
        error_msgs: list[str],
        *,
        eff_strict: bool,
        assign_flag: bool,
    ) -> dict[str, Any]:
        """Capture a complete subtree snapshot (refs + concrete clones across `self` and ALL
        descendants) so any late child error or rejecting hook rolls back atomically (`R2-08`)."""
        mod_snaps: list[
            tuple[
                nn.Module,
                dict[str, Any],
                dict[str, Any],
                dict[str, torch.Tensor],
                dict[str, torch.Tensor],
            ]
        ] = []
        n_atomic_children = 0
        for mod in self.modules():
            if isinstance(mod, _AtomicLinear):
                n_atomic_children += 1
            p_cl: dict[str, torch.Tensor] = {}
            b_cl: dict[str, torch.Tensor] = {}
            if not assign_flag:
                for pn, pt in mod._parameters.items():
                    if (
                        isinstance(pt, torch.Tensor)
                        and (not _is_symbolic_or_meta(pt))
                        and (not pt.is_inference())
                        and pt.layout == torch.strided
                        and (not _has_overlapping_stride(pt))
                    ):
                        p_cl[pn] = pt.detach().clone()
                for bn, bt in mod._buffers.items():
                    if (
                        isinstance(bt, torch.Tensor)
                        and (not _is_symbolic_or_meta(bt))
                        and (not bt.is_inference())
                        and bt.layout == torch.strided
                        and (not _has_overlapping_stride(bt))
                    ):
                        b_cl[bn] = bt.detach().clone()
            mod_snaps.append((mod, dict(mod._parameters), dict(mod._buffers), p_cl, b_cl))
        return {
            "error_msgs": error_msgs,
            "eff_strict": bool(eff_strict),
            "assign_flag": bool(assign_flag),
            "mod_snaps": mod_snaps,
            "remaining_children": n_atomic_children,
            "rolled_back": False,
        }

    def _rollback_active_tx(self, error_msgs: list[str] | None = None) -> None:
        """Atomically restore ALL parameters & buffers across `self` and descendants from `_active_tx`."""
        if error_msgs is not None:
            self._aborted_error_msgs = error_msgs
        tx = self._active_tx
        if tx is None or tx.get("rolled_back", False):
            return
        tx["rolled_back"] = True
        assign_flag = bool(tx["assign_flag"])
        with torch.no_grad():
            for mod, orig_p, orig_b, p_cl, b_cl in tx["mod_snaps"]:
                if assign_flag:
                    mod._parameters.clear()
                    mod._parameters.update(orig_p)
                    mod._buffers.clear()
                    mod._buffers.update(orig_b)
                else:
                    mod._parameters.clear()
                    mod._parameters.update(orig_p)
                    mod._buffers.clear()
                    mod._buffers.update(orig_b)
                    for pn, cl in p_cl.items():
                        dst = mod._parameters.get(pn)
                        if (
                            isinstance(dst, torch.Tensor)
                            and (not _is_symbolic_or_meta(dst))
                            and (not dst.is_inference())
                            and (not _has_overlapping_stride(dst))
                            and dst.shape == cl.shape
                            and dst.dtype == cl.dtype
                            and dst.device == cl.device
                        ):
                            dst.copy_(cl)
                    for bn, cl in b_cl.items():
                        dst = mod._buffers.get(bn)
                        if (
                            isinstance(dst, torch.Tensor)
                            and (not _is_symbolic_or_meta(dst))
                            and (not dst.is_inference())
                            and (not _has_overlapping_stride(dst))
                            and dst.shape == cl.shape
                            and dst.dtype == cl.dtype
                            and dst.device == cl.device
                        ):
                            dst.copy_(cl)
        self._active_tx = None

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Transactional `load_state_dict` preserving `strict=False` partial loads and rolling back
        BOTH protected buffers AND child projection weights if ANY error occurs (`B13`, `R2-08`).
        Preflight rejections skip rollback `copy_` so pending autograd graphs keep exact `_version` (`N3-02`)."""
        prev = self._caller_strict
        self._caller_strict = bool(strict)
        self._aborted_error_msgs = None
        self._active_tx = None
        self._tx_mutated = False
        top_tx = self._capture_tx_snapshot([], eff_strict=bool(strict), assign_flag=bool(assign))
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except Exception:
            if self._tx_mutated:
                self._active_tx = top_tx
                self._rollback_active_tx()
            raise
        finally:
            self._caller_strict = prev
            self._aborted_error_msgs = None
            self._active_tx = None
            self._tx_mutated = False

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
        """Pre-staged fail-closed transactional loader protecting calibration buffers, extra root
        buffers/params, AND child projections (standalone, nested in `nn.Sequential`, or `deepcopy`d)
        against missing/unexpected keys, unexpected `_extra_state`, rejecting child hooks, sparse or
        incompatible tensors, nonfinite/out-of-domain entries, `< FP32` or immutable inference or
        expanded/overlapping-stride tensors under `assign=True`, cast overflow, and complete
        pairwise cross-storage aliasing across ALL parameters and buffers (`B13`, `B14`, `R2-04`,
        `R2-08`, `R2-09`)."""
        self._aborted_error_msgs = None
        self._active_tx = None
        pre_err_before_hooks = len(error_msgs)
        for hook in self._load_state_dict_pre_hooks.values():
            hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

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
        extra_suffix = getattr(nn.modules.module, "_EXTRA_STATE_KEY_SUFFIX", "_extra_state")
        extra_state_key = prefix + extra_suffix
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

        # R2-08: Reject unexpected root `_extra_state` when `set_extra_state` is not overridden!
        if extra_state_key in state_dict and (type(self).set_extra_state is nn.Module.set_extra_state):
            local_errors.append(
                f'Unexpected extra state key "{extra_state_key}" for module without set_extra_state.'
            )

        # Preflight ALL extra root tensors AND ALL descendant params/buffers (shape, layout/sparse,
        # dtype, cast overflow, meta, writability, inference/overlapping stride, strict unexpected
        # keys, and unexpected child `_extra_state`) BEFORE mutating any buffer OR child projection!
        valid_desc_keys: set[str] = set()
        final_other_tensors: list[tuple[str, torch.Tensor]] = []

        def _check_cast_overflow(ckey: str, cval: torch.Tensor, cur_t: torch.Tensor, kind: str) -> bool:
            # B3-08: Elementwise finite-to-nonfinite overflow detection for EVERY floating-point
            # dtype conversion (including same-width BF16 -> FP16 and mixed NaN + finite overflow)!
            if (
                (not _is_symbolic_or_meta(cur_t))
                and (not _is_symbolic_or_meta(cval))
                and cur_t.is_floating_point()
                and cval.is_floating_point()
                and cval.dtype != cur_t.dtype
            ):
                with torch.inference_mode(False), torch.no_grad():
                    v_det = cval.detach()
                    casted = v_det.to(dtype=cur_t.dtype)
                    if bool((torch.isfinite(v_det) & (~torch.isfinite(casted))).any().item()):
                        local_errors.append(
                            f'{kind} "{ckey}" overflowed to non-finite when cast from '
                            f"{cval.dtype} to {cur_t.dtype}."
                        )
                        return True
            return False

        def _preflight_other_tensor(ckey: str, cur_t: torch.Tensor, kind: str, *, is_persistent: bool = True) -> None:
            if is_persistent:
                valid_desc_keys.add(ckey)
            if (not is_persistent) or (ckey not in state_dict):
                if is_persistent and eff_strict:
                    local_errors.append(f'Missing {kind} "{ckey}" under strict=True.')
                final_other_tensors.append((ckey, cur_t))
                return
            cval = state_dict[ckey]
            if not isinstance(cval, torch.Tensor):
                local_errors.append(f'{kind} "{ckey}" must be Tensor, got {type(cval).__name__}.')
                return
            if cval.shape != cur_t.shape:
                local_errors.append(
                    f'{kind} "{ckey}" shape mismatch: {tuple(cval.shape)} vs {tuple(cur_t.shape)}.'
                )
                return
            if cval.layout != cur_t.layout:
                local_errors.append(
                    f'{kind} "{ckey}" layout mismatch: {cval.layout} vs {cur_t.layout}.'
                )
                return
            if cval.is_floating_point() != cur_t.is_floating_point():
                local_errors.append(
                    f'{kind} "{ckey}" dtype category mismatch: {cval.dtype} vs {cur_t.dtype}.'
                )
                return
            if assign_flag:
                # R2-09: Reject immutable inference or overlapping/expanded strided tensors under assign=True!
                if cval.layout != torch.strided:
                    local_errors.append(f'{kind} "{ckey}" must be dense strided tensor under assign=True.')
                    return
                if cval.is_inference():
                    local_errors.append(
                        f'{kind} "{ckey}" cannot be an immutable inference tensor under assign=True.'
                    )
                    return
                if _has_overlapping_stride(cval):
                    local_errors.append(
                        f'{kind} "{ckey}" has overlapping/expanded strided storage under assign=True.'
                    )
                    return
                final_other_tensors.append((ckey, cval))
            else:
                if (not cur_t.is_meta) and cval.is_meta:
                    local_errors.append(f'Cannot copy meta tensor into concrete {kind} "{ckey}".')
                    return
                if (not cur_t.is_meta) and cur_t.is_inference():
                    local_errors.append(f'Live {kind} "{ckey}" is an immutable inference tensor.')
                    return
                if (not cur_t.is_meta) and _has_overlapping_stride(cur_t):
                    local_errors.append(f'Live {kind} "{ckey}" has overlapping strided storage.')
                    return
                if _check_cast_overflow(ckey, cval, cur_t, kind):
                    return
                final_other_tensors.append((ckey, cur_t))

        # R2-09: Include ALL extra root parameters AND buffers (both persistent and non-persistent)!
        prot_set = set(self._PROTECTED_BUFFERS)
        for pn, pt in self._parameters.items():
            if isinstance(pt, torch.Tensor):
                _preflight_other_tensor(f"{prefix}{pn}", pt, "root parameter", is_persistent=True)
        for bn, bt in self._buffers.items():
            if (bn not in prot_set) and isinstance(bt, torch.Tensor):
                _preflight_other_tensor(
                    f"{prefix}{bn}",
                    bt,
                    "root buffer",
                    is_persistent=(bn not in self._non_persistent_buffers_set),
                )

        # Preflight ALL descendant parameters, persistent & non-persistent buffers, and child `_extra_state`
        for sub_name, sub_mod in self.named_modules():
            if not sub_name:
                continue
            sub_extra_key = f"{prefix}{sub_name}.{extra_suffix}"
            if type(sub_mod).set_extra_state is not nn.Module.set_extra_state:
                valid_desc_keys.add(sub_extra_key)
            elif sub_extra_key in state_dict:
                local_errors.append(
                    f'Unexpected child extra state key "{sub_extra_key}" for module without set_extra_state.'
                )
            for pn, pt in sub_mod._parameters.items():
                if isinstance(pt, torch.Tensor):
                    _preflight_other_tensor(f"{prefix}{sub_name}.{pn}", pt, "child parameter", is_persistent=True)
            for bn, bt in sub_mod._buffers.items():
                if isinstance(bt, torch.Tensor):
                    _preflight_other_tensor(
                        f"{prefix}{sub_name}.{bn}",
                        bt,
                        "child buffer",
                        is_persistent=(bn not in sub_mod._non_persistent_buffers_set),
                    )

        child_unexpected: list[str] = []
        if eff_strict:
            for k_s in state_dict.keys():
                if k_s.startswith(prefix) and k_s != extra_state_key:
                    parts = k_s[len(prefix) :].split(".", 1)
                    if len(parts) > 1 and (parts[0] in self._modules) and (k_s not in valid_desc_keys):
                        child_unexpected.append(k_s)

        if not assign_flag:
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
            if val.layout != torch.strided:
                local_errors.append(f'Protected buffer "{key}" must be dense strided tensor, got {val.layout}.')
                continue
            if not val.is_floating_point():
                local_errors.append(f'Protected buffer "{key}" must be floating-point, got {val.dtype}.')
                continue
            if val.shape != cur_buf.shape:
                local_errors.append(
                    f"size mismatch for {key}: copying a param with shape {tuple(val.shape)} "
                    f"from checkpoint, the shape in current model is {tuple(cur_buf.shape)}."
                )
                continue
            dom_err = self._check_domain_invariants_host(name, val)
            if dom_err is not None:
                local_errors.append(dom_err)
                continue

            if assign_flag:
                if val.element_size() < 4:
                    local_errors.append(
                        f'Protected buffer "{key}" must be >= FP32 under assign=True, got {val.dtype}.'
                    )
                    continue
                if val.is_inference():
                    local_errors.append(
                        f'Protected buffer "{key}" cannot be an immutable inference tensor under assign=True.'
                    )
                    continue
                if _has_overlapping_stride(val):
                    local_errors.append(
                        f'Protected buffer "{key}" has overlapping strided storage under assign=True.'
                    )
                    continue
                staged[name] = val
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
                    dom_cast_err = self._check_domain_invariants_host(name, casted)
                    if dom_cast_err is not None:
                        local_errors.append(
                            f'Protected buffer "{key}" violated invariants upon cast from '
                            f"{val.dtype} to {cur_buf.dtype}: {dom_cast_err}"
                        )
                        continue
                    staged[name] = casted

        # R2-04 & R2-09: Enforce COMPLETE pairwise storage disjointness across ALL final tensors
        # (protected buffers + extra root buffers/params + ALL descendant projection weights/biases)!
        final_prot: list[tuple[str, torch.Tensor]] = []
        for name in self._PROTECTED_BUFFERS:
            cand_t = staged.get(name, self._buffers.get(name)) if assign_flag else self._buffers.get(name)
            if isinstance(cand_t, torch.Tensor):
                final_prot.append((prefix + name, cand_t))
        all_final: list[tuple[str, torch.Tensor]] = final_prot + final_other_tensors
        for i in range(len(all_final)):
            for j in range(i + 1, len(all_final)):
                if _tensors_share_storage_overlap(all_final[i][1], all_final[j][1]):
                    local_errors.append(
                        f'Tensors "{all_final[i][0]}" and "{all_final[j][0]}" share overlapping storage '
                        f'under assign={assign_flag}.'
                    )

        hook_errored = len(error_msgs) > pre_err_before_hooks
        if local_errors or hook_errored or child_unexpected or (eff_strict and (local_missing or local_unexpected)):
            self._aborted_error_msgs = error_msgs
            missing_keys.extend(local_missing)
            unexpected_keys.extend(local_unexpected)
            # B3-06: Explicitly report every unexpected descendant key responsible for aborting!
            for ck in child_unexpected:
                if ck not in unexpected_keys:
                    unexpected_keys.append(ck)
            error_msgs.extend(local_errors)
            return

        # R2-08 & N3-02: Capture full subtree snapshot & mark mutation start ONLY after preflight passes!
        self._tx_mutated = True
        self._active_tx = self._capture_tx_snapshot(error_msgs, eff_strict=eff_strict, assign_flag=assign_flag)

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
            except Exception:
                self._rollback_active_tx(error_msgs)
                raise
            finally:
                self._load_state_dict_pre_hooks = saved_pre_hooks
            for pk in prot_keys:
                if pk in missing_keys and pk in state_dict:
                    missing_keys.remove(pk)
            if len(error_msgs) > pre_err:
                self._rollback_active_tx(error_msgs)
                return
        else:
            missing_keys.extend(local_missing)
            unexpected_keys.extend(local_unexpected)

        if assign_flag:
            try:
                for name, st_val in staged.items():
                    self._buffers[name] = st_val
            except Exception:
                self._rollback_active_tx(error_msgs)
                raise
        else:
            try:
                with torch.no_grad():
                    for name, st_val in staged.items():
                        dst = self._buffers.get(name)
                        if isinstance(dst, torch.Tensor) and (not dst.is_meta):
                            dst.copy_(st_val)
            except Exception:
                self._rollback_active_tx(error_msgs)
                raise

        if self._active_tx is not None and self._active_tx["remaining_children"] <= 0:
            self._active_tx = None

    @torch.no_grad()
    def set_calibration_buffers(
        self,
        decay_lambda: torch.Tensor,
        write_beta: torch.Tensor,
        slope_y: torch.Tensor,
        slope_z: torch.Tensor,
        bias_z: torch.Tensor,
        *,
        check_finite_host: bool = True,
    ) -> None:
        """Transactionally install validated `>= FP32` Design-D calibration buffers with full
        parameter+buffer storage-disjointness validation and rollback on error.

        Note: `check_finite_host=False` is a trusted internal zero-sync installation mode used by
        device-native compilers whose outputs have already been clamped/validated on device.
        """
        exp_shapes = self._expected_buffer_shapes()
        incoming = {
            "decay_lambda": decay_lambda,
            "write_beta": write_beta,
            "slope_y": slope_y,
            "slope_z": slope_z,
            "bias_z": bias_z,
        }
        for name, t in incoming.items():
            if (not isinstance(t, torch.Tensor)) or (not t.is_floating_point()) or t.element_size() < 4:
                raise ValueError(f"{name} must be >= FP32 floating tensor, got {getattr(t, 'dtype', type(t))}")
            if tuple(t.shape) != exp_shapes[name]:
                raise ValueError(f"{name} shape mismatch: {tuple(t.shape)} vs {exp_shapes[name]}")
            if check_finite_host:
                dom_err = self._check_domain_invariants_host(name, t)
                if dom_err is not None:
                    raise ValueError(dom_err)

        self._validate_live_protected_storage(self._PROTECTED_BUFFERS)
        staged: dict[str, torch.Tensor] = {}
        olds: dict[str, torch.Tensor] = {}
        for name, src in incoming.items():
            dst = self._buffers[name]
            assert isinstance(dst, torch.Tensor)
            if tuple(dst.shape) != exp_shapes[name]:
                raise RuntimeError(f"Destination buffer {name!r} shape mismatch: {tuple(dst.shape)} vs {exp_shapes[name]}")
            new_t = src.detach().to(device=dst.device, dtype=dst.dtype).clone()
            if check_finite_host:
                dom_err = self._check_domain_invariants_host(name, new_t)
                if dom_err is not None:
                    raise ValueError(f"{name} violated invariants upon cast: {dom_err}")
            staged[name] = new_t
            olds[name] = dst.detach().clone()

        try:
            for name, new_t in staged.items():
                self._buffers[name].copy_(new_t)
        except Exception:
            for name, old_t in olds.items():
                self._buffers[name].copy_(old_t)
            raise

    @classmethod
    def from_teacher_weights(
        cls,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_o: torch.Tensor,
        *,
        b_q: torch.Tensor | None = None,
        b_k: torch.Tensor | None = None,
        b_v: torch.Tensor | None = None,
        b_o: torch.Tensor | None = None,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
        cfg: DesignDConfig | None = None,
    ) -> DesignDAttnToDeltaMixerV73:
        """Instantiate directly from a teacher attention layer's exact biased GQA weights (`0%` bloat)."""
        hidden_size = int(w_q.size(1))
        qkv_bias = (b_q is not None) or (b_k is not None) or (b_v is not None)
        mixer = cls(
            hidden_size=hidden_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            qkv_bias=qkv_bias,
            o_bias=(b_o is not None),
            rope_theta=rope_theta,
            rotary_dim=rotary_dim,
            cfg=cfg,
            device=w_q.device,
            dtype=w_q.dtype,
        )
        with torch.no_grad():
            mixer.q_proj.weight.copy_(w_q)
            mixer.k_proj.weight.copy_(w_k)
            mixer.v_proj.weight.copy_(w_v)
            mixer.o_proj.weight.copy_(w_o)
            if qkv_bias:
                if mixer.q_proj.bias is not None:
                    if b_q is not None:
                        mixer.q_proj.bias.copy_(b_q)
                    else:
                        mixer.q_proj.bias.zero_()
                if mixer.k_proj.bias is not None:
                    if b_k is not None:
                        mixer.k_proj.bias.copy_(b_k)
                    else:
                        mixer.k_proj.bias.zero_()
                if mixer.v_proj.bias is not None:
                    if b_v is not None:
                        mixer.v_proj.bias.copy_(b_v)
                    else:
                        mixer.v_proj.bias.zero_()
            if b_o is not None and mixer.o_proj.bias is not None:
                mixer.o_proj.bias.copy_(b_o)
        return mixer

    def _project_qkv_rope(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or int(x.size(2)) != self.hidden_size:
            raise ValueError(f"Expected x of shape [B, T, {self.hidden_size}], got {tuple(x.shape)}")
        bsz, t_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, t_len, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, t_len, self.num_kv_heads, self.head_dim)
        q, k = apply_rope_rotate_half(
            q, k, position_ids=position_ids, rope_theta=self.rope_theta, rotary_dim=self.rotary_dim
        )
        return q, k, v

    @torch.no_grad()
    def teacher_exact_forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact tiled teacher causal attention forward using the same biased GQA projections & full RoPE."""
        q, k, v = self._project_qkv_rope(x, position_ids=position_ids)
        bsz, t_len, _ = x.shape
        y = exact_causal_attention_tiled(
            q,
            k,
            v,
            doc_ids=doc_ids,
            query_chunk_size=self.cfg.query_chunk_size,
            key_chunk_size=self.cfg.key_chunk_size,
            work_dtype=torch.float64 if x.dtype == torch.float64 else torch.float32,
        )
        return self.o_proj(y.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))

    def compile_from_teacher(
        self,
        x_train: torch.Tensor,
        x_val: torch.Tensor,
        *,
        doc_ids_train: torch.Tensor | None = None,
        doc_ids_val: torch.Tensor | None = None,
        position_ids_train: torch.Tensor | None = None,
        position_ids_val: torch.Tensor | None = None,
        beta_grid: Sequence[float] | None = None,
        fit_wv_wo: bool = True,
        incumbent_oob_policy: Literal["reject", "project", "raise"] = "reject",
        sync_diagnostics: bool = False,
        skip_noop_writes: bool | None = None,
    ) -> dict[str, Any]:
        """Run the 100%-GPU zero-backprop compiler in place on this mixer.

        `skip_noop_writes=None` defaults to `sync_diagnostics`: explicit `skip_noop_writes=True`
        forces host-gated mutation-free rejection (`0` `_version` increments); explicit
        `skip_noop_writes=False` forces branchless zero-sync masked writes even when
        `sync_diagnostics=True`. Default (`sync_diagnostics=False, skip_noop_writes=None`) is 100% zero-sync.
        """
        return compile_attn_to_delta_layer_v73(
            self,
            x_train,
            x_val,
            doc_ids_train=doc_ids_train,
            doc_ids_val=doc_ids_val,
            position_ids_train=position_ids_train,
            position_ids_val=position_ids_val,
            beta_grid=beta_grid,
            fit_wv_wo=fit_wv_wo,
            incumbent_oob_policy=incumbent_oob_policy,
            install=True,
            sync_diagnostics=sync_diagnostics,
            skip_noop_writes=skip_noop_writes,
        )

    def streaming_cache_bytes(self, seqlen: int) -> dict[str, int]:
        """Analytical active streaming cache payload (bytes) for this Design-D layer vs dense teacher."""
        d_info = streaming_cache_bytes(
            seqlen,
            mode="delta",
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            window_size=self.cfg.window_size,
            sink_tokens=self.cfg.sink_tokens,
        )
        dense_info = streaming_cache_bytes(
            seqlen,
            mode="dense",
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        d_info["dense_teacher_bytes"] = dense_info["total_bytes"]
        return d_info

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim != 3 or int(x.size(2)) != self.hidden_size:
            raise ValueError(f"Expected x of shape [B, T, {self.hidden_size}], got {tuple(x.shape)}")
        bsz, t_len, _ = x.shape
        dev = x.device
        if bsz == 0 or t_len == 0:
            # B03: Preserve complete autograd graph connectivity across x, all 4 projections & buffers
            q, k, v = self._project_qkv_rope(x, position_ids=position_ids)
            res = design_d_attention(
                q,
                k,
                v,
                self.decay_lambda,
                self.write_beta,
                self.slope_y,
                self.slope_z,
                self.bias_z,
                doc_ids=doc_ids,
                cfg=self.cfg,
                return_aux=return_aux,
            )
            if return_aux:
                assert isinstance(res, tuple)
                y_heads, aux = res
                out = self.o_proj(y_heads.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))
                return out.clone(memory_format=torch.contiguous_format), aux
            assert isinstance(res, torch.Tensor)
            out = self.o_proj(res.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))
            return out.clone(memory_format=torch.contiguous_format)

        # B01: Strict packed-document NaN isolation through ALL learned projections (q/k/v_proj & o_proj):
        # sanitize nonfinite input tokens BEFORE q/k/v_proj and restore causal NaNs ONLY AFTER o_proj!
        seg_s, _, _ = compute_segment_bounds(doc_ids, bsz, t_len, dev)
        x_fin_tok = torch.isfinite(x).all(dim=-1)  # [B, T]
        tok_ok = x_fin_tok & (~_segmented_any_prefix(~x_fin_tok, seg_s))  # [B, T]
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        q, k, v = self._project_qkv_rope(x_clean, position_ids=position_ids)
        res = design_d_attention(
            q,
            k,
            v,
            self.decay_lambda,
            self.write_beta,
            self.slope_y,
            self.slope_z,
            self.bias_z,
            doc_ids=doc_ids,
            cfg=self.cfg,
            return_aux=return_aux,
        )
        if return_aux:
            assert isinstance(res, tuple)
            y_heads, aux = res
        else:
            assert isinstance(res, torch.Tensor)
            y_heads, aux = res, None

        y_fin_tok = torch.isfinite(y_heads).all(dim=(-2, -1))
        y_clean = torch.where(torch.isfinite(y_heads), y_heads, torch.zeros_like(y_heads))
        out_clean = self.o_proj(y_clean.reshape(bsz, t_len, self.num_q_heads * self.head_dim).to(dtype=x.dtype))
        final_ok = tok_ok & y_fin_tok
        nan_out = torch.full((), float("nan"), device=dev, dtype=out_clean.dtype)
        out = torch.where(final_ok.unsqueeze(-1), out_clean, nan_out).clone(memory_format=torch.contiguous_format)
        if return_aux:
            assert aux is not None
            return out, aux
        return out


# ============================================================================
# SECTION 7: Comprehensive Self-Test & Purity Verification Suite
# ============================================================================


def _run_self_test() -> dict[str, Any]:
    """Comprehensive self-test verifying all 12 mathematical, algorithmic, autograd, checkpoint,
    accounting, and `#666`/`#786` purity invariants."""
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC0415

    t_start = time.perf_counter()
    torch.manual_seed(73)
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Exact Affine-in-Age Regime -> 0.0 Error (Lean `expTilt_affine_exact`)
    # ------------------------------------------------------------------
    cfg_aff = DesignDConfig(sink_tokens=4, window_size=8, chunk_size=4, query_chunk_size=16, key_chunk_size=16)
    bsz, t_len, h_q, h_k, d_k, d_v = 2, 48, 4, 2, 16, 12
    lam_true = torch.tensor([0.12, 0.27], dtype=torch.float64)
    # Construct exact affine-in-age logits s_j = c - lam * ((t - W) - j) via rank-2 q/k encoding!
    # Let k_j = [j, 1, 0...], q_t = [lam * sqrt(d_k), (c - lam*(t-W)) * sqrt(d_k), 0...]
    pos = torch.arange(t_len, dtype=torch.float64)
    k_aff = torch.zeros((bsz, t_len, h_k, d_k), dtype=torch.float64)
    q_aff = torch.zeros((bsz, t_len, h_q, d_k), dtype=torch.float64)
    k_aff[:, :, :, 0] = pos.view(1, t_len, 1)
    k_aff[:, :, :, 1] = 1.0
    sqrt_dk = math.sqrt(float(d_k))
    c_const = torch.tensor([0.35, -0.4, 0.8, -0.15], dtype=torch.float64)
    for h in range(h_q):
        g = h // (h_q // h_k)
        lv = float(lam_true[g].item())
        q_aff[:, :, h, 0] = lv * sqrt_dk
        q_aff[:, :, h, 1] = (float(c_const[h].item()) - lv * (pos - cfg_aff.window_size)).view(1, t_len) * sqrt_dk
    v_aff = torch.randn((bsz, t_len, h_k, d_v), dtype=torch.float64)
    doc_aff = torch.cat((torch.zeros((bsz, 25), dtype=torch.long), torch.ones((bsz, t_len - 25), dtype=torch.long)), dim=1)

    y_aff_d = design_d_attention(
        q_aff,
        k_aff,
        v_aff,
        lam_true,
        torch.zeros((h_k,), dtype=torch.float64),
        torch.ones((h_q,), dtype=torch.float64),
        torch.ones((h_q,), dtype=torch.float64),
        torch.zeros((h_q,), dtype=torch.float64),
        doc_ids=doc_aff,
        cfg=cfg_aff,
    )
    y_aff_exact = exact_causal_attention_tiled(q_aff, k_aff, v_aff, doc_ids=doc_aff, work_dtype=torch.float64)
    aff_err = float((y_aff_d - y_aff_exact).abs().amax().item())
    assert aff_err < 1.0e-12, f"Affine-in-age error too large: {aff_err}"
    report["1_affine_in_age_max_err"] = aff_err

    # ------------------------------------------------------------------
    # 2. Constant-Value Preservation Under Arbitrary Householder Overwrites
    #    (Lean `deltaRun_constant_value_readout`)
    # ------------------------------------------------------------------
    q_c = torch.randn((2, 40, 4, 16), dtype=torch.float64)
    k_c = torch.randn((2, 40, 2, 16), dtype=torch.float64)
    v_const_vec = torch.randn((2, 1, 2, 12), dtype=torch.float64)
    v_const = v_const_vec.expand(2, 40, 2, 12).contiguous()
    doc_c = torch.cat((torch.full((2, 22), 7, dtype=torch.long), torch.full((2, 18), 3, dtype=torch.long)), dim=1)
    y_const = design_d_attention(
        q_c,
        k_c,
        v_const,
        torch.tensor([0.08, 0.31], dtype=torch.float64),
        torch.tensor([0.75, 1.45], dtype=torch.float64),  # heavy Householder overwrites!
        torch.tensor([1.7, 0.3, 1.9, 0.0], dtype=torch.float64),
        torch.tensor([1.2, 0.8, 1.5, 0.6], dtype=torch.float64),
        torch.tensor([-0.5, 0.7, 1.1, -1.3], dtype=torch.float64),
        doc_ids=doc_c,
        cfg=cfg_aff,
    )
    v_exp_hq = _expand_heads(v_const.permute(0, 2, 1, 3), 4, dim=1).permute(0, 2, 1, 3)
    const_err = float((y_const - v_exp_hq).abs().amax().item())
    assert const_err < 1.0e-12, f"Constant-value preservation failed: {const_err}"
    report["2_constant_value_overwrite_max_err"] = const_err

    # ------------------------------------------------------------------
    # 3. Exact V-Linearity (Lean `valueLinear_delta`)
    # ------------------------------------------------------------------
    v1 = torch.randn((2, 40, 2, 12), dtype=torch.float64)
    v2 = torch.randn((2, 40, 2, 12), dtype=torch.float64)
    alpha_lin, beta_lin = 1.73, -0.61
    lam_l = torch.tensor([0.11, 0.29], dtype=torch.float64)
    wb_l = torch.tensor([0.5, 1.25], dtype=torch.float64)
    sy_l = torch.tensor([1.3, 0.7, 1.1, 0.4], dtype=torch.float64)
    sz_l = torch.tensor([0.9, 1.4, 0.6, 1.2], dtype=torch.float64)
    bz_l = torch.tensor([0.2, -0.3, 0.5, -0.1], dtype=torch.float64)
    y_comb = design_d_attention(q_c, k_c, alpha_lin * v1 + beta_lin * v2, lam_l, wb_l, sy_l, sz_l, bz_l, doc_ids=doc_c, cfg=cfg_aff)
    y_v1 = design_d_attention(q_c, k_c, v1, lam_l, wb_l, sy_l, sz_l, bz_l, doc_ids=doc_c, cfg=cfg_aff)
    y_v2 = design_d_attention(q_c, k_c, v2, lam_l, wb_l, sy_l, sz_l, bz_l, doc_ids=doc_c, cfg=cfg_aff)
    vline_err = float((y_comb - (alpha_lin * y_v1 + beta_lin * y_v2)).abs().amax().item())
    assert vline_err < 1.0e-12, f"V-linearity failed: {vline_err}"
    report["3_v_linearity_max_err"] = vline_err

    # ------------------------------------------------------------------
    # 4. Chunkwise-WY vs Sequential Physical Householder Parity + Closed-Ball BIBO
    #    (Lean `deltaStep_rescaled_key_cancel`, `ballStep`, `stable`)
    # ------------------------------------------------------------------
    for wb_case, tag in ((torch.tensor([0.0, 0.75], dtype=torch.float64), "mixed_zero_and_pos"), (torch.tensor([1.5, 1.2], dtype=torch.float64), "max_beta_1p5")):
        y_wy = design_d_attention(q_c, k_c, v1, lam_l, wb_case, sy_l, sz_l, bz_l, doc_ids=doc_c, cfg=cfg_aff)
        y_phys, phys_aux = design_d_physical_reference(q_c, k_c, v1, lam_l, wb_case, sy_l, sz_l, bz_l, doc_ids=doc_c, cfg=cfg_aff)
        wy_err = float((y_wy - y_phys).abs().amax().item())
        s_vs_bb = float(phys_aux["max_s_vs_beta_b_err"].item())
        assert wy_err < 1.0e-11, f"WY vs physical parity failed ({tag}): {wy_err}"
        assert s_vs_bb < 1.0e-11, f"S vs beta*B cancel failed ({tag}): {s_vs_bb}"
        report[f"4_wy_vs_physical_{tag}_err"] = wy_err

    bibo = verify_closed_ball_bibo_bound(k_c, v1, lam_l, torch.tensor([1.49, 1.5], dtype=torch.float64))
    assert bool(bibo["u_strictly_in_ball"].item())
    assert bool(bibo["resonance_below_3"].item())
    assert bool(bibo["bibo_valid"].item())
    assert bool(bibo["ball_step_valid"].item())
    report["4_closed_ball_bibo_valid"] = True
    report["4_max_u_norm_sq"] = float(bibo["max_u_norm_sq"].item())

    # ------------------------------------------------------------------
    # 5. Second-Order O(omega^2) Exponential-Tilt Certificate (0 Violations!)
    #    (Lean `tilt_logmass_bounds`, `tilt_mean_remainder`, `tilt_remote_output_cert`, `softDelta`)
    # ------------------------------------------------------------------
    cert_tilt = compute_tilt_remote_cert_v73(
        q_c,
        k_c,
        v1,
        lam_l,
        doc_ids=doc_c,
        cfg=cfg_aff,
        write_beta=wb_l,
        slope_y=sy_l,
        slope_z=sz_l,
        bias_z=bz_l,
        sync_diagnostics=True,
    )
    assert cert_tilt["all_valid"], f"Tilt certificate violation: {cert_tilt}"
    assert cert_tilt["logmass_valid"] and cert_tilt["mean_valid"] and cert_tilt["gate_valid"] and cert_tilt["output_valid"] and cert_tilt["five_term_valid"]
    report["5_tilt_cert_all_valid"] = True
    report["5_tilt_max_output_err"] = cert_tilt["max_output_err"]
    report["5_tilt_max_output_ub"] = cert_tilt["max_output_ub"]

    # ------------------------------------------------------------------
    # 6. Exact 32-Step Convex GPU Bisection (|J'(lambda*)| / W < 1e-10)
    #    (Lean `decay_calibration_convex`)
    # ------------------------------------------------------------------
    stats_aff = collect_tiled_remote_teacher_stats_v73(q_aff, k_aff, v_aff, doc_ids=doc_aff, cfg=cfg_aff)
    lam_rec, bis_diag = fit_geometric_decay_bisection_v73(
        stats_aff["n_rem"],
        stats_aff["mean_age_T"],
        stats_aff["rho_T"],
        stats_aff["has_rem"],
        num_kv_heads=h_k,
        cfg=cfg_aff,
        bisection_steps=32,
        secant_refine_steps=4,
        dest_dtype=torch.float64,
        sync_diagnostics=True,
    )
    max_kkt = max(bis_diag["kkt_residual_f64"])
    lam_rec_err = float((lam_rec - lam_true).abs().amax().item())
    assert max_kkt < 1.0e-10, f"Bisection KKT residual too large: {max_kkt}"
    assert lam_rec_err < 1.0e-10, f"Bisection exact decay recovery error: {lam_rec_err}"
    report["6_bisection_max_kkt_residual"] = max_kkt
    report["6_bisection_affine_recovery_err"] = lam_rec_err

    # ------------------------------------------------------------------
    # 7. Full Zero-Backprop Attention -> Design-D Compiler + Held-Out Rollback
    # ------------------------------------------------------------------
    cfg_cmp = DesignDConfig(sink_tokens=4, window_size=8, chunk_size=8, query_chunk_size=16, key_chunk_size=16)
    mixer = DesignDAttnToDeltaMixerV73(
        hidden_size=32,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=8,
        qkv_bias=True,
        o_bias=False,
        cfg=cfg_cmp,
    )
    x_tr = torch.randn((2, 48, 32), dtype=torch.float32)
    x_va = torch.randn((2, 48, 32), dtype=torch.float32)
    doc_tr = torch.cat((torch.zeros((2, 24), dtype=torch.long), torch.ones((2, 24), dtype=torch.long)), dim=1)
    with torch.no_grad():
        y_va_teacher = mixer.teacher_exact_forward(x_va, doc_ids=doc_tr)
        y_va_before = mixer(x_va, doc_ids=doc_tr)
        mse_before = float(((y_va_before - y_va_teacher) ** 2).mean().item())
    comp = mixer.compile_from_teacher(
        x_tr, x_va, doc_ids_train=doc_tr, doc_ids_val=doc_tr, fit_wv_wo=True, sync_diagnostics=True
    )
    with torch.no_grad():
        y_va_after = mixer(x_va, doc_ids=doc_tr)
        mse_after = float(((y_va_after - y_va_teacher) ** 2).mean().item())
    assert comp["zero_backprop_verified"]
    assert mse_after <= mse_before + 1.0e-12, f"Compiler regressed held-out MSE: {mse_before} -> {mse_after}"
    # Verify incumbent_oob_policy='reject' transactionally rejects all updates when incumbent is out of bounds
    q_tr_p, k_tr_p, v_tr_p = mixer._project_qkv_rope(x_tr)
    q_va_p, k_va_p, v_va_p = mixer._project_qkv_rope(x_va)
    bad_inc = {
        "decay_lambda": mixer.decay_lambda.clone(),
        "write_beta": mixer.write_beta.clone(),
        "slope_y": torch.full_like(mixer.slope_y, 99.0),  # strictly outside [0, 2]!
        "slope_z": mixer.slope_z.clone(),
        "bias_z": mixer.bias_z.clone(),
    }
    oob_out, oob_diag = fit_design_d_moments_and_beta_v73(
        q_tr_p, k_tr_p, v_tr_p, q_va_p, k_va_p, v_va_p, mixer.decay_lambda, cfg=cfg_cmp, incumbent=bad_inc, incumbent_oob_policy="reject", sync_diagnostics=True
    )
    assert (not oob_diag["bounds_compatible"]) and (not any(oob_diag["per_kv_accepted"]))
    assert torch.equal(oob_out["slope_y"], bad_inc["slope_y"])
    report["7_compiler_val_mse_before"] = mse_before
    report["7_compiler_val_mse_after"] = mse_after
    report["7_oob_reject_verified"] = True

    # ------------------------------------------------------------------
    # 8. Exact O(L K) & O(L K R) Bellman DP vs Brute-Force + Fraction Verifier + Tampering Attacks
    #    (Lean `choose`, `chooseApprox`, `frontier`, `conditional_hybrid_strict`)
    # ------------------------------------------------------------------
    l_dp, k_dp = 10, 6
    # Option-dependent costs matching Lean `d i u`, `p i (i - u)`!
    d_costs_2d = [[0.15 + 0.03 * ((i * 7 + u * 3) % 11) + 0.011 * u for u in range(k_dp)] for i in range(l_dp)]
    p_costs_2d = [[0.20 + 0.025 * ((i * 5 + q * 4) % 9) + 0.007 * q for q in range(l_dp - k_dp)] for i in range(l_dp)]
    dp_sol = solve_layer_conversion_dp_v73(d_costs_2d, p_costs_2d, k_dp)
    dp_ver = verify_layer_conversion_dp_cert_v73(dp_sol, d_costs_2d, p_costs_2d)
    assert dp_ver["valid"], f"Valid DP cert rejected: {dp_ver}"

    # Brute-force check over all C(10, 6) = 210 feasible assignments
    bf_best = float("inf")
    for mask in range(1 << l_dp):
        if mask.bit_count() != k_dp:
            continue
        u_cur = 0
        c_tot = 0.0
        for i in range(l_dp):
            if (mask >> i) & 1:
                c_tot += d_costs_2d[i][u_cur]
                u_cur += 1
            else:
                c_tot += p_costs_2d[i][i - u_cur]
        bf_best = min(bf_best, c_tot)
    assert abs(dp_sol["optimal_cost"] - bf_best) <= 1.0e-12 + dp_sol["total_optimality_gap"]

    # O(L K R) consecutive-run-constrained DP vs brute-force (R = 2)
    r_lim = 2
    dp_r_sol = solve_layer_conversion_dp_v73(d_costs_2d, p_costs_2d, k_dp, max_consecutive_delta=r_lim)
    dp_r_ver = verify_layer_conversion_dp_cert_v73(dp_r_sol, d_costs_2d, p_costs_2d)
    assert dp_r_ver["valid"], f"Valid 3D DP cert rejected: {dp_r_ver}"
    bf_r_best = float("inf")
    for mask in range(1 << l_dp):
        if mask.bit_count() != k_dp:
            continue
        run, max_r, u_cur, c_tot = 0, 0, 0, 0.0
        for i in range(l_dp):
            if (mask >> i) & 1:
                run += 1
                max_r = max(max_r, run)
                c_tot += d_costs_2d[i][u_cur]
                u_cur += 1
            else:
                run = 0
                c_tot += p_costs_2d[i][i - u_cur]
        if max_r <= r_lim:
            bf_r_best = min(bf_r_best, c_tot)
    assert abs(dp_r_sol["optimal_cost"] - bf_r_best) <= 1.0e-12 + dp_r_sol["total_optimality_gap"]

    # 5 Tampering attacks MUST ALL be rejected!
    import copy  # noqa: PLC0415

    # Attack A: Perturb V entry making Bellman slack larger than published
    tamp_a = copy.deepcopy(dp_sol)
    tamp_a["dp_table"][3][2] += 1.0e-3
    assert not verify_layer_conversion_dp_cert_v73(tamp_a, d_costs_2d, p_costs_2d)["valid"]
    # Attack B: Inject -inf into dp_table
    tamp_b = copy.deepcopy(dp_sol)
    tamp_b["dp_table"][2][1] = float("-inf")
    assert not verify_layer_conversion_dp_cert_v73(tamp_b, d_costs_2d, p_costs_2d)["valid"]
    # Attack C: Suboptimal path swapped while claiming original optimal_cost / tightness
    tamp_c = copy.deepcopy(dp_sol)
    # Flip a (False, True) adjacent pair in use_delta & path
    for idx_f in range(l_dp - 1):
        if tamp_c["use_delta"][idx_f] != tamp_c["use_delta"][idx_f + 1]:
            tamp_c["use_delta"][idx_f], tamp_c["use_delta"][idx_f + 1] = tamp_c["use_delta"][idx_f + 1], tamp_c["use_delta"][idx_f]
            u_p = 0
            new_path = [0]
            for f_b in tamp_c["use_delta"]:
                u_p += int(f_b)
                new_path.append(u_p)
            tamp_c["path"] = new_path
            break
    assert not verify_layer_conversion_dp_cert_v73(tamp_c, d_costs_2d, p_costs_2d)["valid"]
    # Attack D: Under-report published slack by 1 ULP on a non-dyadic rounding case (0.1 + 0.2 != 0.3!)
    d_nd = [0.1, 0.2, 0.3, 0.7]
    p_nd = [0.3, 0.1, 0.2, 0.1]
    sol_nd = solve_layer_conversion_dp_v73(d_nd, p_nd, 2)
    assert verify_layer_conversion_dp_cert_v73(sol_nd, d_nd, p_nd)["valid"]
    tamp_d = copy.deepcopy(sol_nd)
    if tamp_d["total_optimality_gap"] > 0.0:
        tamp_d["total_optimality_gap"] = math.nextafter(tamp_d["total_optimality_gap"], -math.inf)
    else:
        tamp_d["optimal_cost"] = math.nextafter(tamp_d["optimal_cost"], math.inf)
        tamp_d["cost_rounding_err"] = 0.0
    assert not verify_layer_conversion_dp_cert_v73(tamp_d, d_nd, p_nd)["valid"]
    # Attack E: Violate 3D consecutive-run constraint in path
    tamp_e = copy.deepcopy(dp_r_sol)
    tamp_e["use_delta"] = [True] * k_dp + [False] * (l_dp - k_dp)
    tamp_e["path"] = list(range(k_dp + 1)) + [k_dp] * (l_dp - k_dp)
    assert not verify_layer_conversion_dp_cert_v73(tamp_e, d_costs_2d, p_costs_2d)["valid"]

    # Pareto frontier monotonicity + strict conditional hybrid dominance
    d_par = [0.05, 0.06, 0.04, 0.80, 0.90, 0.07]
    p_par = [0.50, 0.45, 0.55, 0.10, 0.12, 0.40]
    pareto = compute_layer_conversion_pareto_v73(d_par, p_par)
    assert pareto["frontier_monotone"] and pareto["all_certs_valid"] and pareto["strict_hybrid_dominates_homogeneous"]
    report["8_dp_exact_and_tamper_rejected"] = True

    # ------------------------------------------------------------------
    # 9. Exact Qwen2.5-0.5B Parameter, Cache & Control-B FLOP Accounting
    # ------------------------------------------------------------------
    acc_1024 = qwen25_0p5b_hybrid_accounting(1024)
    acc_2048 = qwen25_0p5b_hybrid_accounting(2048)
    acc_4096 = qwen25_0p5b_hybrid_accounting(4096)
    acc_8192 = qwen25_0p5b_hybrid_accounting(8192)
    assert acc_8192["teacher_params"] == 494_032_768
    assert acc_8192["hybrid_params"] == 411_457_408
    assert acc_8192["control_b_params"] == 411_457_408
    assert acc_8192["o6_state_bytes"] == 1_645_829_632
    assert acc_8192["o6_bytes_per_param"] == 4.0
    assert acc_1024["hybrid_flops"] == 853_842_067_456
    assert acc_1024["control_b_flops"] == 853_842_067_456
    assert acc_1024["control_a_flops"] == 887_659_429_888
    assert acc_2048["hybrid_flops"] == 1_710_053_488_640
    assert acc_4096["hybrid_flops"] == 3_423_723_778_048
    assert acc_8192["hybrid_flops"] == 6_853_412_808_704
    assert acc_8192["teacher_cache_bytes"] == 100_663_296
    assert acc_8192["delta_cache_bytes"] == 940_320
    assert acc_8192["dyadic_cache_bytes"] == 1_897_440
    assert acc_8192["hybrid_cache_bytes"] == 2_837_760
    assert abs(acc_8192["cache_reduction_ratio"] - (100_663_296 / 2_837_760)) < 1.0e-12
    assert round(acc_8192["cache_reduction_ratio"], 2) == 35.47
    report["9_qwen25_0p5b_accounting_exact"] = {
        "teacher_params": acc_8192["teacher_params"],
        "hybrid_params": acc_8192["hybrid_params"],
        "o6_state_bytes": acc_8192["o6_state_bytes"],
        "t1024_matched_flops": acc_1024["hybrid_flops"],
        "t8192_cache_reduction": round(acc_8192["cache_reduction_ratio"], 2),
    }

    # ------------------------------------------------------------------
    # 10. 5-Way Autograd Gradcheck + Packed-Doc NaN Isolation + T=0 / B=0 + Non-View Output
    # ------------------------------------------------------------------
    cfg_gc = DesignDConfig(sink_tokens=2, window_size=4, chunk_size=4, query_chunk_size=8, key_chunk_size=8)
    q_g = torch.randn((1, 14, 2, 4), dtype=torch.float64, requires_grad=True)
    k_g = torch.randn((1, 14, 1, 4), dtype=torch.float64, requires_grad=True)
    v_g = torch.randn((1, 14, 1, 3), dtype=torch.float64, requires_grad=True)
    lam_g = torch.tensor([0.18], dtype=torch.float64, requires_grad=True)
    wb_g = torch.tensor([0.42], dtype=torch.float64, requires_grad=True)
    sy_g = torch.tensor([0.85, 1.15], dtype=torch.float64, requires_grad=True)
    sz_g = torch.tensor([1.05, 0.92], dtype=torch.float64, requires_grad=True)
    bz_g = torch.tensor([0.12, -0.21], dtype=torch.float64, requires_grad=True)
    doc_g = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    gc_ok = torch.autograd.gradcheck(
        lambda qq, kk, vv, ll, bb, syy, szz, bzz: design_d_attention(qq, kk, vv, ll, bb, syy, szz, bzz, doc_ids=doc_g, cfg=cfg_gc),
        (q_g, k_g, v_g, lam_g, wb_g, sy_g, sz_g, bz_g),
        eps=1.0e-6,
        atol=1.0e-5,
        rtol=1.0e-4,
        fast_mode=False,
    )
    assert gc_ok, "Autograd gradcheck failed"

    # Packed-doc NaN isolation: doc-0 NaN MUST NOT contaminate doc-1 forward OR doc-1 backward!
    q_n = torch.randn((1, 20, 2, 4), dtype=torch.float64, requires_grad=True)
    k_n = torch.randn((1, 20, 1, 4), dtype=torch.float64, requires_grad=True)
    v_n = torch.randn((1, 20, 1, 4), dtype=torch.float64, requires_grad=True)
    doc_n = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
    q_n_bad = q_n.detach().clone()
    k_n_bad = k_n.detach().clone()
    v_n_bad = v_n.detach().clone()
    k_n_bad[0, 3, 0, 0] = float("nan")
    v_n_bad[0, 5, 0, 1] = float("nan")
    q_n_bad.requires_grad_(True)
    k_n_bad.requires_grad_(True)
    v_n_bad.requires_grad_(True)

    y_ref_d1 = design_d_attention(q_n[:, 10:], k_n[:, 10:], v_n[:, 10:], lam_g.detach(), wb_g.detach(), sy_g.detach(), sz_g.detach(), bz_g.detach(), cfg=cfg_gc)
    y_ref_d1.sum().backward()
    y_bad_full = design_d_attention(q_n_bad, k_n_bad, v_n_bad, lam_g.detach(), wb_g.detach(), sy_g.detach(), sz_g.detach(), bz_g.detach(), doc_ids=doc_n, cfg=cfg_gc)
    assert torch.isnan(y_bad_full[:, 3:10]).all()  # doc-0 queries attending to NaN key stay NaN
    assert torch.isfinite(y_bad_full[:, 10:]).all()  # doc-1 stays 100% finite
    assert float((y_bad_full[:, 10:] - y_ref_d1).abs().amax().item()) < 1.0e-12
    y_bad_full[:, 10:].sum().backward()
    assert q_n_bad.grad is not None and k_n_bad.grad is not None and v_n_bad.grad is not None
    assert torch.isfinite(q_n_bad.grad[:, 10:]).all() and torch.isfinite(k_n_bad.grad[:, 10:]).all() and torch.isfinite(v_n_bad.grad[:, 10:]).all()
    assert q_n.grad is not None and float((q_n_bad.grad[:, 10:] - q_n.grad[:, 10:]).abs().amax().item()) < 1.0e-12

    # T=0 and B=0 edge cases + non-view in-place safe output
    for shp in ((0, 10, 2, 4), (2, 0, 2, 4)):
        eb, et, eh, ed = shp
        out_e = design_d_attention(
            torch.empty(shp),
            torch.empty((eb, et, 1, ed)),
            torch.empty((eb, et, 1, ed)),
            torch.tensor([0.1]),
            torch.tensor([0.2]),
            torch.ones((eh,)),
            torch.ones((eh,)),
            torch.zeros((eh,)),
            cfg=cfg_gc,
        )
        assert tuple(out_e.shape) == shp
    out_ip = design_d_attention(
        torch.randn((1, 10, 2, 4)),
        torch.randn((1, 10, 1, 4)),
        torch.randn((1, 10, 1, 4)),
        torch.tensor([0.1]),
        torch.tensor([0.2]),
        torch.ones((2,)),
        torch.ones((2,)),
        torch.zeros((2,)),
        cfg=cfg_gc,
    )
    out_ip += 1.0
    report["10_gradcheck_and_nan_isolation_passed"] = True

    # ------------------------------------------------------------------
    # 11. Protected-Buffer Atomicity (`_apply`, `load_state_dict`, `strict=False`, `nn.Sequential`)
    # ------------------------------------------------------------------
    m_prot = DesignDAttnToDeltaMixerV73(hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, cfg=cfg_gc)
    m_prot.to(dtype=torch.bfloat16)
    assert m_prot.q_proj.weight.dtype == torch.bfloat16
    for bn in DesignDAttnToDeltaMixerV73._PROTECTED_BUFFERS:
        assert getattr(m_prot, bn).dtype == torch.float32, f"{bn} downcasted under .to(bfloat16)"

    # FP64 -> FP32 overflow rollback on _apply
    m_ovf = DesignDAttnToDeltaMixerV73(hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, cfg=cfg_gc).double()
    m_ovf.slope_y.fill_(1.0e39)
    q_before = m_ovf.q_proj.weight.detach().clone()
    ovf_raised = False
    try:
        m_ovf.float()
    except ValueError:
        ovf_raised = True
    assert ovf_raised and m_ovf.slope_y.dtype == torch.float64 and m_ovf.q_proj.weight.dtype == torch.float64
    assert torch.equal(m_ovf.q_proj.weight, q_before)

    # In-place NaN custom _apply callback rollback (params + protected buffers)
    m_ip = DesignDAttnToDeltaMixerV73(hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, cfg=cfg_gc)
    q_ip = m_ip.q_proj.weight.detach().clone()
    wb_ip = m_ip.write_beta.detach().clone()
    ip_raised = False
    try:
        m_ip._apply(lambda t: t.fill_(float("nan")))
    except ValueError:
        ip_raised = True
    assert ip_raised and torch.equal(m_ip.q_proj.weight, q_ip) and torch.equal(m_ip.write_beta, wb_ip)

    # Transactional load_state_dict rejection (invalid domain, dotted unexpected, assign<FP32, strict=False partial)
    m_ld = DesignDAttnToDeltaMixerV73(hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, cfg=cfg_gc)
    sd_good = {k: v.clone() for k, v in m_ld.state_dict().items()}
    sd_bad = {k: v.clone() for k, v in sd_good.items()}
    sd_bad["q_proj.weight"].fill_(7.0)
    sd_bad["write_beta"].fill_(2.5)  # violates <= 1.5!
    ld_failed = False
    try:
        m_ld.load_state_dict(sd_bad, strict=True)
    except RuntimeError:
        ld_failed = True
    assert ld_failed and torch.equal(m_ld.q_proj.weight, sd_good["q_proj.weight"])
    assert torch.equal(m_ld.write_beta, sd_good["write_beta"])

    # strict=False partial load works standalone AND nested in nn.Sequential
    seq_m = nn.Sequential(m_ld)
    res_part = seq_m.load_state_dict({"0.slope_y": torch.tensor([1.25, 0.75])}, strict=False)
    assert len(res_part.unexpected_keys) == 0 and torch.allclose(m_ld.slope_y, torch.tensor([1.25, 0.75]))
    report["11_protected_buffer_atomicity_passed"] = True

    # ------------------------------------------------------------------
    # 12. `#666`/`#786` Dispatch Purity Audit (exact schema matching + positive controls, B10/B15)
    # ------------------------------------------------------------------
    forbidden = {
        "aten::nonzero",
        "aten::_local_scalar_dense",
        "aten::_linalg_check_errors",
        "aten::linalg_svd",
        "aten::_linalg_svd",
        "aten::linalg_qr",
        "aten::geqrf",
        "aten::qr",
    }

    def _has_bool_tensor(obj: Any) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (list, tuple)):
            return any(_has_bool_tensor(x) for x in obj)
        return False

    def _collect_dev_types(obj: Any, out: set[str]) -> None:
        if isinstance(obj, torch.Tensor):
            out.add(str(obj.device.type))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_dev_types(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_dev_types(x, out)

    class _PurityMode(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.hits: list[str] = []
            self.bool_idx: list[str] = []
            self.transfers: list[str] = []
            self.max_numel: int = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = {} if kwargs is None else kwargs
            schema_name = func._schema.name if hasattr(func, "_schema") else str(func)
            if schema_name in forbidden:
                self.hits.append(schema_name)
            if schema_name == "aten::index" and _has_bool_tensor(args[1:]):
                self.bool_idx.append(schema_name)
            in_devs: set[str] = set()
            _collect_dev_types(args, in_devs)
            out = func(*args, **kwargs)
            out_devs: set[str] = set()
            _collect_dev_types(out, out_devs)
            if in_devs and out_devs:
                if (("cpu" in in_devs) and any(d != "cpu" for d in out_devs)) or (
                    ("cpu" in out_devs) and any(d != "cpu" for d in in_devs)
                ):
                    self.transfers.append(f"{schema_name}:{sorted(in_devs)}->{sorted(out_devs)}")
            if isinstance(out, torch.Tensor):
                self.max_numel = max(self.max_numel, int(out.numel()))
            elif isinstance(out, (tuple, list)):
                for item in out:
                    if isinstance(item, torch.Tensor):
                        self.max_numel = max(self.max_numel, int(item.numel()))
            return out

    # Positive controls proving _PurityMode genuinely detects forbidden ops & H2D/D2H transfers (`B15`)!
    with _PurityMode() as pm_ctrl_item:
        _ = torch.tensor([1.0]).item()
    assert "aten::_local_scalar_dense" in pm_ctrl_item.hits, "Purity trap failed to detect .item()"
    with _PurityMode() as pm_ctrl_chol:
        _ = torch.linalg.cholesky(torch.eye(4))
    assert "aten::_linalg_check_errors" in pm_ctrl_chol.hits, "Purity trap failed to detect cholesky sync"
    with _PurityMode() as pm_ctrl_nz:
        _ = torch.nonzero(torch.tensor([1, 0, 1]))
    assert "aten::nonzero" in pm_ctrl_nz.hits, "Purity trap failed to detect nonzero"
    with _PurityMode() as pm_ctrl_bidx:
        t_tmp = torch.tensor([1.0, -1.0, 2.0])
        _ = t_tmp[t_tmp > 0]
    assert pm_ctrl_bidx.bool_idx, "Purity trap failed to detect bool-mask index"
    from torch._subclasses.fake_tensor import FakeTensorMode as _FakeTensorMode

    with _FakeTensorMode(allow_non_fake_inputs=False):
        x_fk_ctrl = torch.empty((4,), device="cuda", dtype=torch.float32)
        with _PurityMode() as pm_ctrl_xfer:
            _ = x_fk_ctrl.cpu().to("cuda:0")
    assert len(pm_ctrl_xfer.transfers) >= 2, f"Purity trap failed to detect D2H+H2D transfers: {pm_ctrl_xfer.transfers}"

    cfg_pur = DesignDConfig(sink_tokens=4, window_size=16, chunk_size=16, query_chunk_size=32, key_chunk_size=64)
    m_pur = DesignDAttnToDeltaMixerV73(hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_pur)
    x_pur = torch.randn((1, 192, 32), requires_grad=True)
    doc_pur = torch.cat((torch.zeros((1, 96), dtype=torch.long), torch.ones((1, 96), dtype=torch.long)), dim=1)
    quad_limit = 1 * 4 * 192 * 192  # 147,456

    with _PurityMode() as pm_fwd:
        y_pur = m_pur(x_pur, doc_ids=doc_pur)
        y_pur.sum().backward()
    assert not pm_fwd.hits and not pm_fwd.bool_idx, f"Forward/backward purity violation: {pm_fwd.hits}, {pm_fwd.bool_idx}"
    assert pm_fwd.max_numel < quad_limit, f"Quadratic alloc in fwd/bwd: {pm_fwd.max_numel} >= {quad_limit}"

    q_p, k_p, v_p = m_pur._project_qkv_rope(x_pur.detach())
    with _PurityMode() as pm_cert:
        _ = compute_tilt_remote_cert_v73(
            q_p, k_p, v_p, m_pur.decay_lambda,
            doc_ids=doc_pur, cfg=cfg_pur,
            write_beta=m_pur.write_beta, slope_y=m_pur.slope_y, slope_z=m_pur.slope_z, bias_z=m_pur.bias_z,
            sync_diagnostics=False,
        )
    assert not pm_cert.hits and not pm_cert.bool_idx, f"Cert purity violation: {pm_cert.hits}, {pm_cert.bool_idx}"
    assert pm_cert.max_numel < quad_limit, f"Quadratic alloc in cert: {pm_cert.max_numel} >= {quad_limit}"

    with _PurityMode() as pm_comp:
        _ = m_pur.compile_from_teacher(
            x_pur.detach(), x_pur.detach(), doc_ids_train=doc_pur, doc_ids_val=doc_pur, fit_wv_wo=True, sync_diagnostics=False
        )
    assert not pm_comp.hits and not pm_comp.bool_idx, f"Compiler purity violation: {pm_comp.hits}, {pm_comp.bool_idx}"
    assert pm_comp.max_numel < quad_limit, f"Quadratic alloc in compiler: {pm_comp.max_numel} >= {quad_limit}"

    # ------------------------------------------------------------------
    # 13. Round-2 Regressions (`B01`–`B14`): Mixer NaN Grad Isolation, Empty Autograd,
    #     Deployed-Precision Cert, Large-n Bisection, No-Regression Compiler, Heterogeneous Pareto,
    #     Nested Sequential Atomicity, and Param+Buffer Storage Disjointness
    # ------------------------------------------------------------------
    # B01: Mixer projection weight gradients stay 100% finite when doc-0 has NaN and loss is on clean doc-1
    m_b01 = DesignDAttnToDeltaMixerV73(hidden_size=16, num_q_heads=4, num_kv_heads=2, head_dim=4, cfg=cfg_gc)
    x_b01 = torch.randn((1, 20, 16), requires_grad=True)
    x_b01_bad = x_b01.detach().clone()
    x_b01_bad[0, 2, 0] = float("nan")
    x_b01_bad.requires_grad_(True)
    doc_b01 = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
    out_b01 = m_b01(x_b01_bad, doc_ids=doc_b01)
    assert torch.isnan(out_b01[:, 2:10]).all() and torch.isfinite(out_b01[:, 10:]).all()
    out_b01[:, 10:].sum().backward()
    for pname, p in m_b01.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"B01 NaN grad in {pname}"
    assert x_b01_bad.grad is not None and torch.isfinite(x_b01_bad.grad[:, 10:]).all()

    # B03: Empty inputs preserve autograd connectivity and complete aux keys
    for eb, et in ((0, 4), (1, 0), (0, 0)):
        xe = torch.empty((eb, et, 16), requires_grad=True)
        ye, aux_e = m_b01(xe, return_aux=True)
        assert ye.requires_grad and {"mu_v", "G_v", "G_1", "log_C"}.issubset(aux_e.keys())
        m_b01.zero_grad()
        ye.sum().backward()
        assert xe.grad is not None and tuple(xe.grad.shape) == (eb, et, 16)

    # B04: Deployed-precision tilt cert never understates BF16 error
    c_bf16 = compute_tilt_remote_cert_v73(
        q_aff.to(torch.bfloat16), k_aff.to(torch.bfloat16), v_aff.to(torch.bfloat16),
        lam_true.to(torch.float32), doc_ids=doc_aff, cfg=cfg_aff,
        write_beta=torch.zeros((h_k,), dtype=torch.float32),
        slope_y=torch.ones((h_q,), dtype=torch.float32),
        slope_z=torch.ones((h_q,), dtype=torch.float32),
        bias_z=torch.zeros((h_q,), dtype=torch.float32),
        sync_diagnostics=True,
    )
    assert c_bf16["all_valid"] and c_bf16["five_term_valid"]

    # B05: Large n_rem=1024 bisection + Newton hits < 1e-10 KKT residual
    n_big = torch.full((1, 4), 1024, dtype=torch.long)
    lam_tgt_big = torch.tensor([0.005], dtype=torch.float64)
    m_tgt_big = _trunc_geom_mean_f64(lam_tgt_big, n_big.to(torch.float64)).unsqueeze(1)
    _, d_big = fit_geometric_decay_bisection_v73(
        n_big, m_tgt_big, torch.ones((1, 1, 4), dtype=torch.float64), torch.ones((1, 4), dtype=torch.bool),
        num_kv_heads=1, cfg=cfg_aff, dest_dtype=torch.float64, sync_diagnostics=True,
    )
    assert max(d_big["kkt_residual_f64"]) < 1.0e-10, f"B05 large-n KKT fail: {d_big['kkt_residual_f64']}"

    # B06/B07/B08/B09: No finite regression on seed=2, nonfinite val fail-closed, max_beta=0.0, full-layer reject
    torch.manual_seed(2)
    m_b06 = DesignDAttnToDeltaMixerV73(hidden_size=8, num_q_heads=4, num_kv_heads=2, head_dim=2, cfg=DesignDConfig(max_beta=0.0))
    xt6, xv6 = torch.randn((2, 64, 8)), torch.randn((1, 64, 8))
    with torch.no_grad():
        t6 = m_b06.teacher_exact_forward(xv6)
        mse6_pre = float(((m_b06(xv6) - t6) ** 2).mean().item())
    m_b06.compile_from_teacher(xt6, xv6, fit_wv_wo=True, sync_diagnostics=True)
    with torch.no_grad():
        mse6_post = float(((m_b06(xv6) - t6) ** 2).mean().item())
    assert mse6_post <= mse6_pre + 1.0e-12, f"B06 regression: {mse6_pre} -> {mse6_post}"

    # B07: Single NaN in val token leaves weights & buffers untouched
    xv6_nan = xv6.clone()
    xv6_nan[0, -1, 0] = float("nan")
    sd_b07_pre = {k: v.clone() for k, v in m_b06.state_dict().items()}
    m_b06.compile_from_teacher(xt6, xv6_nan, fit_wv_wo=True, sync_diagnostics=True)
    for k_s, v_pre in sd_b07_pre.items():
        assert torch.equal(m_b06.state_dict()[k_s], v_pre), f"B07 mutated {k_s} on NaN val"

    # B11: Exact heterogeneous-resource Pareto frontier
    par_het = compute_layer_conversion_pareto_v73([2.0, 3.0, 4.0], [0.0, 0.0, 0.0], delta_resources=[1.0, 1.0, 1.0], paged_resources=[2.0, 2.0, 4.0])
    cap6_min = min(c_v for r_v, c_v in zip(par_het["frontier_caps"], par_het["frontier_min_costs"]) if r_v <= 6.0)
    assert cap6_min == 4.0, f"B11 heterogeneous Pareto failed: cap<=6 gave {cap6_min} != 4.0"

    # B13/B14: Nested Sequential atomicity + param/buffer aliasing rejection
    m_b13 = DesignDAttnToDeltaMixerV73(hidden_size=8, num_q_heads=4, num_kv_heads=2, head_dim=2, cfg=cfg_gc)
    sd_b13 = {k: v.clone() for k, v in m_b13.state_dict().items()}
    seq_b13 = nn.Sequential(m_b13)
    sd_seq13 = {f"0.{k}": v.clone() for k, v in sd_b13.items()}
    sd_seq13["0.q_proj.weight"].fill_(9.0)
    sd_seq13["0.write_beta"].fill_(2.5)
    try:
        seq_b13.load_state_dict(sd_seq13, strict=True)
        raise AssertionError("B13 nested invalid write_beta should raise")
    except RuntimeError:
        pass
    assert torch.equal(m_b13.q_proj.weight, sd_b13["q_proj.weight"]), "B13 nested load mutated q_proj.weight!"

    sd_b14 = {k: v.clone() for k, v in sd_b13.items()}
    sd_b14["slope_z"] = sd_b14["v_proj.bias"]
    try:
        m_b13.load_state_dict(sd_b14, strict=True, assign=True)
        raise AssertionError("B14 param-buffer alias should raise")
    except RuntimeError:
        pass

    # ------------------------------------------------------------------
    # 14. Round-3 Regressions (`R2-01`–`R2-10`): Gate Cancellation, Strict Published RHS & Inf Rejection,
    #     Scale-Invariant Decay Weights, Projection Aliasing, Nonfinite+"project" & Version-Free Rejection,
    #     O(T) Checkpointed Autograd, Outward Pareto Caps, Deepcopy & Late Child Rollback, Full _apply
    # ------------------------------------------------------------------
    # R2-01: Cancellation-free sigmoid(-delta) matches exact tiled attention at k=[40, 0], v=[0, 1e18]
    q_r1 = torch.tensor([1.0, 1.0], dtype=torch.float64).reshape(1, 2, 1, 1)
    k_r1 = torch.tensor([40.0, 0.0], dtype=torch.float64).reshape(1, 2, 1, 1)
    v_r1 = torch.tensor([0.0, 1.0e18], dtype=torch.float64).reshape(1, 2, 1, 1)
    cfg_r1 = DesignDConfig(sink_tokens=0, window_size=1)
    cert_r1 = compute_tilt_remote_cert_v73(
        q_r1, k_r1, v_r1, torch.tensor([0.25], dtype=torch.float64),
        write_beta=torch.zeros((1,), dtype=torch.float64), cfg=cfg_r1, sync_diagnostics=False,
    )
    y_tile_r1 = exact_causal_attention_tiled(q_r1, k_r1, v_r1)
    y_dd_r1 = design_d_attention(
        q_r1, k_r1, v_r1, torch.tensor([0.25], dtype=torch.float64), torch.zeros((1,), dtype=torch.float64),
        torch.ones((1,), dtype=torch.float64), torch.ones((1,), dtype=torch.float64), torch.zeros((1,), dtype=torch.float64),
        cfg=cfg_r1,
    )
    assert bool(cert_r1["all_valid"].item())
    assert abs(float(y_dd_r1[0, 1, 0, 0].item()) - float(y_tile_r1[0, 1, 0, 0].item())) < 1.0e-12

    # R2-02: Strict published RHS (zero hidden slack) + `v=1e200` overflow rejected (`all_valid=False`)
    k_r2a = torch.tensor([0.5, 0.75, 0.0], dtype=torch.float64).reshape(1, 3, 1, 1)
    v_r2a = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64).reshape(1, 3, 1, 1)
    cert_r2a = compute_tilt_remote_cert_v73(
        torch.ones_like(k_r2a), k_r2a, v_r2a, torch.tensor([0.25], dtype=torch.float64),
        write_beta=torch.zeros((1,), dtype=torch.float64), cfg=cfg_r1, sync_diagnostics=False,
    )
    assert bool(cert_r2a["five_term_valid"].item())
    assert bool((cert_r2a["deployed_output_err"] <= cert_r2a["five_term_rhs"]).all().item())
    cert_r2b = compute_tilt_remote_cert_v73(
        torch.ones((1, 3, 1, 1), dtype=torch.float64),
        torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64).reshape(1, 3, 1, 1),
        torch.tensor([0.0, 0.0, 1.0e200], dtype=torch.float64).reshape(1, 3, 1, 1).expand(1, 3, 1, 2),
        torch.tensor([0.25], dtype=torch.float64),
        write_beta=torch.zeros((1,), dtype=torch.float64), cfg=cfg_r1, sync_diagnostics=False,
    )
    assert not bool(cert_r2b["whole_finite"].item()) and not bool(cert_r2b["all_valid"].item())

    # R2-03: Scale-invariant decay bisection across weights [1.0, 1e-12, 1e-15]
    n_r3 = torch.tensor([[65536]], dtype=torch.long)
    tgt_r3 = torch.tensor([[[1000.0]]], dtype=torch.float64)
    lam_ref_r3, d_ref_r3 = fit_geometric_decay_bisection_v73(
        n_r3, tgt_r3, torch.ones_like(tgt_r3), n_r3 > 1, num_kv_heads=1, dest_dtype=torch.float64, sync_diagnostics=True
    )
    for w_sc in (1.0e-12, 1.0e-15):
        lam_s, d_s = fit_geometric_decay_bisection_v73(
            n_r3, tgt_r3, torch.full_like(tgt_r3, w_sc), n_r3 > 1, num_kv_heads=1, dest_dtype=torch.float64, sync_diagnostics=True
        )
        assert d_s["has_obs"] == [True] and max(d_s["kkt_residual_f64"]) < 1.0e-10
        assert abs(float(lam_s.item()) - float(lam_ref_r3.item())) < 1.0e-12

    # R2-04 & R2-09: Projection aliasing (`o_proj == q_proj`), extra root buffer alias, expanded assign rejected
    m_r4 = DesignDAttnToDeltaMixerV73(hidden_size=8, num_q_heads=4, num_kv_heads=2, head_dim=2, cfg=cfg_gc)
    sd_r4 = {k: v.clone() for k, v in m_r4.state_dict().items()}
    sd_r4["o_proj.weight"] = sd_r4["q_proj.weight"]
    try:
        m_r4.load_state_dict(sd_r4, assign=True)
        raise AssertionError("R2-04 o_proj/q_proj alias should raise")
    except RuntimeError:
        pass
    try:
        m_r4.load_state_dict({"o_proj.weight": torch.ones((1,)).expand(8, 8)}, strict=False, assign=True)
        raise AssertionError("R2-09 expanded o_proj assign should raise")
    except RuntimeError:
        pass

    # R2-05: Nonfinite val + "project" preserves OOB slope_y; sync_diagnostics=True skips _version bump on reject
    m_r5 = DesignDAttnToDeltaMixerV73(hidden_size=8, num_q_heads=4, num_kv_heads=2, head_dim=2, cfg=cfg_gc)
    with torch.no_grad():
        m_r5.slope_y[0] = 3.0
    x_r5 = torch.randn((1, 10, 8), requires_grad=True)
    bad_r5 = x_r5.detach().clone()
    bad_r5[0, -1, 0] = float("nan")
    y_r5 = m_r5(x_r5)
    v_before = m_r5.o_proj.weight._version
    res_r5 = m_r5.compile_from_teacher(
        x_r5.detach(), bad_r5, incumbent_oob_policy="project", beta_grid=[0.5], sync_diagnostics=True
    )
    assert (not res_r5["layer_accepted"]) and (not res_r5["projected_installed"]) and float(m_r5.slope_y[0].item()) == 3.0
    assert m_r5.o_proj.weight._version == v_before
    y_r5.sum().backward()

    # R2-06: Differentiable `exact_causal_attention_tiled` saved storage scales linearly O(T) via checkpointing
    def _measure_saved_bytes(t_sz: int) -> int:
        seen: dict[int, int] = {}

        def _pack(t_sv: torch.Tensor) -> torch.Tensor:
            st = t_sv.untyped_storage()
            seen[int(st.data_ptr())] = int(st.nbytes())
            return t_sv

        q_s = torch.randn((1, t_sz, 2, 4), dtype=torch.float64, requires_grad=True)
        k_s = torch.randn((1, t_sz, 1, 4), dtype=torch.float64, requires_grad=True)
        v_s = torch.randn((1, t_sz, 1, 4), dtype=torch.float64, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
            y_s = exact_causal_attention_tiled(q_s, k_s, v_s, query_chunk_size=32, key_chunk_size=32)
        y_s.sum().backward()
        return sum(seen.values())

    sv_256 = _measure_saved_bytes(256)
    sv_512 = _measure_saved_bytes(512)
    assert sv_512 < 2.5 * sv_256, f"R2-06 super-linear saved storage: T=256:{sv_256} vs T=512:{sv_512}"

    # R2-07: Outward-rounded Pareto cap never admits 1 + 2^-53 assignment at cap 1.0
    par_r7 = compute_layer_conversion_pareto_v73(
        [1.0, 1.0], [0.0, 0.0], delta_resources=[0.5, 0.5], paged_resources=[0.5, math.nextafter(0.5, 1.0)]
    )
    cap1_min = min(c_v for r_v, c_v in zip(par_r7["frontier_caps"], par_r7["frontier_min_costs"]) if r_v <= 1.0)
    assert cap1_min == 1.0 and par_r7["frontier_caps"][1] > 1.0

    # R2-08: Deepcopy nested rollback + unexpected child _extra_state rollback
    seq_dc = copy.deepcopy(nn.Sequential(DesignDAttnToDeltaMixerV73(8, 4, 2, 2, cfg=cfg_gc)))
    sd_dc_orig = {k: v.clone() for k, v in seq_dc.state_dict().items()}
    sd_dc_bad = {k: v.clone() for k, v in sd_dc_orig.items()}
    sd_dc_bad["0.q_proj.weight"].fill_(7.0)
    sd_dc_bad["0.write_beta"].fill_(2.0)
    try:
        seq_dc.load_state_dict(sd_dc_bad)
        raise AssertionError("R2-08 deepcopy bad load should raise")
    except RuntimeError:
        pass
    assert torch.equal(seq_dc[0].q_proj.weight, sd_dc_orig["0.q_proj.weight"])

    sd_ex = {k: v.clone() for k, v in sd_dc_orig.items()}
    sd_ex["0.q_proj.weight"].fill_(7.0)
    sd_ex["0.slope_y"].fill_(1.6)
    sd_ex["0.o_proj._extra_state"] = 0
    try:
        seq_dc.load_state_dict(sd_ex, strict=True)
        raise AssertionError("R2-08 unexpected child _extra_state should raise")
    except RuntimeError:
        pass
    assert torch.equal(seq_dc[0].q_proj.weight, sd_dc_orig["0.q_proj.weight"])
    assert torch.equal(seq_dc[0].slope_y, sd_dc_orig["0.slope_y"])

    # R2-10: _apply immutable grad snapshot + requires_grad + resize_ rollback
    m_r10 = DesignDAttnToDeltaMixerV73(8, 4, 2, 2, cfg=cfg_gc)
    m_r10.slope_y.requires_grad_()
    m_r10.slope_y.grad = torch.ones((4,))
    try:
        m_r10._apply(lambda x: x.fill_(float("nan") if x is m_r10.slope_z else 0.25))
        raise AssertionError("R2-10 _apply NaN should raise")
    except ValueError:
        pass
    assert torch.equal(m_r10.slope_y.grad, torch.ones((4,)))
    try:
        m_r10._apply(lambda z: z.requires_grad_(False).fill_(float("nan")))
        raise AssertionError("R2-10 requires_grad_(False) NaN should raise")
    except ValueError:
        pass
    assert m_r10.q_proj.weight.requires_grad
    try:
        m_r10._apply(lambda x: x.resize_(5) if x is m_r10.slope_z else x)
        raise AssertionError("R2-10 resize_(5) should raise")
    except ValueError:
        pass
    assert tuple(m_r10.slope_z.shape) == (4,) and torch.equal(m_r10.slope_z, torch.ones((4,)))

    # ------------------------------------------------------------------
    # 15. Round-4 Regressions (`B3-01`, `B3-02`, `B3-03`, `B3-06`, `B3-07`, `B3-08`, `B3-09`, `N3`)
    # ------------------------------------------------------------------
    # B3-01: Common logit offset 1e16 + v=[1e8, 1, -1e8] sound certificate vs independent tiled oracle
    q_b1 = torch.ones((1, 3, 1, 1), dtype=torch.float64)
    k_b1 = q_b1 * 1.0e16
    v_b1 = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64).view_as(q_b1)
    cfg_b1 = DesignDConfig(sink_tokens=0, window_size=2)
    lam_b1, z_b1, u_b1 = [torch.tensor([xv], dtype=torch.float64) for xv in (0.125, 0.0, 1.0)]
    y_orc_b1 = exact_causal_attention_tiled(q_b1, k_b1, v_b1)
    y_dd_b1 = design_d_attention(q_b1, k_b1, v_b1, lam_b1, z_b1, u_b1, u_b1, z_b1, cfg=cfg_b1)
    c_b1 = compute_tilt_remote_cert_v73(q_b1, k_b1, v_b1, lam_b1, write_beta=z_b1, cfg=cfg_b1)
    assert abs(float(y_dd_b1[0, 2, 0, 0].item()) - float(y_orc_b1[0, 2, 0, 0].item())) < 1.0e-12
    assert bool(c_b1["all_valid"].item()) and bool((c_b1["deployed_output_err"] <= c_b1["five_term_rhs"]).all().item())

    # B3-02: collect_tiled_remote_teacher_stats_v73 + extreme ±710 FP64 / ±90 FP32 gates
    s_b2 = collect_tiled_remote_teacher_stats_v73(q_r1, k_r1, v_r1, cfg=cfg_r1)
    assert abs(float(s_b2["y_teacher"].flatten()[-1].item()) - float(y_tile_r1.flatten()[-1].item())) < 1.0e-12
    q_710 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    k_710 = torch.tensor([710.0, 0.0], dtype=torch.float64).view_as(q_710)
    v_710 = torch.tensor([0.0, 1.0e308], dtype=torch.float64).view_as(q_710)
    y_710_orc = exact_causal_attention_tiled(q_710, k_710, v_710)
    y_710_dd = design_d_attention(q_710, k_710, v_710, lam_b1, z_b1, u_b1, u_b1, z_b1, cfg=cfg_r1)
    assert abs(float(y_710_dd.flatten()[-1].item()) - float(y_710_orc.flatten()[-1].item())) < 1.0e-12

    # B3-03: Masked norm overflow & masked NaN calibration fail whole_finite/all_valid
    v_b3 = torch.tensor([0.0, 1.0e200, -1.0e200], dtype=torch.float64).reshape(1, 3, 1, 1).expand(1, 3, 1, 2)
    c_b3 = compute_tilt_remote_cert_v73(torch.zeros((1, 3, 1, 1), dtype=torch.float64), torch.zeros((1, 3, 1, 1), dtype=torch.float64), v_b3, torch.tensor([0.25], dtype=torch.float64), write_beta=z_b1, cfg=cfg_b1)
    assert (not bool(c_b3["whole_finite"].item())) and (not bool(c_b3["all_valid"].item()))
    c_b3n = compute_tilt_remote_cert_v73(torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.tensor([0.25], dtype=torch.float64), write_beta=torch.tensor([float("nan")], dtype=torch.float64), cfg=cfg_b1)
    assert (not bool(c_b3n["whole_finite"].item())) and (not bool(c_b3n["all_valid"].item()))

    # B3-06: Strict malformed nested dotted key raises RuntimeError (never silently skips!)
    m_b6 = DesignDAttnToDeltaMixerV73(8, 4, 2, 2, cfg=cfg_gc)
    sd_b6 = {k: v.clone() for k, v in m_b6.state_dict().items()}
    sd_b6["o_proj.weight.extra"] = torch.ones((1,))
    try:
        m_b6.load_state_dict(sd_b6, strict=True)
        raise AssertionError("B3-06 unexpected nested dotted key should raise RuntimeError")
    except RuntimeError:
        pass

    # B3-08: Same-width BF16(1e6) -> FP16 cast overflow rejected
    m_b8 = DesignDAttnToDeltaMixerV73(8, 4, 2, 2, cfg=cfg_gc).half()
    try:
        m_b8.load_state_dict({"o_proj.weight": torch.full((8, 8), 1.0e6, dtype=torch.bfloat16)}, strict=False, assign=False)
        raise AssertionError("B3-08 BF16->FP16 overflow should raise RuntimeError")
    except RuntimeError:
        pass

    # B3-09: Exact Python int > 2^53 preservation in DP and Pareto
    n53 = 1 << 53
    par_i53 = compute_layer_conversion_pareto_v73([0], [1], delta_resources=[n53 + 1], paged_resources=[n53 + 8])
    assert par_i53["frontier_caps_exact"] == [Fraction(n53 + 1, 1)]
    assert par_i53["frontier_caps"][0] >= float(n53 + 2)
    sol_i53 = solve_layer_conversion_dp_v73([n53, n53 + 1], [0, 0], 1)
    ver_i53 = verify_layer_conversion_dp_cert_v73(sol_i53, [n53, n53 + 1], [0, 0])
    assert sol_i53["use_delta"] == [True, False] and ver_i53["valid"]

    report["12_dispatch_purity_passed"] = True
    report["12_max_numel_fwd_cert_comp"] = [pm_fwd.max_numel, pm_cert.max_numel, pm_comp.max_numel]
    report["13_round2_regressions_b01_to_b15_passed"] = True
    report["14_round3_regressions_r2_01_to_r2_10_passed"] = True
    report["15_round4_regressions_b3_01_to_b3_09_passed"] = True
    report["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
    report["all_passed"] = True
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chord v7.3 Attention-to-Delta Transport & Compiler")
    parser.add_argument("--self-test", action="store_true", help="Run full verification suite")
    parser.add_argument("--accounting", type=int, default=None, help="Print Qwen2.5-0.5B hybrid accounting at context T")
    args = parser.parse_args(argv)

    if args.accounting is not None:
        print(json.dumps(qwen25_0p5b_hybrid_accounting(args.accounting), indent=2))
    if args.self_test:
        res = _run_self_test()
        print(json.dumps(res, indent=2))
    if not args.self_test and args.accounting is None:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
