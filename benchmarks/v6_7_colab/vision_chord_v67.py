# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Strictly O(P) Bidirectional Vision Encoder (`ChordVisionV67`) &
Unified 3-Tier Adaptive Visual Memory Hierarchy (`Adaptive3TierVisualMemory`).

Directly implements the Lean 4 verified specifications in
`Chord/ATGVisionAndUnifiedOptV67.lean` (Part II — Workstream B):

  1. `NormalizedBiExpScan2D`: Boundary-corrected normalized bidirectional separable
     exponential 2D scan `A_H(rho_y) kron A_W(rho_x)` with exact finite mass
     `Z_i = (1 + rho - rho^{i+1} - rho^{n-i}) / (1 - rho)`:
       - Exact unit BIBO gain (`||A_2D x||_inf <= ||x||_inf`, `A_2D 1 = 1`; Lean `axial2D_bibo_exact`).
       - Exact full spatial rank `H * W = P` (Lean `axial2D_full_rank`, `expLineKernel_det`).
       - Strictly O(P) forward & exact transpose backward (`A_n(rho)^T g = T_n (D_n^{-1} g)`),
         attaining the exact nearest-neighbor linear communication lower bound
         `4 H W - 2 (H + W)` (Lean `axial_linear_communication_optimal`).
       - Optional fused CUDA O(P) kernel (`_load_biexp_cuda_ext`) for zero Python loop overhead.
  2. `ChordVisionBlockV67` (V7 Reference Block):
       - Stage A+B: Parameter-free unit RMSNorm -> depthwise 3x3 + 5x5 conjunctive 2D conv
         (`depthwise2D_linf_le`, `conjunctive2D_linf_le`) + optional 4x4 tile mean `B_4`
         (`tileMean_selfAdjoint`, `tileMean_idempotent`) + `NormalizedBiExpScan2D`.
       - Stage C: Bidirectional `P <-> S` summary relay (`O(P * S)` MACs, 8 Clos-3 maps).
       - Stage D: Shared Clos-3 SwiGLU FFN (`9` Clos-3 maps) applied to both patches & summaries.
       - Exact parameter count: `17 * C + 34 * d_v = 73,984` at `d_v=128 (a=8, b=16, C=4096)`
         matching Lean `visual_structured_block_params` & `v67_chart_visual_block_witness`.
  3. `ChordVisionStemV67`:
       - Exact stem parameter count: `172,032` at `L_v=2, max_grid=32, S=8, d_v=128, d_rail=256`
         matching Lean `v67VisionStemParams` & `v67_chart_architecture_witness` (`-67.94%` vs
         v6.6 dense `BidirectionalVisionStemV66` `536,576`).
       - Permanent hard-box projection on `rail_norm.weight` (`[-0.04, 0.04]` -> `200x` Q30 headroom,
         matching Lean `vision_rail_gain_initial_pack` & `vision_checked_stack_refinement`).
       - Optional 8D centered-simplex spatial tile addressing (`u_r (+) u_c / sqrt(2)`, exact
         cosine margins `{1, 1/3, -1/3}`, `97.14%` target-cell mass at `tau=8`; Lean `chart_simplex_mass`).
  4. `Adaptive3TierVisualMemory`:
       - Composes **Tier 0 (Global Summary)** -> **Tier 1 (independent `V8` coarse spatial keys
         `k_V8` with cross-tier discrepancy radii `delta_c`)** -> **Tier 2 (`V7` fine contextual
         patches `k_V7`)** via computable greedy refinement against ONE common exact `V7` target
         (`cross_tier_v8_to_v7_discrepancy_cert`, `refineVisualTiles_terminates`,
         `visual_hierarchy_adaptive_refinement`).
"""
from __future__ import annotations

import argparse
import collections.abc as _abc
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
for _d in (V61_DIR, V66_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_dense as md  # noqa: E402
import models_chord_v62 as v62  # noqa: E402


def _autocast_disabled(device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=False)


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit RMSNorm `x / sqrt(mean(x^2) + eps)` via fused native `F.rms_norm` (FP32 precision; closes B8)."""
    with _autocast_disabled(x.device):
        if x.dtype == torch.float64:
            return F.rms_norm(x.float(), (x.size(-1),), None, float(eps)).to(x.dtype)
        return F.rms_norm(x, (x.size(-1),), None, float(eps))


def inward_box_bounds(lo: float, hi: float, dtype: torch.dtype) -> tuple[float, float]:
    """Return inward-rounded representable endpoints `(lo_in, hi_in)` in `dtype` with `lo <= lo_in <= hi_in <= hi`.

    Prevents FP16/BF16 upward cast overshoot (e.g., `float16(0.04) = 0.0400085 > 0.04`).
    """
    lo_f, hi_f = float(lo), float(hi)
    if (not math.isfinite(lo_f)) or (not math.isfinite(hi_f)) or lo_f > hi_f:
        raise ValueError(f"Invalid box bounds ({lo_f}, {hi_f})")
    if dtype == torch.float64:
        return lo_f, hi_f
    finfo = torch.finfo(dtype)
    if hi_f < -float(finfo.max) or lo_f > float(finfo.max):
        raise ValueError(f"Box bounds ({lo_f}, {hi_f}) lie outside representable range of {dtype}")
    lo_clamped = max(lo_f, -float(finfo.max))
    hi_clamped = min(hi_f, float(finfo.max))
    t_lo = torch.tensor(lo_clamped, dtype=dtype, device="cpu")
    if float(t_lo.item()) < lo_f:
        t_lo = torch.nextafter(t_lo, torch.tensor(float("inf"), dtype=dtype, device="cpu"))
    t_hi = torch.tensor(hi_clamped, dtype=dtype, device="cpu")
    if float(t_hi.item()) > hi_f:
        t_hi = torch.nextafter(t_hi, torch.tensor(float("-inf"), dtype=dtype, device="cpu"))
    lo_in = float(t_lo.item())
    hi_in = float(t_hi.item())
    if (not math.isfinite(lo_in)) or (not math.isfinite(hi_in)) or lo_in > hi_in or lo_in < lo_f or hi_in > hi_f:
        raise ValueError(f"No representable value of {dtype} lies inside [{lo_f}, {hi_f}]")
    return lo_in, hi_in


# ---------------- 1. Normalized Bidirectional Separable Exponential 2D Scan ----------------

_BIEXP_CUDA_EXT = None
_BIEXP_CUDA_TRIED = False
_BIEXP_CUDA_ERROR: str | None = None

_BIEXP_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

// Cancellation-free exact positive normalization mass Z_i = 1 + rho * (a_i + a_{W-1-i})
// where a_k = (1 - rho^k) / (1 - rho) = -expm1(k * log1p(-(1 - rho))) / (1 - rho).
// Identical across W <= 1024, W > 1024, forward, and backward; exact 1.0 at W = 1 or rho = 0!
__device__ __forceinline__ float biexp_inv_z(int i, int W, double rho_d, double one_m_rho_d, double log_rho_d) {
    if (rho_d <= 0.0) return 1.0f;
    double a_l = (i > 0) ? (-expm1(static_cast<double>(i) * log_rho_d) / one_m_rho_d) : 0.0;
    int r_idx = W - 1 - i;
    double a_r = (r_idx > 0) ? (-expm1(static_cast<double>(r_idx) * log_rho_d) / one_m_rho_d) : 0.0;
    double z = 1.0 + rho_d * (a_l + a_r);
    return static_cast<float>(1.0 / z);
}

// Fused O(P) 1D normalized bidirectional exponential scan along last dim W:
//   input  x: [B, C, L_other, W] float32 contiguous
//   decay  rho: [C] float32 in [0, 1)
//   Grid: (C, min(ceil(B * L_other / 256), 65535)) with 64-bit grid-stride loop over rows so
//   all 256 threads in a CTA share ONE channel `ch` & precompute `invZ_s[0..W-1]` in parallel!
//   Prescales each row by max|x| to prevent intermediate 1/(1-rho) overflow up to FLT_MAX.
__global__ void biexp_1d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ rhos,
    float* __restrict__ y,
    int64_t B, int64_t C, int64_t L_other, int W, int transpose
) {
    __shared__ float invZ_s[1024];

    const int64_t ch = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int64_t total_bl = B * L_other;
    const float rho = rhos[ch];
    const double rho_d = static_cast<double>(rho);
    const double one_m_rho_d = 1.0 - rho_d;
    const double log_rho_d = (rho_d > 0.0 && rho_d < 1.0) ? log1p(-one_m_rho_d) : 0.0;
    const bool use_smem = (W <= 1024);

    if (use_smem && rho > 0.0f) {
        for (int i = tid; i < W; i += blockDim.x) {
            invZ_s[i] = biexp_inv_z(i, W, rho_d, one_m_rho_d, log_rho_d);
        }
        __syncthreads();
    }

    const int64_t stride_bl = static_cast<int64_t>(gridDim.y) * blockDim.x;
    for (int64_t bl = static_cast<int64_t>(blockIdx.y) * blockDim.x + tid; bl < total_bl; bl += stride_bl) {
        const int64_t b = bl / L_other;
        const int64_t lo = bl % L_other;
        const int64_t row = (b * C + ch) * L_other + lo;
        const float* xr = x + row * static_cast<int64_t>(W);
        float* yr = y + row * static_cast<int64_t>(W);

        if (rho <= 0.0f) {
            for (int i = 0; i < W; ++i) yr[i] = xr[i];
            continue;
        }

        // Row max prescale prevents intermediate 1/(1-rho) FP32 overflow on huge finite inputs
        float max_a = 0.0f;
        bool row_fin = true;
        for (int i = 0; i < W; ++i) {
            float xi = xr[i];
            if (!isfinite(xi)) { row_fin = false; break; }
            max_a = fmaxf(max_a, fabsf(xi));
        }
        if (row_fin && max_a == 0.0f) {
            for (int i = 0; i < W; ++i) yr[i] = 0.0f;
            continue;
        }
        const float scale = (row_fin && max_a > 0.0f) ? max_a : 1.0f;

        float acc = 0.0f;
        if (!transpose) {
            for (int i = 0; i < W; ++i) {
                float xs = __fdiv_rn(xr[i], scale);
                acc = xs + rho * acc;
                yr[i] = acc;
            }
            float b_acc = 0.0f;
            if (use_smem) {
                for (int i = W - 1; i >= 0; --i) {
                    float xs = __fdiv_rn(xr[i], scale);
                    b_acc = xs + rho * b_acc;
                    float nv = (yr[i] + b_acc - xs) * invZ_s[i];
                    if (row_fin) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                    yr[i] = nv * scale;
                }
            } else {
                for (int i = W - 1; i >= 0; --i) {
                    float xs = __fdiv_rn(xr[i], scale);
                    b_acc = xs + rho * b_acc;
                    float iz = biexp_inv_z(i, W, rho_d, one_m_rho_d, log_rho_d);
                    float nv = (yr[i] + b_acc - xs) * iz;
                    if (row_fin) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                    yr[i] = nv * scale;
                }
            }
        } else {
            if (use_smem) {
                for (int i = 0; i < W; ++i) {
                    float ui = __fdiv_rn(xr[i], scale) * invZ_s[i];
                    acc = ui + rho * acc;
                    yr[i] = acc;
                }
                float b_acc = 0.0f;
                for (int i = W - 1; i >= 0; --i) {
                    float ui = __fdiv_rn(xr[i], scale) * invZ_s[i];
                    b_acc = ui + rho * b_acc;
                    yr[i] = (yr[i] + b_acc - ui) * scale;
                }
            } else {
                for (int i = 0; i < W; ++i) {
                    float iz = biexp_inv_z(i, W, rho_d, one_m_rho_d, log_rho_d);
                    float ui = __fdiv_rn(xr[i], scale) * iz;
                    acc = ui + rho * acc;
                    yr[i] = acc;
                }
                float b_acc = 0.0f;
                for (int i = W - 1; i >= 0; --i) {
                    float iz = biexp_inv_z(i, W, rho_d, one_m_rho_d, log_rho_d);
                    float ui = __fdiv_rn(xr[i], scale) * iz;
                    b_acc = ui + rho * b_acc;
                    yr[i] = (yr[i] + b_acc - ui) * scale;
                }
            }
        }
    }
}

torch::Tensor biexp_1d_cuda(torch::Tensor x, torch::Tensor rhos, int64_t B, int64_t C, int64_t L_other, bool transpose) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && !x.is_conj() && !x.is_neg() && x.scalar_type() == torch::kFloat32, "x must be plain contiguous FP32 CUDA");
    TORCH_CHECK(rhos.is_cuda() && rhos.is_contiguous() && !rhos.is_conj() && !rhos.is_neg() && rhos.scalar_type() == torch::kFloat32, "rhos must be plain contiguous FP32 CUDA");
    TORCH_CHECK(x.device() == rhos.device(), "x and rhos device mismatch");
    TORCH_CHECK(x.dim() == 4 && x.size(0) == B && x.size(1) == C && x.size(2) == L_other, "x shape mismatch");
    TORCH_CHECK(rhos.numel() == C, "rhos numel must equal C");
    TORCH_CHECK(B >= 0 && C >= 0 && L_other >= 0, "negative dimension");
    TORCH_CHECK(C <= static_cast<int64_t>(INT_MAX), "C exceeds gridDim.x limit");
    TORCH_CHECK(x.size(-1) >= 0 && x.size(-1) <= static_cast<int64_t>(INT_MAX), "W exceeds int32");
    c10::cuda::CUDAGuard device_guard(x.device());
    const int W = static_cast<int>(x.size(-1));
    auto y = torch::empty_like(x);
    const int64_t total_bl = B * L_other;
    if (total_bl == 0 || C == 0 || W == 0) return y;
    const int threads = 256;
    const int64_t grid_y_raw = (total_bl + threads - 1) / threads;
    const unsigned int grid_y = static_cast<unsigned int>(grid_y_raw > 65535 ? 65535 : grid_y_raw);
    dim3 grid(static_cast<unsigned int>(C), grid_y);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    biexp_1d_kernel<<<grid, threads, 0, stream>>>(
        x.data_ptr<float>(), rhos.data_ptr<float>(), y.data_ptr<float>(),
        B, C, L_other, W, transpose ? 1 : 0
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("biexp_1d_cuda", &biexp_1d_cuda, "Normalized 1D bidirectional exponential scan (CUDA)");
}
"""


def _get_biexp_cuda_ext(strict: bool = False):
    """Lazy-compile fused O(P) CUDA bidirectional scan kernel when running on CUDA.

    Records any compile error in `_BIEXP_CUDA_ERROR` and re-raises when `strict=True`.
    """
    global _BIEXP_CUDA_EXT, _BIEXP_CUDA_TRIED, _BIEXP_CUDA_ERROR
    if _BIEXP_CUDA_TRIED:
        if strict and _BIEXP_CUDA_EXT is None:
            raise RuntimeError(f"biexp CUDA extension unavailable: {_BIEXP_CUDA_ERROR or 'CUDA not available'}")
        return _BIEXP_CUDA_EXT
    _BIEXP_CUDA_TRIED = True
    if not torch.cuda.is_available():
        _BIEXP_CUDA_ERROR = "torch.cuda.is_available() is False"
        if strict:
            raise RuntimeError(_BIEXP_CUDA_ERROR)
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        h = hashlib.sha256(_BIEXP_CUDA_SRC.encode()).hexdigest()[:12]
        _BIEXP_CUDA_EXT = load_inline(
            name=f"chord_biexp_v67_{h}",
            cpp_sources="",
            cuda_sources=_BIEXP_CUDA_SRC,
            functions=None,
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        _BIEXP_CUDA_ERROR = None
    except Exception as exc:
        _BIEXP_CUDA_EXT = None
        _BIEXP_CUDA_ERROR = f"{type(exc).__name__}: {exc}"
        if strict:
            raise
    return _BIEXP_CUDA_EXT


def biexp_cuda_ext_status() -> dict[str, Any]:
    """Return explicit compilation/load status of the fused CUDA biexp scan extension."""
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "tried": bool(_BIEXP_CUDA_TRIED),
        "loaded": _BIEXP_CUDA_EXT is not None,
        "error": _BIEXP_CUDA_ERROR,
    }


def _validate_rhos_work(rhos: torch.Tensor, name: str = "rhos") -> None:
    """Validate that decay constants lie strictly in `[0, 1)` AFTER conversion to working dtype."""
    if rhos.numel() == 0:
        return
    ok = torch.isfinite(rhos) & (rhos >= 0.0) & (rhos < 1.0)
    if not bool(ok.all().item()):
        raise ValueError(
            f"{name} in working dtype {rhos.dtype} must be finite and strictly in [0, 1)"
        )


def line_mass_exact(n: int, rhos: torch.Tensor) -> torch.Tensor:
    """Cancellation-free exact positive normalization mass `Z_i = 1 + rho * (a_i + a_{n-1-i})` [C, n].

    Uses `a_k = -expm1(k * log1p(-(1 - rho))) / (1 - rho)` in FP64, eliminating `(1+rho) - 2*rho`
    cancellation near `rho -> 1` and guaranteeing exact `Z_0 = 1.0` at `n = 1` or `rho = 0`
    (matching Lean `lineMass_closed`).
    """
    dtype = rhos.dtype
    device = rhos.device
    if n == 0:
        return torch.empty((rhos.size(0), 0), device=device, dtype=dtype)
    r64 = rhos.double().unsqueeze(-1)  # [C, 1]
    d64 = (1.0 - r64).clamp_min(1e-300)
    log_r = torch.where(r64 > 0.0, torch.log1p(-(1.0 - r64)), torch.zeros_like(r64))
    idx_l = torch.arange(n, device=device, dtype=torch.float64).unsqueeze(0)  # [1, n]
    idx_r = float(n - 1) - idx_l
    a_l = torch.where(idx_l > 0.0, -torch.expm1(idx_l * log_r) / d64, torch.zeros_like(idx_l * log_r))
    a_r = torch.where(idx_r > 0.0, -torch.expm1(idx_r * log_r) / d64, torch.zeros_like(idx_r * log_r))
    z64 = 1.0 + r64 * (a_l + a_r)
    z64 = torch.where(r64 <= 0.0, torch.ones_like(z64), z64)
    return z64.to(dtype=dtype)


def biexp_1d_ref(x: torch.Tensor, rhos: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Exact O(n) sequential 1D normalized bidirectional exponential scan on `[B, C, L_other, n]`.

    Prescales finite nonzero rows by `max_i |x_i|` to prevent intermediate `1 / (1 - rho)`
    overflow on large finite inputs while preserving exact linearity and adjoint semantics.
    """
    b, c, lo, n = x.shape
    if n == 0:
        return x.clone()
    z = line_mass_exact(n, rhos).view(1, c, 1, n)  # [1, C, 1, n]
    r = rhos.view(1, c, 1)  # [1, C, 1]

    # Prescale finite nonzero rows to [-1, 1] before unnormalized accumulation
    row_fin = torch.isfinite(x).all(dim=-1, keepdim=True)
    row_max = x.abs().amax(dim=-1, keepdim=True)
    use_scale = row_fin & (row_max > 0.0)
    scale = torch.where(use_scale, row_max, torch.ones_like(row_max))
    xs = x / scale
    u = xs / z if transpose else xs

    # Forward pass f_i = u_i + rho * f_{i-1}
    fwd_cols = []
    acc = torch.zeros((b, c, lo), device=x.device, dtype=x.dtype)
    for i in range(n):
        acc = u[..., i] + r * acc
        fwd_cols.append(acc)
    fwd = torch.stack(fwd_cols, dim=-1)

    # Reverse pass b_i = u_i + rho * b_{i+1}
    rev_cols = [None] * n
    acc = torch.zeros((b, c, lo), device=x.device, dtype=x.dtype)
    for i in range(n - 1, -1, -1):
        acc = u[..., i] + r * acc
        rev_cols[i] = acc
    rev = torch.stack(rev_cols, dim=-1)

    out = fwd + rev - u
    if not transpose:
        out = out / z
        # Normalized bi-exp is a convex combination of `xs in [-1, 1]`; bound FP rounding overshoot
        # to [-1, 1] before rescaling so finite FLT_MAX inputs never overflow to Inf -> NaN (closes B5!).
        out = torch.where(use_scale & (out.abs() > 1.0), out.clamp(-1.0, 1.0), out)
    return out * scale


def _biexp_1d_dispatch(
    x: torch.Tensor,
    rhos: torch.Tensor,
    transpose: bool = False,
    use_cuda_ext: bool = True,
    strict_cuda: bool = False,
) -> torch.Tensor:
    """Apply exact 1D scan along the last dim of `[B, C, L_other, n]` (CUDA fused or O(n) ref)."""
    b, c, lo, n = x.shape
    if use_cuda_ext and x.is_cuda and x.dtype == torch.float32:
        ext = _get_biexp_cuda_ext(strict=strict_cuda)
        if ext is not None:
            xc = x.resolve_conj().resolve_neg().contiguous()
            rc = rhos.resolve_conj().resolve_neg().contiguous()
            return ext.biexp_1d_cuda(xc, rc, int(b), int(c), int(lo), bool(transpose))
    return biexp_1d_ref(x, rhos, transpose=transpose)


class _NormalizedBiExpScan2DFn(torch.autograd.Function):
    """Exact differentiable O(P) 2D scan `A_H(rho_y) kron A_W(rho_x)` with exact transpose backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        rhos_y: torch.Tensor,
        rhos_x: torch.Tensor,
        use_cuda_ext: bool,
        rhos_prevalidated: bool = False,
        strict_cuda: bool = False,
    ):
        # x: [B, C, H, W]
        if (not isinstance(x, torch.Tensor)) or (not x.is_floating_point()):
            raise ValueError(f"NormalizedBiExpScan2D expects floating-point 4D tensor, got {getattr(x, 'dtype', type(x))}")
        if x.ndim != 4:
            raise ValueError(f"NormalizedBiExpScan2D expects 4D [B, C, H, W] tensor, got {tuple(x.shape)}")
        if (not isinstance(rhos_y, torch.Tensor)) or (not rhos_y.is_floating_point()):
            raise ValueError(f"rhos_y must be floating-point Tensor, got {getattr(rhos_y, 'dtype', type(rhos_y))}")
        if (not isinstance(rhos_x, torch.Tensor)) or (not rhos_x.is_floating_point()):
            raise ValueError(f"rhos_x must be floating-point Tensor, got {getattr(rhos_x, 'dtype', type(rhos_x))}")
        if rhos_y.requires_grad or rhos_x.requires_grad:
            raise ValueError(
                "NormalizedBiExpScan2D treats rhos_y/rhos_x as fixed scan parameters; detach rho tensors (requires_grad=False)"
            )
        c_dim = int(x.size(1))
        if rhos_y.ndim != 1 or int(rhos_y.size(0)) != c_dim or rhos_x.ndim != 1 or int(rhos_x.size(0)) != c_dim:
            raise ValueError(
                f"rhos_y ({tuple(rhos_y.shape)}) and rhos_x ({tuple(rhos_x.shape)}) must be 1D of length C={c_dim}"
            )
        in_dtype = x.dtype
        work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        ry = rhos_y.to(device=x.device, dtype=work_dtype)
        rx = rhos_x.to(device=x.device, dtype=work_dtype)
        if not rhos_prevalidated:
            _validate_rhos_work(ry, "rhos_y")
            _validate_rhos_work(rx, "rhos_x")
        if x.numel() == 0:
            ctx.save_for_backward(ry, rx)
            ctx.in_dtype = in_dtype
            ctx.use_ext = False
            ctx.used_coalesced_cuda = False
            ctx.strict_cuda = bool(strict_cuda)
            return torch.empty_like(x)

        xf = x.to(work_dtype)
        use_ext = bool(use_cuda_ext and work_dtype == torch.float32)
        used_coalesced = False
        if use_ext and xf.is_cuda:
            fk67 = _get_fast_kernels_mod()
            fk67_ext = fk67.get_fast_cuda_ext(strict=False) if fk67 is not None else None
            if fk67_ext is not None:
                xc = xf.resolve_conj().resolve_neg().contiguous()
                ryc = ry.resolve_conj().resolve_neg().contiguous()
                rxc = rx.resolve_conj().resolve_neg().contiguous()
                v_out = fk67_ext.biexp2d_coalesced_cuda(xc, ryc, rxc, False)
                ctx.save_for_backward(ryc, rxc)
                ctx.in_dtype = in_dtype
                ctx.use_ext = use_ext
                ctx.used_coalesced_cuda = True
                ctx.strict_cuda = bool(strict_cuda)
                return v_out.to(in_dtype)

        # Fallback: exact 1D scan along W + transpose + 1D scan along H (legacy CUDA or O(P) ref)
        h_out = _biexp_1d_dispatch(xf, rx, transpose=False, use_cuda_ext=use_ext, strict_cuda=strict_cuda)
        v_out = _biexp_1d_dispatch(
            h_out.transpose(-1, -2).contiguous(), ry, transpose=False, use_cuda_ext=use_ext, strict_cuda=strict_cuda
        ).transpose(-1, -2).contiguous()

        ctx.save_for_backward(ry, rx)
        ctx.in_dtype = in_dtype
        ctx.use_ext = use_ext
        ctx.used_coalesced_cuda = used_coalesced
        ctx.strict_cuda = bool(strict_cuda)
        return v_out.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ry, rx = ctx.saved_tensors
        if grad_out.numel() == 0:
            return torch.empty_like(grad_out, dtype=ctx.in_dtype), None, None, None, None, None
        gf = grad_out.to(ry.dtype)
        if getattr(ctx, "used_coalesced_cuda", False):
            fk67 = _get_fast_kernels_mod()
            fk67_ext = fk67.get_fast_cuda_ext(strict=ctx.strict_cuda) if fk67 is not None else None
            if fk67_ext is not None:
                gfc = gf.resolve_conj().resolve_neg().contiguous()
                gh = fk67_ext.biexp2d_coalesced_cuda(gfc, ry, rx, True)
                return gh.to(ctx.in_dtype), None, None, None, None, None
        # Preserve global spatial-map scale across BOTH transpose passes so intermediate
        # `||A_H^T||_inf <= 1 + rho` amplification never overflows to Inf -> NaN when the
        # true 2D adjoint is representable (e.g. 3x3 rho=0.5 [1,-1,1]*FLT_MAX; closes B5!).
        map_fin = torch.isfinite(gf).all(dim=(-2, -1), keepdim=True)
        g_scale = gf.abs().amax(dim=(-2, -1), keepdim=True)
        use_g_scale = map_fin & (g_scale > 0.0)
        eff_scale = torch.where(use_g_scale, g_scale, torch.ones_like(g_scale))
        gf_s = torch.where(use_g_scale, gf / eff_scale, gf)
        # Exact transpose (A_H kron A_W)^T = A_H^T kron A_W^T
        gv_s = _biexp_1d_dispatch(
            gf_s.transpose(-1, -2).contiguous(), ry, transpose=True, use_cuda_ext=ctx.use_ext, strict_cuda=ctx.strict_cuda
        ).transpose(-1, -2).contiguous()
        gh_s = _biexp_1d_dispatch(gv_s, rx, transpose=True, use_cuda_ext=ctx.use_ext, strict_cuda=ctx.strict_cuda)
        gh = torch.where(use_g_scale, gh_s * eff_scale, gh_s)
        return gh.to(ctx.in_dtype), None, None, None, None, None


_FAST_KERNELS_MOD = None
_FAST_KERNELS_TRIED = False


def _get_fast_kernels_mod():
    """Lazy-import `cuda_v67_fast_kernels` without creating module-load circular imports."""
    global _FAST_KERNELS_MOD, _FAST_KERNELS_TRIED
    if not _FAST_KERNELS_TRIED:
        _FAST_KERNELS_TRIED = True
        try:
            import cuda_v67_fast_kernels as fk67  # noqa: E402
            _FAST_KERNELS_MOD = fk67
        except Exception:
            _FAST_KERNELS_MOD = None
    return _FAST_KERNELS_MOD


def _try_fused_clos3_linear(
    mod: v62.ClosMonarchLinear,
    x: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    use_cuda_ext: bool = True,
) -> torch.Tensor | None:
    """Apply 1-pass SMEM-fused `fused_clos3_linear` on CUDA when eligible; return `None` to fall back."""
    if (
        (not use_cuda_ext)
        or (not x.is_cuda)
        or (not x.is_floating_point())
        or x.numel() == 0
        or x.ndim < 2
        or int(x.size(-1)) != int(mod.in_features)
        or (x.numel() // int(mod.in_features)) > 64
        or int(mod.factors) != 3
        or bool(getattr(mod, "use_hadamard", False))
        or mod.b3 is None
        or mod.b1.device != x.device
        or mod.b2.device != x.device
        or mod.b3.device != x.device
        or (bias is not None and bias.device != x.device)
    ):
        return None
    amp_enabled = bool(torch.is_autocast_enabled("cuda")) if hasattr(torch, "is_autocast_enabled") else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else x.dtype
    if amp_enabled:
        if amp_dtype != torch.float16:
            return None
        if (
            x.dtype not in (torch.float32, torch.float16)
            or mod.b1.dtype not in (torch.float32, torch.float16)
            or mod.b2.dtype not in (torch.float32, torch.float16)
            or mod.b3.dtype not in (torch.float32, torch.float16)
            or (bias is not None and bias.dtype not in (torch.float32, torch.float16))
        ):
            return None
        work_dtype = torch.float16
    else:
        if (
            x.dtype not in (torch.float32, torch.float16)
            or mod.b1.dtype != x.dtype
            or mod.b2.dtype != x.dtype
            or mod.b3.dtype != x.dtype
        ):
            return None
        work_dtype = x.dtype
    a, b = int(mod.a), int(mod.b)
    d = a * b
    max_leg = max(b * a * a, a * b * b)
    if (max_leg * 4 + 4 * d * 4) > 48000:
        return None
    fk67 = _get_fast_kernels_mod()
    if fk67 is None or fk67.get_fast_cuda_ext(strict=False) is None:
        return None
    bias_arg = bias.to(dtype=work_dtype) if (bias is not None and bias.dtype != work_dtype) else bias
    return fk67.fused_clos3_linear(
        x, mod.b1, mod.b2, mod.b3, bias_arg,
        in_features=int(mod.in_features),
        out_features=int(mod.out_features),
        use_cuda_ext=True,
        strict_cuda=False,
    )


class FusedClos3Linear(v62.ClosMonarchLinear):
    """Exact `ClosMonarchLinear` subclass dispatching eligible 3-factor CUDA calls to 1-pass SMEM `fused_clos3_linear`.

    Preserves `isinstance(..., ClosMonarchLinear) == True`, exact parameter names/shapes/counts
    (`b1, b2, b3`), `state_dict()`, `mu_p_lr_mult()`, `reset_balanced()`, and exact CPU/ineligible fallback.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int | None = None,
        factors: int = 3,
        use_hadamard: bool = False,
        use_cuda_ext: bool = True,
    ):
        super().__init__(in_features, out_features=out_features, factors=factors, use_hadamard=use_hadamard)
        self.use_cuda_ext = bool(use_cuda_ext)

    @classmethod
    def from_clos_monarch(cls, src: v62.ClosMonarchLinear, *, use_cuda_ext: bool = True) -> "FusedClos3Linear":
        """Wrap an existing `ClosMonarchLinear` into `FusedClos3Linear` preserving exact parameter tensors & init metadata (0 RNG calls!)."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = int(src.in_features)
        obj.out_features = int(src.out_features)
        obj.a = int(src.a)
        obj.b = int(src.b)
        obj.m = int(src.m)
        obj.factors = int(src.factors)
        obj.use_hadamard = bool(src.use_hadamard)
        obj.b1 = src.b1
        obj.b2 = src.b2
        obj.b3 = src.b3
        if getattr(src, "h_out", None) is not None:
            obj.register_buffer("h_out", src.h_out, persistent=False)
        else:
            obj.h_out = None
        if hasattr(src, "_init_eff_gain"):
            obj._init_eff_gain = src._init_eff_gain
        obj.use_cuda_ext = bool(use_cuda_ext)
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_cuda_ext and x.is_cuda:
            y = _try_fused_clos3_linear(self, x, bias=None, use_cuda_ext=True)
            if y is not None:
                return y
        return super().forward(x)


Clos3Linear = FusedClos3Linear

_CANONICAL_CLOS3_CLASS_FWD = v62.ClosMonarchLinear.forward
_CANONICAL_FUSED_CLOS3_CLASS_FWD = FusedClos3Linear.forward
_CANONICAL_SWIGLU_CLASS_FWD = v62.StructuredSwiGLUV62.forward


def _no_global_module_hooks_v67() -> bool:
    return not (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def _mod_has_no_local_hooks(mod: nn.Module) -> bool:
    return not (
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
    )


def _is_unoverridden_or_mk_owned(mod: nn.Module, attr: str) -> bool:
    if attr not in mod.__dict__:
        return True
    inst = mod.__dict__.get("_v66_installed_patches")
    return inst is not None and attr in inst and mod.__dict__.get(attr) == inst[attr]


def _is_canonical_hookfree_clos(mod: nn.Module) -> bool:
    t = type(mod)
    if t is FusedClos3Linear:
        cls_ok = (
            t.forward is _CANONICAL_FUSED_CLOS3_CLASS_FWD
            and v62.ClosMonarchLinear.forward is _CANONICAL_CLOS3_CLASS_FWD
        )
    elif t is v62.ClosMonarchLinear:
        cls_ok = (t.forward is _CANONICAL_CLOS3_CLASS_FWD)
    else:
        return False
    return cls_ok and _is_unoverridden_or_mk_owned(mod, "forward") and _mod_has_no_local_hooks(mod)


class NormalizedBiExpScan2D(nn.Module):
    """Multi-band normalized bidirectional separable exponential 2D scan (`A_H(rho_y) kron A_W(rho_x)`).

    Fixed multi-band decay constants `bands = (0.0, 0.5, 0.875, 0.9375)` spread evenly across
    the `dim` channels (zero trainable parameters, exact unit BIBO gain `||.||_inf = 1`, exact
    full spatial rank `H * W = P`, strictly `O(P)` work).
    """

    def __init__(
        self,
        dim: int,
        bands: tuple[float, ...] = (0.0, 0.5, 0.875, 0.9375),
        use_cuda_ext: bool = True,
        strict_cuda: bool = False,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        for r in bands:
            rf = float(r)
            if (not math.isfinite(rf)) or (not (0.0 <= rf < 1.0)):
                raise ValueError(f"Decay band {r} must be finite and lie in [0, 1)")
            r32 = float(torch.tensor(rf, dtype=torch.float32).item())
            if not (0.0 <= r32 < 1.0):
                raise ValueError(
                    f"Decay band {r} rounds to {r32} in FP32, violating strict rho < 1 in working dtype"
                )
        self.dim = int(dim)
        self.bands = tuple(float(r) for r in bands)
        self.use_cuda_ext = bool(use_cuda_ext)
        self.strict_cuda = bool(strict_cuda)
        rhos = torch.tensor(
            [self.bands[(c * len(self.bands)) // dim] for c in range(dim)],
            dtype=torch.float32,
        )
        self.register_buffer("rhos_y", rhos.clone(), persistent=False)
        self.register_buffer("rhos_x", rhos.clone(), persistent=False)
        self._validated_sig: tuple | None = None

    @staticmethod
    def _buf_cache_sig(t: torch.Tensor) -> tuple | None:
        if t.is_inference():
            return None
        return (
            id(t),
            t.dtype,
            t.device,
            int(t.data_ptr()),
            int(t.storage_offset()),
            tuple(t.shape),
            tuple(t.stride()),
            bool(t.is_neg()),
            bool(t.is_conj()),
            int(t._version),
        )

    def _apply(self, fn):
        self._validated_sig = None
        return super()._apply(fn)

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Apply exact O(P) normalized 2D scan to `[B, C, H, W]` (coalesced SMEM on CUDA, 0 host syncs steady-state)."""
        if (not isinstance(x_2d, torch.Tensor)) or (not x_2d.is_floating_point()):
            raise ValueError(f"NormalizedBiExpScan2D expects floating-point 4D tensor, got {getattr(x_2d, 'dtype', type(x_2d))}")
        if (not isinstance(self.rhos_y, torch.Tensor)) or (not self.rhos_y.is_floating_point()):
            raise ValueError(f"rhos_y must be floating-point Tensor, got {getattr(self.rhos_y, 'dtype', type(self.rhos_y))}")
        if (not isinstance(self.rhos_x, torch.Tensor)) or (not self.rhos_x.is_floating_point()):
            raise ValueError(f"rhos_x must be floating-point Tensor, got {getattr(self.rhos_x, 'dtype', type(self.rhos_x))}")
        if self.rhos_y.requires_grad or self.rhos_x.requires_grad:
            raise ValueError(
                "NormalizedBiExpScan2D treats rhos_y/rhos_x as fixed scan parameters; detach rho tensors (requires_grad=False)"
            )
        work_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
        sy = self._buf_cache_sig(self.rhos_y)
        sx = self._buf_cache_sig(self.rhos_x)
        cur_sig = (sy, sx, work_dtype) if (sy is not None and sx is not None) else None
        preval = (
            cur_sig is not None
            and self._validated_sig == cur_sig
            and self.rhos_y.dtype == work_dtype
            and self.rhos_x.dtype == work_dtype
        )
        with _autocast_disabled(x_2d.device):
            out = _NormalizedBiExpScan2DFn.apply(
                x_2d, self.rhos_y, self.rhos_x, self.use_cuda_ext, preval, self.strict_cuda
            )
        if (not preval) and cur_sig is not None and self.rhos_y.dtype == work_dtype and self.rhos_x.dtype == work_dtype:
            self._validated_sig = cur_sig
        return out


def tile_mean_2d(x_2d: torch.Tensor, tile_size: int = 4) -> torch.Tensor:
    """Self-adjoint idempotent within-tile mean operator `B_t` on `[B, C, H, W]`.

    Matches Lean `tileMean_selfAdjoint`, `tileMean_idempotent`, `tileMean_global_within_cell`.
    """
    b, c, h, w = x_2d.shape
    t = int(tile_size)
    if t <= 1 or (h % t != 0) or (w % t != 0):
        return x_2d
    gh, gw = h // t, w // t
    pooled = x_2d.view(b, c, gh, t, gw, t).mean(dim=(3, 5), keepdim=True)
    return pooled.expand(b, c, gh, t, gw, t).reshape(b, c, h, w)


# ---------------- 2. 8D Centered-Simplex Spatial Tile Addressing (V8) ----------------

def centered_simplex_vertices_4(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Four unit vertices of the regular 3-simplex embedded in R^4 (`simplexVec4_inner`).

    Satisfies exact pairwise inner products:
      <u_a, u_a> = 1,   <u_a, u_b> = -1/3  for a != b.
    """
    # Exact orthonormal-centered 4-simplex vertices in R^4:
    # u_k = sqrt(4/3) * (e_k - (1/4) * 1)
    eye = torch.eye(4, device=device, dtype=torch.float64)
    u = math.sqrt(4.0 / 3.0) * (eye - 0.25)
    return u.to(dtype=dtype)


_POS_YX_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _make_pos_yx(hp: int, wp: int, batch_size: int, device: torch.device) -> torch.Tensor:
    """Return independently owned `[B, hp*wp, 2]` FP32 grid cloned from a private template (closes B5!)."""
    key = (int(hp), int(wp), device)
    base = _POS_YX_CACHE.get(key)
    if base is None:
        with torch.inference_mode(False), torch.no_grad():
            yy = torch.linspace(0.0, 1.0, int(hp), device=device, dtype=torch.float32)
            xx = torch.linspace(0.0, 1.0, int(wp), device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            base = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1).unsqueeze(0).contiguous()
        if len(_POS_YX_CACHE) >= 64:
            _POS_YX_CACHE.pop(next(iter(_POS_YX_CACHE)))
        _POS_YX_CACHE[key] = base
    # Always clone private `[1, P, 2]` template before expanding across `B` so callers never alias shared cache storage!
    return base.clone().expand(int(batch_size), -1, -1)


def infer_grid_hw_from_pos_yx(pos_yx: torch.Tensor | None, p_cnt: int) -> tuple[int, int] | None:
    """Infer exact rectangular `(hp, wp)` patch grid from stem-generated `pos_yx` (closes B4 #10 & B5).

    Returns `(hp, wp)` ONLY when `pos_yx` matches a canonical row-major 2D linspace grid
    with `hp * wp == p_cnt`; returns `None` otherwise so callers fall back cleanly.
    """
    if pos_yx is None or p_cnt <= 0:
        return None
    p2 = pos_yx[0] if pos_yx.ndim == 3 else pos_yx
    if p2.ndim != 2 or int(p2.size(0)) != int(p_cnt) or int(p2.size(1)) != 2:
        return None
    if p_cnt == 1:
        return (1, 1)
    y = p2[:, 0].detach().to(device="cpu", dtype=torch.float32)
    x = p2[:, 1].detach().to(device="cpu", dtype=torch.float32)
    if not (bool(torch.isfinite(y).all().item()) and bool(torch.isfinite(x).all().item())):
        return None
    y_span = float((y.max() - y.min()).item())
    x_span = float((x.max() - x.min()).item())
    if y_span <= 1e-6 and x_span > 1e-6:
        ref_x = torch.linspace(float(x[0].item()), float(x[-1].item()), p_cnt, dtype=torch.float32)
        if float(x[-1].item()) > float(x[0].item()) and torch.allclose(x, ref_x, atol=1e-4, rtol=1e-4):
            return (1, int(p_cnt))
        return None
    if x_span <= 1e-6 and y_span > 1e-6:
        ref_y = torch.linspace(float(y[0].item()), float(y[-1].item()), p_cnt, dtype=torch.float32)
        if float(y[-1].item()) > float(y[0].item()) and torch.allclose(y, ref_y, atol=1e-4, rtol=1e-4):
            return (int(p_cnt), 1)
        return None
    if y_span <= 1e-6 or x_span <= 1e-6:
        return None
    diff_y = (y - y[0]).abs() > 1e-6
    nz = torch.nonzero(diff_y, as_tuple=False)
    if nz.numel() == 0:
        return None
    wp = int(nz[0].item())
    if wp <= 0 or (p_cnt % wp) != 0:
        return None
    hp = int(p_cnt // wp)
    y_grid = y.view(hp, wp)
    x_grid = x.view(hp, wp)
    y0, y1 = float(y_grid[0, 0].item()), float(y_grid[-1, 0].item())
    x0, x1 = float(x_grid[0, 0].item()), float(x_grid[0, -1].item())
    if not (y1 > y0 and x1 > x0):
        return None
    ref_y = torch.linspace(y0, y1, hp, dtype=torch.float32).unsqueeze(1).expand(hp, wp)
    ref_x = torch.linspace(x0, x1, wp, dtype=torch.float32).unsqueeze(0).expand(hp, wp)
    if torch.allclose(y_grid, ref_y, atol=1e-4, rtol=1e-4) and torch.allclose(x_grid, ref_x, atol=1e-4, rtol=1e-4):
        return (hp, wp)
    return None


def partition_visual_tiles_2d(
    hp: int,
    wp: int,
    tile_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Canonical 2D spatial page IDs `[hp * wp]` for any `(hp, wp)` grid and `tile_size` (closes B4)."""
    t = max(1, int(tile_size))
    if hp <= 0 or wp <= 0:
        return torch.empty((0,), device=device, dtype=torch.long), 0
    ys = torch.arange(hp, device=device, dtype=torch.long)
    xs = torch.arange(wp, device=device, dtype=torch.long)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gh = (hp + t - 1) // t
    gw = (wp + t - 1) // t
    tile_ids = ((gy // t) * gw + (gx // t)).reshape(-1)
    return tile_ids, int(gh * gw)


def centered_simplex_coords_2d(
    hp: int,
    wp: int,
    tile_size: int = 4,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    *,
    return_simplex_ids: bool = False,
) -> tuple:
    """Compute exact 8D centered-simplex tile keys `[hp * wp, 8]` and canonical physical page IDs `[hp * wp]`.

    - Physical page IDs (`tile_ids`) ALWAYS match `partition_visual_tiles_2d(hp, wp, tile_size)`
      (`2x2 -> 1`, `8x8 -> 4`, `16x16 -> 16`, `17x17 -> 25`, `32x32 -> 64` at `tile_size=4`),
      agreeing identically with `partition_visual_tiles` on every square grid (closes B4!).
    - Separate 4x4 simplex addressing classes `(sr, sc) in {0..3}^2` assign every patch inside a
      physical tile the same unit 8D vector `(u_sr (+) u_sc) / sqrt(2)` (`R_ball = 0` within every
      physical tile!). Pass `return_simplex_ids=True` to also receive the 4x4 simplex class IDs.
    """
    dev = device or torch.device("cpu")
    u4 = centered_simplex_vertices_4(dev, dtype=torch.float64)  # [4, 4]
    inv_s2 = 1.0 / math.sqrt(2.0)

    t = max(1, int(tile_size))
    ys = torch.arange(hp, device=dev, dtype=torch.long)
    xs = torch.arange(wp, device=dev, dtype=torch.long)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [hp, wp]

    gh = (hp + t - 1) // t
    gw = (wp + t - 1) // t
    tr = gy // t
    tc = gx // t
    tile_ids = (tr * gw + tc).reshape(-1)  # Canonical physical page IDs!

    # Separate 4x4 simplex addressing classes (constant within every physical tile!)
    sr = tr if gh <= 4 else ((tr * 4) // gh).clamp(0, 3)
    sc = tc if gw <= 4 else ((tc * 4) // gw).clamp(0, 3)
    ur = u4[sr.reshape(-1)]  # [P, 4]
    uc = u4[sc.reshape(-1)]  # [P, 4]
    simplex8 = (torch.cat((ur, uc), dim=-1) * inv_s2).to(dtype=dtype)  # [P, 8], unit norm!
    if return_simplex_ids:
        simplex_ids = (sr * 4 + sc).reshape(-1)
        return simplex8, tile_ids, simplex_ids
    return simplex8, tile_ids


# ---------------- 3. ChordVisionBlockV67 & ChordVisionStemV67 ----------------

class ChordVisionBlockV67(nn.Module):
    """Strictly O(P) Bidirectional 2D Visual Block (`ChordVision v6.7`, V7 Reference).

    Exact parameter inventory (`visual_structured_block_params` in Lean):
      - Depthwise 3x3 (`9 * d_v`) + Depthwise 5x5 (`25 * d_v`) conjunctive convs = `34 * d_v`
      - Stage C1 (`P -> S` summary relay): `q_s, k_p, v_p, o_s` = `4 * C` Clos-3 params
      - Stage C2 (`S -> P` broadcast relay): `q_p, k_s, v_s, o_p` = `4 * C` Clos-3 params
      - Stage D (Shared Clos-3 SwiGLU FFN, `hidden = 3 * d_v`): `9 * C` Clos-3 params
      - Total = `17 * C + 34 * d_v` (`73,984` exact params at `d_v = 128, C = 4,096`!).
    """

    def __init__(
        self,
        vis_dim: int,
        vis_heads: int = 4,
        use_tile_mean: bool = False,
        tile_size: int = 4,
        use_cuda_scan: bool = True,
    ):
        super().__init__()
        if vis_dim % vis_heads != 0:
            raise ValueError(f"vis_dim {vis_dim} must be divisible by vis_heads {vis_heads}")
        self.vis_dim = int(vis_dim)
        self.vis_heads = int(vis_heads)
        self.d_head = self.vis_dim // self.vis_heads
        self.use_tile_mean = bool(use_tile_mean)
        self.tile_size = int(tile_size)

        # Stage A: Depthwise 3x3 + 5x5 conjunctive convs (exact 34 * d_v params, bias=False)
        self.dw3_weight = nn.Parameter(torch.empty(vis_dim, 1, 3, 3))
        self.dw5_weight = nn.Parameter(torch.empty(vis_dim, 1, 5, 5))

        # Stage B: Fixed multi-band normalized bidirectional 2D scan (0 trainable params, O(P), full rank P)
        self.axial_scan = NormalizedBiExpScan2D(vis_dim, use_cuda_ext=use_cuda_scan)

        # Stage C1 (P -> S) & C2 (S -> P): 8 Clos-3 projections (exact 8 * C params, 1-pass SMEM fused on CUDA!)
        self.p2s_q = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.p2s_k = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.p2s_v = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.p2s_o = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)

        self.s2p_q = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.s2p_k = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.s2p_v = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)
        self.s2p_o = FusedClos3Linear(vis_dim, vis_dim, factors=3, use_cuda_ext=use_cuda_scan)

        # Stage D: Shared Clos-3 SwiGLU FFN (`hidden = 3 * vis_dim` -> 9 * C params, 1-pass SMEM fused on CUDA!)
        self.ffn = v62.StructuredSwiGLUV62(vis_dim, 3 * vis_dim, proj_mode="clos3")
        if type(self.ffn.gate_up) is v62.ClosMonarchLinear and self.ffn.gate_up.factors == 3:
            self.ffn.gate_up = FusedClos3Linear.from_clos_monarch(self.ffn.gate_up, use_cuda_ext=use_cuda_scan)
        if type(self.ffn.down) is v62.ClosMonarchLinear and self.ffn.down.factors == 3:
            self.ffn.down = FusedClos3Linear.from_clos_monarch(self.ffn.down, use_cuda_ext=use_cuda_scan)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            # Calm local residual initialization
            nn.init.normal_(self.dw3_weight, std=0.02)
            self.dw3_weight[:, 0, 1, 1] += 0.25
            nn.init.normal_(self.dw5_weight, std=0.02)
            # Attenuated output projections for clean residual flow across L_v blocks
            self.p2s_o.reset_balanced(gain=0.25)
            self.s2p_o.reset_balanced(gain=0.25)

    def _cross_attn(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        wq: nn.Module,
        wk: nn.Module,
        wv: nn.Module,
        wo: nn.Module,
    ) -> torch.Tensor:
        """O(N_q * N_kv * d) multi-head cross-attention with Clos-3 projections."""
        b, nq, d = q_in.shape
        nkv = kv_in.size(1)
        q = wq(q_in).view(b, nq, self.vis_heads, self.d_head).transpose(1, 2)
        k = wk(kv_in).view(b, nkv, self.vis_heads, self.d_head).transpose(1, 2)
        v = wv(kv_in).view(b, nkv, self.vis_heads, self.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).reshape(b, nq, d)
        return wo(out)

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        hp: int,
        wp: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one strictly O(P) visual block to patches `x [B, P, D]` & summaries `s [B, S, D]`."""
        b, p, d = x.shape
        if p != hp * wp:
            raise ValueError(f"Patch count {p} != hp*wp ({hp}*{wp})")

        # Stage A + B: Local 3x3/5x5 conjunctive conv + optional tile mean + O(P) global 2D scan
        h_p = _rms_norm_unit(x)
        h_2d = h_p.transpose(1, 2).reshape(b, d, hp, wp)
        loc3 = F.conv2d(h_2d, self.dw3_weight.to(h_2d.dtype), padding=1, groups=d)
        loc5 = F.conv2d(h_2d, self.dw5_weight.to(h_2d.dtype), padding=2, groups=d)
        # Exact Lean `conjunctive2D_linf_le`: `C_3(x) * (1 + tanh(C_5(x)))` (zero-init `dw5_weight` -> 1 at init!)
        loc = loc3 * (1.0 + torch.tanh(loc5))
        if self.use_tile_mean:
            loc = loc + 0.25 * tile_mean_2d(h_2d, self.tile_size)
        scanned = self.axial_scan(h_2d)
        spatial_delta = (0.5 * (loc + scanned)).flatten(2).transpose(1, 2)
        x = x + spatial_delta

        # Stage C1: Patch -> Summary cross-attention (O(P * S)); evaluate Stage C2 `x_norm` reuse eligibility
        # BEFORE Stage C1 runs so one-shot self-removing hooks cannot evade detection (closes B6!).
        s_norm = _rms_norm_unit(s)
        x_norm = _rms_norm_unit(x)
        can_reuse_x_norm = (
            _no_global_module_hooks_v67()
            and type(self)._cross_attn is _CANONICAL_VIS_CROSS_ATTN
            and "_cross_attn" not in self.__dict__
            and _is_canonical_hookfree_clos(self.p2s_q)
            and _is_canonical_hookfree_clos(self.p2s_k)
            and _is_canonical_hookfree_clos(self.p2s_v)
            and _is_canonical_hookfree_clos(self.p2s_o)
        )
        x_norm_ver = None if x_norm.is_inference() else int(x_norm._version)
        s = s + self._cross_attn(s_norm, x_norm, self.p2s_q, self.p2s_k, self.p2s_v, self.p2s_o)

        # Stage C2: Summary -> Patch broadcast cross-attention (O(P * S)); reuse `x_norm` ONLY when Stage C1 was canonical, hook-free & non-mutating!
        s_norm2 = _rms_norm_unit(s)
        if can_reuse_x_norm and x_norm_ver is not None and int(x_norm._version) != x_norm_ver:
            can_reuse_x_norm = False
        x_norm2 = x_norm if can_reuse_x_norm else _rms_norm_unit(x)
        x = x + self._cross_attn(x_norm2, s_norm2, self.s2p_q, self.s2p_k, self.s2p_v, self.s2p_o)

        # Stage D: Shared Clos-3 SwiGLU FFN on BOTH patches and summaries; batch `[x, s]` ONLY when non-empty, canonical & hook-free (closes B6!)
        s_len = s.size(1)
        can_batch_ffn = (
            p > 0
            and s_len > 0
            and x.dtype == s.dtype
            and _no_global_module_hooks_v67()
            and type(self.ffn) is v62.StructuredSwiGLUV62
            and type(self.ffn).forward is _CANONICAL_SWIGLU_CLASS_FWD
            and _is_unoverridden_or_mk_owned(self.ffn, "forward")
            and _mod_has_no_local_hooks(self.ffn)
            and _is_canonical_hookfree_clos(self.ffn.gate_up)
            and _is_canonical_hookfree_clos(self.ffn.down)
        )
        if can_batch_ffn:
            xs_delta = self.ffn(_rms_norm_unit(torch.cat((x, s), dim=1)))
            dx_ffn, ds_ffn = xs_delta.split((p, s_len), dim=1)
            x = x + dx_ffn
            s = s + ds_ffn
        else:
            x = x + self.ffn(_rms_norm_unit(x))
            s = s + self.ffn(_rms_norm_unit(s))
        return x, s


_CANONICAL_VIS_CROSS_ATTN = ChordVisionBlockV67._cross_attn


_PREFLIGHT_TLS = threading.local()


def _effective_preflight_strict(hook_strict: bool) -> bool:
    """Resolve caller's true `strict` flag (PyTorch passes `strict=True` to pre-hooks even on `strict=False`!)."""
    ov = getattr(_PREFLIGHT_TLS, "strict", None)
    return bool(hook_strict) if ov is None else bool(ov)


_UNSUPPORTED_UINT_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt for nm in ("uint16", "uint32", "uint64") if (dt := getattr(torch, nm, None)) is not None
)


def _strided_abs_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return absolute byte address interval `(abs_lo, abs_hi)` for a non-empty strided tensor (closes R9-1!)."""
    base = int(t.untyped_storage().data_ptr())
    esz = int(t.element_size())
    off = int(t.storage_offset())
    min_idx = off
    max_idx = off
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st)
            if span >= 0:
                max_idx += span
            else:
                min_idx += span
    return base + min_idx * esz, base + (max_idx + 1) * esz


def _exact_tensors_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Zero-loss mathematical elementwise equality across ALL float/int/uint/bool dtypes (closes R8-2, R9-3 & Adv F!)."""
    ad = a.detach()
    bd = b.detach()
    if tuple(ad.shape) != tuple(bd.shape):
        return False
    if ad.numel() == 0:
        return True
    if ad.device != bd.device:
        bd = bd.to(device=ad.device)
    if ad.dtype == bd.dtype:
        return bool(torch.equal(ad, bd))
    # Never narrow uint16/uint32/uint64 to signed int64 (prevents 2^64-1 wrapping to -1; closes R9-3!)
    if ad.dtype in _UNSUPPORTED_UINT_DTYPES or bd.dtype in _UNSUPPORTED_UINT_DTYPES:
        a_list = ad.reshape(-1).cpu().tolist()
        b_list = bd.reshape(-1).cpu().tolist()
        for av, bv in zip(a_list, b_list):
            if isinstance(av, float) and (not math.isfinite(av) or not av.is_integer()):
                return False
            if isinstance(bv, float) and (not math.isfinite(bv) or not bv.is_integer()):
                return False
            if int(av) != int(bv):
                return False
        return True
    if ad.is_floating_point() and bd.is_floating_point():
        return bool(torch.equal(ad.to(dtype=torch.float64), bd.to(dtype=torch.float64)))
    if (not ad.is_floating_point()) and (not bd.is_floating_point()):
        return bool(torch.equal(ad.to(dtype=torch.int64), bd.to(dtype=torch.int64)))
    # Mixed float vs signed integer/bool: exact in FP64 on [-2^53, 2^53], exact Python int comparison beyond!
    f_t, i_t = (ad.to(dtype=torch.float64), bd.to(dtype=torch.int64)) if ad.is_floating_point() else (bd.to(dtype=torch.float64), ad.to(dtype=torch.int64))
    if not bool(torch.isfinite(f_t).all().item()):
        return False
    if not bool(torch.equal(f_t, torch.trunc(f_t))):
        return False
    exact_lim = float(1 << 53)
    in_f64_exact = (f_t.abs() <= exact_lim) & (i_t.abs() <= (1 << 53))
    if bool(in_f64_exact.all().item()):
        return bool(torch.equal(f_t, i_t.to(dtype=torch.float64)))
    if not bool(torch.equal(f_t[in_f64_exact], i_t[in_f64_exact].to(dtype=torch.float64))):
        return False
    rem = ~in_f64_exact
    f_rem = f_t[rem].cpu().tolist()
    i_rem = i_t[rem].cpu().tolist()
    return all(int(fv) == int(iv) for fv, iv in zip(f_rem, i_rem))


def _reject_assign_metadata(state_dict: Any, prefix: str, local_metadata: Any, owner_name: str) -> None:
    """Reject `assign=True` / `assign_to_params_buffers=True` for any Mapping (`dict`, `UserDict`, etc.) or malformed metadata (closes R9-2 & R10-1!)."""
    if local_metadata is not None:
        if not isinstance(local_metadata, _abc.Mapping):
            raise ValueError(
                f"{owner_name}.load_state_dict expected Mapping for local_metadata, got {type(local_metadata).__name__}"
            )
        if bool(local_metadata.get("assign_to_params_buffers", False)):
            raise ValueError(
                f"{owner_name}.load_state_dict rejected assign_to_params_buffers=True in local_metadata before mutation"
            )
    sd_meta = getattr(state_dict, "_metadata", None)
    if sd_meta is not None:
        if not isinstance(sd_meta, _abc.Mapping):
            raise ValueError(
                f"{owner_name}.load_state_dict expected Mapping for state_dict._metadata, got {type(sd_meta).__name__}"
            )
        p_root = prefix[:-1] if prefix.endswith(".") else prefix
        for m_k, m_v in sd_meta.items():
            in_subtree = (prefix == "") or (m_k == p_root) or (isinstance(m_k, str) and m_k.startswith(prefix))
            if not in_subtree:
                continue
            if not isinstance(m_v, _abc.Mapping):
                raise ValueError(
                    f"{owner_name}.load_state_dict expected Mapping for state_dict._metadata[{m_k!r}], got {type(m_v).__name__}"
                )
            if bool(m_v.get("assign_to_params_buffers", False)):
                raise ValueError(
                    f"{owner_name}.load_state_dict rejected assign_to_params_buffers=True in "
                    f"state_dict._metadata[{m_k!r}] before mutation"
                )


def _tx_get_stack() -> list[dict[str, Any]]:
    st = getattr(_PREFLIGHT_TLS, "tx_stack", None)
    if st is None:
        st = []
        _PREFLIGHT_TLS.tx_stack = st
    return st


def _tx_restore_and_pop(tx: dict[str, Any]) -> None:
    """Restore every backed-up param/buffer in-place and preserve exact Parameter object identities (closes R10-1!)."""
    with torch.no_grad():
        for sub_mod, saved_params, saved_bufs in tx["sub_refs"]:
            sub_mod._parameters.clear()
            sub_mod._parameters.update(saved_params)
            sub_mod._buffers.clear()
            sub_mod._buffers.update(saved_bufs)
        for target_t, saved_clone in tx["backup"]:
            target_t.copy_(saved_clone)


def _tx_descendant_pre_load_hook(
    sub_mod: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Picklable descendant pre-load hook rejecting nested `assign_to_params_buffers` and rolling back root atomically (closes R10-1!)."""
    try:
        _reject_assign_metadata(state_dict, prefix, local_metadata, type(sub_mod).__name__)
    except ValueError:
        stack = _tx_get_stack()
        for idx in range(len(stack) - 1, -1, -1):
            if sub_mod in stack[idx]["submodules"]:
                tx = stack.pop(idx)
                _tx_restore_and_pop(tx)
        raise


def _tx_root_post_load_hook(root_mod: nn.Module, _incompatible: Any) -> None:
    """Picklable post-load hook clearing active root transaction backup on successful load (closes R10-1!)."""
    stack = _tx_get_stack()
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx]["root"] is root_mod:
            stack.pop(idx)


def _tx_begin_root_backup(root_mod: nn.Module, owner_name: str) -> None:
    """Snapshot live params/buffers and idempotently arm picklable descendant hooks on every submodule (closes R10-1!)."""
    stack = _tx_get_stack()
    # Clear any stale backup for the same root from an earlier aborted external wrapper load
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx]["root"] is root_mod:
            stack.pop(idx)
    # If already inside an enclosing ChordV67 root transaction (e.g. ChordV67 -> vision_stem), let outer tx own backup!
    if any(root_mod in tx["submodules"] for tx in stack):
        return
    submods = list(root_mod.modules())
    backup: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen_ids: set[int] = set()
    sub_refs: list[tuple[nn.Module, dict[str, Any], dict[str, Any]]] = []
    for sub in submods:
        sub_refs.append((sub, dict(sub._parameters), dict(sub._buffers)))
        for p in sub._parameters.values():
            if p is not None and id(p) not in seen_ids and p.device.type != "meta":
                seen_ids.add(id(p))
                backup.append((p, p.detach().clone()))
        non_pers = getattr(sub, "_non_persistent_buffers_set", set())
        for b_nm, b in sub._buffers.items():
            if b is not None and b_nm not in non_pers and id(b) not in seen_ids and b.device.type != "meta":
                seen_ids.add(id(b))
                backup.append((b, b.detach().clone()))
        if not any(getattr(h, "hook", h) is _tx_descendant_pre_load_hook for h in sub._load_state_dict_pre_hooks.values()):
            sub._register_load_state_dict_pre_hook(_tx_descendant_pre_load_hook, with_module=True)
    stack.append({
        "root": root_mod,
        "owner_name": owner_name,
        "submodules": set(submods),
        "backup": backup,
        "sub_refs": sub_refs,
    })


def _tx_abort_root_backup(root_mod: nn.Module) -> None:
    """Restore & pop active transaction for `root_mod` if a direct `load_state_dict` call raises mid-load."""
    stack = _tx_get_stack()
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx]["root"] is root_mod:
            tx = stack.pop(idx)
            _tx_restore_and_pop(tx)


def _preflight_module_state_dict(
    module: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    strict: bool,
    owner_name: str,
    local_metadata: Any = None,
) -> None:
    """Shared alias-aware atomic preflight validating keys, shapes, layouts, devices, address overlap, copyability & tied aliases BEFORE mutation (closes R6-7, R2-2, R7-4, R8-2, R9-1, R9-2, R9-3 & Adv F!)."""
    _reject_assign_metadata(state_dict, prefix, local_metadata, owner_name)
    expected: dict[str, torch.Tensor] = {}
    for name, p in module.named_parameters(remove_duplicate=False):
        expected[f"{prefix}{name}"] = p
    for sub_name, sub_mod in module.named_modules(remove_duplicate=False):
        non_pers = getattr(sub_mod, "_non_persistent_buffers_set", set())
        for b_name, buf in sub_mod._buffers.items():
            if buf is None or b_name in non_pers:
                continue
            full_k = f"{prefix}{sub_name}.{b_name}" if sub_name else f"{prefix}{b_name}"
            expected[full_k] = buf
    if strict:
        miss = [k for k in expected.keys() if k not in state_dict]
        unexp = [k for k in state_dict.keys() if k.startswith(prefix) and k not in expected]
        if miss or unexp:
            raise RuntimeError(
                f"{owner_name}.load_state_dict(strict=True) key mismatch before mutation: "
                f"missing={miss[:5]} (total {len(miss)}), unexpected={unexp[:5]} (total {len(unexp)})"
            )
    # Index live destination ABSOLUTE byte-address intervals per device so distinct storages aliasing
    # overlapping memory (e.g., `torch.from_numpy(sd["emb.weight"].numpy()[1])`) are caught (closes R9-1!).
    dst_spans_by_dev: dict[torch.device, list[tuple[int, int, int, torch.Tensor]]] = {}
    seen_dst_ids: set[int] = set()
    for dst_t in expected.values():
        did = id(dst_t)
        if did in seen_dst_ids or dst_t.device.type == "meta" or dst_t.numel() == 0 or dst_t.layout != torch.strided:
            continue
        seen_dst_ids.add(did)
        d_lo, d_hi = _strided_abs_byte_span(dst_t)
        dst_spans_by_dev.setdefault(dst_t.device, []).append((did, d_lo, d_hi, dst_t))

    seen_by_target: dict[int, tuple[str, torch.Tensor]] = {}
    for k, dst_t in expected.items():
        if k not in state_dict:
            continue
        src_t = state_dict[k]
        if not isinstance(src_t, torch.Tensor):
            raise RuntimeError(f"{owner_name}.load_state_dict expected tensor for {k!r}, got {type(src_t).__name__}")
        if src_t.is_sparse or src_t.layout != torch.strided or src_t.is_nested or src_t.is_quantized:
            raise RuntimeError(
                f"{owner_name}.load_state_dict rejected non-strided/sparse/nested/quantized tensor for {k!r} "
                f"(layout={src_t.layout}) before mutation"
            )
        if src_t.dtype in _UNSUPPORTED_UINT_DTYPES:
            raise RuntimeError(
                f"{owner_name}.load_state_dict rejected unsupported unsigned integer dtype {src_t.dtype} "
                f"for {k!r} before mutation (closes R9-3)"
            )
        if src_t.device.type == "meta" and dst_t.device.type != "meta":
            raise RuntimeError(
                f"{owner_name}.load_state_dict rejected meta tensor for {k!r} into {dst_t.device} before mutation"
            )
        if tuple(src_t.shape) != tuple(dst_t.shape):
            raise RuntimeError(
                f"{owner_name}.load_state_dict size mismatch for {k!r} before mutation: "
                f"checkpoint has {tuple(src_t.shape)}, model expects {tuple(dst_t.shape)}"
            )
        if src_t.is_complex() and not dst_t.is_complex():
            raise RuntimeError(
                f"{owner_name}.load_state_dict rejected complex tensor {src_t.dtype} into {dst_t.dtype} for {k!r}"
            )
        # Reject ANY absolute byte-address intersection with live destinations unless exact identical view (closes R9-1!)
        if src_t.device.type != "meta" and src_t.numel() > 0:
            s_lo, s_hi = _strided_abs_byte_span(src_t)
            for other_did, d_lo, d_hi, other_dst in dst_spans_by_dev.get(src_t.device, ()):
                if s_lo < d_hi and d_lo < s_hi:
                    same_exact_view = (
                        other_did == id(dst_t)
                        and int(src_t.data_ptr()) == int(other_dst.data_ptr())
                        and tuple(src_t.stride()) == tuple(other_dst.stride())
                        and src_t.dtype == other_dst.dtype
                        and src_t.is_neg() == other_dst.is_neg()
                        and src_t.is_conj() == other_dst.is_conj()
                    )
                    if not same_exact_view:
                        raise RuntimeError(
                            f"{owner_name}.load_state_dict rejected overlapping memory address range for {k!r} "
                            f"before mutation (clone transposed or aliased tensors before loading)"
                        )
        # Dry-run 1-element copy check catches any dtype/device copy incompatibility BEFORE live mutation!
        if dst_t.device.type != "meta":
            try:
                if src_t.numel() > 0:
                    dst_t.new_empty((1,)).copy_(src_t.detach().reshape(-1)[:1])
                else:
                    dst_t.new_empty((0,)).copy_(src_t.detach().reshape(0))
            except Exception as exc:
                raise RuntimeError(
                    f"{owner_name}.load_state_dict copy preflight failed for {k!r} "
                    f"({src_t.dtype}@{src_t.device} -> {dst_t.dtype}@{dst_t.device}): {exc}"
                ) from exc
        tid = id(dst_t)
        if tid in seen_by_target:
            prev_k, prev_t = seen_by_target[tid]
            if src_t is not prev_t and not _exact_tensors_equal(src_t, prev_t):
                raise RuntimeError(
                    f"{owner_name}.load_state_dict tied-alias mismatch before mutation: "
                    f"{prev_k!r} ({prev_t.dtype}) and {k!r} ({src_t.dtype}) share target tensor but differ"
                )
        else:
            seen_by_target[tid] = (k, src_t)


def _vision_stem_pre_load_hook(
    mod: ChordVisionStemV67,
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Picklable pre-load hook validating complete stem state inventory & rail_norm finiteness BEFORE mutating live params (closes R6-7, R7-4b & R9-2)."""
    _reject_assign_metadata(state_dict, prefix, local_metadata, "ChordVisionStemV67")
    key = prefix + "rail_norm.weight"
    if key in state_dict:
        src = state_dict[key]
        if not isinstance(src, torch.Tensor):
            raise ValueError(f"ChordVisionStemV67.load_state_dict expected tensor for {key}, got {type(src).__name__}")
        if src.is_sparse or src.layout != torch.strided or src.is_nested or src.is_quantized or (
            src.device.type == "meta" and mod.rail_norm.weight.device.type != "meta"
        ) or src.dtype in _UNSUPPORTED_UINT_DTYPES:
            raise RuntimeError(
                f"ChordVisionStemV67.load_state_dict rejected non-strided/meta/unsupported-uint {key} before mutating model"
            )
        if tuple(src.shape) != tuple(mod.rail_norm.weight.shape):
            raise RuntimeError(
                f"ChordVisionStemV67.load_state_dict size mismatch for {key}: "
                f"checkpoint has {tuple(src.shape)}, model expects {tuple(mod.rail_norm.weight.shape)}"
            )
        if not bool(torch.isfinite(src).all().item()):
            raise ValueError(f"ChordVisionStemV67.load_state_dict rejected nonfinite {key} before mutating model")
        dst_dtype = mod.rail_norm.weight.dtype
        if not bool(torch.isfinite(src.detach().to(dtype=dst_dtype)).all().item()):
            raise ValueError(
                f"ChordVisionStemV67.load_state_dict rejected {key} overflowing target dtype {dst_dtype} before mutating model"
            )
    eff_strict = _effective_preflight_strict(strict)
    _preflight_module_state_dict(mod, state_dict, prefix, eff_strict, "ChordVisionStemV67", local_metadata=local_metadata)
    _tx_begin_root_backup(mod, "ChordVisionStemV67")


def _vision_stem_post_load_hook(mod: ChordVisionStemV67, _incompatible: Any) -> None:
    """Picklable post-load hook re-enforcing inward-rounded finite rail_norm cap (closes C7 & B5 pickle)."""
    mod.project_rail_norm_()


class ChordVisionStemV67(nn.Module):
    """Strictly O(P) ATG Linear Vision Stem for Chord v6.7 (`ChordVisionV67`).

    Replaces `BidirectionalVisionStemV66` (`O(P^2)`, 536,576 params at T2b) with
    `O(P)` `ChordVisionBlockV67` layers + Clos-3 export projections (**172,032 exact params**
    at T2b: `-67.94%` stem parameters, `-364,544` model params, `4.4x` fewer MACs at `P=256`,
    strictly linear scaling to `P=4,096+`!).

    Implements permanent Q30 rail safety (`project_rail_norm_` hard box `[-rail_gain_cap, rail_gain_cap]`)
    matching Lean `vision_rail_gain_initial_pack` & `vision_checked_stack_refinement`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 4,
        max_grid: int = 32,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        rail_dim: int = 256,
        fine_dim: int = 128,
        n_summary: int = 8,
        rail_rms_scale: float = 0.02,
        rail_gain_cap: float = 0.04,
        use_tile_mean: bool = False,
        tile_size: int = 4,
        use_cuda_scan: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.max_grid = int(max_grid)
        self.vis_dim = int(vis_dim)
        self.vis_depth = int(vis_depth)
        self.vis_heads = int(vis_heads)
        self.rail_dim = int(rail_dim)
        self.fine_dim = int(fine_dim)
        self.n_summary = int(n_summary)
        self.rail_rms_scale = float(rail_rms_scale)
        self.rail_gain_cap = float(rail_gain_cap)
        self.use_tile_mean = bool(use_tile_mean)
        self.tile_size = int(tile_size)

        self.patch_embed = nn.Conv2d(
            in_channels, vis_dim, kernel_size=patch_size, stride=patch_size
        )
        # Exact Lean `v67VisionStemParams` full-width additive separable 2D positions:
        # `(H_pos + W_pos) * d_v = (16 + 16) * 128 = 4,096` params at `max_grid=32` (`pos_grid = max_grid // 2`),
        # so ALL 4,096 positional scalars participate actively on the canonical 16x16 grid (closes B6!).
        # Larger grids up to `max_grid` interpolate smoothly along each 1D axis.
        pos_grid = max(1, self.max_grid // 2)
        self.pos_y = nn.Parameter(torch.randn(pos_grid, vis_dim) * 0.02)
        self.pos_x = nn.Parameter(torch.randn(pos_grid, vis_dim) * 0.02)
        # Learned visual summaries `[1, S, d_v]` (`S * d_v = 1,024`)
        self.summary_queries = nn.Parameter(torch.randn(1, n_summary, vis_dim) * 0.02)

        # L_v strictly O(P) structured linear visual blocks (`L_v * 73,984`)
        self.blocks = nn.ModuleList(
            ChordVisionBlockV67(
                vis_dim=vis_dim,
                vis_heads=vis_heads,
                use_tile_mean=use_tile_mean,
                tile_size=tile_size,
                use_cuda_scan=use_cuda_scan,
            )
            for _ in range(vis_depth)
        )

        # Output norms & Clos-3 export projections (`W_fine`: 1 Clos-3, `W_summary`: d_rail/d_v Clos-3)
        self.norm_out = md.RMSNorm(vis_dim)
        if fine_dim % vis_dim == 0 or vis_dim % fine_dim == 0:
            self.fine_proj: nn.Module = FusedClos3Linear(vis_dim, fine_dim, factors=3, use_cuda_ext=use_cuda_scan)
        else:
            self.fine_proj = nn.Linear(vis_dim, fine_dim, bias=False)
        if rail_dim % vis_dim == 0 or vis_dim % rail_dim == 0:
            self.sum_proj: nn.Module = FusedClos3Linear(vis_dim, rail_dim, factors=3, use_cuda_ext=use_cuda_scan)
        else:
            self.sum_proj = nn.Linear(vis_dim, rail_dim, bias=False)

        # Hard-bounded rail_norm (`vision_rail_gain_initial_pack`: permanent 200x Q30 headroom!)
        self.rail_norm = md.RMSNorm(rail_dim)
        with torch.no_grad():
            self.rail_norm.weight.fill_(rail_rms_scale)
            self.project_rail_norm_()
        # Preflight finiteness BEFORE mutating live params, then clamp inward after load (picklable named hooks, closes C7 #13!)
        self._register_load_state_dict_pre_hook(_vision_stem_pre_load_hook, with_module=True)
        self.register_load_state_dict_post_hook(_vision_stem_post_load_hook)
        self.register_load_state_dict_post_hook(_tx_root_post_load_hook)

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False):
        if assign:
            raise ValueError(
                "ChordVisionStemV67.load_state_dict(..., assign=True) is unsupported because it bypasses "
                "atomic in-place preflight and parameter-alias preservation (closes R8-2)"
            )
        prev = getattr(_PREFLIGHT_TLS, "strict", None)
        _PREFLIGHT_TLS.strict = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=False)
        except Exception:
            _tx_abort_root_backup(self)
            raise
        finally:
            _PREFLIGHT_TLS.strict = prev

    def _apply(self, fn):
        """Re-enforce inward-rounded `rail_norm` cap after `.half()`, `.bfloat16()`, `.to(...)` (closes C7!)."""
        res = super()._apply(fn)
        if hasattr(self, "rail_norm") and self.rail_norm is not None:
            self.project_rail_norm_()
        return res

    @torch.no_grad()
    def project_rail_norm_(self) -> None:
        """Enforce permanent inward-rounded hard-box gain cap `|rail_norm.weight| <= rail_gain_cap`."""
        w = self.rail_norm.weight
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("ChordVisionStemV67.rail_norm.weight contains nonfinite values (NaN/Inf)")
        cap = abs(float(self.rail_gain_cap))
        lo_in, hi_in = inward_box_bounds(-cap, cap, w.dtype)
        w.clamp_(lo_in, hi_in)

    def forward(
        self,
        images: torch.Tensor,
        return_simplex: bool = False,
    ) -> tuple:
        """Encode `[B_img, C, H, W]` -> `(summaries [B, S, d_rail], fine [B, P, d_fine], pos_yx [B, P, 2])`.

        When `return_simplex=True`, returns 5-tuple appending `(simplex8 [B, P, 8], tile_ids [B, P])`
        for V8 zero-radius coarse spatial tile addressing and 3-tier adaptive retrieval.
        """
        b = images.size(0)
        patches = self.patch_embed(images)  # [B, d_v, hp, wp]
        hp, wp = patches.size(2), patches.size(3)
        if hp > self.max_grid or wp > self.max_grid:
            raise ValueError(f"Patch grid {(hp, wp)} exceeds max_grid {self.max_grid}")

        # Full-width additive separable 2D positional encoding (1D linear interpolation when hp/wp > pos_grid)
        if hp <= self.pos_y.size(0):
            py_1d = self.pos_y[:hp]
        else:
            py_1d = F.interpolate(
                self.pos_y.transpose(0, 1).unsqueeze(0), size=hp, mode="linear", align_corners=True
            ).squeeze(0).transpose(0, 1)
        if wp <= self.pos_x.size(0):
            px_1d = self.pos_x[:wp]
        else:
            px_1d = F.interpolate(
                self.pos_x.transpose(0, 1).unsqueeze(0), size=wp, mode="linear", align_corners=True
            ).squeeze(0).transpose(0, 1)
        pos2d = (py_1d.unsqueeze(1) + px_1d.unsqueeze(0)).reshape(1, hp * wp, self.vis_dim)

        x = patches.flatten(2).transpose(1, 2) + pos2d  # [B, P, d_v]
        s = self.summary_queries.expand(b, -1, -1)  # [B, S, d_v]

        for blk in self.blocks:
            x, s = blk(x, s, hp, wp)

        fine_feats = self.fine_proj(self.norm_out(x))  # [B, P, fine_dim]
        summaries = self.rail_norm(self.sum_proj(self.norm_out(s)))  # [B, S, rail_dim]

        pos_yx = _make_pos_yx(hp, wp, b, images.device)

        if return_simplex:
            s8, tids = centered_simplex_coords_2d(
                hp, wp, tile_size=self.tile_size, device=images.device, dtype=torch.float32
            )
            return summaries, fine_feats, pos_yx, s8.unsqueeze(0).expand(b, -1, -1), tids.unsqueeze(0).expand(b, -1)
        return summaries, fine_feats, pos_yx


# ---------------- 4. Unified 3-Tier Adaptive Visual Memory Hierarchy ----------------

_F64_UNIT = 2.0 ** -53
_F64_MIN_SUB = math.nextafter(0.0, 1.0)
_F64_MIN_NORMAL = float(sys.float_info.min)
_INDEX_HMAC_SECRET = os.urandom(32)
_CERT_SAFE_EXPONENT_LIMIT = 1.0e12  # Fail-closed boundary where FP64 shift rounding exceeds 1e-4


def _gamma_f64(n_ops: int) -> float:
    nu = float(max(1, int(n_ops))) * _F64_UNIT
    return nu / max(1e-12, 1.0 - nu)


def _phi2_f64(x: float) -> float:
    """Cancellation-free `exp(x) - 1 - x >= 0` for all finite real `x` (used in §VI.4 secant gap)."""
    if abs(x) < 1.0e-3:
        return x * x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x / 120.0)))
    return max(0.0, math.expm1(x) - x)


def _safe_vec_norm_f64(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Overflow/underflow-safe FP64 L2 norm across full binary64 range, preserving NaN and +Inf (closes B1 #7)."""
    xf = x.detach().double()
    if xf.size(dim) == 0:
        shape = list(xf.shape)
        shape.pop(dim)
        return xf.new_zeros(shape, dtype=torch.float64)
    has_nan = torch.isnan(xf).any(dim=dim)
    has_inf = torch.isinf(xf).any(dim=dim)
    xf_clean = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    s = xf_clean.abs().amax(dim=dim, keepdim=True)
    nz = s > 0.0
    safe_s = torch.where(nz, s, torch.ones_like(s))
    scaled = torch.where(nz, xf_clean / safe_s, torch.zeros_like(xf_clean))
    norm_s = torch.linalg.vector_norm(scaled, ord=2, dim=dim)
    out = torch.where(nz.squeeze(dim), norm_s * s.squeeze(dim), torch.zeros_like(s.squeeze(dim)))
    out = torch.where(has_inf, torch.full_like(out, float("inf")), out)
    out = torch.where(has_nan, torch.full_like(out, float("nan")), out)
    return out


def _safe_vec_norm_ub_f64(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Certified IEEE-754 binary64 UPPER bound on L2 norm across full normal + subnormal range (closes R6-1!)."""
    xf = x.detach().double()
    dim_pos = dim if dim >= 0 else (xf.ndim + dim)
    d_len = int(xf.size(dim_pos))
    if d_len == 0:
        shape = list(xf.shape)
        shape.pop(dim_pos)
        return xf.new_zeros(shape, dtype=torch.float64)
    has_nan = torch.isnan(xf).any(dim=dim_pos)
    has_inf = torch.isinf(xf).any(dim=dim_pos)
    xf_clean = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    s_keep = xf_clean.abs().amax(dim=dim_pos, keepdim=True)
    s = s_keep.squeeze(dim_pos)
    nz = s > 0.0
    nnz = (xf_clean != 0.0).sum(dim=dim_pos)
    safe_s_keep = torch.where(s_keep > 0.0, s_keep, torch.ones_like(s_keep))
    scaled = torch.where(s_keep > 0.0, xf_clean / safe_s_keep, torch.zeros_like(xf_clean))
    norm_s = torch.linalg.vector_norm(scaled, ord=2, dim=dim_pos)
    norm_s_ub = torch.where(nnz <= 1, torch.ones_like(norm_s), norm_s * (1.0 + float(d_len + 16) * _F64_UNIT))
    pos_inf = torch.full_like(s, float("inf"))
    # Normal range (`s >= 1e-290`): outward 1-ULP bump (exact `s` for 1-nonzero vectors)
    raw_norm = norm_s_ub * s
    out_norm = torch.where(nnz <= 1, s, torch.nextafter(raw_norm, pos_inf))
    # Subnormal / near-subnormal range (`0 < s < 1e-290`): scale up by 2^100, compute in normal FP64, ceiling to 2^-1074!
    s_small = torch.where(nz & (s < 1.0e-290), s, torch.zeros_like(s))
    s_hi = torch.ldexp(s_small, torch.full_like(s_small, 100, dtype=torch.int32))
    prod_hi = norm_s_ub * s_hi
    is_sub_res = prod_hi < (_F64_MIN_NORMAL * (2.0 ** 100))
    q_sub = torch.ldexp(prod_hi, torch.full_like(prod_hi, 974, dtype=torch.int32))
    sub_ceil = torch.ldexp(torch.ceil(q_sub), torch.full_like(q_sub, -1074, dtype=torch.int32))
    near_norm = torch.nextafter(
        torch.ldexp(prod_hi, torch.full_like(prod_hi, -100, dtype=torch.int32)), pos_inf
    )
    out_small = torch.where(nnz <= 1, s, torch.where(is_sub_res, sub_ceil, near_norm))
    out = torch.where(nz, torch.where(s >= 1.0e-290, out_norm, out_small), torch.zeros_like(s))
    out = torch.where(has_inf, pos_inf, out)
    out = torch.where(has_nan, torch.full_like(out, float("nan")), out)
    return out


def _safe_vec_norm_log_ub_f64(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exponent-separated outward UPPER bound on `log(||x||_2)` with zero subnormal loss (closes R6-1!)."""
    xf = x.detach().double()
    dim_pos = dim if dim >= 0 else (xf.ndim + dim)
    d_len = int(xf.size(dim_pos))
    if d_len == 0:
        shape = list(xf.shape)
        shape.pop(dim_pos)
        return xf.new_full(shape, -math.inf, dtype=torch.float64)
    has_nan = torch.isnan(xf).any(dim=dim_pos)
    has_inf = torch.isinf(xf).any(dim=dim_pos)
    xf_clean = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    s_keep = xf_clean.abs().amax(dim=dim_pos, keepdim=True)
    s = s_keep.squeeze(dim_pos)
    nz = s > 0.0
    nnz = (xf_clean != 0.0).sum(dim=dim_pos)
    safe_s_keep = torch.where(s_keep > 0.0, s_keep, torch.ones_like(s_keep))
    scaled = torch.where(s_keep > 0.0, xf_clean / safe_s_keep, torch.zeros_like(xf_clean))
    norm_s = torch.linalg.vector_norm(scaled, ord=2, dim=dim_pos)
    norm_s_ub = torch.where(nnz <= 1, torch.ones_like(norm_s), norm_s * (1.0 + float(d_len + 16) * _F64_UNIT))
    log_s = torch.log(torch.where(nz, s, torch.ones_like(s)))
    log_ns = torch.log(norm_s_ub.clamp_min(1.0))
    log_sum = log_s + log_ns
    log_ub = log_sum + 8.0 * _F64_UNIT * (1.0 + log_s.abs() + log_ns.abs())
    out = torch.where(nz, log_ub, torch.full_like(log_ub, -math.inf))
    out = torch.where(has_inf, torch.full_like(out, float("inf")), out)
    out = torch.where(has_nan, torch.full_like(out, float("nan")), out)
    return out


def _vec_norm_le_exact_f64(diff: torch.Tensor, bound: float) -> bool:
    """Exact mathematical check `||diff||_2 <= bound` without subnormal norm underestimation (closes R6-1!)."""
    if math.isnan(bound) or bound < 0.0:
        return False
    d64 = diff.detach().double().reshape(-1)
    if not bool(torch.isfinite(d64).all().item()):
        return False
    if math.isinf(bound):
        return bound > 0.0
    if d64.numel() == 0:
        return True
    ub = float(_safe_vec_norm_ub_f64(d64, dim=0).item())
    if ub <= bound:
        return True
    raw = float(_safe_vec_norm_f64(d64, dim=0).item())
    lb = raw * (1.0 - float(d64.numel() + 16) * _F64_UNIT) - 4.0 * math.sqrt(float(d64.numel())) * _F64_MIN_SUB
    if lb > bound:
        return False
    # Exact IEEE-754 dyadic integer squared-norm comparison (100% exact on normals & subnormals, zero Fraction GCD cost!)
    nz_pairs: list[tuple[int, int]] = []
    for val in d64.tolist():
        if val != 0.0:
            mv, ev = math.frexp(abs(val))
            nz_pairs.append((int(math.ldexp(mv, 53)), ev - 53))
    if not nz_pairs:
        return True
    if bound == 0.0:
        return False
    mb_f, eb = math.frexp(bound)
    mb_i = int(math.ldexp(mb_f, 53))
    eb_i = eb - 53
    e_min = min(eb_i, min(e for _, e in nz_pairs))
    sq_sum = 0
    for mi, ei in nz_pairs:
        term = mi << (ei - e_min)
        sq_sum += term * term
    b_scaled = mb_i << (eb_i - e_min)
    return sq_sum <= (b_scaled * b_scaled)


def _exact_max_vec_norm_ub_f64(v64: torch.Tensor) -> float:
    """Exact minimal IEEE-754 FP64 upper bound `M` such that mathematical `||v_i||_2 <= M` for ALL rows (closes R7-1!)."""
    if v64.numel() == 0 or v64.size(0) == 0:
        return 0.0
    ubs = _safe_vec_norm_ub_f64(v64, dim=-1)
    max_ub = float(ubs.max().item())
    if not math.isfinite(max_ub):
        return float("inf")
    if max_ub == 0.0:
        return 0.0
    raws = _safe_vec_norm_f64(v64, dim=-1)
    cand = float(raws.max().item())
    if (not math.isfinite(cand)) or cand <= 0.0:
        cand = _F64_MIN_SUB
    bumped = False
    active_idx = torch.nonzero(ubs > cand, as_tuple=False).view(-1).tolist()
    for ri in active_idx:
        row = v64[ri]
        while cand < max_ub and not _vec_norm_le_exact_f64(row, cand):
            cand = math.nextafter(cand, math.inf)
            bumped = True
        if cand >= max_ub:
            break
    if not bumped:
        # Check if raw rounded upward by 1-2 ULPs beyond the exact mathematical maximum
        while cand > 0.0:
            prev = math.nextafter(cand, 0.0)
            prev_idx = torch.nonzero(ubs > prev, as_tuple=False).view(-1).tolist()
            if all(_vec_norm_le_exact_f64(v64[ri], prev) for ri in prev_idx):
                cand = prev
            else:
                break
    return cand


def _combine_pos_scale_f64(factors: list[float]) -> float:
    """Exact exponent-separated positive product via `frexp`/`ldexp` (never loses intermediate subnormals)."""
    mant = 1.0
    exp_sum = 0
    for fv in factors:
        if fv == 0.0:
            return 0.0
        if (not math.isfinite(fv)) or fv < 0.0:
            return float("inf")
        m_i, e_i = math.frexp(fv)
        mant *= m_i
        exp_sum += e_i
    try:
        return math.ldexp(mant, exp_sum)
    except OverflowError:
        return float("inf")


def _safe_mat_fro_f64(mat: torch.Tensor) -> float:
    """Overflow/underflow-safe FP64 Frobenius norm (closes B1/B2)."""
    if mat.numel() == 0:
        return 0.0
    return float(_safe_vec_norm_f64(mat.reshape(-1), dim=0).item())


def _safe_mat_op2_f64(mat: torch.Tensor) -> float:
    """Overflow/underflow-safe FP64 spectral norm via max-abs prescaling, preserving NaN/+Inf (closes B1/B2)."""
    if mat.numel() == 0:
        return 0.0
    mf = mat.detach().double()
    if bool(torch.isnan(mf).any().item()):
        return float("nan")
    if bool(torch.isinf(mf).any().item()):
        return float("inf")
    s_t = mf.abs().max()
    s = float(s_t.item())
    if s == 0.0:
        return 0.0
    return float(torch.linalg.matrix_norm(mf / s_t, ord=2).item()) * s


def _shifted_pair_diff(s1: float, c1: float, s2: float, c2: float) -> float:
    """Exact log-ratio `log((c1 * exp(s1)) / (c2 * exp(s2))) = (s1 - s2) + (log(c1) - log(c2))`."""
    return (s1 - s2) + (math.log(c1) - math.log(c2))


def _shifted_sum(terms: list[tuple[float, float]]) -> tuple[float, float]:
    """Jointly-normalized shifted sum `sum_i c_i * exp(s_i) = Z * exp(S)` (closes B2!).

    Orders terms by joint magnitude `(s_i - s_dom) + (log(c_i) - log(c_dom))` so neither huge shifts
    (`1e18`) nor huge/tiny coefficients (`1e±180`) can drop dominant contributions or absorb `log(Z)`.
    """
    dom_s = -math.inf
    dom_c = 0.0
    for s_i, c_i in terms:
        if c_i <= 0.0 or s_i == -math.inf:
            continue
        if math.isinf(s_i) or math.isinf(c_i) or math.isnan(s_i) or math.isnan(c_i):
            return float("inf"), float("inf")
        if dom_c == 0.0:
            dom_s, dom_c = s_i, c_i
        elif _shifted_pair_diff(s_i, c_i, dom_s, dom_c) > 0.0:
            dom_s, dom_c = s_i, c_i
    if dom_c == 0.0:
        return -math.inf, 0.0
    z_rel = 0.0
    for s_i, c_i in terms:
        if c_i <= 0.0 or s_i == -math.inf:
            continue
        diff = _shifted_pair_diff(s_i, c_i, dom_s, dom_c)
        if diff >= -745.0:
            z_rel += math.exp(min(diff, 0.0))
    prod = dom_c * z_rel
    if 1e-200 <= prod <= 1e200:
        return dom_s, prod
    return dom_s + math.log(z_rel), dom_c


def _shifted_max(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Return the larger of two positive shifted numbers `(s, c)` representing `c * exp(s)`."""
    s1, c1 = a
    s2, c2 = b
    if c1 <= 0.0 or s1 == -math.inf:
        return b
    if c2 <= 0.0 or s2 == -math.inf:
        return a
    if math.isinf(s1) or math.isinf(c1):
        return a
    if math.isinf(s2) or math.isinf(c2):
        return b
    return a if _shifted_pair_diff(s1, c1, s2, c2) >= 0.0 else b


def _shifted_ratio(
    s_num: float,
    c_num: float,
    s_den: float,
    c_den: float,
    *,
    upper_bound: bool = False,
) -> float:
    """Compute `(c_num * exp(s_num)) / (c_den * exp(s_den))` without overflow or silent underflow (closes B2!)."""
    if c_num <= 0.0 or s_num == -math.inf:
        return 0.0
    if math.isinf(s_num) or math.isinf(c_num) or math.isnan(s_num) or math.isnan(c_num):
        return float("inf")
    if c_den <= 0.0 or s_den == -math.inf or math.isnan(s_den) or math.isnan(c_den):
        return float("inf")
    if math.isinf(s_den) or math.isinf(c_den):
        return _F64_MIN_SUB if upper_bound else 0.0
    diff = s_num - s_den
    if -300.0 <= diff <= 300.0:
        ratio_c = c_num / c_den
        if 1e-200 <= ratio_c <= 1e200:
            val = ratio_c * math.exp(diff)
            if not math.isfinite(val):
                return float("inf")
            if upper_bound:
                return _F64_MIN_SUB if val == 0.0 else val * (1.0 + 1e-12)
            return val
    log_val = _shifted_pair_diff(s_num, c_num, s_den, c_den)
    if log_val > 709.0:
        return float("inf")
    if log_val < -745.0:
        return _F64_MIN_SUB if upper_bound else 0.0
    val = math.exp(log_val)
    if upper_bound:
        return _F64_MIN_SUB if val == 0.0 else val * (1.0 + 1e-12)
    return val


def _shifted_sinh_from_log_d(base_shift: float, w_coeff: float, log_d: float) -> tuple[float, float]:
    """Compute `w_coeff * exp(base_shift) * sinh(exp(log_d))` as a shifted pair `(s, c)`."""
    if w_coeff <= 0.0 or log_d == -math.inf or base_shift == -math.inf:
        return -math.inf, 0.0
    if math.isinf(base_shift) or math.isinf(w_coeff) or math.isinf(log_d):
        return float("inf"), float("inf")
    if -700.0 <= log_d <= 3.0:
        d = math.exp(log_d)
        return base_shift, w_coeff * math.sinh(d)
    if log_d > 3.0:
        if log_d > 709.0:
            return float("inf"), float("inf")
        return base_shift + math.exp(log_d), 0.5 * w_coeff
    return base_shift + log_d, w_coeff * (1.0 + 1e-12)


def _shifted_cosh_minus_1_from_log_d(base_shift: float, w_coeff: float, log_d: float) -> tuple[float, float]:
    """Compute `w_coeff * exp(base_shift) * (cosh(d) - 1) = 2 * w_coeff * exp(base_shift) * sinh(d/2)^2`."""
    if w_coeff <= 0.0 or log_d == -math.inf or base_shift == -math.inf:
        return -math.inf, 0.0
    if math.isinf(base_shift) or math.isinf(w_coeff) or math.isinf(log_d):
        return float("inf"), float("inf")
    if -350.0 <= log_d <= 3.0:
        sh = math.sinh(0.5 * math.exp(log_d))
        return base_shift, 2.0 * w_coeff * sh * sh
    if log_d > 3.0:
        if log_d > 709.0:
            return float("inf"), float("inf")
        return base_shift + math.exp(log_d), 0.5 * w_coeff
    return base_shift + 2.0 * log_d, 0.5 * w_coeff * (1.0 + 1e-12)


def _shifted_cosh_from_log_d(base_shift: float, w_coeff: float, log_d: float) -> tuple[float, float]:
    """Compute `w_coeff * exp(base_shift) * cosh(exp(log_d))` as a shifted pair `(s, c)`."""
    if w_coeff <= 0.0 or base_shift == -math.inf:
        return -math.inf, 0.0
    if math.isinf(base_shift) or math.isinf(w_coeff):
        return float("inf"), float("inf")
    if log_d == -math.inf or log_d < -20.0:
        return base_shift, w_coeff
    if log_d <= 3.0:
        return base_shift, w_coeff * math.cosh(math.exp(log_d))
    if log_d > 709.0:
        return float("inf"), float("inf")
    d = math.exp(log_d)
    return base_shift + d, 0.5 * w_coeff * (1.0 + math.exp(-2.0 * min(d, 700.0)))


def _shifted_scale(pair: tuple[float, float], log_factor: float) -> tuple[float, float]:
    """Multiply shifted pair `(s, c)` by `exp(log_factor)` without losing precision on large `s`."""
    s, c = pair
    if c <= 0.0 or s == -math.inf or log_factor == -math.inf:
        return -math.inf, 0.0
    if math.isinf(s) or math.isinf(c) or math.isinf(log_factor):
        return float("inf"), float("inf")
    if -300.0 <= log_factor <= 300.0:
        prod = c * math.exp(log_factor)
        if 1e-200 <= prod <= 1e200:
            return s, prod
    return s + log_factor, c


def _eval_exact_tile_terms(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    w_c: torch.Tensor,
    log_w_c: torch.Tensor,
    q64: torch.Tensor,
    tau_f: float,
) -> tuple[float, float, torch.Tensor]:
    """Canonical cancellation-free shifted `(shift, z_shifted, a_unit)` for one tile or rail set (closes B2!).

    - ALWAYS accumulates denominators from strictly NON-NEGATIVE weights (never `w + w*expm1`
      subtraction, fixing `omega=[3.33e-16, 1], tau=40` returning `1.4715` for `M=1`!).
    - Prescales `w_c` by `w_max` BEFORE weighting `v_c` so `omega=1e-90, v=1e-250` never underflows.
    - Reserves `expm1` numerator precision boost strictly for tiny score spread `min(delta_s) >= -1e-4`
      (preserving `tau=1e-200` sub-ULP accuracy while guaranteeing `||a_unit||_2 <= M` everywhere!).
    """
    scores = tau_f * (k_c @ q64)  # [m_c]
    s_max = float(scores.max().item())
    delta_s = scores - s_max  # <= 0 everywhere
    # Tensor/tensor IEEE-754 division avoids PyTorch CUDA `div(tensor, scalar)` reciprocal overflow on FP64 subnormal `5e-324`!
    w_max_t = w_c.max()
    w_max = float(w_max_t.item())
    w_s = w_c / w_max_t  # in (0, 1], max == 1.0
    log_w_max = math.log(w_max)

    # Check if ALL scores lie within tiny spread `[-1e-4, 0]` AND weights are well-conditioned:
    min_ds = float(delta_s.min().item())
    if min_ds >= -1.0e-4:
        ew = w_s * torch.exp(delta_s)  # strictly positive in (0, 1]!
        z_pos_t = ew.sum()
        z_pos = float(z_pos_t.item())
        if z_pos > 0.0 and math.isfinite(z_pos):
            # Exact positive denom + cancellation-aware expm1 numerator for tiny diffs (`tau=1e-200`)!
            a_num = (w_s @ v_c) + ((w_s * torch.expm1(delta_s)) @ v_c)
            s_out, c_out = _shifted_scale((s_max, z_pos), log_w_max)
            return s_out, c_out, a_num / z_pos_t

    # General regime: strictly non-negative joint `(scores - s_max) + log(w_s)` weights in [0, 1]
    rel = delta_s + (log_w_c - log_w_max)  # <= 0 everywhere, immune to s_max=1e18 absorption!
    rel_max = float(rel.max().item())
    ew = torch.exp(rel - rel_max)  # in [0, 1], max == 1.0 -> ZERO cancellation & ZERO v-underflow!
    z_pos_t = ew.sum()
    z_pos = float(z_pos_t.item())
    s_out, c_out = _shifted_scale((s_max, z_pos), log_w_max + rel_max)
    return s_out, c_out, (ew @ v_c) / z_pos_t


def _hash_tensor_into(h: "hashlib._Hash", t: torch.Tensor | None) -> None:
    if t is None:
        h.update(b"NONE")
        return
    if t.device.type != "cpu" and t.is_inference():
        raise ValueError(
            "Adaptive3TierVisualMemory cannot authenticate unversioned non-CPU inference tensors (closes B3 #9)"
        )
    h.update(struct.pack("<QQQ", id(t), int(t.data_ptr()), int(t.storage_offset())))
    h.update(repr((tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device), bool(t.is_neg()), bool(t.is_conj()))).encode())
    ver = -1 if t.is_inference() else int(t._version)
    h.update(struct.pack("<q", ver))
    if t.device.type == "cpu":
        # Zero GPU syncs: hash exact raw bytes on CPU so even inference/numpy mutation is caught!
        h.update(t.detach().resolve_conj().resolve_neg().contiguous().numpy().tobytes())


def _compute_index_summary_seal(index: dict[str, Any]) -> bytes:
    """Compute keyed BLAKE2b integrity seal over ALL query-used summary tensors, scalars & fine-seal bindings (closes B3 #9!).

    Deliberately ignores extra caller-attached keys on `index` or `index["root"]` (for full
    interoperability with `multihop_and_logit_certs_v67.py`) and NEVER dereferences `fine_k/fine_v/fine_w`
    so Tier-0 / Tier-1 lazy evaluation stays 100% genuine.
    """
    h = hashlib.blake2b(key=_INDEX_HMAC_SECRET, digest_size=32)
    h.update(repr((
        int(index["p_cnt"]),
        int(index["dk"]),
        int(index["dv"]),
        str(index["device"]),
        float(index["max_v_norm"]),
        bool(index["use_first_order"]),
        index["low_rank"],
        bool(index["has_k_v8"]),
        int(index.get("unique_factor_storage_scalars", 0)),
        bool(index.get("safe_envelope_ok", False)),
    )).encode())
    root = index.get("root")
    if root is None:
        h.update(b"NO_ROOT")
    else:
        h.update(repr((
            float(root["w_tot"]),
            float(root["log_w_tot"]),
            float(root["r0"]),
            float(root.get("log_r0", -math.inf)),
            root.get("w0_term"),
        )).encode())
        for k_t in ("kbar0", "vsum0", "vmean0", "k_abs_mean0", "k_abs_max0", "k_lo0", "k_hi0"):
            _hash_tensor_into(h, root.get(k_t))
    tiles = index.get("tiles", [])
    h.update(struct.pack("<Q", len(tiles)))
    for td in tiles:
        h.update(repr((
            int(td["tid"]),
            int(td["m_c"]),
            float(td["w_sum"]),
            float(td["w_cov_sum"]),
            float(td["cov_scale"]),
            float(td["log_w"]),
            float(td["delta_c"]),
            float(td.get("log_delta_c", -math.inf)),
            float(td["eta_r"]),
            float(td["eta_r_scaled"]),
            td.get("w_term"),
        )).encode())
        for k_t in ("kbar", "kv8", "vsum", "vmean", "b_fac", "a_fac", "cov", "k_abs_mean", "k_abs_max", "k_lo", "k_hi"):
            _hash_tensor_into(h, td.get(k_t))
    # Bind ordered fine-tile seals into summary seal so fine arrays+seals cannot be swapped across indexes!
    fine_seals = index.get("_v67_fine_seals")
    if not isinstance(fine_seals, tuple) or len(fine_seals) != len(tiles):
        raise ValueError(
            "Adaptive3TierVisualMemory index has malformed _v67_fine_seals metadata; certificates invalidated"
        )
    for fs in fine_seals:
        if not isinstance(fs, bytes) or len(fs) != 32:
            raise ValueError(
                "Adaptive3TierVisualMemory index has malformed fine-tile seal entry; certificates invalidated"
            )
        h.update(fs)
    digest = h.digest()
    if len(digest) != 32:
        raise ValueError("Adaptive3TierVisualMemory summary seal digest length mismatch")
    return digest


_SAFE_ENV_MIN: float = 1e-20
_SAFE_ENV_MAX: float = 1e20
_SAFE_TAU_MAX: float = 1e4


def _tensor_in_safe_envelope(t: torch.Tensor | None) -> bool:
    """Coarse normal-scale envelope check `[1e-20, 1e20]` for active nonzero entries (fail-closed outside)."""
    if t is None or t.numel() == 0:
        return True
    a = t.detach().abs()
    nz = a > 0.0
    if not bool(nz.any().item()):
        return True
    nz_vals = a[nz]
    return bool((nz_vals >= _SAFE_ENV_MIN).all().item() and (nz_vals <= _SAFE_ENV_MAX).all().item())


def _compute_fine_tile_seal(k7_c: torch.Tensor, v_c: torch.Tensor, w_c: torch.Tensor, log_w_c: torch.Tensor) -> bytes:
    h = hashlib.blake2b(key=_INDEX_HMAC_SECRET, digest_size=32)
    for t in (k7_c, v_c, w_c, log_w_c):
        _hash_tensor_into(h, t)
    return h.digest()


def _verify_index_summary_integrity(index: dict[str, Any]) -> None:
    seal = index.get("_v67_summary_seal")
    if not isinstance(seal, bytes) or len(seal) != 32:
        raise ValueError(
            "Adaptive3TierVisualMemory index summary seal missing or malformed; cached certificates invalidated"
        )
    expected = _compute_index_summary_seal(index)
    if len(expected) != 32 or not hmac.compare_digest(seal, expected):
        raise ValueError(
            "Adaptive3TierVisualMemory index summary was mutated or forged after build_index; "
            "cached certificates invalidated"
        )


def _verify_fine_tile_integrity(
    index: dict[str, Any],
    idx_c: int,
    k7_c: torch.Tensor,
    v_c: torch.Tensor,
    w_c: torch.Tensor,
    log_w_c: torch.Tensor,
) -> None:
    seals = index.get("_v67_fine_seals")
    if (
        not isinstance(seals, tuple)
        or idx_c < 0
        or idx_c >= len(seals)
        or seals[idx_c] != _compute_fine_tile_seal(k7_c, v_c, w_c, log_w_c)
    ):
        raise ValueError(
            f"Adaptive3TierVisualMemory fine tile {idx_c} was mutated after build_index; certificates invalidated"
        )


def partition_visual_tiles(
    p_cnt: int,
    tile_size: int,
    device: torch.device,
    *,
    grid_hw: tuple[int, int] | None = None,
    pos_yx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Canonical spatial tile partition shared by GAT compactness loss and 3-tier retrieval (closes B4 #10).

    - When `grid_hw=(hp, wp)` is supplied (or inferred from `pos_yx`), uses exact 2D tiling
      `partition_visual_tiles_2d(hp, wp, tile_size)` for both square AND rectangular grids!
    - Otherwise, for square grids (`hp * hp == p_cnt`), delegates to `partition_visual_tiles_2d(hp, hp, tile_size)`.
    - For unstructured non-square record sets, partitions sequentially into pages of size `tile_size^2`.
    """
    t = max(1, int(tile_size))
    if p_cnt <= 0:
        return torch.empty((0,), device=device, dtype=torch.long), 0
    if grid_hw is not None:
        gh_in, gw_in = int(grid_hw[0]), int(grid_hw[1])
        if gh_in <= 0 or gw_in <= 0 or gh_in * gw_in != p_cnt:
            raise ValueError(f"grid_hw={(gh_in, gw_in)} does not match p_cnt={p_cnt}")
        return partition_visual_tiles_2d(gh_in, gw_in, t, device)
    if pos_yx is not None:
        inferred = infer_grid_hw_from_pos_yx(pos_yx, p_cnt)
        if inferred is not None:
            return partition_visual_tiles_2d(inferred[0], inferred[1], t, device)
    hp = int(math.isqrt(p_cnt))
    if hp * hp == p_cnt:
        return partition_visual_tiles_2d(hp, hp, t, device)
    pg_sz = max(1, t * t)
    tile_ids = torch.arange(p_cnt, device=device, dtype=torch.long) // pg_sz
    k_tiles = int((p_cnt + pg_sz - 1) // pg_sz)
    return tile_ids, k_tiles


class Adaptive3TierVisualMemory:
    """Certified 3-Tier Adaptive Visual Memory Controller (`Tier 0 -> Tier 1 V8 -> Tier 2 V7`).

    Separates:
      1. `build_index(...)`: materializes non-inference versioned clones of all inputs, binds
         ordered fine-tile seals into the summary seal (B3), uses `frexp`/`ldexp` covariance
         scaling and conditioning-aware key summaries (B1/B2), and stores compact low-rank factors.
      2. `query(index, q, ...)`: verifies summary integrity without touching unopened fine tiles,
         runs genuine lazy separated-shift `(shift, coeff)` Tier 0 -> Tier 1 -> Tier 2 adaptive
         refinement with conditioning-aware score-error intervals, optional §VI.4 `moment_mode="secant"`
         (`1 - sech Δ < 1` bounded secant error), and optional §VI.4 certified `remote_tail_eps` omission.
      3. `dense_oracle(index, q, ...)`: canonical positive-denom FP64 dense V7 oracle.
      4. `retrieve_single(...)`: runs `build_index` + `query` + `dense_oracle`, comparing returned
         tensors with NaN/Inf-propagating `_safe_vec_norm_f64`.
    """

    _safe_vec_norm_f64 = staticmethod(_safe_vec_norm_f64)

    @staticmethod
    @torch.no_grad()
    def build_index(
        k_v7: torch.Tensor,                  # [P, dK]
        v: torch.Tensor,                     # [P, dV]
        tile_ids: torch.Tensor,              # [P] integer tile IDs
        *,
        omega: torch.Tensor | None = None,   # [P] strictly positive finite priors (default 1)
        k_v8: torch.Tensor | None = None,    # [K_v8, dK] optional independent V8 coarse keys
        use_first_order: bool = False,
        low_rank: int | None = None,         # Optional rank-r SVD factorization (`r >= 0`)
        m_bound: float | None = None,        # Optional payload bound check `||v_i||_2 <= m_bound`
    ) -> dict[str, Any]:
        """Precompute authenticated cached Tier-0 & Tier-1 page summaries without touching queries or dense oracle."""
        if k_v7.ndim != 2 or v.ndim != 2 or tile_ids.ndim != 1:
            raise ValueError(
                f"Expected k_v7 [P,dK], v [P,dV], tile_ids [P]; got {tuple(k_v7.shape)}, {tuple(v.shape)}, {tuple(tile_ids.shape)}"
            )
        if k_v7.size(0) != v.size(0) or k_v7.size(0) != tile_ids.size(0):
            raise ValueError("Mismatched record count P across k_v7, v, tile_ids")
        if use_first_order and k_v8 is not None:
            raise ValueError(
                "use_first_order=True requires V7 centroid keys (k_v8=None); "
                "pass use_first_order=False for independent k_v8 cross-tier retrieval"
            )
        if low_rank is not None:
            if isinstance(low_rank, bool) or (not isinstance(low_rank, int)) or low_rank < 0:
                raise ValueError(f"low_rank must be a non-negative int or None, got {low_rank!r}")

        # Materialize normal versioned tensors even when called inside `torch.inference_mode()` (closes B3 #9!)
        with torch.inference_mode(False):
            k7 = k_v7.detach().double().contiguous().clone()
            v64 = v.detach().double().contiguous().clone()
            tids = tile_ids.detach().long().contiguous().clone()
            p_cnt, dk = k7.shape
            dv = v64.size(1)
            if not bool(torch.isfinite(k7).all().item()):
                raise ValueError("k_v7 contains nonfinite values")
            if not bool(torch.isfinite(v64).all().item()):
                raise ValueError("v contains nonfinite values")

            if omega is None:
                w = torch.ones(p_cnt, device=k7.device, dtype=torch.float64)
            else:
                if omega.ndim != 1 or omega.size(0) != p_cnt:
                    raise ValueError(f"omega must have shape [{p_cnt}], got {tuple(omega.shape)}")
                w = omega.detach().double().contiguous().clone()
                if (not bool(torch.isfinite(w).all().item())) or (p_cnt > 0 and not bool((w > 0.0).all().item())):
                    raise ValueError("omega must be finite and strictly positive (> 0)")

            max_v_norm = _exact_max_vec_norm_ub_f64(v64) if p_cnt > 0 else 0.0
            if m_bound is not None:
                if isinstance(m_bound, bool):
                    raise ValueError(f"m_bound must be a finite non-negative float, got {m_bound!r}")
                m_f = float(m_bound)
                if (not math.isfinite(m_f)) or m_f < 0.0:
                    raise ValueError(f"m_bound must be finite and >= 0, got {m_f}")
                if p_cnt > 0 and max_v_norm > m_f:
                    raise ValueError(f"Payload norm bound violated: max ||v_i||_2 = {max_v_norm} > m_bound = {m_f}")

            k8 = None
            if k_v8 is not None:
                k8 = k_v8.detach().double().contiguous().clone()
                if k8.ndim != 2 or k8.size(1) != dk:
                    raise ValueError(f"k_v8 must have shape [K, {dk}], got {tuple(k8.shape)}")
                if not bool(torch.isfinite(k8).all().item()):
                    raise ValueError("k_v8 contains nonfinite values")

            if p_cnt == 0:
                idx_empty: dict[str, Any] = {
                    "p_cnt": 0,
                    "dk": dk,
                    "dv": dv,
                    "device": k7.device,
                    "max_v_norm": 0.0,
                    "use_first_order": bool(use_first_order),
                    "low_rank": low_rank,
                    "has_k_v8": k8 is not None,
                    "unique_factor_storage_scalars": 0,
                    "safe_envelope_ok": True,
                    "root": None,
                    "tiles": [],
                    "fine_k": [],
                    "fine_v": [],
                    "fine_w": [],
                    "fine_log_w": [],
                    "_v67_fine_seals": (),
                }
                idx_empty["_v67_summary_seal"] = _compute_index_summary_seal(idx_empty)
                return idx_empty

            # Prescale weights before forming convex root centroids/means via tensor/tensor IEEE-754 div
            # (prevents BOTH omega=1e-90*v=1e-250 underflow AND CUDA scalar-div reciprocal overflow on 5e-324!)
            w_max_all_t = w.max()
            w_max_all = float(w_max_all_t.item())
            w_s_all = w / w_max_all_t
            w_s_sum_t = w_s_all.sum()
            w_s_sum = float(w_s_sum_t.item())
            p_all = w_s_all / w_s_sum_t
            log_w_tot = math.log(w_max_all) + math.log(w_s_sum)
            w0_term = _shifted_scale((0.0, w_s_sum), math.log(w_max_all))
            w_tot = float(w.sum().item())
            if (not math.isfinite(w_s_sum)) or w_s_sum <= 0.0:
                raise ValueError(f"Total prior mass must be finite and > 0, got {w_tot}")
            kbar0 = p_all @ k7
            k_abs_mean0 = p_all @ k7.abs()
            k_abs_max0 = k7.abs().amax(dim=0)
            k_lo0 = k7.amin(dim=0)
            k_hi0 = k7.amax(dim=0)
            vmean0 = p_all @ v64
            vsum0 = (w @ v64) if (1e-100 <= w_max_all <= 1e100) else (w_s_all @ v64)
            dk0 = k7 - kbar0.unsqueeze(0)
            r0 = float(_safe_vec_norm_ub_f64(dk0, dim=-1).max().item())
            log_r0 = float(_safe_vec_norm_log_ub_f64(dk0, dim=-1).max().item())
            root = {
                "w_tot": w_tot if (math.isfinite(w_tot) and w_tot > 0.0) else w_s_sum,
                "log_w_tot": log_w_tot,
                "w0_term": w0_term,
                "kbar0": kbar0,
                "k_abs_mean0": k_abs_mean0,
                "k_abs_max0": k_abs_max0,
                "k_lo0": k_lo0,
                "k_hi0": k_hi0,
                "vsum0": vsum0,
                "vmean0": vmean0,
                "r0": r0,
                "log_r0": log_r0,
            }

            uniq_tiles = torch.unique(tids, sorted=True).tolist()
            tiles = []
            fine_k = []
            fine_v = []
            fine_w = []
            fine_log_w = []
            fine_seals = []
            factor_storage_scalars = 0
            for tid in uniq_tiles:
                tid_i = int(tid)
                if k8 is not None and (tid_i < 0 or tid_i >= k8.size(0)):
                    raise ValueError(f"Tile ID {tid_i} out of bounds for k_v8 with {k8.size(0)} entries")
                mask = (tids == tid_i)
                w_c = w[mask].contiguous().clone()
                k7_c = k7[mask].contiguous().clone()
                v_c = v64[mask].contiguous().clone()
                log_w_c = torch.log(w_c)
                m_c = int(w_c.numel())
                w_max_c_t = w_c.max()
                w_max_c = float(w_max_c_t.item())
                w_s_c = w_c / w_max_c_t
                w_s_sum_c_t = w_s_c.sum()
                w_s_sum_c = float(w_s_sum_c_t.item())
                if (not math.isfinite(w_s_sum_c)) or w_s_sum_c <= 0.0:
                    raise ValueError(f"Tile {tid_i} prior mass must be finite and > 0")
                p_c = w_s_c / w_s_sum_c_t
                log_w_sum_c = math.log(w_max_c) + math.log(w_s_sum_c)
                w_term_c = _shifted_scale((0.0, w_s_sum_c), math.log(w_max_c))
                w_sum_c = float(w_c.sum().item())
                kbar_c = p_c @ k7_c
                k_abs_mean_c = p_c @ k7_c.abs()
                k_abs_max_c = k7_c.abs().amax(dim=0)
                k_lo_c = k7_c.amin(dim=0)
                k_hi_c = k7_c.amax(dim=0)
                vmean_c = p_c @ v_c
                use_w_scale = not (1e-100 <= w_max_c <= 1e100)
                cov_scale = w_max_c if use_w_scale else 1.0
                w_cov = w_s_c if use_w_scale else w_c
                w_cov_sum = w_s_sum_c if use_w_scale else w_sum_c
                vsum_c = w_cov @ v_c
                kv8_c = kbar_c.clone() if k8 is None else k8[tid_i].contiguous().clone()
                dk_tile = k7_c - kv8_c.unsqueeze(0)
                delta_c = float(_safe_vec_norm_ub_f64(dk_tile, dim=-1).max().item())
                log_delta_c = float(_safe_vec_norm_log_ub_f64(dk_tile, dim=-1).max().item())

                b_fac = None
                a_fac = None
                cov_c = None
                eta_r_scaled = 0.0
                if use_first_order:
                    dk_cent = k7_c - kbar_c.unsqueeze(0)  # [m_c, dK]
                    z_f64 = torch.zeros((), device=k7.device, dtype=torch.float64)
                    s_k_t = dk_cent.abs().max() if dk_cent.numel() > 0 else z_f64
                    s_v_t = v_c.abs().max() if v_c.numel() > 0 else z_f64
                    s_w_cov_t = w_cov.abs().max() if w_cov.numel() > 0 else z_f64
                    s_k = float(s_k_t.item())
                    s_v = float(s_v_t.item())
                    s_w_cov = float(s_w_cov_t.item())
                    if s_k == 0.0 or s_v == 0.0 or s_w_cov == 0.0:
                        cov_full = torch.zeros((dv, dk), device=k7.device, dtype=torch.float64)
                        if low_rank is not None:
                            r_eff = min(int(low_rank), min(dv, dk))
                            b_fac = torch.zeros((dv, r_eff), device=k7.device, dtype=torch.float64)
                            a_fac = torch.zeros((dk, r_eff), device=k7.device, dtype=torch.float64)
                            factor_storage_scalars += (
                                int(b_fac.untyped_storage().nbytes()) // 8
                                + int(a_fac.untyped_storage().nbytes()) // 8
                            )
                        else:
                            cov_c = cov_full
                        eta_r_scaled = 0.0
                    else:
                        # Exact `frexp`/`ldexp` scale combination + tensor/tensor IEEE-754 division (closes B2 #8 & subnormal div!)
                        dk_s = dk_cent / s_k_t
                        v_s = v_c / s_v_t
                        w_cs = w_cov / s_w_cov_t
                        mk, ek = math.frexp(s_k)
                        mv, ev = math.frexp(s_v)
                        mw, ew = math.frexp(s_w_cov)
                        try:
                            scale_cov = math.ldexp(mk * mv * mw, ek + ev + ew)
                        except OverflowError:
                            scale_cov = float("inf")
                        cov_s = (v_s.T * w_cs.unsqueeze(0)) @ dk_s  # [dV, dK] O(1)
                        abs_vw_s = v_s.abs().T * w_cs.unsqueeze(0)
                        err_kbar_s = _gamma_f64(m_c + 2) * (k_abs_mean_c / s_k_t)
                        err_dk_s = _F64_UNIT * ((k7_c.abs() + kbar_c.abs().unsqueeze(0)) / s_k_t) + err_kbar_s.unsqueeze(0)
                        e_cov_s = _gamma_f64(m_c + 2) * (abs_vw_s @ dk_s.abs()) + (abs_vw_s @ err_dk_s)

                        # Fail-closed whenever final scale_cov is nonfinite or subnormal (< 2.225e-308)
                        if (not math.isfinite(scale_cov)) or scale_cov < _F64_MIN_NORMAL:
                            cov_c = torch.zeros((dv, dk), device=k7.device, dtype=torch.float64)
                            if low_rank is not None:
                                r_eff = min(int(low_rank), min(dv, dk))
                                b_fac = torch.zeros((dv, r_eff), device=k7.device, dtype=torch.float64)
                                a_fac = torch.zeros((dk, r_eff), device=k7.device, dtype=torch.float64)
                                factor_storage_scalars += (
                                    int(b_fac.untyped_storage().nbytes()) // 8
                                    + int(a_fac.untyped_storage().nbytes()) // 8
                                )
                                cov_c = None
                            eta_r_scaled = float("inf")
                        elif low_rank is not None:
                            r_use = int(low_rank)
                            if r_use == 0:
                                b_fac = torch.zeros((dv, 0), device=k7.device, dtype=torch.float64)
                                a_fac = torch.zeros((dk, 0), device=k7.device, dtype=torch.float64)
                                res_s = cov_s
                                e_prod_s = torch.zeros_like(cov_s)
                            else:
                                u_svd, s_svd, vh_svd = torch.linalg.svd(cov_s, full_matrices=False)
                                r_eff = min(r_use, int(s_svd.numel()))
                                b_s = (u_svd[:, :r_eff] * s_svd[:r_eff].unsqueeze(0)).contiguous().clone()
                                a_fac = vh_svd[:r_eff, :].T.contiguous().clone()
                                b_fac = (b_s * scale_cov).contiguous().clone()
                                if not bool(torch.isfinite(b_fac).all().item()):
                                    eta_r_scaled = float("inf")
                                    b_fac = torch.zeros_like(b_fac)
                                    res_s = cov_s
                                    e_prod_s = torch.zeros_like(cov_s)
                                else:
                                    b_stored_s = b_fac / scale_cov
                                    prod_ba_s = b_stored_s @ a_fac.T
                                    res_s = cov_s - prod_ba_s
                                    e_prod_s = (
                                        _gamma_f64(r_eff + 2) * (b_stored_s.abs() @ a_fac.abs().T)
                                        + _F64_UNIT * (cov_s.abs() + prod_ba_s.abs())
                                    )
                            factor_storage_scalars += (
                                int(b_fac.untyped_storage().nbytes()) // 8
                                + int(a_fac.untyped_storage().nbytes()) // 8
                            )
                            if math.isfinite(eta_r_scaled):
                                raw_eta_s = _safe_mat_op2_f64(res_s)
                                res_fro_s = _safe_mat_fro_f64(res_s)
                                abs_err_s = _safe_mat_fro_f64(e_cov_s + e_prod_s) + _gamma_f64(max(dv, dk) + 4) * res_fro_s
                                eta_cand = (raw_eta_s + abs_err_s) * scale_cov * (1.0 + 1e-12)
                                eta_r_scaled = eta_cand + math.sqrt(float(max(1, dv * dk))) * _F64_MIN_SUB
                                if not math.isfinite(eta_r_scaled):
                                    eta_r_scaled = float("inf")
                        else:
                            cov_full = (cov_s * scale_cov).contiguous().clone()
                            if not bool(torch.isfinite(cov_full).all().item()):
                                cov_c = torch.zeros((dv, dk), device=k7.device, dtype=torch.float64)
                                eta_r_scaled = float("inf")
                            else:
                                cov_c = cov_full
                                store_res_s = cov_s - (cov_full / scale_cov)
                                eta_r_scaled = (
                                    (_safe_mat_op2_f64(store_res_s) + _safe_mat_fro_f64(e_cov_s)) * scale_cov * (1.0 + 1e-12)
                                    + math.sqrt(float(max(1, dv * dk))) * _F64_MIN_SUB
                                )
                                if not math.isfinite(eta_r_scaled):
                                    eta_r_scaled = float("inf")

                eta_r_pub = (eta_r_scaled * cov_scale) if math.isfinite(eta_r_scaled) else float("inf")
                if eta_r_scaled > 0.0 and eta_r_pub == 0.0:
                    eta_r_pub = _F64_MIN_SUB
                tiles.append({
                    "tid": tid_i,
                    "m_c": m_c,
                    "w_sum": w_sum_c if (math.isfinite(w_sum_c) and w_sum_c > 0.0) else w_s_sum_c,
                    "w_cov_sum": w_cov_sum,
                    "cov_scale": cov_scale,
                    "log_w": log_w_sum_c,
                    "w_term": w_term_c,
                    "kbar": kbar_c,
                    "k_abs_mean": k_abs_mean_c,
                    "k_abs_max": k_abs_max_c,
                    "k_lo": k_lo_c,
                    "k_hi": k_hi_c,
                    "kv8": kv8_c,
                    "delta_c": delta_c,
                    "log_delta_c": log_delta_c,
                    "vsum": vsum_c,
                    "vmean": vmean_c,
                    "b_fac": b_fac,
                    "a_fac": a_fac,
                    "cov": cov_c,
                    "eta_r": eta_r_pub,
                    "eta_r_scaled": eta_r_scaled,
                })
                fine_k.append(k7_c)
                fine_v.append(v_c)
                fine_w.append(w_c)
                fine_log_w.append(log_w_c)
                fine_seals.append(_compute_fine_tile_seal(k7_c, v_c, w_c, log_w_c))

            safe_envelope_ok = (
                _tensor_in_safe_envelope(k7)
                and _tensor_in_safe_envelope(v64)
                and _tensor_in_safe_envelope(w)
                and _tensor_in_safe_envelope(k8)
            )
            idx_out: dict[str, Any] = {
                "p_cnt": p_cnt,
                "dk": dk,
                "dv": dv,
                "device": k7.device,
                "max_v_norm": max_v_norm,
                "use_first_order": bool(use_first_order),
                "low_rank": low_rank,
                "has_k_v8": k8 is not None,
                "unique_factor_storage_scalars": int(factor_storage_scalars),
                "safe_envelope_ok": bool(safe_envelope_ok),
                "root": root,
                "tiles": tiles,
                "fine_k": fine_k,
                "fine_v": fine_v,
                "fine_w": fine_w,
                "fine_log_w": fine_log_w,
                "_v67_fine_seals": tuple(fine_seals),
            }
            idx_out["_v67_summary_seal"] = _compute_index_summary_seal(idx_out)
            return idx_out

    @staticmethod
    def _validate_rail_and_query(
        index: dict[str, Any],
        q: torch.Tensor,
        tau: float,
        u: float,
        m_bound: float | None,
        eps_tol: float | None,
        rail_k: torch.Tensor | None,
        rail_v: torch.Tensor | None,
        rail_w: torch.Tensor | None,
        *,
        require_m_bound: bool = True,
    ) -> tuple[torch.Tensor, float, float, float, float, float, float, tuple[float, float] | None, torch.Tensor | None]:
        _verify_index_summary_integrity(index)
        dk, dv = int(index["dk"]), int(index["dv"])
        if q.ndim != 1 or q.size(0) != dk:
            raise ValueError(f"Expected q shape [{dk}], got {tuple(q.shape)}")
        q64 = q.detach().double().contiguous().clone()
        if not bool(torch.isfinite(q64).all().item()):
            raise ValueError("Query q contains nonfinite values")
        tau_f = float(tau)
        u_f = float(u)
        if (not math.isfinite(tau_f)) or tau_f < 0.0:
            raise ValueError(f"tau must be finite and >= 0, got {tau_f}")
        if (not math.isfinite(u_f)) or u_f <= 0.0:
            raise ValueError(f"u must be finite and > 0, got {u_f}")
        m_f = 0.0
        if m_bound is None:
            if require_m_bound:
                raise ValueError(
                    "m_bound is required (finite float >= 0, not None) for certified 3-tier retrieval (closes R6-2!)"
                )
        else:
            if isinstance(m_bound, bool):
                raise ValueError(f"m_bound must be a finite non-negative float, got {m_bound!r}")
            m_f = float(m_bound)
            if (not math.isfinite(m_f)) or m_f < 0.0:
                raise ValueError(f"m_bound must be finite and >= 0, got {m_f}")
            # Strictly O(1) sealed summary check: NEVER reopen/trust unverified `fine_v` in query() (closes R7-1!)
            if float(index["max_v_norm"]) > m_f:
                raise ValueError(
                    f"Payload norm bound violated: max ||v_i||_2 = {index['max_v_norm']} > m_bound = {m_f}"
                )
        eps_f = 0.0
        if eps_tol is not None:
            eps_f = float(eps_tol)
            if (not math.isfinite(eps_f)) or eps_f < 0.0:
                raise ValueError(f"eps_tol must be finite and >= 0, got {eps_f}")

        # Optional exact visible rail memory contribution (always separated `(shift, coeff)`!)
        rail_term: tuple[float, float] | None = None
        rail_a_unit: torch.Tensor | None = None
        if rail_k is not None or rail_v is not None:
            if rail_k is None or rail_v is None:
                raise ValueError("rail_k and rail_v must both be provided when including rail memory")
            rk = rail_k.detach().double().contiguous().clone()
            rv = rail_v.detach().double().contiguous().clone()
            if rk.ndim != 2 or rv.ndim != 2 or rk.size(0) != rv.size(0) or rk.size(1) != dk or rv.size(1) != dv:
                raise ValueError("rail_k / rail_v shape mismatch with index")
            if (not bool(torch.isfinite(rk).all().item())) or (not bool(torch.isfinite(rv).all().item())):
                raise ValueError("rail_k or rail_v contains nonfinite values")
            nr = rk.size(0)
            if nr > 0:
                if rail_w is None:
                    rw = torch.ones(nr, device=rk.device, dtype=torch.float64)
                else:
                    rw = rail_w.detach().double().contiguous().clone()
                    if rw.ndim != 1 or rw.size(0) != nr or (not bool(torch.isfinite(rw).all().item())) or (not bool((rw > 0.0).all().item())):
                        raise ValueError("rail_w must be finite and strictly positive")
                if m_bound is not None:
                    rmax = float(_safe_vec_norm_ub_f64(rv, dim=-1).max().item())
                    if rmax > m_f and not all(_vec_norm_le_exact_f64(rv[ri], m_f) for ri in range(nr)):
                        raise ValueError(f"Rail payload norm {rmax} exceeds m_bound {m_f}")
                s_r, z_r, rail_a_unit = _eval_exact_tile_terms(rk, rv, rw, torch.log(rw), q64, tau_f)
                rail_term = (s_r, z_r)

        q_norm = float(_safe_vec_norm_ub_f64(q64, dim=0).item())
        log_q_norm = float(_safe_vec_norm_log_ub_f64(q64, dim=0).item())
        return q64, q_norm, log_q_norm, tau_f, u_f, m_f, eps_f, rail_term, rail_a_unit

    @staticmethod
    @torch.no_grad()
    def dense_oracle(
        index: dict[str, Any],
        q: torch.Tensor,
        *,
        tau: float,
        u: float,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Offline exact FP64 dense V7 retrieval oracle in separated-shift tile-canonical order."""
        q64, _, _, tau_f, u_f, _, _, rail_term, rail_a_unit = Adaptive3TierVisualMemory._validate_rail_and_query(
            index, q, tau, u, None, None, rail_k, rail_v, rail_w, require_m_bound=False
        )
        dv = int(index["dv"])
        device = index["device"]
        u_term = (0.0, u_f)
        k_tiles = len(index["tiles"])
        if k_tiles == 0 and rail_term is None:
            return torch.zeros(dv, device=device, dtype=torch.float64)

        tile_terms: list[tuple[float, float]] = []
        tile_a_units: list[torch.Tensor] = []
        for idx_c in range(k_tiles):
            k7_c = index["fine_k"][idx_c]
            v_c = index["fine_v"][idx_c]
            w_c = index["fine_w"][idx_c]
            lw_c = index["fine_log_w"][idx_c]
            _verify_fine_tile_integrity(index, idx_c, k7_c, v_c, w_c, lw_c)
            s_c, z_c, au_c = _eval_exact_tile_terms(k7_c, v_c, w_c, lw_c, q64, tau_f)
            tile_terms.append((s_c, z_c))
            tile_a_units.append(au_c)

        all_terms = [u_term] + ([rail_term] if rail_term is not None else []) + tile_terms
        s_tot, z_tot = _shifted_sum(all_terms)
        y = torch.zeros(dv, device=device, dtype=torch.float64)
        if rail_term is not None and rail_a_unit is not None:
            y = y + _shifted_ratio(rail_term[0], rail_term[1], s_tot, z_tot) * rail_a_unit
        for (s_c, z_c), au in zip(tile_terms, tile_a_units):
            y = y + _shifted_ratio(s_c, z_c, s_tot, z_tot) * au
        return y

    @staticmethod
    @torch.no_grad()
    def query(
        index: dict[str, Any],
        q: torch.Tensor,
        *,
        tau: float,
        u: float,
        m_bound: float,
        eps_tol: float,
        allow_tier0: bool = True,
        return_dtype: torch.dtype | None = None,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
        moment_mode: str = "tangent",
        remote_tail_eps: float | None = None,
    ) -> dict[str, Any]:
        """Genuine lazy 3-tier certified adaptive retrieval (NEVER computes dense oracle!).

        Always certifies the ACTUAL returned tensor against the exact FP64 dense V7 oracle with
        conditioning-aware score-error bounds (B2 #6), strict `eps_tol=0` full opening (B1 #7),
        optional §VI.4 `moment_mode="secant"` (`1 - sech Δ < 1`), and optional §VI.4 certified
        `remote_tail_eps` omission.
        """
        if moment_mode not in ("tangent", "secant"):
            raise ValueError(f"moment_mode must be 'tangent' or 'secant', got {moment_mode!r}")
        rem_eps: float | None = None
        if remote_tail_eps is not None:
            if isinstance(remote_tail_eps, bool) or not isinstance(remote_tail_eps, (int, float)):
                raise ValueError(f"remote_tail_eps must be a finite non-negative float or None, got {remote_tail_eps!r}")
            rem_eps = float(remote_tail_eps)
            if (not math.isfinite(rem_eps)) or rem_eps < 0.0:
                raise ValueError(f"remote_tail_eps must be finite and >= 0, got {rem_eps}")

        q64, q_norm, log_q_norm, tau_f, u_f, m_f, eps_f, rail_term, rail_a_unit = (
            Adaptive3TierVisualMemory._validate_rail_and_query(
                index, q, tau, u, m_bound, eps_tol, rail_k, rail_v, rail_w, require_m_bound=True
            )
        )
        dk, dv = int(index["dk"]), int(index["dv"])
        device = index["device"]
        out_dtype = torch.float64 if return_dtype is None else return_dtype
        u_term = (0.0, u_f)
        base_terms = [u_term, rail_term] if rail_term is not None else [u_term]
        q_abs = q64.abs()
        q_pos = q64.clamp_min(0.0)
        q_neg = q64.clamp_max(0.0)

        def _gemv_dot(vec: torch.Tensor) -> float:
            return float((vec.unsqueeze(0) @ q64)[0].item())

        def _score_err_bound(k_ref: torch.Tensor, k_abs_mean: torch.Tensor, k_abs_max: torch.Tensor, m_cnt: int) -> float:
            if tau_f == 0.0 or log_q_norm == -math.inf:
                return 0.0
            dot_max = float((q_abs * (k_abs_max + k_ref.abs())).sum().item())
            dot_mean = float((q_abs * k_abs_mean).sum().item())
            sub_dot_pad = 4.0 * float(dk + 2) * _combine_pos_scale_f64([tau_f, _F64_MIN_SUB])
            err = 2.0 * tau_f * (2.0 * _gamma_f64(dk + 4) * dot_max + _gamma_f64(m_cnt + 4) * dot_mean) + sub_dot_pad
            return err if math.isfinite(err) else float("inf")

        def _finalize_output(y_fp64: torch.Tensor, cert_fp64: float) -> tuple[torch.Tensor, float]:
            if not bool(torch.isfinite(y_fp64).all().item()):
                return y_fp64.to(out_dtype), float("inf")
            if out_dtype == torch.float64:
                return y_fp64, cert_fp64
            y_cast = y_fp64.to(out_dtype)
            if not bool(torch.isfinite(y_cast).all().item()):
                return y_cast, float("inf")
            # Outward subnormal-safe cast-error upper bound (closes R6-1 Repro 2!)
            cast_err = float(_safe_vec_norm_ub_f64(y_cast.double() - y_fp64, dim=0).item())
            if not math.isfinite(cast_err):
                return y_cast, float("inf")
            if cast_err == 0.0 and not bool(torch.equal(y_cast.double(), y_fp64)):
                cast_err = _F64_MIN_SUB
            tot_cert = cert_fp64 + cast_err * (1.0 + 1e-12)
            if tot_cert < cast_err:
                tot_cert = cast_err
            if math.isfinite(tot_cert) and cert_fp64 > 0.0 and cast_err > 0.0:
                tot_cert = math.nextafter(tot_cert, math.inf)
            return y_cast, tot_cert

        tiles = index["tiles"]
        k_tiles = len(tiles)
        if k_tiles == 0:
            s_b, z_b = _shifted_sum(base_terms)
            y0 = (
                _shifted_ratio(rail_term[0], rail_term[1], s_b, z_b) * rail_a_unit
                if (rail_term is not None and rail_a_unit is not None)
                else torch.zeros(dv, device=device, dtype=torch.float64)
            )
            y_ret, c_ret = _finalize_output(y0, 0.0)
            return {
                "output": y_ret,
                "tier": 0,
                "n_tiles_total": 0,
                "n_tiles_opened": 0,
                "n_tiles_omitted": 0,
                "n_records_read": 0,
                "cert_l2": c_ret,
                "tier0_cert_l2": c_ret,
                "tier1_cert_l2": None,
                "low_rank": index["low_rank"],
                "moment_mode": moment_mode,
                "max_eta_r": 0.0,
            }

        # Never allow a positive uncertainty floor to underflow to 0 on subnormal payload bounds (closes B1 #9!)
        if m_f == 0.0:
            fp64_early_stop_floor = 0.0
        elif m_f < _F64_MIN_NORMAL:
            fp64_early_stop_floor = float("inf")
        else:
            fp64_early_stop_floor = (
                64.0 * float(int(index["p_cnt"]) + dk + dv + k_tiles + 1) * _F64_UNIT * m_f
                + 4.0 * math.sqrt(float(max(1, dv))) * _F64_MIN_SUB
            )
            if fp64_early_stop_floor <= 0.0 or not math.isfinite(fp64_early_stop_floor):
                fp64_early_stop_floor = float("inf")
        log_tau_q = (math.log(tau_f) + log_q_norm) if (tau_f > 0.0 and log_q_norm > -math.inf) else -math.inf
        log_2m = (math.log(2.0) + math.log(m_f)) if m_f > 0.0 else -math.inf

        def _outward_radius_d(log_r_val: float, score_err: float) -> tuple[float, float]:
            """Compute outward-rounded `(log_d_up, d_up)` for `tau * ||q|| * r + score_err` using exponent-separated `log_r_val` (closes R6-1!)."""
            if not math.isfinite(score_err):
                return float("inf"), float("inf")
            if log_tau_q == -math.inf or log_r_val == -math.inf:
                if score_err <= 0.0:
                    return -math.inf, 0.0
                return math.log(score_err), score_err
            if math.isinf(log_tau_q) or math.isinf(log_r_val) or math.isnan(log_tau_q) or math.isnan(log_r_val):
                return float("inf"), float("inf")
            log_d = log_tau_q + log_r_val
            if -600.0 <= log_d <= 600.0:
                d_up = math.exp(log_d) * (1.0 + 32.0 * _F64_UNIT) + score_err
                if not math.isfinite(d_up):
                    return float("inf"), float("inf")
                return (math.log(d_up) if d_up > 0.0 else -math.inf), d_up
            if log_d > 709.0:
                return float("inf"), float("inf")
            if log_d < -745.0:
                if score_err > 0.0:
                    return math.log(score_err), score_err
                return log_d + 1e-12, 0.0
            d_geom = math.exp(min(709.0, log_d + 32.0 * _F64_UNIT * max(1.0, abs(log_d))))
            d_up = d_geom + score_err
            return (math.log(d_up) if (math.isfinite(d_up) and d_up > 0.0) else float("inf")), d_up

        # Hard coarse fail-closed envelope `[1e-20, 1e20]` & `tau <= 1e4` for summarized fast paths:
        # outside normal FP64 scales, immediately disable Tier-0/Tier-1/omission (`cert = +inf` -> exact Tier-2 dense).
        in_safe_envelope = (
            bool(index.get("safe_envelope_ok", False))
            and (tau_f <= _SAFE_TAU_MAX)
            and (_SAFE_ENV_MIN <= u_f <= _SAFE_ENV_MAX)
            and (m_f == 0.0 or (_SAFE_ENV_MIN <= m_f <= _SAFE_ENV_MAX))
            and _tensor_in_safe_envelope(q64)
            and _tensor_in_safe_envelope(rail_k)
            and _tensor_in_safe_envelope(rail_v)
            and _tensor_in_safe_envelope(rail_w)
        )

        # ---- Tier 0: Global Summary Root Page (0 tiles, 0 fine records accessed!) ----
        root = index["root"]
        mc0 = tau_f * _gemv_dot(root["kbar0"])
        log_r0 = float(root.get("log_r0", math.log(float(root["r0"])) if float(root["r0"]) > 0.0 else -math.inf))
        w0_s, w0_c = root["w0_term"]
        score_err0 = _score_err_bound(root["kbar0"], root["k_abs_mean0"], root["k_abs_max0"], int(index["p_cnt"]))
        log_d0, d0_val = _outward_radius_d(log_r0, score_err0)
        t0_ambiguous = (
            (not in_safe_envelope)
            or (not math.isfinite(mc0))
            or (not math.isfinite(score_err0))
            or (score_err0 > 1.0)
            or (abs(mc0) > _CERT_SAFE_EXPONENT_LIMIT)
            or (d0_val > _CERT_SAFE_EXPONENT_LIMIT)
        )
        cosh_cap0 = math.cosh(d0_val) if (not t0_ambiguous and d0_val <= 2.0) else 2.0
        proxy_mul0 = 2.0 if cosh_cap0 > 2.0 else cosh_cap0
        proxy0_term = (mc0 + w0_s, w0_c * proxy_mul0)
        z0_lb_s, z0_lb_c = _shifted_sum(base_terms + [(mc0 - score_err0 + w0_s, w0_c)])

        if t0_ambiguous:
            cert0_fp64 = float("inf")
        elif m_f == 0.0:
            cert0_fp64 = 0.0
        else:
            if log_d0 == -math.inf:
                e0_term = (-math.inf, 0.0)
            elif cosh_cap0 <= 2.0:
                e0_term = _shifted_sinh_from_log_d(mc0 + w0_s, w0_c, log_d0)
            else:
                if math.isinf(d0_val):
                    e0_term = (float("inf"), float("inf"))
                else:
                    e0_term = (mc0 + w0_s + d0_val, w0_c * (1.0 - 2.0 * math.exp(-min(d0_val, 700.0))))
            num0_s, num0_c = _shifted_scale(e0_term, log_2m)
            cert0_math = _shifted_ratio(num0_s, num0_c, z0_lb_s, z0_lb_c, upper_bound=True)
            cert0_fp64 = cert0_math + fp64_early_stop_floor

        # At eps_tol == 0.0, NEVER early-stop at Tier 0 so exact equality holds even on subnormals (closes B1 #7!)
        if allow_tier0 and eps_f > 0.0 and cert0_fp64 <= eps_f:
            s_z0, c_z0 = _shifted_sum(base_terms + [proxy0_term])
            y0_fp64 = torch.zeros(dv, device=device, dtype=torch.float64)
            if rail_term is not None and rail_a_unit is not None:
                y0_fp64 = y0_fp64 + _shifted_ratio(rail_term[0], rail_term[1], s_z0, c_z0) * rail_a_unit
            y0_fp64 = y0_fp64 + _shifted_ratio(proxy0_term[0], proxy0_term[1], s_z0, c_z0) * root["vmean0"]
            y0_ret, cert0_ret = _finalize_output(y0_fp64, cert0_fp64)
            if cert0_ret <= eps_f:
                return {
                    "output": y0_ret,
                    "tier": 0,
                    "n_tiles_total": k_tiles,
                    "n_tiles_opened": 0,
                    "n_tiles_omitted": 0,
                    "n_records_read": 0,
                    "cert_l2": cert0_ret,
                    "tier0_cert_l2": cert0_ret,
                    "tier1_cert_l2": None,
                    "low_rank": index["low_rank"],
                    "moment_mode": moment_mode,
                    "max_eta_r": 0.0,
                }

        # ---- Tier 1: Coarse V8 / Low-Rank First-Order / §VI.4 Secant Summaries (0 fine records accessed!) ----
        fo_active = bool(index["use_first_order"])
        use_secant = moment_mode == "secant"

        tile_q = []
        for idx_c, td in enumerate(tiles):
            mc_v7 = tau_f * _gemv_dot(td["kbar"])
            m_v8 = mc_v7 if (not index["has_k_v8"]) else tau_f * _gemv_dot(td["kv8"])
            delta_c = float(td["delta_c"])
            log_delta_c = float(td.get("log_delta_c", math.log(delta_c) if delta_c > 0.0 else -math.inf))
            wt_s, wt_c = td["w_term"]
            k_ref_t = td["kv8"] if index["has_k_v8"] else td["kbar"]
            score_err_c = _score_err_bound(k_ref_t, td["k_abs_mean"], td["k_abs_max"], int(td["m_c"]))
            log_dc, dc_val = _outward_radius_d(log_delta_c, score_err_c)
            tile_ambiguous = (
                (not in_safe_envelope)
                or (not math.isfinite(mc_v7))
                or (not math.isfinite(m_v8))
                or (not math.isfinite(score_err_c))
                or (score_err_c > 1.0)
                or (abs(mc_v7) > _CERT_SAFE_EXPONENT_LIMIT)
                or (abs(m_v8) > _CERT_SAFE_EXPONENT_LIMIT)
                or (dc_val > _CERT_SAFE_EXPONENT_LIMIT)
            )

            # Exact intersected box+ball score bracket [lo_c, hi_c] containing every record score s_i
            if tile_ambiguous:
                lo_c = -math.inf
                hi_c = math.inf
                z_sec_term = (float("inf"), float("inf"))
                z_sec_ub_term = (float("inf"), float("inf"))
                sec_gap_term = (float("inf"), float("inf"))
                b_slope_term = (float("inf"), float("inf"))
                r_slope_over_u = 1.0
                z_box_mid = (float("inf"), float("inf"))
                box_tail_term = (float("inf"), float("inf"))
                z_cr_term = (-math.inf, 0.0)
            else:
                s_box_lo = tau_f * float((q_pos * td["k_lo"] + q_neg * td["k_hi"]).sum().item()) - score_err_c
                s_box_hi = tau_f * float((q_pos * td["k_hi"] + q_neg * td["k_lo"]).sum().item()) + score_err_c
                m_ref = m_v8
                lo_c = max(s_box_lo, m_ref - dc_val) if math.isfinite(s_box_lo) else (m_ref - dc_val)
                hi_c = min(s_box_hi, m_ref + dc_val) if math.isfinite(s_box_hi) else (m_ref + dc_val)
                lo_c = min(lo_c, mc_v7, m_ref)
                hi_c = max(hi_c, mc_v7, m_ref)
                a_s = max(0.0, mc_v7 - lo_c)
                b_s = max(0.0, hi_c - mc_v7)
                span_s = a_s + b_s
                if span_s == 0.0:
                    z_sec_term = (mc_v7 + wt_s, wt_c)
                    sec_gap_raw = (-math.inf, 0.0)
                    b_slope_term = (lo_c, 1.0)
                else:
                    z_sec_term = _shifted_sum([
                        (lo_c + wt_s, wt_c * (b_s / span_s)),
                        (hi_c + wt_s, wt_c * (a_s / span_s)),
                    ])
                    if b_s <= 500.0:
                        rel_g = max(0.0, (b_s * _phi2_f64(-a_s) + a_s * _phi2_f64(b_s)) / span_s) * (1.0 + 32.0 * _F64_UNIT)
                        sec_gap_raw = (mc_v7 + wt_s, wt_c * rel_g) if rel_g > 0.0 else (-math.inf, 0.0)
                    elif a_s > 0.0:
                        sec_gap_raw = _shifted_sum([
                            (mc_v7 + wt_s, wt_c * (b_s / span_s) * _phi2_f64(-a_s)),
                            (hi_c + wt_s, wt_c * (a_s / span_s) * (1.0 + 32.0 * _F64_UNIT)),
                        ])
                    else:
                        sec_gap_raw = (-math.inf, 0.0)
                    if span_s <= 500.0:
                        b_slope_term = (lo_c, math.expm1(span_s) / span_s)
                    else:
                        b_slope_term = (hi_c, (1.0 + 1e-12) / span_s)
                if score_err_c > 0.0:
                    cond_sec = (b_slope_term[0] + wt_s, b_slope_term[1] * wt_c * score_err_c)
                    sec_gap_term = _shifted_sum([sec_gap_raw, cond_sec])
                    # Outward conditioning-aware upper bound on omitted page mass (closes VI.4 #7!)
                    z_sec_ub_term = _shifted_sum([
                        (z_sec_term[0], z_sec_term[1] * (1.0 + 64.0 * _F64_UNIT)),
                        (cond_sec[0], cond_sec[1] * (1.0 + 64.0 * _F64_UNIT)),
                    ])
                else:
                    sec_gap_term = sec_gap_raw
                    z_sec_ub_term = (z_sec_term[0], z_sec_term[1] * (1.0 + 64.0 * _F64_UNIT))
                r_slope_over_u = _shifted_ratio(
                    b_slope_term[0] + wt_s, b_slope_term[1] * wt_c, z_sec_term[0], z_sec_term[1]
                )
                # Box+ball 0th-order midpoint proxy & tail for 0th-order secant mode
                if span_s == 0.0:
                    z_box_mid = (lo_c + wt_s, wt_c)
                    box_tail_term = (-math.inf, 0.0)
                else:
                    z_box_mid = _shifted_sum([(lo_c + wt_s, 0.5 * wt_c), (hi_c + wt_s, 0.5 * wt_c)])
                    if span_s <= 500.0:
                        box_tail_term = (lo_c + wt_s, 0.5 * wt_c * math.expm1(span_s) * (1.0 + 32.0 * _F64_UNIT))
                    else:
                        box_tail_term = (hi_c + wt_s, 0.5 * wt_c * (1.0 + 32.0 * _F64_UNIT))
                z_cr_term = (lo_c + wt_s, wt_c) if use_secant else (m_v8 + wt_s - dc_val, wt_c)

            z_jen_term = (mc_v7 + wt_s, wt_c)
            z_jen_lb_term = (-math.inf, 0.0) if tile_ambiguous else (mc_v7 - score_err_c + wt_s, wt_c)
            mid_term = (
                z_box_mid
                if use_secant
                else ((float("inf"), float("inf")) if tile_ambiguous else _shifted_cosh_from_log_d(m_v8 + wt_s, wt_c, log_dc))
            )

            eta_sc = float(td["eta_r_scaled"])
            cov_sc = float(td["cov_scale"])
            if fo_active:
                if tile_ambiguous or (not math.isfinite(eta_sc)):
                    res_term = (float("inf"), float("inf"))
                elif use_secant:
                    # Exact Lean §VI.4 `paged_secantLowRank_retrieval_cert`!
                    t_res_term = _shifted_scale(sec_gap_term, log_2m)
                    if eta_sc > 0.0 and log_tau_q != -math.inf:
                        s_res_term = _shifted_scale(
                            (b_slope_term[0] + math.log(cov_sc), b_slope_term[1] * eta_sc), log_tau_q
                        )
                    else:
                        s_res_term = (-math.inf, 0.0)
                    res_term = _shifted_sum([t_res_term, s_res_term])
                else:
                    tail_raw = _shifted_cosh_minus_1_from_log_d(mc_v7 + wt_s, wt_c, log_dc)
                    if score_err_c > 0.0:
                        cosh_d = _shifted_cosh_from_log_d(mc_v7 + wt_s, wt_c, log_dc)
                        cond_tan = _shifted_sum([
                            (cosh_d[0], cosh_d[1] * score_err_c),
                            (mc_v7 + wt_s, wt_c * score_err_c),
                        ])
                        tail_term = _shifted_sum([tail_raw, cond_tan])
                    else:
                        tail_term = tail_raw
                    t_res_term = _shifted_scale(tail_term, log_2m)
                    if eta_sc > 0.0 and log_tau_q != -math.inf:
                        s_res_term = _shifted_scale((mc_v7 + math.log(cov_sc), eta_sc), log_tau_q)
                    else:
                        s_res_term = (-math.inf, 0.0)
                    res_term = _shifted_sum([t_res_term, s_res_term])
                z_approx_term = z_sec_term if use_secant else z_jen_term
            else:
                if tile_ambiguous:
                    res_term = (float("inf"), float("inf"))
                elif use_secant:
                    res_term = _shifted_scale(box_tail_term, log_2m)
                else:
                    tail_term = _shifted_sinh_from_log_d(m_v8 + wt_s, wt_c, log_dc)
                    res_term = _shifted_scale(tail_term, log_2m)
                z_approx_term = mid_term

            rs_k, rc_k = res_term
            sort_key = (
                -math.inf
                if rc_k <= 0.0
                else (float("inf") if (math.isinf(rs_k) or math.isinf(rc_k)) else (rs_k + math.log(rc_k)))
            )
            us_k, uc_k = z_sec_ub_term
            upper_mass_key = (
                -math.inf
                if uc_k <= 0.0
                else (float("inf") if (math.isinf(us_k) or math.isinf(uc_k)) else (us_k + math.log(uc_k)))
            )
            tile_q.append({
                "td_idx": idx_c,
                "ambiguous": bool(tile_ambiguous),
                "z_jen": z_jen_term,
                "z_jen_lb": z_jen_lb_term,
                "z_cr": z_cr_term,
                "z_mid": mid_term,
                "z_sec": z_sec_term,
                "z_sec_ub": z_sec_ub_term,
                "z_approx": z_approx_term,
                "r_slope_over_u": r_slope_over_u,
                "res_term": res_term,
                "sort_key": sort_key,
                "upper_mass_key": upper_mass_key,
                "eta_r": float(td["eta_r"]),
            })

        # Lazily computed first-order tile value vectors with exponent-separated scaling (closes B2 #8!)
        fo_vec_cache: dict[int, tuple[torch.Tensor, bool]] = {}
        s_q_max_t = q64.abs().max() if q64.numel() > 0 else torch.zeros((), device=device, dtype=torch.float64)
        s_q_max = float(s_q_max_t.item())
        q64_unit = (q64 / s_q_max_t) if (s_q_max > 0.0 and math.isfinite(s_q_max)) else None

        def _combine_pos_scale(num_factors: list[float], den_factor: float) -> tuple[float, float]:
            """Return `(scale_val, log_scale)` for `prod(num_factors) / den_factor` via exact frexp/ldexp."""
            if den_factor <= 0.0 or not math.isfinite(den_factor):
                return float("inf"), float("inf")
            m_den, e_den = math.frexp(den_factor)
            mant = 1.0 / m_den
            exp_sum = -e_den
            log_tot = -math.log(den_factor)
            for f in num_factors:
                if f == 0.0:
                    return 0.0, -math.inf
                if f < 0.0 or not math.isfinite(f):
                    return float("inf"), float("inf")
                mf, ef = math.frexp(f)
                mant *= mf
                exp_sum += ef
                log_tot += math.log(f)
                # Keep mantissa normalized so product never overflows/underflows mid-loop
                mn, en = math.frexp(mant)
                mant = mn
                exp_sum += en
            try:
                val = math.ldexp(mant, exp_sum)
            except OverflowError:
                val = float("inf")
            return val, log_tot

        def _get_fo_vec(idx_c: int) -> tuple[torch.Tensor, bool]:
            if idx_c in fo_vec_cache:
                return fo_vec_cache[idx_c]
            td = tiles[idx_c]
            w_cov_sum = float(td["w_cov_sum"])
            slope_mul = tile_q[idx_c]["r_slope_over_u"] if use_secant else 1.0
            zeros_v = torch.zeros(dv, device=device, dtype=torch.float64)
            if (
                q64_unit is None
                or tau_f == 0.0
                or slope_mul == 0.0
                or not math.isfinite(slope_mul)
                or not math.isfinite(w_cov_sum)
                or w_cov_sum <= 0.0
            ):
                fin_z = math.isfinite(slope_mul) and math.isfinite(w_cov_sum) and (w_cov_sum > 0.0)
                fv = td["vmean"] if fin_z else zeros_v
                fin = fin_z and bool(torch.isfinite(fv).all().item())
                fo_vec_cache[idx_c] = (fv, fin)
                return fv, fin

            sign_s = 1.0 if slope_mul >= 0.0 else -1.0
            abs_slope = abs(slope_mul)
            if td["b_fac"] is not None:
                b_fac = td["b_fac"]
                a_fac = td["a_fac"]
                if b_fac.size(1) == 0:
                    vec_s = zeros_v
                    scale_tot, log_tot = 0.0, -math.inf
                else:
                    s_a_t = a_fac.abs().max()
                    s_b_t = b_fac.abs().max()
                    s_a = float(s_a_t.item())
                    s_b = float(s_b_t.item())
                    if s_a == 0.0 or s_b == 0.0:
                        vec_s = zeros_v
                        scale_tot, log_tot = 0.0, -math.inf
                    elif (not math.isfinite(s_a)) or (not math.isfinite(s_b)):
                        fo_vec_cache[idx_c] = (zeros_v, False)
                        return zeros_v, False
                    else:
                        aq_s = (a_fac / s_a_t).T @ q64_unit
                        s_aq_t = aq_s.abs().max()
                        s_aq = float(s_aq_t.item())
                        if s_aq == 0.0:
                            vec_s = zeros_v
                            scale_tot, log_tot = 0.0, -math.inf
                        elif not math.isfinite(s_aq):
                            fo_vec_cache[idx_c] = (zeros_v, False)
                            return zeros_v, False
                        else:
                            vec_s = (b_fac / s_b_t) @ (aq_s / s_aq_t)
                            scale_tot, log_tot = _combine_pos_scale(
                                [s_b, s_a, s_aq, s_q_max, abs_slope, tau_f], w_cov_sum
                            )
            else:
                cov = td["cov"]
                s_c_t = cov.abs().max()
                s_c = float(s_c_t.item())
                if s_c == 0.0:
                    vec_s = zeros_v
                    scale_tot, log_tot = 0.0, -math.inf
                elif not math.isfinite(s_c):
                    fo_vec_cache[idx_c] = (zeros_v, False)
                    return zeros_v, False
                else:
                    vec_s = (cov / s_c_t) @ q64_unit
                    scale_tot, log_tot = _combine_pos_scale(
                        [s_c, s_q_max, abs_slope, tau_f], w_cov_sum
                    )

            s_vec = float(vec_s.abs().max().item()) if vec_s.numel() > 0 else 0.0
            if s_vec == 0.0 or log_tot == -math.inf:
                fv = td["vmean"]
                fin = bool(torch.isfinite(fv).all().item())
                fo_vec_cache[idx_c] = (fv, fin)
                return fv, fin
            if (not math.isfinite(scale_tot)) or (not math.isfinite(s_vec)):
                fo_vec_cache[idx_c] = (zeros_v, False)
                return zeros_v, False
            # Fail closed if final exponent-recombined delta risks subnormal loss relative to early-stop floor!
            log_delta_max = log_tot + math.log(s_vec)
            if scale_tot < _F64_MIN_NORMAL or (scale_tot * s_vec) < _F64_MIN_NORMAL:
                log_floor = math.log(fp64_early_stop_floor) if (0.0 < fp64_early_stop_floor < float("inf")) else -math.inf
                if log_delta_max >= log_floor - 10.0:
                    fo_vec_cache[idx_c] = (zeros_v, False)
                    return zeros_v, False
            delta_v = (sign_s * scale_tot) * vec_s
            fv = td["vmean"] + delta_v
            fin = bool(torch.isfinite(delta_v).all().item() and torch.isfinite(fv).all().item())
            fo_vec_cache[idx_c] = (fv, fin)
            return fv, fin

        # Lazily populated exact fine-tile cache (ONLY filled for opened tiles!)
        opened_exact: dict[int, tuple[float, float, torch.Tensor]] = {}
        records_read = 0

        def _open_tile(idx_c: int) -> None:
            nonlocal records_read
            if idx_c in opened_exact:
                return
            k7_c = index["fine_k"][idx_c]
            v_c = index["fine_v"][idx_c]
            w_c_t = index["fine_w"][idx_c]
            log_w_c_t = index["fine_log_w"][idx_c]
            _verify_fine_tile_integrity(index, idx_c, k7_c, v_c, w_c_t, log_w_c_t)
            s_c, z_c, au_c = _eval_exact_tile_terms(k7_c, v_c, w_c_t, log_w_c_t, q64, tau_f)
            opened_exact[idx_c] = (s_c, z_c, au_c)
            records_read += int(k7_c.size(0))

        def _eval_current() -> tuple[torch.Tensor, float, int]:
            opened_terms = [(opened_exact[i][0], opened_exact[i][1]) for i in range(k_tiles) if i in opened_exact]
            closed_idxs = [i for i in range(k_tiles) if i not in opened_exact]

            # Optional §VI.4 Certified Remote-Tail Omission (zero vmean/cov reads on omitted tiles!)
            omitted_set: set[int] = set()
            omit_terms: list[tuple[float, float]] = []
            omit_err_final = 0.0
            if rem_eps is not None and rem_eps > 0.0 and eps_f > 0.0 and closed_idxs:
                closed_asc = sorted(closed_idxs, key=lambda i: tile_q[i]["upper_mass_key"])
                z_o_pair = _shifted_sum(base_terms + opened_terms)
                cand_omit_terms: list[tuple[float, float]] = []
                cand_omitted: set[int] = set()
                for idx_c in closed_asc:
                    if tile_q[idx_c]["ambiguous"]:
                        break
                    z_u_c = tile_q[idx_c]["z_sec_ub"]
                    if math.isinf(z_u_c[0]) or math.isinf(z_u_c[1]):
                        break
                    next_omit_terms = cand_omit_terms + [z_u_c]
                    next_omitted = cand_omitted | {idx_c}
                    s_om, c_om = _shifted_sum(next_omit_terms)
                    num_om = _shifted_scale((s_om, c_om), log_2m)
                    kept_cand = [i for i in closed_idxs if i not in next_omitted]
                    if not kept_cand:
                        # Exact Lean `paged_remoteTail_omission_openedOnly_cert`: 2 M_v U_sec / (Z_O + U_sec)
                        z_ou = _shifted_sum([z_o_pair, (s_om, c_om)])
                        err_om = _shifted_ratio(num_om[0], num_om[1], z_ou[0], z_ou[1], upper_bound=True)
                    elif fo_active:
                        z_den_c = _shifted_sum(
                            base_terms + opened_terms + [tile_q[i]["z_approx"] for i in kept_cand]
                        )
                        if not use_secant:
                            z_jlb_c = _shifted_sum(
                                base_terms + opened_terms + [tile_q[i]["z_jen_lb"] for i in kept_cand]
                            )
                            if _shifted_pair_diff(z_jlb_c[0], z_jlb_c[1], z_den_c[0], z_den_c[1]) < 0.0:
                                z_den_c = z_jlb_c
                        err_om = _shifted_ratio(num_om[0], num_om[1], z_den_c[0], z_den_c[1], upper_bound=True)
                    else:
                        z_lb_c = _shifted_max(
                            _shifted_sum(base_terms + opened_terms + [tile_q[i]["z_cr"] for i in kept_cand]),
                            _shifted_sum(base_terms + opened_terms + [tile_q[i]["z_jen_lb"] for i in kept_cand]),
                        )
                        err_om = _shifted_ratio(num_om[0], num_om[1], z_lb_c[0], z_lb_c[1], upper_bound=True)
                    if math.isfinite(err_om) and err_om <= rem_eps:
                        cand_omit_terms = next_omit_terms
                        cand_omitted = next_omitted
                        omit_err_final = err_om
                    else:
                        break
                omitted_set = cand_omitted
                omit_terms = cand_omit_terms

            kept_idxs = [i for i in closed_idxs if i not in omitted_set]
            z_cr_terms = list(base_terms) + list(opened_terms)
            z_jen_lb_terms = list(base_terms) + list(opened_terms)
            z_num_terms = list(base_terms) + list(opened_terms)
            res_terms: list[tuple[float, float]] = []
            for idx_c in kept_idxs:
                tq = tile_q[idx_c]
                z_cr_terms.append(tq["z_cr"])
                z_jen_lb_terms.append(tq["z_jen_lb"])
                z_num_terms.append(tq["z_approx"])
                if tq["res_term"][1] > 0.0:
                    res_terms.append(tq["res_term"])

            s_num, z_num = _shifted_sum(z_num_terms)
            if fo_active:
                s_den, z_den = s_num, z_num
                if not use_secant:
                    # Use conditioning-safe Jensen lower bound for tangent denominator!
                    s_jlb, z_jlb = _shifted_sum(z_jen_lb_terms)
                    if _shifted_pair_diff(s_jlb, z_jlb, s_den, z_den) < 0.0:
                        s_den, z_den = s_jlb, z_jlb
            else:
                s_den, z_den = _shifted_max(_shifted_sum(z_cr_terms), _shifted_sum(z_jen_lb_terms))

            has_closed = bool(closed_idxs)
            y_fp64 = torch.zeros(dv, device=device, dtype=torch.float64)
            if rail_term is not None and rail_a_unit is not None:
                y_fp64 = y_fp64 + _shifted_ratio(rail_term[0], rail_term[1], s_num, z_num) * rail_a_unit
            for idx_c in range(k_tiles):
                if idx_c in opened_exact:
                    s_ex, z_ex, au_ex = opened_exact[idx_c]
                    y_fp64 = y_fp64 + _shifted_ratio(s_ex, z_ex, s_num, z_num) * au_ex
            fo_all_fin = True
            for idx_c in kept_idxs:
                tq = tile_q[idx_c]
                s_t, c_t = tq["z_approx"]
                if fo_active:
                    fv, fin = _get_fo_vec(idx_c)
                    if not fin:
                        fo_all_fin = False
                    y_fp64 = y_fp64 + _shifted_ratio(s_t, c_t, s_num, z_num) * fv
                else:
                    y_fp64 = y_fp64 + _shifted_ratio(s_t, c_t, s_num, z_num) * tiles[idx_c]["vmean"]

            if not has_closed:
                cert_fp64 = 0.0
            elif not fo_all_fin:
                cert_fp64 = float("inf")
            elif not kept_idxs:
                # All unopened tiles omitted -> exact `paged_remoteTail_omission_openedOnly_cert`!
                cert_fp64 = omit_err_final + fp64_early_stop_floor
            else:
                if not res_terms:
                    cert_kept = 0.0
                else:
                    s_res, c_res = _shifted_sum(res_terms)
                    cert_kept = _shifted_ratio(s_res, c_res, s_den, z_den, upper_bound=True)
                cert_fp64 = cert_kept + omit_err_final + fp64_early_stop_floor
            return y_fp64, cert_fp64, len(omitted_set)

        max_eta = max((tq["eta_r"] for tq in tile_q), default=0.0)
        y_t1_fp64, cert1_fp64, n_omit_t1 = _eval_current()
        y_t1_ret, cert1_ret = _finalize_output(y_t1_fp64, cert1_fp64)
        # At eps_tol == 0.0, NEVER early-stop at Tier 1 so exact equality holds even on subnormals (closes B1 #7!)
        if eps_f > 0.0 and cert1_ret <= eps_f:
            return {
                "output": y_t1_ret,
                "tier": 1,
                "n_tiles_total": k_tiles,
                "n_tiles_opened": 0,
                "n_tiles_omitted": n_omit_t1,
                "n_records_read": 0,
                "cert_l2": cert1_ret,
                "tier0_cert_l2": cert0_fp64,
                "tier1_cert_l2": cert1_ret,
                "low_rank": index["low_rank"],
                "moment_mode": moment_mode,
                "max_eta_r": max_eta,
            }

        # ---- Tier 2: Greedy Lazy Tile Expansion (`refineVisualTiles`) ----
        order = sorted(range(k_tiles), key=lambda i: tile_q[i]["sort_key"], reverse=True)
        y_cur_ret, cert_cur_ret, n_omit_cur = y_t1_ret, cert1_ret, n_omit_t1
        for idx_c in order:
            _open_tile(idx_c)
            y_cur_fp64, cert_cur_fp64, n_omit_cur = _eval_current()
            y_cur_ret, cert_cur_ret = _finalize_output(y_cur_fp64, cert_cur_fp64)
            if (eps_f > 0.0 and cert_cur_ret <= eps_f) or len(opened_exact) == k_tiles:
                break

        return {
            "output": y_cur_ret,
            "tier": 2,
            "n_tiles_total": k_tiles,
            "n_tiles_opened": len(opened_exact),
            "n_tiles_omitted": n_omit_cur,
            "n_records_read": records_read,
            "cert_l2": cert_cur_ret,
            "tier0_cert_l2": cert0_fp64,
            "tier1_cert_l2": cert1_ret,
            "low_rank": index["low_rank"],
            "moment_mode": moment_mode,
            "max_eta_r": max_eta,
        }

    @staticmethod
    @torch.no_grad()
    def retrieve_single(
        q: torch.Tensor,          # [dK]
        k_v7: torch.Tensor,       # [P, dK]
        v: torch.Tensor,          # [P, dV]
        tile_ids: torch.Tensor,   # [P] integer tile IDs
        tau: float,
        u: float,
        m_bound: float,
        eps_tol: float,
        omega: torch.Tensor | None = None,   # [P] positive priors (default 1)
        k_v8: torch.Tensor | None = None,    # [K, dK] independent V8 coarse keys (default V7 tile centroids)
        allow_tier0: bool = True,
        use_first_order: bool = False,
        low_rank: int | None = None,         # Optional rank-r SVD factorization (`r >= 0`)
        return_dtype: torch.dtype | None = None,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
        moment_mode: str = "tangent",
        remote_tail_eps: float | None = None,
    ) -> dict[str, Any]:
        """Run `build_index` + lazy `query` + offline `dense_oracle` verification with zero-slack checks."""
        if m_bound is None:
            raise ValueError(
                "m_bound is required (finite float >= 0, not None) for Adaptive3TierVisualMemory.retrieve_single (closes R6-2!)"
            )
        index = Adaptive3TierVisualMemory.build_index(
            k_v7, v, tile_ids,
            omega=omega, k_v8=k_v8,
            use_first_order=use_first_order, low_rank=low_rank,
            m_bound=m_bound,
        )
        res = Adaptive3TierVisualMemory.query(
            index, q,
            tau=tau, u=u, m_bound=m_bound, eps_tol=eps_tol,
            allow_tier0=allow_tier0, return_dtype=return_dtype,
            rail_k=rail_k, rail_v=rail_v, rail_w=rail_w,
            moment_mode=moment_mode, remote_tail_eps=remote_tail_eps,
        )
        y_v7 = Adaptive3TierVisualMemory.dense_oracle(
            index, q, tau=tau, u=u, rail_k=rail_k, rail_v=rail_v, rail_w=rail_w
        )
        out_d = res["output"].double()
        out_fin = bool(torch.isfinite(out_d).all().item())
        ref_fin = bool(torch.isfinite(y_v7).all().item())
        eps_f = float(eps_tol)
        if not (out_fin and ref_fin):
            actual_l2 = float("inf")
            cert_valid = False
            tol_satisfied = False
        else:
            diff_v = out_d - y_v7
            actual_l2 = float(_safe_vec_norm_ub_f64(diff_v, dim=0).item())
            if actual_l2 == 0.0 and not bool(torch.equal(out_d, y_v7)):
                actual_l2 = _F64_MIN_SUB
            cert_val_raw = float(res["cert_l2"])
            # R9-4B/C & R10-6: Strict `type(x) is int`, independent index totals, & full tier/opening/record bounds at EVERY eps_tol!
            raw_tier = res.get("tier")
            raw_open = res.get("n_tiles_opened")
            raw_recs = res.get("n_records_read")
            raw_tot = res.get("n_tiles_total")
            k_tot_idx = len(index["tiles"])
            p_cnt_idx = int(index["p_cnt"])
            raw_telemetry_ok = (
                (type(raw_tier) is int)
                and (type(raw_open) is int)
                and (type(raw_recs) is int)
                and (type(raw_tot) is int)
                and (raw_tot == k_tot_idx)
                and (raw_tier in (0, 1, 2))
                and (0 <= raw_open <= k_tot_idx)
                and (0 <= raw_recs <= p_cnt_idx)
                and (
                    (raw_open == 0 and raw_recs == 0)
                    if raw_tier in (0, 1)
                    else (
                        (k_tot_idx == 0 and raw_open == 0 and raw_recs == 0)
                        or (
                            k_tot_idx > 0
                            and raw_open >= 1
                            and (p_cnt_idx == 0 or raw_recs >= 1)
                        )
                    )
                )
                and (raw_open != k_tot_idx or raw_recs == p_cnt_idx)
            )
            fp64_full_open_ok = True
            if (return_dtype in (None, torch.float64)) and k_tot_idx > 0 and raw_open == k_tot_idx:
                fp64_full_open_ok = (raw_tier == 2 and raw_recs == p_cnt_idx and cert_val_raw == 0.0 and actual_l2 == 0.0)
            raw_eps0_ok = raw_telemetry_ok and fp64_full_open_ok
            if eps_f == 0.0:
                raw_eps0_ok = (
                    raw_eps0_ok
                    and cert_val_raw == 0.0
                    and actual_l2 == 0.0
                    and (
                        k_tot_idx == 0
                        or (raw_tier == 2 and raw_open == k_tot_idx and raw_recs == p_cnt_idx)
                    )
                )
            cert_valid = raw_telemetry_ok and _vec_norm_le_exact_f64(diff_v, cert_val_raw)
            tol_satisfied = _vec_norm_le_exact_f64(diff_v, eps_f) and (cert_val_raw <= eps_f) and raw_eps0_ok
        res["exact_v7"] = y_v7
        res["actual_l2"] = actual_l2
        res["cert_valid"] = cert_valid
        res["tol_satisfied"] = tol_satisfied
        return res


# ---------------- 5. Self-Test Verifying Every Lean Part II Contract ----------------

def self_test() -> dict[str, Any]:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(device)}

    # 1. Exact agreement of NormalizedBiExpScan2D vs explicit dense Kronecker matrix A_H kron A_W
    #    plus unit BIBO gain and exact FP64 autograd gradcheck!
    h, w, c = 6, 8, 4
    scan = NormalizedBiExpScan2D(c, bands=(0.0, 0.5, 0.875, 0.9375)).to(device)
    x = torch.randn(2, c, h, w, device=device, dtype=torch.float64, requires_grad=True)
    y = _NormalizedBiExpScan2DFn.apply(x, scan.rhos_y.double(), scan.rhos_x.double(), False)

    # Build dense Kronecker reference per channel
    max_kron_err = 0.0
    for ch in range(c):
        rho = float(scan.rhos_x[ch].item())
        ih = torch.arange(h, device=device, dtype=torch.float64)
        iw = torch.arange(w, device=device, dtype=torch.float64)
        kh = torch.pow(torch.tensor(rho, device=device, dtype=torch.float64), (ih[:, None] - ih[None, :]).abs())
        if rho == 0.0:
            kh = torch.eye(h, device=device, dtype=torch.float64)
        ah = kh / kh.sum(dim=-1, keepdim=True)
        kw = torch.pow(torch.tensor(rho, device=device, dtype=torch.float64), (iw[:, None] - iw[None, :]).abs())
        if rho == 0.0:
            kw = torch.eye(w, device=device, dtype=torch.float64)
        aw = kw / kw.sum(dim=-1, keepdim=True)
        ref = torch.einsum("ij,bkjl,ml->bkim", ah, x[:, ch:ch + 1], aw)
        max_kron_err = max(max_kron_err, float((y[:, ch:ch + 1] - ref).abs().max().item()))
    assert max_kron_err < 1e-12, f"Kronecker mismatch: {max_kron_err}"

    # Unit BIBO gain on all-ones
    ones = torch.ones(2, c, h, w, device=device, dtype=torch.float32)
    bibo_err = float((scan(ones) - ones).abs().max().item())
    assert bibo_err < 1e-6, f"BIBO gain error: {bibo_err}"

    # Exact FP64 gradcheck
    x_gc = torch.randn(1, c, 4, 5, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: _NormalizedBiExpScan2DFn.apply(t, scan.rhos_y.double(), scan.rhos_x.double(), False),
        (x_gc,),
        eps=1e-6,
        atol=1e-7,
    ), "NormalizedBiExpScan2D gradcheck failed"

    # CUDA kernel vs ref parity when CUDA is available
    cuda_err = 0.0
    if device.type == "cuda":
        x32 = torch.randn(2, c, 16, 16, device=device, dtype=torch.float32, requires_grad=True)
        x32_ref = x32.detach().clone().requires_grad_(True)
        y_cuda = _NormalizedBiExpScan2DFn.apply(x32, scan.rhos_y, scan.rhos_x, True)
        y_ref = _NormalizedBiExpScan2DFn.apply(x32_ref, scan.rhos_y, scan.rhos_x, False)
        g = torch.randn_like(y_cuda)
        y_cuda.backward(g)
        y_ref.backward(g)
        cuda_err = max(
            float((y_cuda - y_ref).abs().max().item()),
            float((x32.grad - x32_ref.grad).abs().max().item()),
        )
        assert cuda_err < 1e-5, f"CUDA scan parity error: {cuda_err}"

    report["scan_kron_max_err"] = max_kron_err
    report["scan_bibo_ones_err"] = bibo_err
    report["scan_cuda_parity_err"] = cuda_err

    # 2. Exact T2b parameter count matching Lean `v67_chart_visual_block_witness` & `v67_chart_architecture_witness`
    stem = ChordVisionStemV67(
        in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2,
        vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
    ).to(device)
    blk_params = sum(p.numel() for p in stem.blocks[0].parameters())
    stem_params = sum(p.numel() for p in stem.parameters())
    assert blk_params == 73984, f"Expected Lean visualBlockParams=73984, got {blk_params}"
    assert stem_params == 172032, f"Expected Lean v67VisionStemParams=172032, got {stem_params}"

    # Verify forward shape + rail_norm Q30 headroom + 8D simplex cosine margins
    imgs = torch.randn(2, 3, 64, 64, device=device)
    summaries, fine, pos_yx, s8, tids = stem(imgs, return_simplex=True)
    assert summaries.shape == (2, 8, 256)
    assert fine.shape == (2, 256, 128)
    assert pos_yx.shape == (2, 256, 2)
    assert s8.shape == (2, 256, 8)
    assert tids.shape == (2, 256)
    assert float(stem.rail_norm.weight.abs().max().item()) <= 0.04 + 1e-7

    # Verify Lean `chart_simplex_mass` at tau = 8 -> 1 / (1 + 3*exp(-16/3))^2 = 0.9714...
    s8_64, tids_64 = centered_simplex_coords_2d(16, 16, tile_size=4, device=device, dtype=torch.float64)
    u_cells = torch.stack([s8_64[tids_64 == c][0] for c in range(16)], dim=0)
    sim_mat = u_cells @ u_cells.T
    probs = torch.softmax(8.0 * sim_mat, dim=-1)
    expected_mass = 1.0 / ((1.0 + 3.0 * math.exp(-16.0 / 3.0)) ** 2)
    diag_err = float((probs.diagonal() - expected_mass).abs().max().item())
    assert diag_err < 1e-12, f"FP64 simplex mass mismatch: {diag_err}"
    u_cells_32 = torch.stack([s8[0, tids[0] == c][0] for c in range(16)], dim=0).double()
    diag_err_32 = float((torch.softmax(8.0 * (u_cells_32 @ u_cells_32.T), dim=-1).diagonal() - expected_mass).abs().max().item())
    assert diag_err_32 < 1e-6, f"FP32 simplex mass mismatch: {diag_err_32}"

    # 3. Verify Astra's exact Round-2 one-record counterexample (`k_v7=1, k_v8=-1, delta=2, eps=0`)
    #    against Adaptive3TierVisualMemory: MUST reject Tier 1, open tile in Tier 2, return exact V7!
    res_adv = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device),
        k_v7=torch.tensor([[1.0]], device=device),
        v=torch.tensor([[1.0]], device=device),
        tile_ids=torch.tensor([0], device=device),
        tau=1.0,
        u=1.0,
        m_bound=1.0,
        eps_tol=0.0,
        k_v8=torch.tensor([[-1.0]], device=device),
        allow_tier0=False,
    )
    assert res_adv["tier"] == 2 and res_adv["n_tiles_opened"] == 1
    assert res_adv["actual_l2"] < 1e-12 and res_adv["tier1_cert_l2"] > 0.5

    # 4. Verify 3-tier adaptive controller across ALL THREE tiers (Tier 0, Tier 1, Tier 2)
    #    using compact within-tile clustered keys (realistic visual tiles) + first-order vs zero-order
    tile_centers = F.normalize(torch.randn(16, 16, device=device), dim=-1)
    tids_256 = tids[0]
    k_clustered = F.normalize(tile_centers[tids_256] + 0.03 * torch.randn(256, 16, device=device), dim=-1)
    q_rand = F.normalize(tile_centers[3] + 0.05 * torch.randn(16, device=device), dim=-1)
    v_rand = F.normalize(torch.randn(256, 16, device=device), dim=-1) * 0.9  # ||v||_2 <= 1.0
    # Tier 0 easy query: all keys near one global center
    k_easy = F.normalize(tile_centers[0].unsqueeze(0) + 0.02 * torch.randn(256, 16, device=device), dim=-1)
    r_t0 = Adaptive3TierVisualMemory.retrieve_single(
        q=tile_centers[0], k_v7=k_easy, v=v_rand, tile_ids=tids_256,
        tau=2.0, u=1.0, m_bound=1.0, eps_tol=0.5,
    )
    assert r_t0["tier"] == 0 and r_t0["cert_valid"] and r_t0["tol_satisfied"], f"Tier 0 failed: {r_t0}"

    tier_checks = {
        "tier0_easy": {"tier": r_t0["tier"], "opened": r_t0["n_tiles_opened"],
                       "cert_l2": round(r_t0["cert_l2"], 6), "actual_l2": round(r_t0["actual_l2"], 6)},
    }
    for eps in (0.5, 0.05, 0.0):
        r3 = Adaptive3TierVisualMemory.retrieve_single(
            q=q_rand, k_v7=k_clustered, v=v_rand, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=eps,
            use_first_order=False,
        )
        assert r3["cert_valid"] and r3["tol_satisfied"], f"3-tier zero-order failed at eps={eps}: {r3}"
        r3_fo = Adaptive3TierVisualMemory.retrieve_single(
            q=q_rand, k_v7=k_clustered, v=v_rand, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=eps,
            use_first_order=True,
        )
        assert r3_fo["cert_valid"] and r3_fo["tol_satisfied"], f"3-tier first-order failed at eps={eps}: {r3_fo}"
        tier_checks[f"eps_{eps}"] = {
            "zo_tier": r3["tier"],
            "zo_opened": r3["n_tiles_opened"],
            "zo_cert_l2": round(r3["cert_l2"], 6),
            "zo_actual_l2": round(r3["actual_l2"], 6),
            "fo_tier": r3_fo["tier"],
            "fo_opened": r3_fo["n_tiles_opened"],
            "fo_cert_l2": round(r3_fo["cert_l2"], 6),
            "fo_actual_l2": round(r3_fo["actual_l2"], 6),
        }
    assert tier_checks["eps_0.5"]["fo_tier"] == 1 and tier_checks["eps_0.0"]["zo_tier"] == 2

    # 5. Dedicated 64x64, m=16 Certified Low-Rank Page Moments verification (Lean Part IV:
    #    `lowRank_page_storage_64x64_witness`, `pageFirstMomentCov_rank_le_card_sub_one`,
    #    `paged_lowRankFirstOrder_retrieval_cert`):
    #    raw = 2048 scalars, full cov = 4096 scalars, r = 4 -> 512 scalars (643 total),
    #    r = 8 -> 1024 scalars (1155 total), algebraic rank <= m - 1 = 15, rank-8 cert <= rank-4 cert!
    dk64, dv64, m16 = 64, 64, 16
    raw_scalars = m16 * (dk64 + dv64)
    full_cov_scalars = dk64 * dv64
    r4_cov_scalars = 4 * (dk64 + dv64)
    r8_cov_scalars = 8 * (dk64 + dv64)
    r4_total_scalars = (4 + 1) * (dk64 + dv64) + 3
    r8_total_scalars = (8 + 1) * (dk64 + dv64) + 3
    assert raw_scalars == 2048 and full_cov_scalars == 4096 == 2 * raw_scalars
    assert r4_cov_scalars == 512 and r4_total_scalars == 643 < raw_scalars
    assert r8_cov_scalars == 1024 and r8_total_scalars == 1155 < raw_scalars

    tile_centers_64 = F.normalize(torch.randn(16, dk64, device=device), dim=-1)
    k_64 = F.normalize(tile_centers_64[tids_256] + 0.04 * torch.randn(256, dk64, device=device), dim=-1)
    v_64 = F.normalize(torch.randn(256, dv64, device=device), dim=-1) * 0.95  # ||v_i||_2 <= 1.0
    q_64 = F.normalize(tile_centers_64[5] + 0.05 * torch.randn(dk64, device=device), dim=-1)

    # Verify Lean `pageFirstMomentCov_rank_le_card_sub_one`: rank(C_p) <= m - 1 = 15 on every page
    max_sv16 = 0.0
    for c_idx in range(16):
        mask_c = (tids_256 == c_idx)
        kc = k_64[mask_c].double()
        vc = v_64[mask_c].double()
        cov_c = vc.T @ (kc - kc.mean(dim=0, keepdim=True))
        svs = torch.linalg.svdvals(cov_c)
        max_sv16 = max(max_sv16, float(svs[m16 - 1].item()))
    assert max_sv16 < 1e-12, f"Algebraic rank cap m-1=15 violated: sigma_16={max_sv16}"

    # Verify Tier-1 monotonicity (`full_cert <= rank8_cert <= rank4_cert`, `rank8_eta <= rank4_eta`)
    # and end-to-end `cert_valid` & `tol_satisfied` across tolerances!
    lr_tier1 = {}
    for label, r_opt in (("rank4", 4), ("rank8", 8), ("rank15", 15), ("full", None), ("rank0", 0)):
        res_t1 = Adaptive3TierVisualMemory.retrieve_single(
            q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=10.0,
            allow_tier0=False, use_first_order=True, low_rank=r_opt,
        )
        assert res_t1["tier"] == 1 and res_t1["n_tiles_opened"] == 0
        assert res_t1["cert_valid"] and res_t1["tol_satisfied"], f"64x64 Tier-1 failed ({label}): {res_t1}"
        lr_tier1[label] = res_t1

    assert lr_tier1["full"]["cert_l2"] <= lr_tier1["rank8"]["cert_l2"] + 1e-12
    assert lr_tier1["rank8"]["cert_l2"] <= lr_tier1["rank4"]["cert_l2"] + 1e-12
    assert lr_tier1["rank4"]["cert_l2"] <= lr_tier1["rank0"]["cert_l2"] + 1e-12
    assert lr_tier1["rank8"]["max_eta_r"] <= lr_tier1["rank4"]["max_eta_r"] + 1e-12
    assert lr_tier1["rank15"]["max_eta_r"] < 1e-12
    assert abs(lr_tier1["rank15"]["cert_l2"] - lr_tier1["full"]["cert_l2"]) < 1e-11

    lr_tol_summary: dict[str, Any] = {}
    for eps_lr in (0.5, 0.25, 0.1, 0.05, 0.0):
        r4_e = Adaptive3TierVisualMemory.retrieve_single(
            q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=eps_lr,
            allow_tier0=False, use_first_order=True, low_rank=4,
        )
        r8_e = Adaptive3TierVisualMemory.retrieve_single(
            q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=eps_lr,
            allow_tier0=False, use_first_order=True, low_rank=8,
        )
        rf_e = Adaptive3TierVisualMemory.retrieve_single(
            q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
            tau=4.0, u=1.0, m_bound=1.0, eps_tol=eps_lr,
            allow_tier0=False, use_first_order=True, low_rank=None,
        )
        for tag, res_e in (("r4", r4_e), ("r8", r8_e), ("full", rf_e)):
            assert res_e["cert_valid"] and res_e["tol_satisfied"], f"64x64 {tag} eps={eps_lr} failed: {res_e}"
        assert r8_e["tier1_cert_l2"] <= r4_e["tier1_cert_l2"] + 1e-12
        assert rf_e["tier1_cert_l2"] <= r8_e["tier1_cert_l2"] + 1e-12
        lr_tol_summary[f"eps_{eps_lr}"] = {
            "r4_opened": r4_e["n_tiles_opened"],
            "r4_cert_l2": round(r4_e["cert_l2"], 6),
            "r4_actual_l2": round(r4_e["actual_l2"], 6),
            "r8_opened": r8_e["n_tiles_opened"],
            "r8_cert_l2": round(r8_e["cert_l2"], 6),
            "r8_actual_l2": round(r8_e["actual_l2"], 6),
            "full_opened": rf_e["n_tiles_opened"],
            "full_cert_l2": round(rf_e["cert_l2"], 6),
            "full_actual_l2": round(rf_e["actual_l2"], 6),
        }

    # 6. Adversarial Astra B1/B2/B3/B4/B5/B6/C7 Round 2 + Round 3 regression checks!
    # B1: FP16 input tensors with tight eps_tol=1e-4 AND eps_tol=0.00031 return consistent FP64 `exact_v7`!
    res_b1_fp64 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float16),
        k_v7=torch.tensor([[0.01], [-0.01]], device=device, dtype=torch.float16),
        v=torch.tensor([[0.75], [0.75]], device=device, dtype=torch.float16),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1.0, u=0.99856, m_bound=1.0, eps_tol=1e-4,
        allow_tier0=False, use_first_order=True, low_rank=1,
    )
    assert res_b1_fp64["output"].dtype == torch.float64 and res_b1_fp64["exact_v7"].dtype == torch.float64
    assert res_b1_fp64["cert_valid"] and res_b1_fp64["tol_satisfied"]
    for eps_b1 in (1e-4, 0.00031):
        res_b1_fp16 = Adaptive3TierVisualMemory.retrieve_single(
            q=torch.tensor([1.0], device=device, dtype=torch.float16),
            k_v7=torch.tensor([[0.01], [-0.01]], device=device, dtype=torch.float16),
            v=torch.tensor([[0.75], [0.75]], device=device, dtype=torch.float16),
            tile_ids=torch.tensor([0, 0], device=device),
            tau=1.0, u=0.99856, m_bound=1.0, eps_tol=eps_b1,
            allow_tier0=False, use_first_order=True, low_rank=1, return_dtype=torch.float16,
        )
        assert res_b1_fp16["exact_v7"].dtype == torch.float64
        ret_disc = float(torch.linalg.vector_norm(res_b1_fp16["output"].double() - res_b1_fp16["exact_v7"].double()).item())
        assert ret_disc <= res_b1_fp16["cert_l2"] and res_b1_fp16["cert_valid"]
        if eps_b1 == 1e-4:
            assert not res_b1_fp16["tol_satisfied"]

    # B1 FP64 zero-radius counterexample at eps=0 MUST open tile for bit-exact 0.0 error!
    res_b1_zr = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([1.0, 3.0], device=device, dtype=torch.float64),
        tau=1.0, u=1.0, m_bound=1.0, eps_tol=0.0,
    )
    assert res_b1_zr["actual_l2"] == 0.0 and res_b1_zr["cert_l2"] == 0.0 and res_b1_zr["cert_valid"]

    # B2: tau=1000, tau=1e18 (must return 1.0 <= M, NOT 2.0!), tau=1e-200 underflow, & rigorous eta_r!
    res_b2 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device),
        k_v7=torch.tensor([[1.0], [-1.0]], device=device),
        v=torch.tensor([[1.0], [-1.0]], device=device),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1000.0, u=1.0, m_bound=1.0, eps_tol=0.1,
    )
    assert res_b2["cert_valid"] and res_b2["tol_satisfied"] and res_b2["actual_l2"] == 0.0

    res_b2_huge = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 1], device=device),
        tau=1e18, u=1.0, m_bound=1.0, eps_tol=0.0,
    )
    assert abs(float(res_b2_huge["output"].item()) - 1.0) < 1e-15, f"B2 tau=1e18 returned {res_b2_huge}"
    assert abs(float(res_b2_huge["exact_v7"].item()) - 1.0) < 1e-15 and res_b2_huge["cert_valid"]

    res_b2_tiny1 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1e-200], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1e-200, u=1.0, m_bound=1.0, eps_tol=1e-6,
        use_first_order=True, low_rank=1,
    )
    assert res_b2_tiny1["cert_valid"] and res_b2_tiny1["tol_satisfied"]

    res_b2_tiny2 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1e-200, u=1.0, m_bound=1.0, eps_tol=1e-6,
        allow_tier0=False, use_first_order=True, low_rank=None,
    )
    assert res_b2_tiny2["cert_valid"] and res_b2_tiny2["tol_satisfied"]

    idx_b2_eta = Adaptive3TierVisualMemory.build_index(
        k_v7=torch.tensor([[2.0, 7.0], [-2.0, -7.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        use_first_order=True, low_rank=1,
    )
    assert idx_b2_eta["tiles"][0]["eta_r"] > 2.1210560920033748e-16, f"B2 eta_r too small: {idx_b2_eta['tiles'][0]['eta_r']}"

    # B3: Caller in-place mutation of k_v8 does not corrupt index; compact low-rank storage (NO 4096-scalar leak!)
    kv8_mut = k_clustered[:16].double().clone()
    idx_mut = Adaptive3TierVisualMemory.build_index(
        k_clustered, v_rand, tids_256, k_v8=kv8_mut, use_first_order=False, m_bound=1.0
    )
    q_before = Adaptive3TierVisualMemory.query(idx_mut, q_rand, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.5)
    kv8_mut.neg_()
    q_after = Adaptive3TierVisualMemory.query(idx_mut, q_rand, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.5)
    assert torch.equal(q_before["output"], q_after["output"])
    idx_r4 = Adaptive3TierVisualMemory.build_index(
        k_64, v_64, tids_256, use_first_order=True, low_rank=4, m_bound=1.0
    )
    assert idx_r4["tiles"][0]["a_fac"].untyped_storage().nbytes() == 64 * 4 * 8, "B3 a_fac retained full SVD storage!"
    assert idx_r4["tiles"][0]["b_fac"].untyped_storage().nbytes() == 64 * 4 * 8, "B3 b_fac retained full SVD storage!"
    assert idx_r4["unique_factor_storage_scalars"] == 16 * 512

    # B4-tiles: centered_simplex_coords_2d and partition_visual_tiles agree on 8x8 tile_size=4
    _, tids_s8 = centered_simplex_coords_2d(8, 8, tile_size=4, device=device)
    tids_p8, k_p8 = partition_visual_tiles(64, 4, device=device)
    assert k_p8 == 4 and torch.equal(tids_s8, tids_p8), "B4 8x8 tile partition mismatch!"

    # B5: Near-1 rho BIBO, FLT_MAX stays finite (no Inf->NaN!), .half().float() rejected, inference_mode works!
    rho_edge = 1.0 - 3.0 * (2.0 ** -24)
    scan_edge = NormalizedBiExpScan2D(2, bands=(0.0, rho_edge), use_cuda_ext=False).to(device)
    y_edge = scan_edge(torch.ones(1, 2, 1, 1, device=device, dtype=torch.float32))
    assert float((y_edge - 1.0).abs().max().item()) < 1e-6, f"B5 1x1 near-1 BIBO error: {y_edge}"
    scan_max = NormalizedBiExpScan2D(1, bands=(0.875,), use_cuda_ext=False).to(device)
    fmax_x = torch.full((1, 1, 1, 32), torch.finfo(torch.float32).max, device=device, dtype=torch.float32)
    y_fmax = scan_max(fmax_x)
    assert torch.isfinite(y_fmax).all(), f"B5 FLT_MAX scan produced nonfinite values: {y_fmax}"
    x_fp16 = torch.ones(1, 2, 4, 4, device=device, dtype=torch.float16, requires_grad=True)
    scan_edge(x_fp16).backward(torch.full_like(x_fp16, 32768.0))
    assert torch.isfinite(x_fp16.grad).all(), "B5 FP16 representable upstream grad produced Inf"
    try:
        NormalizedBiExpScan2D(2, bands=(0.99999999,))
        raise AssertionError("Should reject rho rounding to 1.0 in FP32")
    except ValueError:
        pass
    scan_hf = NormalizedBiExpScan2D(1, bands=(0.99999994,), use_cuda_ext=False).half().float().to(device)
    try:
        scan_hf(torch.tensor([[[[1.0, 2.0]]]], device=device))
        raise AssertionError("B5 .half().float() bypassed rho < 1 validation!")
    except ValueError:
        pass
    with torch.inference_mode():
        scan_inf = NormalizedBiExpScan2D(2, use_cuda_ext=False).to(device)
        y_inf = scan_inf(torch.ones(1, 2, 4, 4, device=device))
        assert torch.isfinite(y_inf).all()

    # B6 + C7: full-width [16, 128] additive positions, 128x128 interpolation, & permanent cap across .half()/.bfloat16()!
    assert stem.pos_y.shape == (16, 128) and stem.pos_x.shape == (16, 128)
    s128, f128, _ = stem(torch.randn(1, 3, 128, 128, device=device))
    assert s128.shape == (1, 8, 256) and f128.shape == (1, 1024, 128)
    for cast_dt in (torch.float16, torch.bfloat16):
        stem_c7 = ChordVisionStemV67(
            in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=1,
            vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
            rail_rms_scale=0.04, rail_gain_cap=0.04,
        ).to(device=device, dtype=cast_dt)
        # MUST be strictly <= 0.04 IMMEDIATELY after .to(dtype) without extra project_rail_norm_()!
        assert float(stem_c7.rail_norm.weight.double().abs().max().item()) <= 0.04, f"C7 violated on {cast_dt}"

    # 7. Round 4 Adversarial Regressions (#5 B1, #6 B2, #7 B2, #8 B3, #9 B4-simplex, #10 B5, #14 C7)
    import pickle as _pickle

    # #5 (B1): Subnormal FP16 cast error at eps_tol=0 + tiny-query extreme tau=1e200
    res_r4_b1a = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0, 0.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0, 0.0], [1.0, 0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1e-200, 0.0], [1e-200, 0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1.0, u=1.0, m_bound=1.0, eps_tol=0.0, return_dtype=torch.float16,
    )
    assert res_r4_b1a["cert_l2"] > 0.0 and res_r4_b1a["actual_l2"] > 0.0
    assert res_r4_b1a["cert_valid"] and (not res_r4_b1a["tol_satisfied"])

    res_r4_b1b = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1e-200, 0.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0, 0.0], [-1.0, 0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1e200, u=1.0, m_bound=1.0, eps_tol=1e-6,
    )
    assert res_r4_b1b["cert_valid"] and res_r4_b1b["tol_satisfied"] and res_r4_b1b["n_tiles_opened"] == 1

    # #6 (B2): Cancellation witness (omega=[3.33e-16, 1], tau=40, u=1.0), tau=1e18 ambiguity, huge omega, _shifted_ratio!
    res_r4_b2a = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([3.33e-16, 1.0], device=device, dtype=torch.float64),
        tau=40.0, u=1.0, m_bound=1.0, eps_tol=0.0,
    )
    assert abs(float(res_r4_b2a["output"].item()) - 0.9751192081831739) < 1e-12, f"B2a mismatch: {res_r4_b2a}"
    assert float(res_r4_b2a["output"].item()) <= 1.0 and res_r4_b2a["cert_valid"]

    res_r4_b2b = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([2e-16, 1.0], device=device, dtype=torch.float64),
        tau=40.0, u=1.0, m_bound=1.0, eps_tol=0.0,
    )
    exp_b2b = (2e-16 * math.exp(40.0)) / (2e-16 * math.exp(40.0) + 2.0)
    assert abs(float(res_r4_b2b["output"].item()) - exp_b2b) < 1e-12, f"B2b mismatch: {res_r4_b2b}"

    for fo_flag in (False, True):
        res_r4_b2c = Adaptive3TierVisualMemory.retrieve_single(
            q=torch.tensor([1.0], device=device, dtype=torch.float64),
            k_v7=torch.tensor([[0.0], [-2.0]], device=device, dtype=torch.float64),
            v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
            tile_ids=torch.tensor([0, 0], device=device),
            tau=1e18, u=1.0, m_bound=1.0, eps_tol=1e-8,
            use_first_order=fo_flag,
        )
        assert res_r4_b2c["n_tiles_opened"] == 1 and res_r4_b2c["cert_valid"] and res_r4_b2c["tol_satisfied"]
        assert abs(float(res_r4_b2c["output"].item()) - 0.5) < 1e-12, f"B2c fo={fo_flag}: {res_r4_b2c}"

    res_r4_b2d = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([1e180, 1e-180], device=device, dtype=torch.float64),
        tau=746.0, u=1.0, m_bound=1.0, eps_tol=0.0,
    )
    assert 0.999999 <= float(res_r4_b2d["output"].item()) <= 1.0 + 1e-12 and res_r4_b2d["cert_valid"]
    sr_r4 = _shifted_ratio(700.0, 1e-200, 0.0, 1e200, upper_bound=True)
    assert sr_r4 > 1e-96 and math.isfinite(sr_r4), f"B2 _shifted_ratio underflowed: {sr_r4}"

    # #7 (B2): Extreme-small key covariance residual & extreme-small omega*v retrieval
    idx_r4_eta = Adaptive3TierVisualMemory.build_index(
        k_v7=torch.tensor([[1e-200, 14e-200], [-1e-200, -14e-200]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        use_first_order=True, low_rank=1,
    )
    assert idx_r4_eta["tiles"][0]["eta_r"] > 5.89e-216, f"R4 B2 tiny eta_r too small: {idx_r4_eta['tiles'][0]['eta_r']}"
    res_r4_tiny_ov = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[1e-250], [1e-250]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([1e-90, 1e-90], device=device, dtype=torch.float64),
        tau=1.0, u=1e-90, m_bound=1.0, eps_tol=0.0,
    )
    assert float(res_r4_tiny_ov["output"].item()) > 0.0 and res_r4_tiny_ov["cert_valid"]

    # #8 (B3): Sealed index rejects post-build kv8 mutation while keeping genuine Tier-0 laziness!
    idx_seal = Adaptive3TierVisualMemory.build_index(
        k_easy, v_rand, tids_256, use_first_order=False, m_bound=1.0
    )
    # Tier-0 MUST NOT touch fine_k!
    class _RaisingList(list):
        def __getitem__(self, item):
            raise AssertionError("Tier-0 touched fine_k!")
    idx_lazy = dict(idx_seal)
    idx_lazy["fine_k"] = _RaisingList(idx_seal["fine_k"])
    res_lazy = Adaptive3TierVisualMemory.query(
        idx_lazy, tile_centers[0], tau=2.0, u=1.0, m_bound=1.0, eps_tol=0.5, allow_tier0=True
    )
    assert res_lazy["tier"] == 0 and res_lazy["n_tiles_opened"] == 0
    idx_seal["tiles"][0]["kv8"].neg_()
    try:
        Adaptive3TierVisualMemory.query(idx_seal, tile_centers[0], tau=2.0, u=1.0, m_bound=1.0, eps_tol=0.5)
        raise AssertionError("B3 failed to reject mutated kv8 inside built index!")
    except ValueError:
        pass

    # #9 (B4-simplex): centered_simplex_coords_2d agrees with partition_visual_tiles across all grid sizes!
    for h_g, expected_k in ((2, 1), (8, 4), (16, 16), (17, 25), (32, 64)):
        _, tids_s_g = centered_simplex_coords_2d(h_g, h_g, tile_size=4, device=device)
        tids_p_g, k_p_g = partition_visual_tiles(h_g * h_g, 4, device=device)
        assert k_p_g == expected_k and torch.equal(tids_s_g, tids_p_g), f"B4 mismatch at {h_g}x{h_g}: k={k_p_g}"

    # #10 (B5): FLT_MAX alternating backward stays finite & accurate; _neg_view bypass blocked; pickleable stem!
    scan_r4 = NormalizedBiExpScan2D(1, bands=(0.5,), use_cuda_ext=False).to(device)
    for dt_b5 in (torch.float32, torch.bfloat16, torch.float16):
        fmax_dt = float(torch.finfo(dt_b5).max)
        g_alt_row = torch.tensor([1.0, -1.0, 1.0], device=device, dtype=dt_b5) * fmax_dt
        g_alt = g_alt_row.view(1, 1, 1, 3).expand(1, 1, 3, 3).contiguous()
        x_b5 = torch.zeros(1, 1, 3, 3, device=device, dtype=dt_b5, requires_grad=True)
        scan_r4(x_b5).backward(g_alt)
        assert torch.isfinite(x_b5.grad).all(), f"B5 max-finite alternating backward NaN/Inf on {dt_b5}"
        assert float(x_b5.grad.float().abs().max().item()) > 0.4 * fmax_dt
    # Negative-view bypass on rhos_x MUST fail validation
    scan_neg = NormalizedBiExpScan2D(1, bands=(0.5,), use_cuda_ext=False).to(device)
    _ = scan_neg(torch.ones(1, 1, 2, 2, device=device))
    scan_neg._buffers["rhos_x"] = torch._neg_view(scan_neg._buffers["rhos_x"])
    try:
        scan_neg(torch.ones(1, 1, 2, 2, device=device))
        raise AssertionError("B5 failed to reject torch._neg_view(rhos_x)!")
    except ValueError:
        pass
    # Named post-load hook MUST allow standard pickle roundtrip
    stem_rt = _pickle.loads(_pickle.dumps(stem.cpu()))
    assert isinstance(stem_rt, ChordVisionStemV67)
    stem.to(device)

    # #14 (C7): NaN in rail_norm.weight MUST raise ValueError in project_rail_norm_() and load_state_dict()
    stem_nan = ChordVisionStemV67(
        in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=1,
        vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
    ).to(device)
    sd_nan = {k: v.clone() for k, v in stem_nan.state_dict().items()}
    sd_nan["rail_norm.weight"].fill_(float("nan"))
    try:
        stem_nan.load_state_dict(sd_nan)
        raise AssertionError("C7 load_state_dict failed to reject NaN rail_norm.weight!")
    except ValueError:
        pass
    with torch.no_grad():
        stem_nan.rail_norm.weight.fill_(float("nan"))
    try:
        stem_nan.project_rail_norm_()
        raise AssertionError("C7 project_rail_norm_() failed to reject NaN rail_norm.weight!")
    except ValueError:
        pass

    # 8. Round 5 Adversarial Regressions (#6 B2, #7 B1, #8 B2, #9 B3, #10 B4, #11 B5, #13 C7/A6) + §VI.4 Secant & Remote Omission!
    # #6 (B2): In-domain score cancellation witness (q=[1e6,1e6,1,1], k=[[-1e6,1e6,1e-6,1e-6]], tau=1e6) MUST open tile!
    res_r5_c6 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1e6, 1e6, 1.0, 1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[-1e6, 1e6, 1e-6, 1e-6]], device=device, dtype=torch.float64),
        v=torch.tensor([[1.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0], device=device),
        tau=1e6, u=1.0, m_bound=1.0, eps_tol=1e-6,
    )
    assert res_r5_c6["tier"] == 2 and res_r5_c6["n_tiles_opened"] == 1
    assert res_r5_c6["cert_valid"] and res_r5_c6["tol_satisfied"] and res_r5_c6["actual_l2"] == 0.0

    # #7 (B1): (a) Subnormal v=5e-324 at eps_tol=0 forces full opening; (b) _safe_vec_norm_f64 preserves NaN and +Inf!
    res_r5_sub0 = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[_F64_MIN_SUB], [0.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        tau=1.0, u=1.0, m_bound=1e-320, eps_tol=0.0,
    )
    assert res_r5_sub0["tier"] == 2 and res_r5_sub0["n_tiles_opened"] == 1
    assert res_r5_sub0["cert_valid"] and res_r5_sub0["tol_satisfied"] and res_r5_sub0["actual_l2"] == 0.0
    assert math.isnan(float(_safe_vec_norm_f64(torch.tensor([float("nan"), 1.0], device=device), dim=0).item()))
    assert math.isinf(float(_safe_vec_norm_f64(torch.tensor([float("inf"), 1.0], device=device), dim=0).item()))
    assert math.isnan(float(_safe_mat_op2_f64(torch.tensor([[float("nan"), 0.0]], device=device))))
    assert math.isinf(float(_safe_mat_op2_f64(torch.tensor([[float("inf"), 0.0]], device=device))))

    # #8 (B2): frexp/ldexp avoids intermediate subnormal scale_cov (s_k=2e-200, s_v=2e-124, s_w=1e90 -> exact 4e-234!)
    res_r5_cov_sc = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0, 0.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[2e-200, 1e-200], [-2e-200, -1e-200]], device=device, dtype=torch.float64),
        v=torch.tensor([[2e-124, 0.0], [0.0, 2e-124]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        omega=torch.tensor([1e90, 1e90], device=device, dtype=torch.float64),
        tau=1.0, u=1e90, m_bound=1.0, eps_tol=1e-12,
        allow_tier0=False, use_first_order=True, low_rank=1,
    )
    assert res_r5_cov_sc["cert_valid"] and res_r5_cov_sc["tol_satisfied"]
    # Truly subnormal final scale_cov (< 2.225e-308) fails closed with eta_r = inf
    idx_r5_subcov = Adaptive3TierVisualMemory.build_index(
        k_v7=torch.tensor([[1e-200, 2e-200], [-1e-200, -2e-200]], device=device, dtype=torch.float64),
        v=torch.tensor([[1e-200, 0.0], [0.0, 1e-200]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device),
        use_first_order=True, low_rank=1,
    )
    assert math.isinf(idx_r5_subcov["tiles"][0]["eta_r_scaled"])

    # #9 (B3): Mutating w_cov_sum, swapping fine arrays+seals across indexes, & inference_mode build_index!
    idx_r5_a = Adaptive3TierVisualMemory.build_index(k_64, v_64, tids_256, use_first_order=True, low_rank=4, m_bound=1.0)
    idx_r5_b = Adaptive3TierVisualMemory.build_index(k_64, -v_64, tids_256, use_first_order=True, low_rank=4, m_bound=1.0)
    idx_r5_wmut = dict(idx_r5_a)
    idx_r5_wmut["tiles"] = [dict(t) for t in idx_r5_a["tiles"]]
    idx_r5_wmut["tiles"][0]["w_cov_sum"] = 1e-6
    try:
        Adaptive3TierVisualMemory.query(idx_r5_wmut, q_64, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.5)
        raise AssertionError("B3 #9 failed to reject mutated w_cov_sum!")
    except ValueError:
        pass
    idx_r5_swap = dict(idx_r5_a)
    idx_r5_swap["fine_v"] = idx_r5_b["fine_v"]
    idx_r5_swap["_v67_fine_seals"] = idx_r5_b["_v67_fine_seals"]
    try:
        Adaptive3TierVisualMemory.query(idx_r5_swap, q_64, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.5)
        raise AssertionError("B3 #9 failed to reject cross-index fine_v + _v67_fine_seals swap!")
    except ValueError:
        pass
    with torch.inference_mode():
        idx_r5_inf = Adaptive3TierVisualMemory.build_index(k_64, v_64, tids_256, use_first_order=True, low_rank=4, m_bound=1.0)
    assert not idx_r5_inf["tiles"][0]["kbar"].is_inference(), "B3 #9 build_index leaked inference tensor!"
    assert not idx_r5_inf["fine_k"][0].is_inference(), "B3 #9 build_index leaked fine inference tensor!"

    # #10 (B4): Rectangular image (8x32 -> 2x8 -> 2 pages) pos_yx grid inference matches stem & partition_visual_tiles!
    _, _, pos_rect, _, tids_rect_stem = stem(torch.randn(1, 3, 8, 32, device=device), return_simplex=True)
    assert infer_grid_hw_from_pos_yx(pos_rect, 16) == (2, 8)
    tids_rect_part, k_rect_part = partition_visual_tiles(16, 4, device=device, pos_yx=pos_rect)
    assert k_rect_part == 2 and torch.equal(tids_rect_part, tids_rect_stem[0]), "B4 #10 rectangular 8x32 tile mismatch!"

    # #11 (B5): Unrepresentable FP16 adjoint (3x3 rho=0.5 fill(60000) -> 68877.55 > 65504) MUST produce Inf (NOT clamped 65504)!
    x_ovf = torch.zeros(1, 1, 3, 3, device=device, dtype=torch.float16, requires_grad=True)
    scan_r4(x_ovf).backward(torch.full((1, 1, 3, 3), 60000.0, device=device, dtype=torch.float16))
    assert bool(torch.isinf(x_ovf.grad).any().item()), f"B5 #11 silently clamped unrepresentable FP16 adjoint: {x_ovf.grad}"

    # #13 (C7/A6): Rejected load_state_dict with NaN or FP16-overflowing rail_norm leaves live stem params 100% untouched!
    stem_atom = ChordVisionStemV67(
        in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=1,
        vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
    ).to(device=device, dtype=torch.float16)
    orig_patch = stem_atom.patch_embed.weight.detach().clone()
    orig_rail = stem_atom.rail_norm.weight.detach().clone()
    sd_bad_ovf = {k: v.detach().float().clone() for k, v in stem_atom.state_dict().items()}
    sd_bad_ovf["patch_embed.weight"].fill_(1.25)
    sd_bad_ovf["rail_norm.weight"].fill_(1e10)  # finite FP32, overflows FP16!
    try:
        stem_atom.load_state_dict(sd_bad_ovf)
        raise AssertionError("C7/A6 #13 failed to reject FP16-overflowing rail_norm.weight!")
    except ValueError:
        pass
    assert torch.equal(stem_atom.patch_embed.weight, orig_patch), "C7/A6 #13 mutated patch_embed before raising!"
    assert torch.equal(stem_atom.rail_norm.weight, orig_rail), "C7/A6 #13 mutated rail_norm before raising!"
    # Pre-load hook MUST still be picklable!
    stem_atom_rt = _pickle.loads(_pickle.dumps(stem_atom.cpu()))
    assert isinstance(stem_atom_rt, ChordVisionStemV67)

    # §VI.4: Secant-Enhanced Exponential Page Moments (`1 - sech Δ < 1` -> >100x tighter Tier-1 cert than tangent at large Δ!)
    #        + Certified Remote-Tail Omission (`remote_tail_eps`)!
    r_tan_lg = Adaptive3TierVisualMemory.retrieve_single(
        q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
        tau=20.0, u=1.0, m_bound=1.0, eps_tol=100.0,
        allow_tier0=False, use_first_order=True, low_rank=8, moment_mode="tangent",
    )
    r_sec_lg = Adaptive3TierVisualMemory.retrieve_single(
        q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
        tau=20.0, u=1.0, m_bound=1.0, eps_tol=100.0,
        allow_tier0=False, use_first_order=True, low_rank=8, moment_mode="secant",
    )
    assert r_tan_lg["cert_valid"] and r_sec_lg["cert_valid"]
    assert r_sec_lg["tier"] == 1 and r_sec_lg["n_tiles_opened"] == 0
    assert r_sec_lg["tier1_cert_l2"] < r_tan_lg["tier1_cert_l2"] / 10.0, (
        f"§VI.4 secant tier1 cert ({r_sec_lg['tier1_cert_l2']}) not dramatically tighter than tangent ({r_tan_lg['tier1_cert_l2']})"
    )
    r_sec_tight = Adaptive3TierVisualMemory.retrieve_single(
        q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256,
        tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.05,
        allow_tier0=False, use_first_order=True, low_rank=8, moment_mode="secant",
    )
    assert r_sec_tight["cert_valid"] and r_sec_tight["tol_satisfied"]
    # Sharp remote-tail omission test: 1 hot tile (score +12) + 15 cold tiles (score -12) -> cold tiles omitted with cert_valid!
    k_rem = torch.full((256, 8), -1.0, device=device, dtype=torch.float64)
    k_rem[tids_256 == 0] = 1.0
    q_rem = torch.ones(8, device=device, dtype=torch.float64) / math.sqrt(8.0)
    v_rem = F.normalize(torch.randn(256, 8, device=device, dtype=torch.float64), dim=-1) * 0.9
    r_omit = Adaptive3TierVisualMemory.retrieve_single(
        q=q_rem, k_v7=k_rem, v=v_rem, tile_ids=tids_256,
        tau=8.0, u=1.0, m_bound=1.0, eps_tol=1e-3,
        allow_tier0=False, use_first_order=True, low_rank=4,
        moment_mode="secant", remote_tail_eps=1e-4,
    )
    assert r_omit["cert_valid"] and r_omit["tol_satisfied"] and r_omit["n_tiles_omitted"] >= 1, f"§VI.4 omit failed: {r_omit}"

    # ---- Round 6 Astra Regressions (#7, #8, #9, #11b) ----
    # #7 (VI.4 remote-tail omission conditioning witness): MUST stay cert_valid & tol_satisfied!
    r6_q7 = torch.tensor([200000.0, 500000.0, 0.0], device=device, dtype=torch.float64)
    r6_k7 = torch.tensor([[500000.0, -200000.0, 1.0], [500000.0, -200000.0, -1.0]], device=device, dtype=torch.float64)
    r6_v7 = torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64)
    r6_w7 = torch.tensor([2.0, 5.0], device=device, dtype=torch.float64)
    r6_t7 = torch.tensor([0, 0], device=device, dtype=torch.long)
    r6_rk7 = torch.tensor([[0.0, 0.0, 0.0]], device=device, dtype=torch.float64)
    r6_rv7 = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
    r6_rw7 = torch.tensor([13992.99], device=device, dtype=torch.float64)
    r6_res7 = Adaptive3TierVisualMemory.retrieve_single(
        q=r6_q7, k_v7=r6_k7, v=r6_v7, tile_ids=r6_t7, omega=r6_w7,
        tau=1.0, u=1e-9, m_bound=1.0, eps_tol=0.001, allow_tier0=False,
        use_first_order=True, low_rank=None, moment_mode="secant", remote_tail_eps=0.001,
        rail_k=r6_rk7, rail_v=r6_rv7, rail_w=r6_rw7,
    )
    assert r6_res7["cert_valid"] and r6_res7["tol_satisfied"], f"R6 #7 remote-tail conditioning failed: {r6_res7}"

    # #8 (B2 first-order covariance action underflow before tau scaling): all 4 (tangent/secant x full/rank1) MUST pass!
    r6_q8 = torch.tensor([1e-200], device=device, dtype=torch.float64)
    r6_k8 = torch.tensor([[0.01], [-0.01]], device=device, dtype=torch.float64)
    r6_v8 = torch.tensor([[1e-150], [-1e-150]], device=device, dtype=torch.float64)
    for mm8 in ("tangent", "secant"):
        for lr8 in (None, 1):
            r6_res8 = Adaptive3TierVisualMemory.retrieve_single(
                q=r6_q8, k_v7=r6_k8, v=r6_v8, tile_ids=r6_t7,
                tau=1e200, u=1.0, m_bound=1e-150, eps_tol=1e-153,
                allow_tier0=False, use_first_order=True, low_rank=lr8, moment_mode=mm8,
            )
            assert r6_res8["cert_valid"] and r6_res8["tol_satisfied"], f"R6 #8 ({mm8}, r={lr8}) failed: {r6_res8}"

    # #9 (B1 positive eps_tol with subnormal m_bound=ulp(0.0)): MUST force Tier 2 and stay cert_valid!
    r6_tiny = math.ulp(0.0)
    r6_q9 = torch.tensor([1.0], device=device, dtype=torch.float64)
    r6_k9 = torch.tensor([[0.0], [0.0]], device=device, dtype=torch.float64)
    r6_v9 = torch.tensor([[r6_tiny], [r6_tiny]], device=device, dtype=torch.float64)
    for mm9 in ("tangent", "secant"):
        r6_res9 = Adaptive3TierVisualMemory.retrieve_single(
            q=r6_q9, k_v7=r6_k9, v=r6_v9, tile_ids=r6_t7,
            tau=1.0, u=1.0, m_bound=r6_tiny, eps_tol=1e-3,
            allow_tier0=True, use_first_order=True, low_rank=None, moment_mode=mm9,
        )
        assert r6_res9["tier"] == 2 and r6_res9["cert_valid"] and r6_res9["tol_satisfied"], f"R6 #9 ({mm9}) failed: {r6_res9}"

    # #11b (B3 malformed empty _v67_fine_seals + _v67_summary_seal = b""): MUST raise ValueError!
    idx_r6_empty = dict(idx_r5_a)
    idx_r6_empty["_v67_fine_seals"] = ()
    idx_r6_empty["_v67_summary_seal"] = b""
    try:
        Adaptive3TierVisualMemory.query(idx_r6_empty, q_64, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.5)
        raise AssertionError("R6 #11b failed to reject empty _v67_fine_seals + empty _v67_summary_seal!")
    except ValueError:
        pass

    # ---- Round 7 Astra Regressions (R6-1 subnormal geometric norm & cast-error + R6-2 m_bound=None) ----
    # R6-1 Repro 1 (all modes + swapped scales): subnormal k=[[t,t],[-t,-t]], q=[5e23,5e23], tau=1e300!
    r7_t = math.ulp(0.0)
    for swap_s in (False, True):
        q_r7 = torch.tensor([r7_t, r7_t] if swap_s else [5e23, 5e23], device=device, dtype=torch.float64)
        k_r7 = torch.tensor([[5e23, 5e23], [-5e23, -5e23]] if swap_s else [[r7_t, r7_t], [-r7_t, -r7_t]], device=device, dtype=torch.float64)
        v_r7 = torch.tensor([[1.0], [1.0]], device=device, dtype=torch.float64)
        rk_r7 = torch.tensor([[0.0, 0.0]], device=device, dtype=torch.float64)
        rv_r7 = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
        rw_r7 = torch.tensor([1e5], device=device, dtype=torch.float64)
        for mm7, fo7, lr7, t07, rem7 in (
            ("secant", True, None, False, 0.001),
            ("tangent", True, None, False, 0.001),
            ("secant", True, 1, False, 0.001),
            ("secant", False, None, False, 0.001),
            ("tangent", False, None, False, 0.001),
            ("secant", False, None, False, None),
            ("secant", False, None, True, None),
        ):
            r7_res = Adaptive3TierVisualMemory.retrieve_single(
                q=q_r7, k_v7=k_r7, v=v_r7, tile_ids=r6_t7,
                tau=1e300, u=1.0, m_bound=1.0, eps_tol=0.001,
                rail_k=rk_r7, rail_v=rv_r7, rail_w=rw_r7,
                use_first_order=fo7, low_rank=lr7, allow_tier0=t07,
                moment_mode=mm7, remote_tail_eps=rem7,
            )
            assert r7_res["cert_valid"] and r7_res["tol_satisfied"], (
                f"R6-1 (swap={swap_s}, {mm7}, fo={fo7}, r={lr7}, t0={t07}, rem={rem7}) failed: {r7_res}"
            )
    # R6-1 Repro 2: multidimensional subnormal cast-error v=[[t,t],[t,t]], return_dtype=float32!
    r7_cast = Adaptive3TierVisualMemory.retrieve_single(
        q=torch.tensor([1.0], device=device, dtype=torch.float64),
        k_v7=torch.tensor([[0.0], [0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[r7_t, r7_t], [r7_t, r7_t]], device=device, dtype=torch.float64),
        tile_ids=r6_t7,
        tau=1.0, u=1.0, m_bound=2.0 * r7_t, eps_tol=2.0 * r7_t,
        return_dtype=torch.float32,
    )
    assert r7_cast["cert_valid"] and r7_cast["cert_l2"] >= 2.0 * r7_t, f"R6-1 cast-error failed: {r7_cast}"
    assert not _vec_norm_le_exact_f64(torch.tensor([r7_t, r7_t], dtype=torch.float64), r7_t)
    assert _vec_norm_le_exact_f64(torch.tensor([r7_t, r7_t], dtype=torch.float64), 2.0 * r7_t)
    # R6-2: m_bound=None MUST raise ValueError in BOTH retrieve_single() and query() (dense_oracle still works)!
    try:
        Adaptive3TierVisualMemory.retrieve_single(
            q=torch.tensor([1.0], device=device, dtype=torch.float64),
            k_v7=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
            v=torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float64),
            tile_ids=r6_t7, tau=1.0, u=1.0, m_bound=None, eps_tol=0.001,  # type: ignore[arg-type]
        )
        raise AssertionError("R6-2 failed to reject m_bound=None in retrieve_single!")
    except ValueError:
        pass
    try:
        Adaptive3TierVisualMemory.query(idx_r5_a, q_64, tau=4.0, u=1.0, m_bound=None, eps_tol=0.5)  # type: ignore[arg-type]
        raise AssertionError("R6-2 failed to reject m_bound=None in query!")
    except ValueError:
        pass
    # ---- Round 8 Astra Regressions (R7-1 O(1) exact sealed max_v_norm + R7-4b standalone stem atomic preflight) ----
    idx_r71 = Adaptive3TierVisualMemory.build_index(
        k_v7=torch.tensor([[1.0, 0.0], [1.0, 0.0]], device=device, dtype=torch.float64),
        v=torch.tensor([[3.0, 4.0], [3.0, 4.0]], device=device, dtype=torch.float64),
        tile_ids=torch.tensor([0, 0], device=device, dtype=torch.long),
        m_bound=5.0,
    )
    assert idx_r71["max_v_norm"] == 5.0, f"R7-1 exact max_v_norm expected 5.0, got {idx_r71['max_v_norm']}"
    idx_r71_lazy = dict(idx_r71)
    idx_r71_lazy["fine_v"] = _RaisingList(idx_r71["fine_v"])
    res_r71_t0 = Adaptive3TierVisualMemory.query(
        idx_r71_lazy, torch.tensor([1.0, 0.0], device=device, dtype=torch.float64),
        tau=1.0, u=1.0, m_bound=5.0, eps_tol=0.5, allow_tier0=True,
    )
    assert res_r71_t0["tier"] == 0 and res_r71_t0["n_tiles_opened"] == 0, f"R7-1 broke Tier-0 laziness: {res_r71_t0}"
    for bad_fv in ([torch.zeros_like(idx_r71["fine_v"][0])], []):
        idx_r71_bad = dict(idx_r71)
        idx_r71_bad["fine_v"] = bad_fv
        try:
            Adaptive3TierVisualMemory.query(
                idx_r71_bad, torch.tensor([1.0, 0.0], device=device, dtype=torch.float64),
                tau=1.0, u=1.0, m_bound=0.0, eps_tol=0.5, allow_tier0=True,
            )
            raise AssertionError("R7-1 failed to reject m_bound=0.0 after fine_v tamper!")
        except ValueError:
            pass
    # R7-4b: Standalone ChordVisionStemV67 atomic preflight on wrong-shaped/missing/unexpected/sparse/meta sum_proj.b3!
    stem_r74 = ChordVisionStemV67(
        in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=1,
        vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
    ).to(device)
    orig_posy = stem_r74.pos_y.detach().clone()
    for kind_r74 in ("shape", "missing", "unexpected", "sparse", "meta"):
        sd_r74 = {k: v.clone() for k, v in stem_r74.state_dict().items()}
        sd_r74["pos_y"] = sd_r74["pos_y"] + 1.0
        if kind_r74 == "shape":
            sd_r74["sum_proj.b3"] = sd_r74["sum_proj.b3"][..., :-1].clone()
        elif kind_r74 == "missing":
            del sd_r74["sum_proj.b3"]
        elif kind_r74 == "unexpected":
            sd_r74["extra_bogus"] = torch.zeros(1, device=device)
        elif kind_r74 == "sparse":
            sd_r74["sum_proj.b3"] = sd_r74["sum_proj.b3"].to_sparse()
        elif kind_r74 == "meta":
            sd_r74["sum_proj.b3"] = torch.empty_like(sd_r74["sum_proj.b3"], device="meta")
        try:
            stem_r74.load_state_dict(sd_r74, strict=True)
            raise AssertionError(f"R7-4b failed to reject standalone stem {kind_r74} mutation!")
        except RuntimeError:
            pass
        assert torch.equal(stem_r74.pos_y, orig_posy), f"R7-4b mutated pos_y on {kind_r74}!"
    # Adv F: strict=False with missing rail_norm.weight succeeds cleanly
    sd_r74_ns = {k: v.clone() for k, v in stem_r74.state_dict().items() if k != "rail_norm.weight"}
    stem_r74.load_state_dict(sd_r74_ns, strict=False)
    # R8-2: Overlapping transposed view & assign=True MUST reject atomically without mutating pos_y!
    orig_posy2 = stem_r74.pos_y.detach().clone()
    sd_r82_ov = stem_r74.state_dict()
    sd_r82_ov["pos_y"] = stem_r74.pos_y.detach() + 1.0
    sd_r82_ov["sum_proj.b3"] = sd_r82_ov["sum_proj.b3"].transpose(-1, -2)
    try:
        stem_r74.load_state_dict(sd_r82_ov, strict=True)
        raise AssertionError("R8-2 failed to reject overlapping transposed sum_proj.b3!")
    except RuntimeError:
        pass
    assert torch.equal(stem_r74.pos_y, orig_posy2), "R8-2 mutated pos_y on overlapping transpose!"
    sd_r82_as = {k: v.clone() for k, v in stem_r74.state_dict().items()}
    sd_r82_as["pos_y"] = sd_r82_as["pos_y"] + 1.0
    try:
        stem_r74.load_state_dict(sd_r82_as, strict=True, assign=True)
        raise AssertionError("R8-2 failed to reject assign=True on ChordVisionStemV67!")
    except ValueError:
        pass
    assert torch.equal(stem_r74.pos_y, orig_posy2), "R8-2 mutated pos_y on assign=True!"
    # R9-1, R9-2, R9-3: numpy-backed overlapping storage, wrapper assign=True, metadata assign, & uint64 tie!
    if device.type == "cpu":
        sd_r91 = stem_r74.state_dict()
        sd_r91["pos_y"] = stem_r74.pos_y.detach() + 1.0
        sd_r91["norm_out.weight"] = torch.from_numpy(sd_r91["pos_x"].numpy()[0])
        try:
            stem_r74.load_state_dict(sd_r91, strict=True)
            raise AssertionError("R9-1 failed to reject numpy-backed distinct-storage overlap!")
        except RuntimeError:
            pass
        assert torch.equal(stem_r74.pos_y, orig_posy2), "R9-1 mutated pos_y on numpy overlap!"
    wrap_r92 = nn.Sequential(stem_r74)
    sd_w92 = {f"0.{k}": v.clone() for k, v in stem_r74.state_dict().items()}
    sd_w92["0.pos_y"] = sd_w92["0.pos_y"] + 1.0
    try:
        wrap_r92.load_state_dict(sd_w92, strict=True, assign=True)
        raise AssertionError("R9-2 failed to reject nn.Sequential(stem).load_state_dict(..., assign=True)!")
    except ValueError:
        pass
    assert torch.equal(stem_r74.pos_y, orig_posy2), "R9-2 mutated pos_y via wrapper assign=True!"
    if hasattr(torch, "uint64"):
        assert not _exact_tensors_equal(
            torch.tensor([18446744073709551615], dtype=torch.uint64),
            torch.tensor([-1], dtype=torch.int64),
        ), "R9-3 uint64 wrapped to -1!"
        assert not _exact_tensors_equal(
            torch.tensor([18446744073709551615], dtype=torch.uint64),
            torch.tensor([-1.0], dtype=torch.float32),
        ), "R9-3 uint64 matched FP32 -1!"
    # R10-1: Nested descendant assign_to_params_buffers under nn.Sequential(stem) + UserDict metadata rollback atomically!
    from collections import UserDict as _UserDict
    sd_w10 = {f"0.{k}": v.clone() for k, v in stem_r74.state_dict().items()}
    sd_w10["0.pos_y"] = sd_w10["0.pos_y"] + 1.0
    sd_w10_od = type(stem_r74.state_dict())(sd_w10)
    sd_w10_od._metadata = {"0.sum_proj": {"assign_to_params_buffers": True}}  # type: ignore[attr-defined]
    try:
        wrap_r92.load_state_dict(sd_w10_od, strict=True)
        raise AssertionError("R10-1 failed to reject nested descendant assign_to_params_buffers under wrapper!")
    except ValueError:
        pass
    assert torch.equal(stem_r74.pos_y, orig_posy2), "R10-1 mutated pos_y on nested descendant assign!"
    sd_ud10 = type(stem_r74.state_dict())({k: v.clone() for k, v in stem_r74.state_dict().items()})
    sd_ud10["pos_y"] = sd_ud10["pos_y"] + 1.0
    sd_ud10._metadata = _UserDict({"sum_proj": _UserDict({"assign_to_params_buffers": True})})  # type: ignore[attr-defined]
    try:
        stem_r74.load_state_dict(sd_ud10, strict=True)
        raise AssertionError("R10-1 failed to reject UserDict _metadata assign_to_params_buffers!")
    except ValueError:
        pass
    assert torch.equal(stem_r74.pos_y, orig_posy2), "R10-1 mutated pos_y on UserDict metadata!"
    # R10-6: Impossible integer telemetry at positive eps_tol MUST fail BOTH cert_valid and tol_satisfied!
    orig_query_fn = Adaptive3TierVisualMemory.query
    for bad_tel in (
        {"tier": 9, "n_tiles_opened": 42, "n_records_read": -2},
        {"tier": 2, "n_tiles_opened": 16, "n_records_read": 0},
        {"tier": 0, "n_tiles_opened": 1, "n_records_read": 16},
    ):
        def _fake_q(*a, _bt=bad_tel, **kw):
            r = orig_query_fn(*a, **kw)
            r.update(_bt)
            return r
        Adaptive3TierVisualMemory.query = staticmethod(_fake_q)  # type: ignore[assignment]
        try:
            r10_6 = Adaptive3TierVisualMemory.retrieve_single(
                q=q_64, k_v7=k_64, v=v_64, tile_ids=tids_256, tau=4.0, u=1.0, m_bound=1.0, eps_tol=0.05
            )
            assert (not r10_6["cert_valid"]) and (not r10_6["tol_satisfied"]), f"R10-6 accepted impossible telemetry {bad_tel}: {r10_6}"
        finally:
            Adaptive3TierVisualMemory.query = orig_query_fn  # type: ignore[assignment]

    # Subnormal prior mass `5e-324` tensor/tensor division regression (Stage-1 live T4 CUDA fix!)
    sub_min = math.nextafter(0.0, 1.0)
    k_sub = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=device, dtype=torch.float64)
    v_sub = torch.tensor([[0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]], device=device, dtype=torch.float64)
    tid_sub = torch.tensor([0, 0], device=device, dtype=torch.long)
    w_sub = torch.full((2,), sub_min, device=device, dtype=torch.float64)
    q_sub = torch.ones((4,), device=device, dtype=torch.float64)
    for fo_flag in (False, True):
        res_sub = Adaptive3TierVisualMemory.retrieve_single(
            q=q_sub, k_v7=k_sub, v=v_sub, tile_ids=tid_sub,
            tau=1.0, u=1.0, m_bound=1.0, eps_tol=0.0, omega=w_sub,
            use_first_order=fo_flag,
        )
        assert res_sub["cert_valid"] and torch.isfinite(res_sub["output"]).all(), (
            f"Subnormal 5e-324 retrieval failed (use_first_order={fo_flag}): {res_sub}"
        )

    # FusedClos3Linear exact parity & subclass contract
    fc3 = FusedClos3Linear(64, 128, factors=3, use_cuda_ext=True).to(device)
    ref_c3 = v62.ClosMonarchLinear(64, 128, factors=3).to(device)
    ref_c3.load_state_dict(fc3.state_dict())
    assert isinstance(fc3, v62.ClosMonarchLinear) and not hasattr(fc3, "bias")
    x_c3 = torch.randn(2, 8, 64, device=device, requires_grad=True)
    x_c3_ref = x_c3.detach().clone().requires_grad_(True)
    y_c3 = fc3(x_c3)
    y_c3_ref = ref_c3(x_c3_ref)
    assert float((y_c3 - y_c3_ref).abs().max().item()) < 1e-4
    y_c3.sum().backward(); y_c3_ref.sum().backward()
    assert float((x_c3.grad - x_c3_ref.grad).abs().max().item()) < 1e-4

    # B5 + Advisory A regressions: fixed-rho requires_grad & non-float input fail-closed even after warm cache; subnormal _safe_mat_op2_f64!
    sc_b5 = NormalizedBiExpScan2D(16, use_cuda_ext=True).to(device)
    _ = sc_b5(torch.randn(1, 16, 4, 4, device=device))  # warm _validated_sig cache
    try:
        sc_b5(torch.zeros((1, 16, 4, 4), device=device, dtype=torch.int32))
        raise AssertionError("B5: integer input was accepted by NormalizedBiExpScan2D!")
    except ValueError:
        pass
    sc_b5.rhos_x.requires_grad_(True)
    try:
        sc_b5(torch.randn(1, 16, 4, 4, device=device))
        raise AssertionError("B5: rhos_x.requires_grad=True was accepted by NormalizedBiExpScan2D!")
    except ValueError:
        pass
    sc_b5.rhos_x.requires_grad_(False)
    op_sub = _safe_mat_op2_f64(torch.full((2, 2), sub_min, device=device, dtype=torch.float64))
    assert math.isfinite(op_sub) and op_sub > 0.0, f"Advisory A subnormal _safe_mat_op2_f64 failed: {op_sub}"

    # Iter #2 B5/B6/B8 regressions:
    # B8: FP64 `_rms_norm_unit` matches explicit FP32 working precision bit-identically!
    x_b8 = torch.randn(2, 8, 32, device=device, dtype=torch.float64) * 1.234567890123
    xf_b8 = x_b8.float()
    ref_b8 = (xf_b8 * torch.rsqrt(xf_b8.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.float64)
    assert torch.equal(_rms_norm_unit(x_b8), ref_b8), "B8: FP64 _rms_norm_unit drifted from FP32 working dtype!"
    # B5: `ChordVisionStemV67.forward` emits independent `pos_yx` storage (0 cross-call aliasing or numpy cache spoof!)
    stem_b5 = ChordVisionStemV67(vis_dim=32, vis_depth=1, vis_heads=4, rail_dim=64, fine_dim=32, n_summary=4, use_cuda_scan=False).to(device)
    img_b5 = torch.randn(2, 3, 16, 16, device=device)
    _, _, p_b5_1 = stem_b5(img_b5)
    _, _, p_b5_2 = stem_b5(img_b5)
    p_b5_orig = p_b5_2.clone()
    with torch.no_grad():
        p_b5_1[0].fill_(7.0)
    assert torch.equal(p_b5_2, p_b5_orig), "B5: mutating pos_yx from call 1 aliased call 2!"
    assert infer_grid_hw_from_pos_yx(p_b5_1, p_b5_1.size(1)) is None, "B5: mutated pos_yx spoofed infer_grid_hw_from_pos_yx!"
    # B6: Hook-observed sequence lengths on `ffn` (`[P, S]` & `[P, 0]`) and Stage C1 pre-hook mutation isolation!
    blk_b6 = ChordVisionBlockV67(vis_dim=32, vis_heads=4, use_cuda_scan=False).to(device)
    seen_ffn_lens: list[int] = []
    h_ffn = blk_b6.ffn.register_forward_hook(lambda _m, inp, _out: seen_ffn_lens.append(int(inp[0].size(1))))
    try:
        _ = blk_b6(torch.randn(1, 6, 32, device=device), torch.randn(1, 2, 32, device=device), 2, 3)
        assert seen_ffn_lens == [6, 2], f"B6: hooked Stage D FFN saw batched lengths {seen_ffn_lens} instead of [6, 2]!"
        seen_ffn_lens.clear()
        _ = blk_b6(torch.randn(1, 6, 32, device=device), torch.randn(1, 0, 32, device=device), 2, 3)
        assert seen_ffn_lens == [6, 0], f"B6: hooked Stage D FFN empty-s saw {seen_ffn_lens} instead of [6, 0]!"
    finally:
        h_ffn.remove()
    seen_s2p_norm: list[float] = []
    h_c1 = blk_b6.p2s_k.register_forward_pre_hook(lambda _m, inp: (inp[0].fill_(0.0),))
    h_c2 = blk_b6.s2p_q.register_forward_pre_hook(lambda _m, inp: seen_s2p_norm.append(float(inp[0].abs().max().item())))
    try:
        x_b6 = torch.randn(1, 6, 32, device=device)
        s_b6 = torch.randn(1, 2, 32, device=device)
        x_out_hooked, _ = blk_b6(x_b6, s_b6, 2, 3)
        assert torch.isfinite(x_out_hooked).all()
        assert seen_s2p_norm and seen_s2p_norm[0] > 0.1, f"B6: Stage C1 in-place hook leaked zeroed x_norm into Stage C2: {seen_s2p_norm}!"
    finally:
        h_c1.remove()
        h_c2.remove()
    # B6 R3: Self-removing one-shot `p2s_k` forward hook (`args[0].add_(3); handle.remove()`) MUST NOT leak into Stage C2 `x_norm`!
    x_b6_os = torch.randn(1, 6, 32, device=device)
    s_b6_os = torch.randn(1, 2, 32, device=device)
    x_ref_os, s_ref_os = blk_b6(x_b6_os, s_b6_os, 2, 3)
    os_handle: list[Any] = []
    os_s2p_q: list[torch.Tensor] = []

    def _oneshot_c1(_m, inp, _out):
        with torch.no_grad():
            inp[0].add_(3.0)
        if os_handle:
            os_handle[0].remove()

    os_handle.append(blk_b6.p2s_k.register_forward_hook(_oneshot_c1))
    h_os_q = blk_b6.s2p_q.register_forward_pre_hook(lambda _m, inp: os_s2p_q.append(inp[0].detach().clone()))
    try:
        x_os_out, _ = blk_b6(x_b6_os, s_b6_os, 2, 3)
        assert torch.isfinite(x_os_out).all()
        # Compare Stage C2 `s2p_q` input against exact unmutated Stage C2 `_rms_norm_unit(x_after_ab)`
        os_ref_q: list[torch.Tensor] = []
        h_ref_q = blk_b6.s2p_q.register_forward_pre_hook(lambda _m, inp: os_ref_q.append(inp[0].detach().clone()))
        try:
            _ = blk_b6(x_b6_os, s_b6_os, 2, 3)
        finally:
            h_ref_q.remove()
        assert torch.equal(os_s2p_q[0], os_ref_q[0]), "B6 R3: one-shot self-removing p2s_k hook leaked mutated x_norm into Stage C2!"
        # Also verify under torch.inference_mode() (where tensor._version is unavailable!)
        os_inf_q: list[torch.Tensor] = []
        os_handle.clear()
        os_handle.append(blk_b6.p2s_k.register_forward_hook(_oneshot_c1))
        h_inf_q = blk_b6.s2p_q.register_forward_pre_hook(lambda _m, inp: os_inf_q.append(inp[0].detach().clone()))
        try:
            with torch.inference_mode():
                _ = blk_b6(x_b6_os, s_b6_os, 2, 3)
        finally:
            h_inf_q.remove()
        assert float((os_inf_q[0] - os_ref_q[0]).abs().max().item()) == 0.0, "B6 R3: inference_mode one-shot hook leaked mutated x_norm!"
    finally:
        h_os_q.remove()
        if os_handle:
            os_handle[0].remove()

    report.update({
        "block_params": blk_params,
        "stem_params": stem_params,
        "simplex_mass_err": diag_err,
        "astra_counterexample_defeated": True,
        "b1_b2_b5_c7_regressions_passed": True,
        "round4_regressions_passed": True,
        "round5_regressions_passed": True,
        "vi4_secant_checks": {
            "tau20_rank8_tangent_tier1_cert": round(r_tan_lg["tier1_cert_l2"], 6),
            "tau20_rank8_secant_tier1_cert": round(r_sec_lg["tier1_cert_l2"], 6),
            "remote_omission_n_omitted": int(r_omit["n_tiles_omitted"]),
            "remote_omission_cert_l2": round(r_omit["cert_l2"], 8),
            "remote_omission_actual_l2": round(r_omit["actual_l2"], 8),
        },
        "adaptive_3tier_checks": tier_checks,
        "lowrank_64x64_m16_checks": {
            "raw_page_kv_scalars": raw_scalars,
            "full_cov_scalars": full_cov_scalars,
            "rank4_cov_scalars": r4_cov_scalars,
            "rank4_total_scalars": r4_total_scalars,
            "rank8_cov_scalars": r8_cov_scalars,
            "rank8_total_scalars": r8_total_scalars,
            "max_sigma_16": max_sv16,
            "tier1_cert_l2": {
                k_lbl: round(lr_tier1[k_lbl]["cert_l2"], 6) for k_lbl in ("full", "rank15", "rank8", "rank4", "rank0")
            },
            "tier1_max_eta_r": {
                k_lbl: round(lr_tier1[k_lbl]["max_eta_r"], 6) for k_lbl in ("full", "rank15", "rank8", "rank4", "rank0")
            },
            "tolerances": lr_tol_summary,
        },
        "status": "PASS",
    })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChordVisionV67 self-test")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test(), indent=2))
